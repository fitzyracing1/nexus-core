"""examples/xai_backup: nexus-core as the user-side backup behind xai-sdk's on_unavailable hook."""
from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

pytest.importorskip("xai_sdk.fallback", reason="needs xai-sdk with on_unavailable (examples/xai_backup/requirements.txt)")

from xai_sdk import Client  # noqa: E402
from xai_sdk.chat import system, tool, user  # noqa: E402

from nexus_core.approvals import ApprovalQueue  # noqa: E402
from nexus_core.chat import OpenAICompatClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "xai_backup"))
from backup import make_on_unavailable  # noqa: E402

NO_RETRIES = [("grpc.enable_retries", 0)]


@pytest.fixture
def dead_host():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"localhost:{s.getsockname()[1]}"


@pytest.fixture
def backup(monkeypatch):
    monkeypatch.setenv("NEXUS_BACKUP_KEY", "test-key")
    sent = []

    def transport(method, url, headers, body, timeout):
        sent.append(body)
        return 200, {"choices": [{"message": {"content": "backup answer"}}]}

    client = OpenAICompatClient("https://backup.example/v1", "backup-model",
                                api_key_env="NEXUS_BACKUP_KEY", transport=transport)
    client.sent = sent
    return client


def _chat(host, hook, *messages):
    chat = Client(api_key="test", api_host=host, channel_options=NO_RETRIES,
                  on_unavailable=hook).chat.create(model="grok-4.6")
    for m in messages:
        chat.append(m)
    return chat


def test_backup_answers_sample_and_stream(dead_host, backup):
    chat = _chat(dead_host, make_on_unavailable(backup), system("be brief"), user("hi"))
    assert chat.sample().content == "backup answer"
    assert "".join(c.content for _, c in chat.stream()) == "backup answer"
    assert backup.sent[0]["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]


def test_queue_mode_sends_nothing_until_approved(dead_host, backup):
    queue = ApprovalQueue(":memory:", dry_run=False)
    chat = _chat(dead_host, make_on_unavailable(backup, queue=queue), user("hi"))
    assert "queued for approval" in chat.sample().content
    assert backup.sent == []
    [item] = queue.pending()
    assert item.kind == "send" and item.payload["messages"] == [{"role": "user", "content": "hi"}]
    result = queue.approve(item.id, approved_by="owner")
    assert backup.sent and result
    assert queue.get(item.id).status == "executed"


def test_unsupported_requests_reraise(dead_host, backup):
    import grpc

    chat = Client(api_key="test", api_host=dead_host, channel_options=NO_RETRIES,
                  on_unavailable=make_on_unavailable(backup)).chat.create(
        model="grok-4.6", tools=[tool(name="f", description="d", parameters={"type": "object", "properties": {}})])
    chat.append(user("hi"))
    with pytest.raises(grpc.RpcError):
        chat.sample()
    assert backup.sent == []


def test_backup_failure_reraises_original_error(dead_host, monkeypatch):
    import grpc

    monkeypatch.setenv("NEXUS_BACKUP_KEY", "test-key")
    broken = OpenAICompatClient("https://backup.example/v1", "m", api_key_env="NEXUS_BACKUP_KEY",
                                transport=lambda *a: (503, {"error": "down too"}))
    chat = _chat(dead_host, make_on_unavailable(broken), user("hi"))
    with pytest.raises(grpc.RpcError) as excinfo:
        chat.sample()
    assert excinfo.value.code() == grpc.StatusCode.UNAVAILABLE


def test_needs_backup_or_queue():
    with pytest.raises(ValueError):
        make_on_unavailable()
