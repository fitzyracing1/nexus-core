"""Offline demo: the xAI SDK keeps answering while its API host is unreachable.

Points ``xai_sdk.Client`` at a local port with nothing listening (so every call fails
with UNAVAILABLE, like an outage) and uses a fake HTTP transport for the backup, so no
network and no API key are needed.

    pip install --no-deps -r examples/xai_backup/requirements.txt   # xai-sdk with on_unavailable
    python examples/xai_backup/app.py
"""
from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backup import make_on_unavailable  # noqa: E402

from nexus_core.approvals import ApprovalQueue  # noqa: E402
from nexus_core.chat import OpenAICompatClient  # noqa: E402


def _dead_host() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"localhost:{s.getsockname()[1]}"


def _fake_backup(method, url, headers, body, timeout):
    last = body["messages"][-1]["content"]
    return 200, {"choices": [{"message": {"content": f"(backup) you said: {last}"}}]}


def main(out=print) -> int:
    try:
        from xai_sdk import Client
        from xai_sdk.chat import user
        from xai_sdk.fallback import UnavailableCall  # noqa: F401  (only in xai-sdk with on_unavailable)
    except ImportError:
        out("needs an xai-sdk build with the on_unavailable hook; see examples/xai_backup/README.md")
        return 2

    os.environ.setdefault("NEXUS_BACKUP_KEY", "demo-not-a-real-key")
    backup = OpenAICompatClient(
        "https://backup.example/v1", "backup-model", api_key_env="NEXUS_BACKUP_KEY", transport=_fake_backup
    )
    no_retries = [("grpc.enable_retries", 0)]

    # 1. Direct backup: answers come from the backup provider.
    client = Client(api_key="demo", api_host=_dead_host(), channel_options=no_retries,
                    on_unavailable=make_on_unavailable(backup, log=out))
    chat = client.chat.create(model="grok-4.6")
    chat.append(user("hello while xAI is down"))
    out("sample:", chat.sample().content)
    out("stream:", "".join(chunk.content for _, chunk in chat.stream()))

    # 2. Approval-gated backup: nothing is sent anywhere until the owner approves.
    queue = ApprovalQueue(":memory:", dry_run=True)
    client = Client(api_key="demo", api_host=_dead_host(), channel_options=no_retries,
                    on_unavailable=make_on_unavailable(backup, queue=queue, log=out))
    chat = client.chat.create(model="grok-4.6")
    chat.append(user("this one needs approval first"))
    out("sample:", chat.sample().content)
    out("pending:", [item.summary for item in queue.pending()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
