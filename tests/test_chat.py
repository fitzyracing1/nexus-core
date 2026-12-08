import json

import pytest

from nexus_core.approvals import ApprovalQueue
from nexus_core.browser import FakeDriver, GatedBrowser
from nexus_core.chat import ChatError, ChatSession, OpenAICompatClient, chat_completions_url, run_repl

KEY = "sk-test-not-a-real-key-1234567890"


class FakeHttp:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, method, url, headers, body, timeout):
        self.requests.append({"method": method, "url": url, "headers": headers, "body": json.loads(json.dumps(body))})
        return self.replies.pop(0)


def ok(content="", tool_calls=None):
    return 200, {"choices": [{"message": {"content": content, "tool_calls": tool_calls}}]}


def call(name, args, cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("NEXUS_API_KEY", KEY)


def test_url_building_and_https_only():
    assert chat_completions_url("https://api.x.ai/v1/") == "https://api.x.ai/v1/chat/completions"
    assert chat_completions_url("https://h/v1/chat/completions") == "https://h/v1/chat/completions"
    for bad in ("http://api.x.ai/v1", "ftp://x", ""):
        with pytest.raises(ChatError):
            chat_completions_url(bad)


def test_key_only_from_env(monkeypatch):
    monkeypatch.delenv("NEXUS_API_KEY", raising=False)
    with pytest.raises(TypeError):
        OpenAICompatClient("https://h/v1", "m", api_key=KEY)  # no such parameter
    c = OpenAICompatClient("https://h/v1", "m", transport=FakeHttp([]))
    assert not c.has_key
    with pytest.raises(ChatError):
        c.complete([{"role": "user", "content": "hi"}])


def test_complete_sends_bearer_and_model(key):
    http = FakeHttp([ok("hello")])
    c = OpenAICompatClient("https://h/v1", "grok-x", transport=http)
    assert c.complete([{"role": "user", "content": "hi"}])["content"] == "hello"
    r = http.requests[0]
    assert r["url"] == "https://h/v1/chat/completions"
    assert r["headers"]["Authorization"] == f"Bearer {KEY}"
    assert r["body"]["model"] == "grok-x" and "tools" not in r["body"]


def test_error_messages_redact_key(key):
    http = FakeHttp([(401, {"error": {"message": f"bad key {KEY}"}})])
    c = OpenAICompatClient("https://h/v1", "m", transport=http)
    with pytest.raises(ChatError) as e:
        c.complete([{"role": "user", "content": "hi"}])
    assert KEY not in str(e.value) and "[redacted-key]" in str(e.value)


def test_network_error_redacts_key(key):
    def boom(*a):
        raise OSError(f"connection reset {KEY}")
    c = OpenAICompatClient("https://h/v1", "m", transport=boom)
    with pytest.raises(ChatError) as e:
        c.complete([{"role": "user", "content": "hi"}])
    assert KEY not in str(e.value)


def test_malformed_reply(key):
    c = OpenAICompatClient("https://h/v1", "m", transport=FakeHttp([(200, {"nope": 1})]))
    with pytest.raises(ChatError):
        c.complete([{"role": "user", "content": "hi"}])


def test_demo_mode_without_key(monkeypatch):
    monkeypatch.delenv("NEXUS_API_KEY", raising=False)
    http = FakeHttp([])
    s = ChatSession(OpenAICompatClient("https://h/v1", "m", transport=http))
    r = s.send("hello there")
    assert r.mode == "demo" and "hello there" in r.content
    assert http.requests == []


def test_tool_loop_reads_page_and_queues_risky_click(key):
    d = FakeDriver({"#buy": {"tag": "button", "text": "Buy now"}, "p": {"tag": "p", "text": "Cable $5"}})
    q = ApprovalQueue()
    http = FakeHttp([
        ok(tool_calls=[call("get_text", {"selector": "p"}, "a")]),
        ok(tool_calls=[call("click", {"selector": "#buy"}, "b")]),
        ok("I read the page; the purchase is waiting for your approval."),
    ])
    s = ChatSession(OpenAICompatClient("https://h/v1", "m", transport=http), browser=GatedBrowser(d, q), queue=q)
    r = s.send("buy the cable")
    assert r.mode == "live" and len(r.pending_approvals) == 1
    assert "click" not in d.actions()
    assert q.get(r.pending_approvals[0]).kind == "buy"
    # tool results went back to the model
    last = http.requests[-1]["body"]["messages"]
    assert last[0]["role"] == "system"
    assert any(m["role"] == "tool" and "Cable $5" in m["content"] for m in last)
    assert {t["function"]["name"] for t in http.requests[0]["body"]["tools"]} >= {"click", "propose_action"}


def test_propose_action_tool(key):
    q = ApprovalQueue()
    http = FakeHttp([
        ok(tool_calls=[call("propose_action", {"kind": "post", "summary": "post hi", "payload": {"text": "hi"}})]),
        ok("queued"),
    ])
    s = ChatSession(OpenAICompatClient("https://h/v1", "m", transport=http), queue=q)
    r = s.send("post hi")
    assert r.pending_approvals == [1]
    assert q.get(1).payload == {"text": "hi"} and q.get(1).source == "chat"


def test_bad_kind_from_model_is_reported_not_queued(key):
    q = ApprovalQueue()
    http = FakeHttp([ok(tool_calls=[call("propose_action", {"kind": "wire", "summary": "x"})]), ok("ok")])
    s = ChatSession(OpenAICompatClient("https://h/v1", "m", transport=http), queue=q)
    s.send("x")
    assert q.list() == []
    assert '"ok": false' in http.requests[1]["body"]["messages"][-1]["content"]


def test_unknown_tool_and_round_limit(key):
    http = FakeHttp([ok(tool_calls=[call("rm_rf", {})])] * 3)
    s = ChatSession(OpenAICompatClient("https://h/v1", "m", transport=http), max_rounds=3)
    r = s.send("x")
    assert "too many tool rounds" in r.content
    assert r.tool_calls[0]["ok"] is False


def test_history_is_kept_between_turns(key):
    http = FakeHttp([ok("one"), ok("two")])
    s = ChatSession(OpenAICompatClient("https://h/v1", "m", transport=http))
    s.send("first")
    s.send("second")
    contents = [m["content"] for m in http.requests[1]["body"]["messages"]]
    assert contents[1:] == ["first", "one", "second"]


def test_empty_message_refused(key):
    with pytest.raises(ChatError):
        ChatSession(OpenAICompatClient("https://h/v1", "m", transport=FakeHttp([]))).send("  ")


def test_repl_adapter(monkeypatch):
    monkeypatch.delenv("NEXUS_API_KEY", raising=False)
    lines = iter(["hi", ""])
    out = []
    run_repl(ChatSession(OpenAICompatClient("https://h/v1", "m")), lambda _: next(lines), out.append)
    assert "demo" in out[0] and "hi" in out[1]
