import pytest

from nexus_core.approvals import ApprovalQueue
from nexus_core.browser import BridgeDriver, BrowserError, FakeDriver, GatedBrowser, RiskPolicy, TOOLS

PAGE = {
    "#q": {"tag": "input", "attrs": {"type": "text", "name": "q"}},
    "#pw": {"tag": "input", "attrs": {"type": "password", "name": "password"}},
    "#buy": {"tag": "button", "text": "Place order"},
    "#tweet": {"tag": "button", "text": "Post"},
    "#login": {"tag": "button", "text": "Sign in"},
    "#del": {"tag": "button", "text": "Delete account"},
    "#go": {"tag": "button", "attrs": {"type": "submit"}},
    "#tab": {"tag": "a", "text": "Docs", "attrs": {"href": "/docs"}},
    "#cart": {"tag": "a", "text": "View", "attrs": {"href": "https://shop.test/checkout"}},
}


def setup(dry_run=True):
    d = FakeDriver(PAGE, "https://site.test")
    q = ApprovalQueue(dry_run=dry_run)
    return d, q, GatedBrowser(d, q)


def test_read_only_actions_run_directly():
    d, q, b = setup()
    assert b.navigate("https://site.test/a")["ok"]
    assert b.read_page()["ok"]
    assert b.run("get_url")["result"]["url"] == "https://site.test/a"
    assert q.list() == []
    assert d.actions() == ["navigate", "get_text", "get_url"]


def test_screenshot_is_shortened_for_model():
    _, _, b = setup()
    r = b.screenshot()["result"]
    assert "data_url" not in r and r["data_url_length"] > 200


@pytest.mark.parametrize("selector,kind", [
    ("#buy", "buy"), ("#tweet", "post"), ("#login", "login"), ("#del", "delete"),
    ("#go", "submit"), ("#cart", "buy"), ("#missing", "submit"),
])
def test_risky_clicks_are_queued_not_run(selector, kind):
    d, q, b = setup()
    res = b.click(selector)
    assert res["pending_approval"] and res["kind"] == kind
    assert "click" not in d.actions()
    assert q.get(res["pending_approval"]).kind == kind


def test_plain_click_runs():
    d, q, b = setup()
    assert b.click("#tab")["ok"]
    assert "click" in d.actions() and q.list() == []


def test_typing_rules():
    d, q, b = setup()
    assert b.type("#q", "cats")["ok"] and q.list() == []
    r = b.type("#q", "cats", submit=True)
    assert r["kind"] == "submit"
    r = b.type("#pw", "hunter2")
    assert r["kind"] == "login"
    assert [a for a in d.actions() if a == "type"] == ["type"]


def test_enter_key_is_gated_other_keys_are_not():
    d, q, b = setup()
    assert b.run("press", {"key": "Escape"})["ok"]
    assert b.run("press", {"key": "Enter"})["kind"] == "submit"
    assert d.actions().count("press") == 1


def test_approved_action_runs_only_in_live_mode():
    d, q, b = setup(dry_run=True)
    pid = b.click("#buy")["pending_approval"]
    assert q.approve(pid, "joshua")["dry_run"] is True
    assert "click" not in d.actions()

    d, q, b = setup(dry_run=False)
    pid = b.click("#buy")["pending_approval"]
    assert "click" not in d.actions()
    assert q.approve(pid, "joshua")["status"] == "executed"
    assert d.calls[-1] == ("click", {"selector": "#buy"})


def test_rejected_action_never_runs():
    d, q, b = setup(dry_run=False)
    pid = b.click("#tweet")["pending_approval"]
    q.reject(pid, "no")
    assert "click" not in d.actions()


def test_unknown_action_refused():
    _, q, b = setup()
    assert b.run("eval_js", {"code": "1"})["ok"] is False
    assert q.list() == []


def test_policy_can_allow_unknown_targets():
    assert RiskPolicy(gate_unknown=False).classify("click", {"selector": "#x"}, None).kind is None


def test_tool_schema_matches_actions():
    names = {t["function"]["name"] for t in TOOLS}
    assert {"navigate", "get_text", "click", "type", "screenshot"} <= names


def test_bridge_driver_requires_https_off_loopback():
    with pytest.raises(BrowserError):
        BridgeDriver("http://example.com:17777")
    BridgeDriver("http://127.0.0.1:17777")
    BridgeDriver("https://bridge.example.com")


def test_bridge_driver_protocol(monkeypatch):
    monkeypatch.setenv("NEXUS_BRIDGE_TOKEN", "tok-123")
    seen = {}

    def transport(method, url, headers, body, timeout):
        seen.update(method=method, url=url, headers=headers, body=body)
        return 200, {"ok": True, "result": {"url": "u"}}

    d = BridgeDriver(transport=transport)
    assert d.run("get_url", {})["ok"]
    assert seen["url"] == "http://127.0.0.1:17777/command"
    assert seen["headers"]["X-Auth-Token"] == "tok-123"
    assert seen["body"]["action"] == "get_url"


def test_bridge_driver_errors(monkeypatch):
    monkeypatch.delenv("NEXUS_BRIDGE_TOKEN", raising=False)
    d401 = BridgeDriver(transport=lambda *a: (401, {}))
    assert "auth token" in d401.run("get_url", {})["error"]
    d402 = BridgeDriver(transport=lambda *a: (402, {"error": "free tier limit reached"}))
    assert "free tier" in d402.run("get_url", {})["error"]
    assert BridgeDriver(transport=lambda *a: (200, {})).run("nope", {})["ok"] is False
