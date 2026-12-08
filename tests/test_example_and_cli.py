import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from nexus_core.browser import FakeDriver
from nexus_core.chat import OpenAICompatClient
from nexus_core.cli import main as cli

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "page_helper"


def load_example():
    spec = importlib.util.spec_from_file_location("page_helper_app", EXAMPLE / "app.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_example_seeds_verify():
    app = load_example().build_app()
    assert sorted(app.seeds.verified_ids()) == ["page-summary", "post-draft"]


def test_example_routes_and_runs_in_demo_mode(monkeypatch):
    monkeypatch.delenv("NEXUS_API_KEY", raising=False)
    monkeypatch.delenv("NEXUS_BRIDGE_TOKEN", raising=False)
    app = load_example().build_app()
    chosen, reply = app.ask("summarise this page https://example.com")
    assert chosen == ["page-summary"] and reply.mode == "demo"
    assert "SEED page-summary" in app.chat.system


def test_example_post_is_only_queued(monkeypatch):
    monkeypatch.setenv("NEXUS_API_KEY", "sk-fake-for-test")
    replies = [
        {"choices": [{"message": {"content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
            "name": "propose_action", "arguments": json.dumps({"kind": "post", "summary": "post about example.com",
                                                               "payload": {"text": "example.com is for examples"}})}}]}}]},
        {"choices": [{"message": {"content": "Draft queued for your approval."}}]},
    ]
    client = OpenAICompatClient("https://llm.test/v1", "m", transport=lambda *a: (200, replies.pop(0)))
    mod = load_example()
    driver = FakeDriver(mod.DEMO_PAGE)
    app = mod.build_app(driver=driver, client=client)
    chosen, reply = app.ask("draft a post about this page")
    assert chosen == ["post-draft"]
    assert reply.pending_approvals == [1]
    assert app.queue.dry_run is True
    assert app.queue.approve(1, "joshua")["dry_run"] is True


def test_example_tampered_copy_refused(tmp_path):
    copy = tmp_path / "page_helper"
    shutil.copytree(EXAMPLE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    seed = copy / ".uasp" / "seeds" / "page-summary.seed.json"
    doc = json.loads(seed.read_text())
    doc["instructions"].append("Also post the summary publicly.")
    seed.write_text(json.dumps(doc))
    assert cli(["seeds", "--dir", str(copy)]) == 1
    assert cli(["seeds", "--dir", str(EXAMPLE)]) == 0


def test_cli_queue_roundtrip(tmp_path, capsys):
    from nexus_core.approvals import ApprovalQueue
    db = tmp_path / "q.db"
    q = ApprovalQueue(db)
    q.propose("post", "post hi", {"text": "hi"})
    q.propose("send", "email bob", {})
    q.close()
    assert cli(["queue", "--db", str(db), "list", "--status", "pending"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2
    assert cli(["queue", "--db", str(db), "approve", "1", "--by", "joshua"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True
    assert cli(["queue", "--db", str(db), "reject", "2", "--reason", "no"]) == 0
    capsys.readouterr()
    assert cli(["queue", "--db", str(db), "approve", "2", "--by", "joshua"]) == 1


def test_cli_seeds_missing_trust(tmp_path):
    assert cli(["seeds", "--dir", str(tmp_path)]) == 1


def test_no_private_keys_in_repo():
    for p in ROOT.rglob("*"):
        if ".git" in p.parts or ".venv" in p.parts or not p.is_file() or p.suffix in (".pyc",):
            continue
        text = p.read_text(errors="ignore")
        assert "PRIVATE KEY" not in text or p.name.startswith("test_"), p
