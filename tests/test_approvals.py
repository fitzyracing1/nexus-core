import pytest

from nexus_core.approvals import APPROVED, EXECUTED, FAILED, PENDING, REJECTED, ApprovalError, ApprovalQueue


def test_default_is_dry_run():
    assert ApprovalQueue().dry_run is True


def test_propose_does_not_execute():
    q = ApprovalQueue(dry_run=False)
    ran = []
    q.register_executor("post", lambda p: ran.append(p))
    item = q.propose("post", "post hello", {"text": "hello"})
    assert item.status == PENDING
    assert ran == []
    assert [i.id for i in q.pending()] == [item.id]


def test_dry_run_approve_runs_nothing():
    q = ApprovalQueue()
    ran = []
    q.register_executor("send", lambda p: ran.append(p))
    item = q.propose("send", "email bob", {"to": "bob"})
    res = q.approve(item.id, "joshua")
    assert res["dry_run"] is True and res["status"] == APPROVED
    assert res["would_run"]["payload"] == {"to": "bob"}
    assert ran == []
    assert q.get(item.id).status == APPROVED


def test_live_approve_runs_executor_once():
    q = ApprovalQueue(dry_run=False)
    ran = []
    q.register_executor("buy", lambda p: ran.append(p) or {"order": 1})
    item = q.propose("buy", "buy a cable", {"sku": "x"})
    res = q.approve(item.id, "joshua")
    assert res["status"] == EXECUTED and res["result"] == {"order": 1}
    assert ran == [{"sku": "x"}]
    with pytest.raises(ApprovalError):
        q.approve(item.id, "joshua")
    assert len(ran) == 1


def test_approve_requires_approver():
    q = ApprovalQueue()
    item = q.propose("post", "x", {})
    with pytest.raises(ApprovalError):
        q.approve(item.id, "  ")


def test_reject_blocks_later_approval():
    q = ApprovalQueue(dry_run=False)
    ran = []
    q.register_executor("delete", lambda p: ran.append(p))
    item = q.propose("delete", "delete repo", {"repo": "r"})
    assert q.reject(item.id, "no")["status"] == REJECTED
    with pytest.raises(ApprovalError):
        q.approve(item.id, "joshua")
    assert ran == []


def test_unknown_kind_and_empty_summary_refused():
    q = ApprovalQueue()
    with pytest.raises(ApprovalError):
        q.propose("transfer", "move money", {})
    with pytest.raises(ApprovalError):
        q.propose("post", "   ", {})


def test_missing_executor_keeps_item_approved():
    q = ApprovalQueue(dry_run=False)
    item = q.propose("submit", "submit form", {})
    with pytest.raises(ApprovalError):
        q.approve(item.id, "joshua")
    assert q.get(item.id).status == APPROVED


def test_named_executors_do_not_collide():
    q = ApprovalQueue(dry_run=False)
    a, b = [], []
    q.register_executor("post", lambda p: a.append(p))
    q.register_executor("post", lambda p: b.append(p), name="browser")
    q.approve(q.propose("post", "app post", {"n": 1}).id, "j")
    q.approve(q.propose("post", "browser post", {"n": 2}, executor="browser").id, "j")
    assert a == [{"n": 1}] and b == [{"n": 2}]


def test_executor_failure_marks_failed_and_can_retry():
    q = ApprovalQueue(dry_run=False)
    calls = []

    def flaky(p):
        calls.append(p)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return "ok"

    q.register_executor("post", flaky)
    item = q.propose("post", "p", {})
    with pytest.raises(RuntimeError):
        q.approve(item.id, "j")
    assert q.get(item.id).status == FAILED
    assert q.approve(item.id, "j")["status"] == EXECUTED


def test_list_filters_and_audit(tmp_path):
    db = tmp_path / "q.db"
    q = ApprovalQueue(db)
    i1 = q.propose("post", "a", {})
    i2 = q.propose("send", "b", {})
    q.reject(i2.id, "nope")
    assert [i.id for i in q.list(status="pending")] == [i1.id]
    assert [i.id for i in q.list(kind="send")] == [i2.id]
    events = [e["event"] for e in q.audit_log(i2.id)]
    assert events == ["propose", "reject"]
    q.close()
    # persisted
    q2 = ApprovalQueue(db)
    assert len(q2.list()) == 2


def test_payload_must_be_json():
    q = ApprovalQueue()
    with pytest.raises(ApprovalError):
        q.propose("post", "x", {"obj": object()})
