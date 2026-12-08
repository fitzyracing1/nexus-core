"""Approval queue for every outward action.

Pattern taken from the siteless core outbox (fitzyracing1/siteless, queue.mjs):
an app *proposes* an outward action; nothing runs until the owner approves that
exact item, and even then the queue stays in dry-run mode unless the app was
built with ``dry_run=False``.

Kinds of outward action (post, send, buy, submit, delete, login, ...) each have
an executor registered by the app. Approving an item in live mode calls its
executor exactly once. Approving in dry-run mode records what *would* have run.

Storage is a single SQLite file (stdlib ``sqlite3``) or ``:memory:``.
Every state change is appended to an audit log table.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Outward action kinds. Apps may add their own with ``ApprovalQueue(kinds=...)``.
DEFAULT_KINDS = ("post", "send", "buy", "submit", "delete", "login")

PENDING = "pending"
APPROVED = "approved"          # approved, dry run only: nothing was executed
EXECUTED = "executed"          # approved and the executor ran successfully
FAILED = "failed"              # approved, executor raised; may be approved again
REJECTED = "rejected"
STATUSES = (PENDING, APPROVED, EXECUTED, FAILED, REJECTED)

Executor = Callable[[dict[str, Any]], Any]


class ApprovalError(RuntimeError):
    """An approval-queue rule was broken (unknown item, wrong state, ...)."""


@dataclass(frozen=True)
class Item:
    id: int
    kind: str
    summary: str
    payload: dict[str, Any]
    source: str
    executor: str
    status: str
    created_at: float
    decided_at: float | None
    decided_by: str | None
    note: str | None
    result: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "summary": self.summary, "payload": self.payload,
            "source": self.source, "executor": self.executor, "status": self.status, "created_at": self.created_at,
            "decided_at": self.decided_at, "decided_by": self.decided_by, "note": self.note,
            "result": self.result,
        }


_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  summary TEXT NOT NULL,
  payload TEXT NOT NULL,
  source TEXT NOT NULL,
  executor TEXT NOT NULL DEFAULT 'default',
  status TEXT NOT NULL,
  created_at REAL NOT NULL,
  decided_at REAL,
  decided_by TEXT,
  note TEXT,
  result TEXT
);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at REAL NOT NULL,
  actor TEXT NOT NULL,
  event TEXT NOT NULL,
  item_id INTEGER,
  detail TEXT
);
"""


class ApprovalQueue:
    """Propose / list / approve / reject outward actions. Dry run by default."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        dry_run: bool = True,
        kinds: tuple[str, ...] | list[str] = DEFAULT_KINDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.dry_run = dry_run
        self.kinds = tuple(kinds)
        self._clock = clock
        self._executors: dict[tuple[str, str], Executor] = {}
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        self._db.commit()

    # ------------------------------------------------------------ setup
    def register_executor(self, kind: str, fn: Executor, *, name: str = "default") -> None:
        """Register the function that performs ``kind`` once an item is approved (live mode).

        ``name`` lets several modules handle the same kind (e.g. the browser's
        "post" click and an app's own X publisher); a proposal names its executor.
        """
        self._check_kind(kind)
        self._executors[(kind, name)] = fn

    def _check_kind(self, kind: str) -> None:
        if kind not in self.kinds:
            raise ApprovalError(f"unknown kind {kind!r}; expected one of {', '.join(self.kinds)}")

    # ------------------------------------------------------------ helpers
    def _audit(self, actor: str, event: str, item_id: int | None, detail: Any = None) -> None:
        self._db.execute(
            "INSERT INTO audit (at, actor, event, item_id, detail) VALUES (?, ?, ?, ?, ?)",
            (self._clock(), actor, event, item_id, json.dumps(detail, default=str) if detail is not None else None),
        )

    @staticmethod
    def _row(row: sqlite3.Row) -> Item:
        return Item(
            id=row["id"], kind=row["kind"], summary=row["summary"], payload=json.loads(row["payload"]),
            source=row["source"], executor=row["executor"], status=row["status"], created_at=row["created_at"],
            decided_at=row["decided_at"], decided_by=row["decided_by"], note=row["note"],
            result=json.loads(row["result"]) if row["result"] is not None else None,
        )

    # ------------------------------------------------------------ API
    def propose(self, kind: str, summary: str, payload: dict[str, Any] | None = None, *,
                source: str = "app", executor: str = "default") -> Item:
        """Queue an outward action. It does NOT run. Returns the pending item."""
        self._check_kind(kind)
        summary = str(summary or "").strip()
        if not summary:
            raise ApprovalError("summary is required: say in plain words what this action will do")
        payload = dict(payload or {})
        try:
            blob = json.dumps(payload, sort_keys=True)
        except TypeError as exc:
            raise ApprovalError(f"payload must be JSON-serialisable: {exc}") from exc
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO items (kind, summary, payload, source, executor, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (kind, summary, blob, source, executor, PENDING, self._clock()),
            )
            item_id = int(cur.lastrowid)
            self._audit(source, "propose", item_id, {"kind": kind})
            self._db.commit()
            return self.get(item_id)

    def get(self, item_id: int) -> Item:
        row = self._db.execute("SELECT * FROM items WHERE id = ?", (int(item_id),)).fetchone()
        if row is None:
            raise ApprovalError(f"no queue item #{item_id}")
        return self._row(row)

    def list(self, status: str | None = None, kind: str | None = None) -> list[Item]:
        where, args = [], []
        if status:
            if status not in STATUSES:
                raise ApprovalError(f"unknown status {status!r}")
            where.append("status = ?")
            args.append(status)
        if kind:
            where.append("kind = ?")
            args.append(kind)
        sql = "SELECT * FROM items" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id"
        return [self._row(r) for r in self._db.execute(sql, args).fetchall()]

    def pending(self) -> list[Item]:
        return self.list(PENDING)

    def approve(self, item_id: int, approved_by: str) -> dict[str, Any]:
        """Approve one item. Live mode runs its executor once; dry-run mode runs nothing."""
        approved_by = str(approved_by or "").strip()
        if not approved_by:
            raise ApprovalError("approved_by is required (who said yes?)")
        with self._lock:
            item = self.get(item_id)
            if item.status not in (PENDING, APPROVED, FAILED):
                raise ApprovalError(f"item #{item.id} is {item.status}; only pending, approved (dry run) or failed items can be approved")
            now = self._clock()
            self._db.execute(
                "UPDATE items SET status = ?, decided_at = ?, decided_by = ? WHERE id = ?",
                (APPROVED, now, approved_by, item.id),
            )
            self._audit(approved_by, "approve", item.id)
            if self.dry_run:
                self._audit("queue", "dry_run", item.id, {"kind": item.kind})
                self._db.commit()
                return {
                    "id": item.id, "status": APPROVED, "dry_run": True,
                    "would_run": {"kind": item.kind, "payload": item.payload},
                    "note": "Dry run: nothing was executed. Build the queue with dry_run=False to run approved actions.",
                }
            executor = self._executors.get((item.kind, item.executor))
            if executor is None:
                self._db.commit()
                raise ApprovalError(
                    f"no executor {item.executor!r} registered for kind {item.kind!r}; item #{item.id} stays approved")
            # Mark as in-flight-safe: commit approval before the side effect.
            self._db.commit()
            try:
                result = executor(dict(item.payload))
            except Exception as exc:  # executor failure is recorded, then re-raised
                self._db.execute("UPDATE items SET status = ?, note = ? WHERE id = ?", (FAILED, str(exc)[:500], item.id))
                self._audit("queue", "execute_failed", item.id, {"error": str(exc)[:200]})
                self._db.commit()
                raise
            self._db.execute(
                "UPDATE items SET status = ?, result = ? WHERE id = ?",
                (EXECUTED, json.dumps(result, default=str), item.id),
            )
            self._audit("queue", "executed", item.id)
            self._db.commit()
            return {"id": item.id, "status": EXECUTED, "dry_run": False, "result": result}

    def reject(self, item_id: int, reason: str = "", rejected_by: str = "owner") -> dict[str, Any]:
        with self._lock:
            item = self.get(item_id)
            if item.status == EXECUTED:
                raise ApprovalError(f"item #{item.id} already executed; it cannot be rejected")
            self._db.execute(
                "UPDATE items SET status = ?, decided_at = ?, decided_by = ?, note = ? WHERE id = ?",
                (REJECTED, self._clock(), rejected_by, reason or None, item.id),
            )
            self._audit(rejected_by, "reject", item.id, {"reason": reason or None})
            self._db.commit()
            return {"id": item.id, "status": REJECTED}

    def audit_log(self, item_id: int | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM audit", []
        if item_id is not None:
            sql += " WHERE item_id = ?"
            args.append(int(item_id))
        rows = self._db.execute(sql + " ORDER BY id", args).fetchall()
        return [
            {"at": r["at"], "actor": r["actor"], "event": r["event"], "item_id": r["item_id"],
             "detail": json.loads(r["detail"]) if r["detail"] else None}
            for r in rows
        ]

    def close(self) -> None:
        self._db.close()
