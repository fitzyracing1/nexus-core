"""``nexus-core`` command line: review the approval queue and check an app's seeds."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .approvals import ApprovalError, ApprovalQueue


def _queue(args: argparse.Namespace) -> ApprovalQueue:
    # The CLI never executes anything: it is always a dry-run view. Apps run approved
    # items through their own live queue, where their executors are registered.
    return ApprovalQueue(args.db, dry_run=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nexus-core")
    p.add_argument("--version", action="version", version=f"nexus-core {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("queue", help="list, approve or reject queued outward actions")
    q.add_argument("--db", required=True, help="path to the app's approval queue (SQLite file)")
    qs = q.add_subparsers(dest="qcmd", required=True)
    ql = qs.add_parser("list")
    ql.add_argument("--status")
    qa = qs.add_parser("approve")
    qa.add_argument("id", type=int)
    qa.add_argument("--by", required=True, help="who approved it")
    qr = qs.add_parser("reject")
    qr.add_argument("id", type=int)
    qr.add_argument("--reason", default="")

    s = sub.add_parser("seeds", help="verify an app's signed seeds")
    s.add_argument("--dir", required=True)
    s.add_argument("--trust")

    args = p.parse_args(argv)
    try:
        if args.cmd == "queue":
            queue = _queue(args)
            if args.qcmd == "list":
                print(json.dumps([i.to_dict() for i in queue.list(args.status)], indent=2, default=str))
            elif args.qcmd == "approve":
                print(json.dumps(queue.approve(args.id, args.by), indent=2, default=str))
            else:
                print(json.dumps(queue.reject(args.id, args.reason, "cli"), indent=2))
            return 0
        from .seeds import SeedPack, SecurityError
        try:
            pack = SeedPack(args.dir, trust_path=args.trust)
        except SecurityError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        bad = 0
        for r in pack.reports():
            print(f"{'OK  ' if r.ok else 'FAIL'} {r.seed_id} signer={r.signer}" + ("" if r.ok else " :: " + "; ".join(r.problems)))
            bad += not r.ok
        return 1 if bad else 0
    except ApprovalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
