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


def _models(args: argparse.Namespace) -> int:
    from .models import ModelError, ModelPack, SecurityError, describe_model
    if args.mcmd == "describe":
        try:
            doc = describe_model(args.kind, args.file, seed_id=args.seed_id, expected_accuracy=args.accuracy,
                                 expected_metric=args.metric, leaderboard=args.leaderboard)
        except ModelError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, indent=2) + "\n")
        print(f"wrote unsigned model seed {args.out}; now: uasp sign --key <key> {args.out}")
        return 0
    try:
        pack = ModelPack(args.dir, trust_path=args.trust)
    except SecurityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    bad = 0
    for sid in pack.ids():
        try:
            info = pack.load(sid).info
            print(f"OK   {sid} {info['architecture']} {info['file_bytes']} bytes, {info['bits_per_weight']} b/w, "
                  f"expected {info['expected_accuracy']:.4f}")
        except (SecurityError, ModelError) as exc:
            bad += 1
            print(f"FAIL {sid} :: {str(exc).splitlines()[0]}")
    return 1 if bad else 0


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

    m = sub.add_parser("models", help="describe or verify tiny signed model seeds (needs the models extra)")
    ms = m.add_subparsers(dest="mcmd", required=True)
    md = ms.add_parser("describe", help="write an UNSIGNED model-seed file (sign it with `uasp sign`)")
    md.add_argument("--kind", required=True, choices=["mnist-mlp", "ipv4-header-recovery"])
    md.add_argument("--file", required=True, help="packed model path inside nexus_ai_sub_nano, e.g. models/0.53.sbl1")
    md.add_argument("--id", required=True, dest="seed_id")
    md.add_argument("--accuracy", required=True, type=float, help="expected accuracy, 0-1")
    md.add_argument("--metric", required=True, help="what the accuracy measures")
    md.add_argument("--leaderboard", action="store_true", help="record the subbit-seeds leaderboard source")
    md.add_argument("--out", required=True)
    mc = ms.add_parser("check", help="verify every model seed in a project and rebuild its weights")
    mc.add_argument("--dir", required=True)
    mc.add_argument("--trust")

    args = p.parse_args(argv)
    try:
        if args.cmd == "models":
            return _models(args)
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
