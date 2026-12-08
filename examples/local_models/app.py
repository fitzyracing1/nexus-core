"""local_models: cheap, offline, signed, tiny-download inference on nexus-core.

Loads four signed model seeds (three digit readers and one IPv4-header repairer),
rebuilds their weights from generator seeds on this machine, and runs them. No network.

These are small classifiers, not language models. LLM chat stays in nexus_core.chat.

    python examples/local_models/app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from nexus_core.models import ModelPack

HERE = Path(__file__).resolve().parent


def digit_demo(pack: ModelPack, out=print) -> dict[str, float]:
    sample = np.load(HERE / "data" / "mnist_sample_200.npz")   # 20 test digits per class
    images, labels = sample["images"], sample["labels"]
    scores = {}
    for sid in ("mnist-digits-0-53", "mnist-digits-0-28", "mnist-digits-0-09"):
        t0 = time.perf_counter()
        model = pack.load(sid)                                  # verifies, then rebuilds the weights
        load_ms = (time.perf_counter() - t0) * 1000
        pred = model.run(images)["labels"]
        acc = float(np.mean(np.array(pred) == labels))
        info = model.info
        scores[sid] = acc
        out(f"{sid}: {info['file_bytes']:>6,} bytes, {info['bits_per_weight']:.3f} bits/weight, "
            f"rebuilt in {load_ms:.0f} ms, {acc:.1%} on {len(labels)} test digits "
            f"(full-test expectation {info['expected_accuracy']:.1%})")
    return scores


def header_demo(pack: ModelPack, out=print) -> dict[str, str]:
    """Repair the addresses in a (synthetic) IPv4 header that lost two bytes in transit."""
    from nexus_ai_sub_nano.ip import header as H
    d = H.sample_eval(np.random.default_rng(7), 1, "erase", 1)   # synthetic data only
    model = pack.load("ipv4-header-recovery")
    got = model.run(d["recv"], erased=d["erased"])[0]
    true = ".".join(map(str, d["true"][0][:4])), ".".join(map(str, d["true"][0][4:]))
    out(f"ipv4-header-recovery ({model.info['file_bytes']:,} bytes): recovered {got['src']} -> {got['dst']} "
        f"(true {true[0]} -> {true[1]})")
    return got


def main() -> int:
    pack = ModelPack(HERE)
    for r in pack.reports():
        print(f"model seed {r.seed_id}: {'verified' if r.ok else 'REFUSED: ' + '; '.join(r.problems)}")
    digit_demo(pack)
    header_demo(pack)
    return 0


if __name__ == "__main__":
    sys.exit(main())
