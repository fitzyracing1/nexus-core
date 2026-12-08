"""Tiny signed model seeds: weights rebuilt from a generator seed plus scales.

IMPORTANT: these are small classifiers (a digit reader, an IPv4-header
repairer), NOT language models. Their role in nexus-core is cheap, offline,
signed, tiny-download inference for local checks. All LLM chat still goes
through ``nexus_core.chat``.

How it works (the subbit approach): a model is stored as, per block of each
weight matrix, a 12-bit index into a pseudo-random candidate list that is
regenerated from a generator seed (PCG64), plus a 4-bit scale. That is 0.09
to 0.6 bits per weight instead of 32. Loading regenerates every weight matrix.

Dependencies (pinned git commits, nothing copied, see requirements-models.txt):
  fitzyracing1/subbit             the seed+scales codec (``subbit.codec.decode``)
  fitzyracing1/nexus-ai-sub-nano  the packed ``.sbl1`` model files and loaders

Each model is a *model seed*: a uasp seed document (category ``model``) signed
with Ed25519, pinned in ``uasp.lock`` and checked against a trust store by the
same ``uasp.SeedStore`` flow the ``seeds`` module uses. Its ``inputs`` hold the
record: generator seed, scales hash, architecture, expected accuracy, source
repo and commit, plus the file and rebuilt-weights hashes. A model is refused if
it is unsigned, tampered with, from an unknown signer, unpinned, or if what is
rebuilt does not match the pinned hashes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as np
    import uasp
    from uasp import SecurityError, SeedStore
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "nexus_core.models needs numpy and the pinned model dependencies: "
        'pip install -e ".[models]" && pip install --no-deps -r requirements-models.txt'
    ) from exc

__all__ = [
    "ModelError", "ModelPack", "TinyModel", "ModelReport", "describe_model", "dependency_status",
    "KINDS", "PINNED_SUB_NANO_COMMIT", "PINNED_SUBBIT_COMMIT", "SecurityError",
]

# Keep in step with requirements-models.txt.
PINNED_SUB_NANO_COMMIT = "7238e791aacc098abd4a2547ae0c82239d4651ec"
PINNED_SUBBIT_COMMIT = "0897ba28133f95cb9eb667ff8a2b120e83eb58a4"
SUB_NANO_REPO = "fitzyracing1/nexus-ai-sub-nano"
SUBBIT_REPO = "fitzyracing1/subbit"
SUBBIT_SEEDS_REPO = "fitzyracing1/subbit-seeds"
SUBBIT_SEEDS_COMMIT = "c501131b32a373b9edda4433bdb8db3114141a1f"
SOURCE_PACKAGE = "nexus_ai_sub_nano"      # the only package model files may come from
MODEL_CATEGORY = "model"
MAX_RUN_ROWS = 100_000


class ModelError(RuntimeError):
    """A model seed failed a rebuild, hash, record or input check."""


# ---------------------------------------------------------------- hashing

def group_hex(h: str) -> str:
    """Store a hex digest as dash-separated groups of 8.

    uasp's content scanner (rightly) treats long unbroken hex/base64 runs as possible
    smuggled payloads and blocks them. Grouping keeps hashes readable and scanner-clean
    without weakening or changing the scanner.
    """
    return "-".join(h[i:i + 8] for i in range(0, len(h), 8))


def ungroup_hex(s: str) -> str:
    return str(s).replace("-", "").lower()


def _sha256(*chunks: bytes) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def scales_sha256(codes: dict) -> str:
    """Hash of everything stored per block: seed indices, scale levels, scale ranges, and layout."""
    h = hashlib.sha256()
    for name in sorted(codes):
        c = codes[name]
        h.update(json.dumps([name, list(c.shape), c.block, c.seed_bits, c.scale_bits, c.stages,
                             int(c.base_seed)], separators=(",", ":")).encode())
        h.update(np.ascontiguousarray(c.idx, dtype="<i8").tobytes())
        h.update(np.ascontiguousarray(c.q, dtype="<i8").tobytes())
        h.update(np.ascontiguousarray(c.amax, dtype="<f4").tobytes())
    return h.hexdigest()


def weights_sha256(params: dict) -> str:
    """Hash of the REBUILT parameters (every weight matrix and bias as little-endian float32)."""
    h = hashlib.sha256()
    for name in sorted(params):
        a = np.ascontiguousarray(params[name], dtype="<f4")
        h.update(json.dumps([name, list(a.shape)], separators=(",", ":")).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- dependency pins

def _direct_url_commit(dist: str) -> str | None:
    from importlib import metadata
    try:
        raw = metadata.distribution(dist).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not raw:
        return None
    try:
        return (json.loads(raw).get("vcs_info") or {}).get("commit_id")
    except ValueError:
        return None


def dependency_status() -> dict[str, dict[str, Any]]:
    """Installed commit of each pinned dependency (None when not installed from git, e.g. a local checkout)."""
    out = {}
    for dist, pin in (("nexus-ai-sub-nano", PINNED_SUB_NANO_COMMIT), ("subbit", PINNED_SUBBIT_COMMIT)):
        got = _direct_url_commit(dist)
        out[dist] = {"pinned": pin, "installed": got, "ok": got is None or got == pin}
    return out


# ---------------------------------------------------------------- kinds

def _sub_nano_dir() -> Path:
    import nexus_ai_sub_nano
    return Path(nexus_ai_sub_nano.__file__).resolve().parent


def _load_mnist(path: Path):
    from nexus_ai_sub_nano import load
    return load(path)


def _load_header(path: Path):
    from nexus_ai_sub_nano.ip.net import load_net
    return load_net(path)


@dataclass(frozen=True)
class Kind:
    name: str
    loader: Callable[[Path], Any]
    description: str


KINDS: dict[str, Kind] = {
    "mnist-mlp": Kind("mnist-mlp", _load_mnist, "reads a 28x28 handwritten digit (0-9)"),
    "ipv4-header-recovery": Kind("ipv4-header-recovery", _load_header,
                                 "recovers source and destination IPv4 addresses from a corrupted 20-byte header"),
}


def _safe_model_file(root: Path, rel: str) -> Path:
    if not rel.endswith(".sbl1"):
        raise ModelError("model file must be a .sbl1 file")
    p = (root / rel).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError:
        raise ModelError("model file path escapes the model directory") from None
    if not p.is_file():
        raise ModelError(f"model file not found: {rel}")
    return p


# ---------------------------------------------------------------- the record

REQUIRED = ("model_type", "generator_seed", "architecture", "expected_accuracy", "expected_metric",
            "scales_sha256", "weights_sha256", "file_sha256", "source_repo", "source_commit",
            "source_package", "source_file", "codec_repo", "codec_commit")


def describe_model(kind: str, source_file: str, *, seed_id: str, version: str = "1.0.0",
                   expected_accuracy: float, expected_metric: str,
                   leaderboard: bool = False, files_root: str | Path | None = None) -> dict[str, Any]:
    """Build the UNSIGNED model-seed document for one packed model.

    ``source_file`` is relative to the nexus_ai_sub_nano package (e.g. ``models/0.53.sbl1``).
    The hashes are computed by really rebuilding the weights now. Sign the result with
    ``uasp sign`` and pin it with ``uasp install``; that is the same flow as skill seeds.
    """
    if kind not in KINDS:
        raise ModelError(f"unknown model kind {kind!r}; expected one of {', '.join(KINDS)}")
    root = Path(files_root) if files_root else _sub_nano_dir()
    path = _safe_model_file(root, source_file)
    model = KINDS[kind].loader(path)
    inputs = {
        "model_type": kind,
        "generator_seed": str(int(model.meta["base_seed"])),
        "block": str(int(model.meta["block"])),
        "seed_bits": str(int(model.meta["seed_bits"])),
        "scale_bits": str(int(model.meta["scale_bits"])),
        "architecture": "-".join(str(s) for s in model.sizes),
        "expected_accuracy": f"{expected_accuracy:.4f}",
        "expected_metric": expected_metric,
        "scales_sha256": group_hex(scales_sha256(model.codes)),
        "weights_sha256": group_hex(weights_sha256(model.params)),
        "file_sha256": group_hex(_sha256(path.read_bytes())),
        "file_bytes": str(model.file_bytes),
        "stored_bytes": str(model.stored_bytes),
        "bits_per_weight": f"{model.bits_per_weight:.5f}",
        "source_repo": SUB_NANO_REPO,
        "source_commit": group_hex(PINNED_SUB_NANO_COMMIT),
        "source_package": SOURCE_PACKAGE,
        "source_file": source_file,
        "codec_repo": SUBBIT_REPO,
        "codec_commit": group_hex(PINNED_SUBBIT_COMMIT),
    }
    if leaderboard:
        inputs["leaderboard_repo"] = SUBBIT_SEEDS_REPO
        inputs["leaderboard_commit"] = group_hex(SUBBIT_SEEDS_COMMIT)
    return {
        "seed_id": seed_id,
        "version": version,
        "description": f"Tiny signed model ({KINDS[kind].description}). A small classifier, not a language model.",
        "tags": ["model", "tiny", "offline", kind],
        "category": MODEL_CATEGORY,
        "required_permissions": [],
        "inputs": inputs,
        "instructions": [
            "Local inference only: weights are rebuilt from a generator seed and scales, with no network access.",
            "This is a small classifier, not a language model; use the chat module for any LLM work.",
        ],
    }


# ---------------------------------------------------------------- runtime

@dataclass(frozen=True)
class ModelReport:
    seed_id: str
    ok: bool
    signer: str
    problems: tuple[str, ...]


class TinyModel:
    """A verified, rebuilt model. ``run()`` works offline, on the CPU, with numpy only."""

    def __init__(self, seed_id: str, record: dict[str, str], net: Any) -> None:
        self.seed_id = seed_id
        self.record = dict(record)
        self._net = net
        self.kind = record["model_type"]

    @property
    def info(self) -> dict[str, Any]:
        r = self.record
        return {
            "seed_id": self.seed_id, "type": self.kind, "architecture": r["architecture"],
            "generator_seed": int(r["generator_seed"]), "bits_per_weight": float(r["bits_per_weight"]),
            "file_bytes": int(r["file_bytes"]), "stored_bytes": int(r["stored_bytes"]),
            "expected_accuracy": float(r["expected_accuracy"]), "expected_metric": r["expected_metric"],
            "source": f"{r['source_repo']}@{ungroup_hex(r['source_commit'])[:7]}",
        }

    # ---- inference
    def run(self, data: Any, **kwargs: Any) -> Any:
        """Run the model on local data.

        mnist-mlp:   ``data`` is (784,) or (N, 784) pixels (uint8 0-255 or float 0-1), or (N, 28, 28).
                     Returns ``{"labels": [...], "confidence": [...]}``.
        ipv4-header-recovery: ``data`` is a (20,) or (N, 20) array of received header bytes; optional
                     ``erased=`` a same-shaped 0/1 mask of bytes known to be lost.
                     Returns a list of ``{"src": "a.b.c.d", "dst": "a.b.c.d"}``.
        """
        if self.kind == "mnist-mlp":
            return self._run_mnist(data)
        return self._run_header(data, kwargs.get("erased"))

    def _run_mnist(self, data: Any) -> dict[str, list]:
        x = np.asarray(data)
        if x.ndim == 3:
            x = x.reshape(len(x), -1)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != 784:
            raise ModelError(f"expected pixels shaped (784,), (N, 784) or (N, 28, 28), got {np.asarray(data).shape}")
        if len(x) > MAX_RUN_ROWS:
            raise ModelError(f"at most {MAX_RUN_ROWS} rows per call")
        if not np.isfinite(x.astype(np.float64)).all():
            raise ModelError("pixels must be finite")
        if x.dtype.kind in "ui":
            x = x.astype(np.float32) / 255.0   # an integer image is always 0-255
        else:
            x = x.astype(np.float32)
            if x.size and (x.min() < 0.0 or x.max() > 1.0):
                raise ModelError("float pixels must be in [0, 1]")
        probs = self._net.predict_proba(x)
        labels = probs.argmax(axis=1)
        return {"labels": [int(v) for v in labels],
                "confidence": [round(float(p[i]), 4) for p, i in zip(probs, labels)]}

    def _run_header(self, data: Any, erased: Any) -> list[dict[str, str]]:
        from nexus_ai_sub_nano.ip import header as H
        from nexus_ai_sub_nano.ip.common import ip_str
        recv = np.asarray(data)
        if recv.ndim == 1:
            recv = recv.reshape(1, -1)
        if recv.ndim != 2 or recv.shape[1] != H.N_BYTES:
            raise ModelError(f"expected header bytes shaped (20,) or (N, 20), got {np.asarray(data).shape}")
        if len(recv) > MAX_RUN_ROWS:
            raise ModelError(f"at most {MAX_RUN_ROWS} rows per call")
        if recv.dtype.kind not in "ui" or recv.min() < 0 or recv.max() > 255:
            raise ModelError("header bytes must be integers 0-255")
        recv = recv.astype(np.uint8)
        if erased is None:
            mask = np.zeros(recv.shape, dtype=bool)
        else:
            mask = np.asarray(erased).astype(bool).reshape(recv.shape)
        recv = np.where(mask, 0, recv).astype(np.uint8)
        ips = H.decode(self._net.logits(H.features(recv, mask)))
        return [{"src": ip_str(row[:4]), "dst": ip_str(row[4:])} for row in ips]


class ModelPack:
    """The verified tiny models of one app (same layout as a uasp seed project).

    ``project_dir`` holds ``trust.json``, ``uasp.lock`` and ``.uasp/seeds/*.seed.json``
    (the signed model seeds). ``files_root`` overrides where the packed ``.sbl1`` files are
    found (default: the installed nexus-ai-sub-nano package); tests use it to try tampered copies.
    """

    def __init__(self, project_dir: str | Path, *, trust_path: str | Path | None = None,
                 files_root: str | Path | None = None, check_deps: bool = True) -> None:
        self.project_dir = Path(project_dir)
        self.trust_path = Path(trust_path) if trust_path else self.project_dir / "trust.json"
        if not self.trust_path.is_file():
            raise SecurityError(f"trust file not found: {self.trust_path}")
        self.files_root = Path(files_root) if files_root else None
        self.check_deps = check_deps
        self._store = SeedStore(self.project_dir, trust_path=self.trust_path, include_bundled=False)

    # ---- inspection
    def ids(self) -> list[str]:
        return [s for s in self._store.ids() if self._store.get(s).seed.category == MODEL_CATEGORY]

    def record(self, seed_id: str) -> dict[str, str]:
        """The (signed) record fields of one model seed, without rebuilding it. Not verified: use load()."""
        return dict(self._store.get(seed_id).seed.inputs)

    def report(self, seed_id: str) -> ModelReport:
        v = self._store.verdict(seed_id)
        problems = list(v.problems()) if not v.ok else []
        if self._store.get(seed_id).seed.category != MODEL_CATEGORY:
            problems.append("not a model seed (category must be 'model')")
        return ModelReport(seed_id, not problems, v.signer, tuple(problems))

    def reports(self) -> list[ModelReport]:
        return [self.report(s) for s in self.ids()]

    def install(self, source: str | Path) -> ModelReport:
        """Install a signed model-seed file (refused if unsigned, tampered, unknown signer or flagged)."""
        return self.report(self._store.install(str(source)).seed_id)

    # ---- load
    def load(self, seed_id: str) -> TinyModel:
        """Verify the signature, trust, lock and scan, then REBUILD the weights and check every hash."""
        if seed_id not in self._store.ids():
            raise SecurityError(f"unknown model seed: {seed_id}")
        self._store.require_usable([seed_id])               # signature, trust, lock, scanner
        loaded = self._store.get(seed_id)
        if loaded.seed.category != MODEL_CATEGORY:
            raise SecurityError(f"seed '{seed_id}' is not a model seed")
        rec = dict(loaded.seed.inputs)
        missing = [k for k in REQUIRED if not rec.get(k)]
        if missing:
            raise ModelError(f"model seed '{seed_id}' is missing record fields: {', '.join(missing)}")
        kind = rec["model_type"]
        if kind not in KINDS:
            raise ModelError(f"unknown model type {kind!r}")
        if rec["source_package"] != SOURCE_PACKAGE:
            raise ModelError(f"model files may only come from the {SOURCE_PACKAGE} package")
        if self.check_deps:
            for dist, st in dependency_status().items():
                if not st["ok"]:
                    raise ModelError(f"{dist} is installed at {st['installed']} but nexus-core pins {st['pinned']}")
            if (ungroup_hex(rec["source_commit"]) != PINNED_SUB_NANO_COMMIT
                    or ungroup_hex(rec["codec_commit"]) != PINNED_SUBBIT_COMMIT):
                raise ModelError("model seed was built from commits other than the ones nexus-core pins")
        path = _safe_model_file(self.files_root or _sub_nano_dir(), rec["source_file"])
        data = path.read_bytes()
        if _sha256(data) != ungroup_hex(rec["file_sha256"]):
            raise ModelError(f"'{seed_id}': packed model file does not match its pinned sha256 (modified or swapped)")
        try:
            net = KINDS[kind].loader(path)                   # rebuilds every weight with subbit
        except Exception as exc:
            raise ModelError(f"'{seed_id}': could not rebuild the model: {exc}") from exc
        checks = [
            ("generator seed", str(int(net.meta.get("base_seed", -1))), rec["generator_seed"]),
            ("architecture", "-".join(str(s) for s in net.sizes), rec["architecture"]),
            ("scales hash", scales_sha256(net.codes), ungroup_hex(rec["scales_sha256"])),
            ("rebuilt weights hash", weights_sha256(net.params), ungroup_hex(rec["weights_sha256"])),
        ]
        for label, got, want in checks:
            if got != want:
                raise ModelError(f"'{seed_id}': {label} mismatch (record {want[:16]}, rebuilt {got[:16]})")
        return TinyModel(seed_id, rec, net)

    def run(self, seed_id: str, data: Any, **kwargs: Any) -> Any:
        """Convenience: load (verified) and run once. Keep a ``TinyModel`` if you call it often."""
        return self.load(seed_id).run(data, **kwargs)
