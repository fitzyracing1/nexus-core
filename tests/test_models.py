"""Model seeds: signature refusal, rebuild-hash match, accuracy smoke tests.

The tiny models are small classifiers, not language models. Keys are generated per test in tmp_path.
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nexus_ai_sub_nano")

from uasp.signing import generate_private_key, load_private_key, sign_document

from nexus_core import models as M
from nexus_core.models import ModelError, ModelPack, SecurityError, describe_model, group_hex

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "local_models"
SAMPLE = np.load(EXAMPLE / "data" / "mnist_sample_200.npz")
METRIC = "mnist-test-top1"


@pytest.fixture
def publisher(tmp_path):
    keyfile = tmp_path / "keys" / "pub.pem"
    _, pub = generate_private_key(keyfile)
    return load_private_key(keyfile), pub


@pytest.fixture
def project(tmp_path, publisher):
    key, pub = publisher
    proj = tmp_path / "app"
    proj.mkdir()
    (proj / "trust.json").write_text(json.dumps({"version": 1, "keys": [{"public_key": pub, "name": "t"}]}))
    return proj, key


def doc(setting="0.09", acc=0.8804, **kw):
    return describe_model("mnist-mlp", f"models/{setting}.sbl1", seed_id=f"digits-{setting.replace('.', '-')}",
                          expected_accuracy=acc, expected_metric=METRIC, **kw)


def write(path, d):
    path.write_text(json.dumps(d, indent=2))
    return path


def install(proj, key, tmp_path, d=None, name="m.seed.json"):
    d = d or doc()
    src = write(tmp_path / name, sign_document(d, key))
    ModelPack(proj).install(src)
    return d["seed_id"]


# ------------------------------------------------------------------ signatures

def test_signed_model_loads_and_runs(project, tmp_path):
    proj, key = project
    sid = install(proj, key, tmp_path)
    pack = ModelPack(proj)
    assert pack.ids() == [sid] and pack.report(sid).ok
    out = pack.load(sid).run(SAMPLE["images"][:5])
    assert len(out["labels"]) == 5 and all(0 <= v <= 9 for v in out["labels"])


def test_unsigned_model_refused(project, tmp_path):
    proj, _ = project
    src = write(tmp_path / "m.seed.json", doc())
    with pytest.raises(SecurityError, match="unsigned"):
        ModelPack(proj).install(src)


def test_tampered_record_refused_at_install(project, tmp_path):
    proj, key = project
    d = sign_document(doc(), key)
    d["inputs"]["expected_accuracy"] = "0.9999"
    with pytest.raises(SecurityError, match="invalid signature"):
        ModelPack(proj).install(write(tmp_path / "m.seed.json", d))


def test_tampered_record_after_install_refused_at_load(project, tmp_path):
    proj, key = project
    sid = install(proj, key, tmp_path)
    f = proj / ".uasp" / "seeds" / f"{sid}.seed.json"
    d = json.loads(f.read_text())
    d["inputs"]["generator_seed"] = "1"
    f.write_text(json.dumps(d))
    pack = ModelPack(proj)
    assert not pack.report(sid).ok
    with pytest.raises(SecurityError):
        pack.load(sid)


def test_unknown_signer_refused(project, tmp_path):
    proj, _ = project
    other = tmp_path / "other.pem"
    generate_private_key(other)
    src = write(tmp_path / "m.seed.json", sign_document(doc(), load_private_key(other)))
    with pytest.raises(SecurityError, match="not in the trust store"):
        ModelPack(proj).install(src)


def test_non_model_seed_is_not_a_model(project, tmp_path):
    proj, key = project
    skill = {"seed_id": "greet", "version": "1.0.0", "description": "Greet.", "instructions": ["Say hi."]}
    ModelPack(proj).install(write(tmp_path / "s.seed.json", sign_document(skill, key)))
    assert ModelPack(proj).ids() == []


# ------------------------------------------------------------------ rebuild hashes

def test_rebuild_hashes_match_record(project):
    d = doc()
    net = M.KINDS["mnist-mlp"].loader(M._safe_model_file(M._sub_nano_dir(), "models/0.09.sbl1"))
    assert M.ungroup_hex(d["inputs"]["weights_sha256"]) == M.weights_sha256(net.params)
    assert M.ungroup_hex(d["inputs"]["scales_sha256"]) == M.scales_sha256(net.codes)
    assert d["inputs"]["generator_seed"] == "407" and d["inputs"]["architecture"] == "784-256-128-10"
    # rebuilding is deterministic
    again = M.KINDS["mnist-mlp"].loader(M._safe_model_file(M._sub_nano_dir(), "models/0.09.sbl1"))
    assert M.weights_sha256(again.params) == M.weights_sha256(net.params)


def test_wrong_weights_hash_refused_even_if_signed(project, tmp_path):
    proj, key = project
    d = doc()
    d["inputs"]["weights_sha256"] = group_hex("0" * 64)
    sid = install(proj, key, tmp_path, d)
    with pytest.raises(ModelError, match="rebuilt weights hash mismatch"):
        ModelPack(proj).load(sid)


def test_wrong_scales_hash_generator_seed_and_architecture_refused(project, tmp_path):
    proj, key = project
    for i, (field, value, msg) in enumerate([
        ("scales_sha256", group_hex("1" * 64), "scales hash mismatch"),
        ("generator_seed", "408", "generator seed mismatch"),
        ("architecture", "784-128-10", "architecture mismatch"),
    ]):
        d = doc()
        d["seed_id"] = f"digits-bad-{i}"
        d["inputs"][field] = value
        sid = install(proj, key, tmp_path, d, name=f"bad{i}.seed.json")
        with pytest.raises(ModelError, match=msg):
            ModelPack(proj).load(sid)


def test_modified_model_file_refused(project, tmp_path):
    proj, key = project
    sid = install(proj, key, tmp_path)
    root = tmp_path / "files"
    (root / "models").mkdir(parents=True)
    shutil.copy(M._sub_nano_dir() / "models" / "0.09.sbl1", root / "models" / "0.09.sbl1")
    assert ModelPack(proj, files_root=root).load(sid)             # an untouched copy is fine
    f = root / "models" / "0.09.sbl1"
    raw = bytearray(f.read_bytes())
    raw[-1] ^= 0x01                                               # flip one bit of a bias
    f.write_bytes(bytes(raw))
    with pytest.raises(ModelError, match="sha256"):
        ModelPack(proj, files_root=root).load(sid)


def test_file_hash_matching_but_weights_swapped_refused(project, tmp_path):
    """A different model file with a correct file hash but the old weights hash is still refused."""
    proj, key = project
    d = doc()
    other = describe_model("mnist-mlp", "models/0.28.sbl1", seed_id="x", expected_accuracy=0.9, expected_metric=METRIC)
    d["inputs"]["source_file"] = "models/0.28.sbl1"
    d["inputs"]["file_sha256"] = other["inputs"]["file_sha256"]   # file hash updated, rebuilt hashes not
    sid = install(proj, key, tmp_path, d)
    with pytest.raises(ModelError, match="mismatch"):
        ModelPack(proj).load(sid)


def test_path_and_package_restrictions(project, tmp_path):
    proj, key = project
    for i, (field, value, msg) in enumerate([
        ("source_file", "../../etc/passwd.sbl1", "escapes|not found"),
        ("source_file", "models/0.09.txt", ".sbl1"),
        ("source_package", "os", "may only come from"),
    ]):
        d = doc()
        d["seed_id"] = f"digits-path-{i}"
        d["inputs"][field] = value
        sid = install(proj, key, tmp_path, d, name=f"p{i}.seed.json")
        with pytest.raises(ModelError, match=msg):
            ModelPack(proj).load(sid)


def test_dependency_commit_mismatch_refused(project, tmp_path, monkeypatch):
    proj, key = project
    sid = install(proj, key, tmp_path)
    monkeypatch.setattr(M, "dependency_status", lambda: {"subbit": {"pinned": "a", "installed": "b", "ok": False}})
    with pytest.raises(ModelError, match="pins"):
        ModelPack(proj).load(sid)
    assert ModelPack(proj, check_deps=False).load(sid)


def test_record_commits_are_the_pinned_ones(project):
    inp = doc(leaderboard=True)["inputs"]
    assert M.ungroup_hex(inp["source_commit"]) == M.PINNED_SUB_NANO_COMMIT
    assert M.ungroup_hex(inp["codec_commit"]) == M.PINNED_SUBBIT_COMMIT
    assert inp["source_repo"] == "fitzyracing1/nexus-ai-sub-nano" and inp["leaderboard_repo"] == "fitzyracing1/subbit-seeds"
    req = (ROOT / "requirements-models.txt").read_text()
    assert M.PINNED_SUB_NANO_COMMIT in req and M.PINNED_SUBBIT_COMMIT in req


def test_models_are_dependencies_not_vendored():
    import nexus_ai_sub_nano
    import subbit
    pkg = Path(M.__file__).parent
    assert not (pkg / "subbit").exists() and not (pkg / "nexus_ai_sub_nano").exists()
    assert not list(pkg.rglob("*.sbl1"))
    assert Path(subbit.__file__).resolve().parent != pkg and Path(nexus_ai_sub_nano.__file__).resolve().parent != pkg


# ------------------------------------------------------------------ accuracy smoke

@pytest.fixture(scope="module")
def example_pack():
    return ModelPack(EXAMPLE)


@pytest.mark.parametrize("sid,floor,max_bytes", [
    ("mnist-digits-0-53", 0.93, 15607),
    ("mnist-digits-0-28", 0.90, 8271),
    ("mnist-digits-0-09", 0.82, 2770),
])
def test_mnist_accuracy_smoke(example_pack, sid, floor, max_bytes):
    model = example_pack.load(sid)
    pred = np.array(model.run(SAMPLE["images"])["labels"])
    acc = float((pred == SAMPLE["labels"]).mean())
    assert acc >= floor, f"{sid} scored {acc:.3f} on the fixed 200-digit sample"
    assert model.info["file_bytes"] <= max_bytes
    assert model.info["expected_accuracy"] - 0.08 <= acc


def test_mnist_input_forms_and_validation(example_pack):
    m = example_pack.load("mnist-digits-0-53")
    img = SAMPLE["images"][:3]
    a = m.run(img)["labels"]
    assert m.run(img.reshape(3, 28, 28))["labels"] == a
    assert m.run(img.astype(np.float32) / 255.0)["labels"] == a
    assert m.run(img[0])["labels"] == a[:1]
    with pytest.raises(ModelError):
        m.run(np.zeros((2, 100), np.uint8))
    with pytest.raises(ModelError):
        m.run(np.full((1, 784), 2.0, np.float32))
    with pytest.raises(ModelError):
        m.run(np.full((1, 784), np.nan, np.float32))


def test_ip_header_model_smoke(example_pack):
    from nexus_ai_sub_nano.ip import header as H
    m = example_pack.load("ipv4-header-recovery")
    # synthetic clean headers: must be recovered exactly
    d = H.sample_eval(np.random.default_rng(0), 200, "clean", 0)
    got = m.run(d["recv"])
    want = [{"src": ".".join(map(str, t[:4])), "dst": ".".join(map(str, t[4:]))} for t in d["true"]]
    assert got == want
    # one erased byte is solved from the checksum
    d = H.sample_eval(np.random.default_rng(1), 200, "erase", 1)
    got = m.run(d["recv"], erased=d["erased"])
    want = [{"src": ".".join(map(str, t[:4])), "dst": ".".join(map(str, t[4:]))} for t in d["true"]]
    assert sum(g == w for g, w in zip(got, want)) / 200 >= 0.95
    # noisy: 1% bit flips, the model repairs most addresses
    d = H.sample_eval(np.random.default_rng(2), 400, "flip", 0.01)
    got = m.run(d["recv"])
    ok = sum(g == w for g, w in zip(got, [{"src": ".".join(map(str, t[:4])), "dst": ".".join(map(str, t[4:]))} for t in d["true"]]))
    assert ok / 400 >= 0.40   # both addresses exactly right; measured 0.535 on this sample


def test_ip_header_input_validation(example_pack):
    m = example_pack.load("ipv4-header-recovery")
    with pytest.raises(ModelError):
        m.run(np.zeros((1, 19), np.uint8))
    with pytest.raises(ModelError):
        m.run(np.full((1, 20), 300))
    with pytest.raises(ModelError):
        m.run(np.zeros((1, 20), np.float32))


def test_example_seeds_all_verified_and_runs_offline(monkeypatch):
    # The whole example must work with the network unreachable.
    import socket

    def no_net(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    spec = importlib.util.spec_from_file_location("local_models_app", EXAMPLE / "app.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    pack = ModelPack(EXAMPLE)
    assert [r.ok for r in pack.reports()] == [True] * 4
    lines = []
    scores = mod.digit_demo(pack, lines.append)
    got = mod.header_demo(pack, lines.append)
    assert scores["mnist-digits-0-53"] >= scores["mnist-digits-0-09"]
    assert got["src"] and got["dst"] and len(lines) == 4


def test_cli_models_check(tmp_path, capsys):
    from nexus_core.cli import main as cli
    assert cli(["models", "check", "--dir", str(EXAMPLE)]) == 0
    assert capsys.readouterr().out.count("OK") == 4
    copy = tmp_path / "lm"
    shutil.copytree(EXAMPLE, copy, ignore=shutil.ignore_patterns("__pycache__"))
    f = copy / ".uasp" / "seeds" / "mnist-digits-0-09.seed.json"
    d = json.loads(f.read_text())
    d["inputs"]["architecture"] = "784-1-10"
    f.write_text(json.dumps(d))
    assert cli(["models", "check", "--dir", str(copy)]) == 1
    assert "FAIL mnist-digits-0-09" in capsys.readouterr().out
