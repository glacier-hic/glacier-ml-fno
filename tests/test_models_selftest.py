"""glacierfno.models (the offered runs, fetched for inference) and glacierfno.selftest (the
FNO inference of this environment): GLACIER's Mac wheel calls both (glacier-fetch-data fno,
glacier-selftest)."""

import hashlib
import json
from pathlib import Path

import pytest

from glacierfno import models


def _remote_run(root: Path, weights=b"weights"):
    ck = root / "run" / "checkpoints"
    ck.mkdir(parents=True)
    (ck / "config.yaml").write_text("model_type: fno\n")
    (ck / "normalizer.npz").write_bytes(b"npz")
    (ck / "best_model.safetensors").write_bytes(weights)
    (ck / "best_model.safetensors.json").write_text(json.dumps(
        {"weights_sha256": hashlib.sha256(b"weights").hexdigest(), "parity_rel_l2": 7e-7}))
    return ck


@pytest.fixture
def local_osdf(monkeypatch, tmp_path):
    """osdf:///x/... -> tmp_path/remote/x/... on the local filesystem."""
    from fsspec.implementations.local import LocalFileSystem
    import glacierfno.remote as remote
    root = tmp_path / "remote"
    monkeypatch.setattr(remote, "_fs", lambda uri: (
        LocalFileSystem(), str(root / str(uri).split("osdf:///", 1)[1])))
    return root


def test_fetch_and_the_export_record(local_osdf, tmp_path):
    _remote_run(local_osdf / "ns")
    cache = tmp_path / "cache"
    run = models.fetch("osdf:///ns/run", cache, log=lambda *a: None)
    assert run == cache / "run"
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == [
        "best_model.safetensors", "best_model.safetensors.json", "config.yaml", "normalizer.npz"]
    assert models.cached(cache) == {"run": run}
    again = models.fetch("osdf:///ns/run", cache, log=lambda *a: None)     # cached: kept
    assert again == run


def test_fetch_refuses_weights_that_differ_from_the_record(local_osdf, tmp_path):
    _remote_run(local_osdf / "ns", weights=b"WEIGHTS")                     # same size, other bytes
    with pytest.raises(OSError, match="sha256"):
        models.fetch("osdf:///ns/run", tmp_path / "cache", log=lambda *a: None)
    assert not (tmp_path / "cache" / "run" / "checkpoints" / "best_model.safetensors").exists()


def test_fetch_says_when_a_run_has_no_mlx_weights(local_osdf, tmp_path):
    ck = _remote_run(local_osdf / "ns")
    (ck / "best_model.safetensors.json").unlink()
    with pytest.raises(FileNotFoundError, match="glacierfno-export-mlx"):
        models.fetch("osdf:///ns/run", tmp_path / "cache", log=lambda *a: None)


def test_offered_runs_and_unknown_names():
    assert set(models.RUNS) == {"U800_s2", "U400_s2", "MX400_s1", "U_s2", "MV_s2"}
    assert models.DEFAULT == "U800_s2" == next(iter(models.RUNS))
    assert all(r["uri"].startswith("osdf:///fno4hic/") for r in models.RUNS.values())
    with pytest.raises(ValueError, match="unknown run"):
        models.fetch("nope")
    assert models.main(["--list"]) == 0


def test_selftest_passes_here():
    pytest.importorskip("mlx.core")
    lines = []
    from glacierfno.selftest import check
    assert check(log=lines.append), "\n".join(lines)
    assert any("a tiny run" in ln and ln.startswith("ok") for ln in lines)


def _without_mlx(monkeypatch, platform):
    """As in glacier-ml-fno's Linux image: mlx does not import; sys.platform is ``platform``."""
    import sys
    for name in [m for m in sys.modules if m == "mlx" or m.startswith("mlx.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    monkeypatch.setattr(sys, "platform", platform)


def test_selftest_linux_image_runs_torch_not_mlx(monkeypatch):
    pytest.importorskip("torch")
    _without_mlx(monkeypatch, "linux")
    lines = []
    from glacierfno.selftest import check
    assert check(log=lines.append), "\n".join(lines)
    assert any(ln.startswith("note") and "mlx is not installed" in ln for ln in lines)
    assert any(ln.startswith("ok") and "torch" in ln and "a tiny run" in ln for ln in lines)
    assert "ok    FNO: backend 'auto' -> torch" in lines
    assert not any(ln.startswith("FAIL") for ln in lines)


def test_selftest_mac_without_mlx_fails(monkeypatch):
    _without_mlx(monkeypatch, "darwin")
    lines = []
    from glacierfno.selftest import check
    assert not check(log=lines.append)
    assert lines[0].startswith("FAIL") and "mlx does not import" in lines[0]
