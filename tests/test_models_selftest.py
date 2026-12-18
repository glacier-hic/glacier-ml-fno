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
    assert set(models.RUNS) == {"MV_s2", "U_s2"}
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
