"""Event fingerprints, the training data manifest and the eval overlap check
(glacierfno/data/fingerprint.py, workflow_torch/check_overlap.py), on synthetic files.

Needs only h5py and numpy; no data files.
"""

import json
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "workflow_torch"))

h5py = pytest.importorskip("h5py")

from glacierfno.data import fingerprint as fp  # noqa: E402
from glacierfno.data.sources import build_source  # noqa: E402

SHAPE = (4, 3, 3, 2, 5)            # (nFeatures, nx, ny, neta, ntau)


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FNO4D_KEY_CACHE", str(tmp_path / "keycache"))


def _write(path, ics, *, shape=SHAPE, attrs=None, seeds=None, bg_id=None):
    """Event i starts from the value ics[i] (its 'collision') and evolves by +i*0.5, so
    files repeating a collision share only the first frame's content."""
    n = len(ics)
    with h5py.File(path, "w") as f:
        f.attrs.update(nevents=n, nFeatures=shape[0], nx=shape[1], ny=shape[2], neta=shape[3],
                       choose_ntau=shape[4], tau_min=0.4, dtau=0.1, eta_min=-0.5, deta=1.0,
                       x_min=-1.0, dx=1.0, y_min=-1.0, dy=1.0, **(attrs or {}))
        arr = np.zeros((n,) + shape, np.float32)
        for i, c in enumerate(ics):
            arr[i] = c
            arr[i, ..., 1:] += 0.5 * (i + 1) + np.arange(1, shape[-1])
        f["arr"] = arr
        f["ntau_freezeout"] = np.full(n, shape[-1], np.int32)
        f["tau_freezeout"] = np.full(n, 0.8, np.float32)
        if seeds is not None or bg_id is not None:
            g = f.create_group("diag")
            if seeds is not None:
                g["seed"] = np.asarray(seeds, np.uint64)
            if bg_id is not None:
                g["bg_id"] = np.asarray(bg_id, np.float64)
    return str(path)


def test_rows_follow_build_source(tmp_path):
    a = _write(tmp_path / "a.h5", [1, 2, 3, 4], bg_id=[0, 0, 2, 2])
    b = _write(tmp_path / "b.h5", [5, 6, 7])
    rows = fp.h5_rows([a, b], start_event=2, nevents=4)
    assert rows == [(a, 2), (a, 3), (b, 0), (b, 1)]
    with pytest.warns(RuntimeWarning, match="tau frame per chunk"):    # whole-event chunks
        arr, _ = build_source([a, b], start_event=2, nevents=4, lazy=False)
    firsts = [float(e[0, 0, 0, 0, 0]) for e in arr]
    assert firsts == [3, 4, 5, 6]                     # the same rows, in the same order
    rows = fp.h5_rows([a, b], unique_bg=True)          # a's reused backgrounds dropped
    assert rows == [(a, 0), (a, 2), (b, 0), (b, 1), (b, 2)]


def test_a_bigger_run_repeating_a_smaller_one_is_found(tmp_path):
    small = _write(tmp_path / "small.h5", [1, 2, 3])
    big = _write(tmp_path / "big.h5", [1, 2, 3, 8, 9])            # same first 3 collisions
    other = _write(tmp_path / "other.h5", [11, 12])
    es = fp.row_keys(fp.h5_rows([small]))
    eb = fp.row_keys(fp.h5_rows([big]))
    eo = fp.row_keys(fp.h5_rows([other]))
    assert fp.overlap(es, eb) == [(0, 0), (1, 1), (2, 2)]
    assert fp.overlap(eo, eb) == []
    assert all(e["seed_key"] is None for e in es)                  # no seeds recorded
    both = fp.row_keys(fp.h5_rows([small]) + fp.h5_rows([big]))
    assert sorted(map(sorted, fp.duplicates(both))) == [[0, 3], [1, 4], [2, 5]]
    lines = fp.format_rows(fp.overlap(es, eb), es, eb, limit=2)
    assert "small.h5 event 0  =  big.h5 event 0  (identical first frame)" in lines[0]
    assert lines[-1].strip() == "... 1 more"


def test_generator_seeds_match_across_grids(tmp_path):
    fast = {"master_seed": 20260919}
    a = _write(tmp_path / "a.h5", [1, 2], attrs=fast, seeds=[111, 222])
    b = _write(tmp_path / "b.h5", [7, 8], shape=(4, 5, 5, 2, 5), attrs=fast, seeds=[222, 333])
    ea, eb = fp.row_keys(fp.h5_rows([a])), fp.row_keys(fp.h5_rows([b]))
    assert ea[1]["seed_key"] == "fasthydro:222" and ea[1]["ic_key"] != eb[0]["ic_key"]
    assert fp.overlap(ea, eb) == [(1, 0)]
    assert "same generator seed" in fp.format_rows(fp.overlap(ea, eb), ea, eb)[0]
    xs = {"prod": "PyJetscape/example/prod_AuAu_0_10", "prod_seed": 7, "prod_reuse": 1}
    c = _write(tmp_path / "c.h5", [1, 2], attrs=xs)
    d = _write(tmp_path / "d.h5", [5, 6, 7], shape=(4, 5, 5, 2, 5), attrs=xs)
    ec, ed = fp.row_keys(fp.h5_rows([c])), fp.row_keys(fp.h5_rows([d]))
    assert fp.overlap(ec, ed) == [(0, 0), (1, 1)]                  # same seed, another grid
    e = _write(tmp_path / "e.h5", [5, 6], attrs=dict(xs, prod_seed=0))   # seed 0: unknown
    assert all(r["seed_key"] is None for r in fp.row_keys(fp.h5_rows([e])))


def test_keys_are_cached_and_refreshed_when_the_file_changes(tmp_path, monkeypatch):
    a = _write(tmp_path / "a.h5", [1, 2, 3])
    k1 = fp.file_event_keys(a)
    assert len(os.listdir(tmp_path / "keycache")) == 1
    calls = []
    real = np.ascontiguousarray
    monkeypatch.setattr(fp.np, "ascontiguousarray", lambda *x, **k: calls.append(1) or real(*x, **k))
    assert fp.file_event_keys(a) == k1 and calls == []             # from the cache
    _write(tmp_path / "a.h5", [4, 2, 3])
    os.utime(a, ns=(1, 1))                                         # a new mtime for sure
    k2 = fp.file_event_keys(a)
    assert calls and k2[0] != k1[0] and k2[1] == k1[1]
    monkeypatch.setenv("FNO4D_KEY_CACHE", "off")
    assert fp.file_event_keys(a) == k2


def test_training_manifest_reports_a_train_val_leak(tmp_path):
    a = _write(tmp_path / "a.h5", [1, 2, 3, 4])
    b = _write(tmp_path / "b.h5", [4, 5])                   # repeats a's event 3
    logs = []
    doc = fp.record_training_data(tmp_path, [a, b], n_total=6, n_train=4, log=logs.append,
                                  extra_settings={"config": "c.yaml"})
    text = "\n".join(logs)
    assert "1 collision(s) appear more than once, 1 of them on both sides" in text
    assert "train row 3 (a.h5 event 3), val row 4 (b.h5 event 0)" in text
    saved = fp.read_manifest(tmp_path / fp.MANIFEST_NAME)
    assert saved["splits"] == doc["splits"] and saved["settings"]["config"] == "c.yaml"
    assert [(r["file"], r["event"]) for r in saved["splits"]["val"]] == [(b, 0), (b, 1)]
    assert {f["name"] for f in saved["files"]} == {"a.h5", "b.h5"}
    with pytest.raises(ValueError, match="train and the val split"):
        fp.record_training_data(tmp_path, [a, b], n_total=6, n_train=4, mode="error",
                                log=logs.append)
    assert fp.record_training_data(tmp_path, [a, b], n_total=6, n_train=4, mode="off",
                                   log=logs.append) is None


def test_resume_keeps_the_first_runs_train_rows(tmp_path):
    a = _write(tmp_path / "a.h5", [1, 2, 3, 4])
    c = _write(tmp_path / "c.h5", [21, 22, 23, 24])
    run1 = tmp_path / "run1"
    run1.mkdir()
    fp.record_training_data(run1, [a], n_total=4, n_train=3, log=lambda m: None)
    run2 = tmp_path / "run2"
    run2.mkdir()
    doc = fp.record_training_data(run2, [c], n_total=4, n_train=3, log=lambda m: None,
                                  resume_from=[run1])
    trained = {(os.path.basename(r["file"]), r["event"]) for r in doc["splits"]["train"]}
    assert trained == {("c.h5", 0), ("c.h5", 1), ("c.h5", 2),
                       ("a.h5", 0), ("a.h5", 1), ("a.h5", 2)}
    assert len(doc["history"]) == 2


def test_eval_overlap_excludes_reports_or_refuses(tmp_path):
    train = _write(tmp_path / "train.h5", [1, 2, 3, 4, 5])
    test = _write(tmp_path / "test.h5", [9, 2, 8, 4])       # events 1 and 3 were trained on
    run = tmp_path / "run"
    run.mkdir()
    fp.record_training_data(run, [train], n_total=5, n_train=4, log=lambda m: None)
    logs = []
    keep, info = fp.check_eval_overlap(run, [test], 0, 4, log=logs.append)
    assert keep.tolist() == [True, False, True, False]
    assert info["n_in_train"] == 2 and info["n_excluded"] == 2 and info["excluded_rows"] == [1, 3]
    assert "2 of 4 events were TRAINED on" in "\n".join(logs)
    keep, info = fp.check_eval_overlap(run, [test], 0, 4, mode="report", log=logs.append)
    assert keep is None and info["n_in_train"] == 2
    with pytest.raises(ValueError, match="used in training"):
        fp.check_eval_overlap(run, [test], 0, 4, mode="error", log=logs.append)
    keep, info = fp.check_eval_overlap(run, [test], 0, 4, mode="off")
    assert keep is None and not info["checked"]
    # the held-out val row of the training file: in the val split, not trained on
    keep, info = fp.check_eval_overlap(run, [train], 4, 5, log=logs.append)
    assert keep is None and info["n_in_train"] == 0 and info["n_in_val"] == 1
    # a val split that no longer matches training (e.g. another start_event) is caught
    keep, info = fp.check_eval_overlap(run, [train], 2, 5, log=logs.append)
    assert keep.tolist() == [False, False, True]
    json.dumps(info)                                         # goes into metrics_eval.json
    with pytest.raises(ValueError, match="nothing left"):
        fp.check_eval_overlap(run, [train], 0, 2, log=logs.append)
    keep, info = fp.check_eval_overlap(tmp_path / "no_run", [test], 0, 4, log=logs.append)
    assert keep is None and "no data_manifest.json" in info["reason"]


def test_check_overlap_cli(tmp_path, capsys):
    import check_overlap as co

    train = _write(tmp_path / "train.h5", [1, 2, 3, 4, 5])
    test = _write(tmp_path / "test.h5", [9, 2, 8])
    clean = _write(tmp_path / "clean.h5", [31, 32])
    assert co.main([clean, "--against", train]) == 0
    assert co.main([test, "--against", train]) == 1
    out = capsys.readouterr().out
    assert "1 of 3 events are the SAME collision" in out and "test.h5: 1 event(s)" in out
    assert co.main([test, train]) == 1                       # repeated inside the files
    assert "REPEATED inside these files: 1 collision(s)" in capsys.readouterr().out
    run = tmp_path / "run"
    run.mkdir()
    fp.record_training_data(run, [train], n_total=5, n_train=4, log=lambda m: None)
    assert co.main([test, "--manifest", str(run / fp.MANIFEST_NAME)]) == 1
    out = capsys.readouterr().out
    assert "[train] (4 events): 1 of 3" in out and "[val] (1 events): no overlap" in out
