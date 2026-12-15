"""PyJetscape pair files with a shared background (``bg_layout = "shared"``), training
on both legs (``h5_key: both``), and the train/val cut that keeps a background whole.

js-contrib 66bc85e: under hydro reuse PairH5Writer stores each background once in
``arr_bg_store`` (row of its first event), ``arr_bg_rows`` maps every event to its row,
and ``arr_bg`` is a virtual dataset over the store.  The synthetic files below are built
the same way, with the vendored ``repad_h5.write_row_view``.  They are read with
EvolutionArray / build_source (formerly with the legacy reader, MultiH5Array, now the oracle in
tests/_reference_reader.py, against which test_evolution_array.py checks these files).

Needs h5py, numpy and pyglacier; no data files.
"""

import os
import pickle
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(__file__)

h5py = pytest.importorskip("h5py")
pytest.importorskip("pyglacier.evolution_layout")

from pyglacier.evolution_layout import (BOTH_KEYS, resolve_keys,                  # noqa: E402
                                        resolve_unique_bg, unique_bg_indices)
from glacierfno.data.evolution_array import EvolutionArray                       # noqa: E402
from glacierfno.data.sources import build_source                                 # noqa: E402
from glacierfno.repad_h5 import repad_to, write_row_view                         # noqa: E402
from glacierfno.data.split import clean_cuts, snap_cut, train_split              # noqa: E402

# the row view (and the "full" helper layout) is not one tau frame per chunk: EvolutionArray's
# read-speed note is not under test here
pytestmark = pytest.mark.filterwarnings("ignore:.*more than one tau frame per chunk")

DIMS = (4, 3, 3, 2)                 # (nFeatures, nx, ny, neta)


def _attrs(n, ntau):
    return dict(nevents=n, nFeatures=DIMS[0], nx=DIMS[1], ny=DIMS[2], neta=DIMS[3],
                choose_ntau=ntau, tau_min=0.4, dtau=0.1, eta_min=-0.5, deta=1.0,
                x_min=-1.0, dx=1.0, y_min=-1.0, dy=1.0)


def _evo(f, name, n, ntau):
    ds = f.create_dataset(name, (n,) + DIMS + (ntau,), maxshape=(None,) + DIMS + (None,),
                          dtype=np.float32, chunks=(1,) + DIMS + (1,), fillvalue=0.0)
    ds.attrs["tau_axis"] = 5
    return ds


def _write_pair(path, n, *, reuse=1, ntau=5, layout="shared", bg_id=True, tag=0):
    """b = the event owning event i's background.  arr_bg = -(1000*tag + b + 1) on its
    first ntau-2 frames; arr starts from the same frame 0 (the shared initial condition),
    then reads 1000*tag + i + 1 up to frame ntau-2 (0 after)."""
    first = (np.arange(n) // reuse) * reuse
    with h5py.File(path, "w") as f:
        f.attrs.update(_attrs(n, ntau))
        jet = _evo(f, "arr", n, ntau)
        for i in range(n):
            jet[i, ..., 0] = -(1000 * tag + first[i] + 1)
            jet[i, ..., 1: ntau - 1] = 1000 * tag + i + 1
        store = _evo(f, "arr_bg_store" if layout == "shared" else "arr_bg", n, ntau)
        for b in np.unique(first):
            store[b, ..., : ntau - 2] = -(1000 * tag + b + 1)
        if layout == "shared":
            store.attrs["note"] = "read arr_bg"
            f.create_dataset("arr_bg_rows", data=first.astype(np.int32), maxshape=(None,))
            write_row_view(f, "arr_bg", "arr_bg_store", "arr_bg_rows")
            f.attrs["bg_layout"] = "shared"
        else:
            for i in range(n):
                store[i] = store[first[i]]
        f["ntau_freezeout"] = np.full(n, ntau - 1, np.int32)
        f["tau_freezeout"] = np.full(n, 0.4 + 0.1 * (ntau - 1), np.float32)
        f["ntau_freezeout_bg"] = np.full(n, ntau - 2, np.int32)
        f["tau_freezeout_bg"] = np.full(n, 0.4 + 0.1 * (ntau - 2), np.float32)
        if bg_id:
            f.create_group("diag")["bg_id"] = first.astype(np.float64)
    return first


def _load(paths, **kw):
    """EvolutionArray(paths, **kw).load(), with the files closed again on return (the
    array keeps its files open; a later writer, e.g. repad_to, needs them closed)."""
    return EvolutionArray([str(p) for p in paths], **kw).load()


def _vals(a):
    """The constant value of each row's second frame (the first is the shared IC)."""
    return [float(e[0, 0, 0, 0, 1]) for e in np.asarray(a)]


# ------------------------------------------------------------------ shared layout
def test_shared_view_reads_like_full_layout(tmp_path):
    a, b = tmp_path / "shared.h5", tmp_path / "full.h5"
    _write_pair(a, 6, reuse=3, layout="shared")
    _write_pair(b, 6, reuse=3, layout="full")
    for ubg in (False, True):
        sa = EvolutionArray([str(a)], key="arr_bg", unique_bg=ubg).load()
        sb = EvolutionArray([str(b)], key="arr_bg", unique_bg=ubg).load()
        np.testing.assert_array_equal(sa, sb)
    assert _vals(EvolutionArray([str(a)], key="arr_bg")) == [-1, -1, -1, -4, -4, -4]


def test_unique_bg_falls_back_to_arr_bg_rows(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 6, reuse=2, bg_id=False)
    with h5py.File(p, "r") as f:
        np.testing.assert_array_equal(unique_bg_indices(f, 6), [0, 2, 4])
    ea = EvolutionArray([str(p)], key="arr_bg", unique_bg=None)
    assert ea.n_dropped_bg == 3 and _vals(ea) == [-1, -3, -5]
    src, _ = build_source([str(p)], h5_key="arr_bg", lazy=False)
    assert _vals(src) == [-1, -3, -5]


def test_store_is_refused_and_not_listed(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 4, reuse=2)
    with pytest.raises(ValueError, match="store behind the row view 'arr_bg'"):
        EvolutionArray([str(p)], key="arr_bg_store")
    with pytest.raises(KeyError) as e:
        build_source([str(p)], h5_key="arr_jet")
    assert "arr_bg'" in str(e.value) and "arr_bg_store" not in str(e.value)


def test_stale_view_is_refused(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 4, reuse=2)
    with h5py.File(p, "r+") as f:       # a tool that grows the store but not the view
        f["arr_bg_store"].resize(7, axis=5)
        f["arr"].resize(7, axis=5)
    with pytest.raises(ValueError, match="does not match its store"):
        EvolutionArray([str(p)], key="arr_bg")


def test_repad_grows_store_and_rebuilds_view(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    _write_pair(a, 4, reuse=2, ntau=5)
    _write_pair(b, 4, reuse=4, ntau=8, tag=1)
    # EvolutionArray reads files of different tau length padded with zero frames ...
    padded = _load([a, b], key="arr_bg")
    assert padded.shape[-1] == 8
    before = _load([a], key="arr_bg")
    target, changed = repad_to([str(a), str(b)], verbose=False)
    assert target == 8 and changed == [str(a)]
    with h5py.File(a, "r") as f:
        assert f.attrs["choose_ntau"] == 8 and f["arr_bg"].is_virtual
        assert f["arr_bg"].shape == f["arr_bg_store"].shape == f["arr"].shape
    m = EvolutionArray([str(a), str(b)], key="arr_bg")
    after = m[0:4]
    np.testing.assert_array_equal(after[..., :5], before)
    assert not after[..., 5:].any()
    assert _vals(m) == [-1, -1, -3, -3] + [-1001] * 4
    np.testing.assert_array_equal(m.load(), padded)    # ... just as after repadding
    # repadding again is a no-op
    assert repad_to([str(a), str(b)], verbose=False) == (8, [])


# ------------------------------------------------------------------ both legs
def test_resolve_keys_and_unique_bg():
    assert resolve_keys("arr") == ("arr",)
    assert resolve_keys("both") == BOTH_KEYS == ("arr_bg", "arr")
    assert resolve_keys(["arr", "arr_bg"]) == ("arr", "arr_bg")
    for bad in ([], ["arr", "arr"], ["both", "arr"]):
        with pytest.raises(ValueError):
            resolve_keys(bad)
    assert resolve_unique_bg(BOTH_KEYS, None) == (True, False)
    assert resolve_unique_bg(BOTH_KEYS, True) == (True, True)
    assert resolve_unique_bg(BOTH_KEYS, {"arr": True}) == (True, True)
    assert resolve_unique_bg(BOTH_KEYS, {"arr_bg": False}) == (False, False)
    with pytest.raises(ValueError):
        resolve_unique_bg(BOTH_KEYS, {"arr_x": True})


@pytest.mark.parametrize("lazy", [True, False])
def test_both_interleaves_legs_per_event(tmp_path, lazy):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    _write_pair(a, 4, reuse=2)                    # backgrounds owned by 0, 2
    _write_pair(b, 2, reuse=1, tag=1, layout="full", bg_id=False)
    src, _ = build_source([str(a), str(b)], h5_key="both", lazy=lazy)
    # a: bg0 jet0 jet1 bg2 jet2 jet3 | b: bg0 jet0 bg1 jet1
    assert _vals(src) == [-1, 1, 2, -3, 3, 4, -1001, 1001, -1002, 1002]
    ea = EvolutionArray([str(a), str(b)], key="both", unique_bg=None)
    assert [k for _, _, k in ea.source_rows()] == ["arr_bg", "arr", "arr", "arr_bg", "arr",
                                                    "arr", "arr_bg", "arr", "arr_bg", "arr"]
    assert ea.key == "arr_bg+arr" and ea.keys == BOTH_KEYS
    assert ea.unique_bg == {"arr_bg": True, "arr": False}
    assert ea.n_dropped_bg == {"arr_bg": 2, "arr": 0}
    # each row's own freeze-out: bg legs ntau-2 = 3, jet legs 4
    ntau = ea.freezeout()[0]
    np.testing.assert_array_equal(ntau, [3, 4, 4, 3, 4, 4, 3, 4, 3, 4])
    assert ntau.dtype == np.int32


def test_both_windows_and_rows(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 4, reuse=2)
    m = EvolutionArray([str(p)], key="both", unique_bg=None)
    assert len(m) == 6 and m.shape == (6,) + DIMS + (5,)
    assert [(e, k) for _, e, k in m.source_rows()] == [
        (0, "arr_bg"), (0, "arr"), (1, "arr"), (2, "arr_bg"), (2, "arr"), (3, "arr")]
    assert [e for _, e in m.source_events()] == [0, 0, 1, 2, 2, 3]
    # every access path agrees
    full = m.load()
    for i in range(len(m)):
        np.testing.assert_array_equal(m[i], full[i])
    np.testing.assert_array_equal(m[1:5], full[1:5])
    w = EvolutionArray([str(p)], 2, 5, key="both", unique_bg=None)
    np.testing.assert_array_equal(w.load(), full[2:5])
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).load(), full)
    # one jet per background: both legs of the owning events only
    u = EvolutionArray([str(p)], key="both", unique_bg=True)
    assert _vals(u) == [-1, 1, -3, 3]


def test_both_through_build_source(tmp_path):
    from glacierfno.data import build_source, FluidDataset

    p = tmp_path / "a.h5"
    _write_pair(p, 4, reuse=2)
    src, grid = build_source([str(p)], h5_key="both")
    assert len(src) == 6 and grid["dx"] == 1.0
    ds = FluidDataset(src, np.arange(6), slice(None), slice(None), slice(None))
    assert float(ds[0][0, 0, 0, 0, 1]) == -1 and float(ds[1][0, 0, 0, 0, 1]) == 1


# ------------------------------------------------------------------ split
def test_row_groups(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    _write_pair(a, 4, reuse=2)
    _write_pair(b, 2, tag=1, layout="full", bg_id=False)
    assert list(EvolutionArray([str(a), str(b)], key="both", unique_bg=None).row_groups()) == \
        [0, 0, 0, 1, 1, 1, 2, 2, 3, 3]
    assert list(EvolutionArray([str(a), str(b)], key="arr").row_groups()) == \
        [0, 0, 1, 1, 2, 3]
    assert list(EvolutionArray([str(a)], key="arr_bg", unique_bg=True).row_groups()) == [0, 1]


def test_clean_cuts_and_snap():
    g = np.array([0, 0, 0, 1, 1, 2])
    assert list(clean_cuts(g)) == [True, False, False, True, False, True, True]
    assert snap_cut(g, 3) == 3
    assert snap_cut(g, 4) == 3          # 3 and 5 tie -> the smaller train split
    assert snap_cut(g, 2) == 3
    assert snap_cut(np.zeros(4, int), 2) == 2      # no clean cut inside: unchanged
    assert snap_cut(g, 0) == 0 and snap_cut(g, 6) == 6
    # a group that is not contiguous blocks every cut between its rows
    assert list(clean_cuts([0, 1, 0, 2])) == [True, False, False, True, True]


def test_train_split_keeps_backgrounds_whole(tmp_path):
    from glacierfno.downsample import DownsampledArrayView

    p = tmp_path / "a.h5"
    _write_pair(p, 10, reuse=5)
    src = EvolutionArray([str(p)], key="arr")               # groups 0 x5, 1 x5
    msgs = []
    assert train_split(src, 10, 0.8, log=msgs.append) == 5
    assert "cut moved 8 -> 5" in msgs[0]
    assert train_split(src, 10, 0.8, group_split=False) == 8
    assert train_split(DownsampledArrayView(src, spatial_factors=1), 10, 0.8,
                       log=msgs.append) == 5
    assert train_split(np.zeros((10, 1)), 10, 0.8) == 8   # no groups: as before
    both = EvolutionArray([str(p)], key="both", unique_bg=None)   # 2 x (1 bg + 5 jets)
    assert len(both) == 12 and train_split(both, 12, 0.7, log=msgs.append) == 6


def test_build_dataloaders_takes_n_train(tmp_path):
    from glacierfno.data import build_dataloaders

    p = tmp_path / "a.h5"
    _write_pair(p, 10, reuse=5)
    src = EvolutionArray([str(p)], key="arr")
    tr, te, _ = build_dataloaders(
        src, n_total=10, train_ratio=0.8, xyslice=slice(None), etaslice=slice(None),
        tauslice=slice(None), norm_cfg={"name": "none"}, grid_params=dict(
            tau_min=0.4, dtau=0.1, eta_min=-0.5, deta=1.0, x_min=-1, dx=1, y_min=-1, dy=1),
        backend="torch", batch_size=2, test_batch_sizes=[2], n_train=5)
    assert len(tr.dataset) == 5 and len(next(iter(te.values())).dataset) == 5


# ------------------------------------------------------------------ fingerprints
def test_manifest_for_both_legs(tmp_path, monkeypatch):
    from glacierfno.data import fingerprint as fp

    monkeypatch.setenv("FNO4D_KEY_CACHE", "off")
    p = tmp_path / "a.h5"
    _write_pair(p, 4, reuse=2)
    rows = fp.h5_rows([str(p)], h5_key="both")
    assert rows[0] == (str(p), 0, "arr_bg") and rows[1] == (str(p), 0, "arr")
    ents = fp.row_keys(rows, "both")
    assert [e["key"] for e in ents] == ["arr_bg", "arr", "arr", "arr_bg", "arr", "arr"]
    # both legs of an event, and the jets on one background, start from the same fluid
    assert ents[0]["ic_key"] == ents[1]["ic_key"] == ents[2]["ic_key"] != ents[3]["ic_key"]

    log = []
    doc = fp.record_training_data(tmp_path, [str(p)], n_total=6, n_train=3, h5_key="both",
                                  log=log.append, mode="error")
    text = "\n".join(log)
    assert "0 collision(s) appear more than once" in text
    assert "shared by several rows by design" in text and "each on one side" in text
    assert [r["key"] for r in doc["splits"]["train"]] == ["arr_bg", "arr", "arr"]
    assert doc["settings"]["h5_key"] == "both"


def test_check_overlap_counts_shared_backgrounds_apart(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, os.path.join(_HERE, "..", "workflow_torch"))
    import check_overlap

    monkeypatch.setenv("FNO4D_KEY_CACHE", "off")
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    _write_pair(a, 4, reuse=2)
    _write_pair(b, 4, reuse=2, tag=1)
    assert check_overlap.main([str(a), str(b), "--h5-key", "both"]) == 0
    out = capsys.readouterr().out
    assert "4 background(s) shared by several rows by design" in out
    assert "no collision appears twice" in out
    _write_pair(b, 4, reuse=2)                      # b now repeats a's collisions
    assert check_overlap.main([str(a), str(b), "--h5-key", "both"]) == 1
    assert "REPEATED inside these files: 2 collision(s)" in capsys.readouterr().out


def test_train_split_eager_source_reads_groups_from_files(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 10, reuse=5)
    arr, _ = build_source([str(p)], h5_key="both", lazy=False)    # a plain ndarray
    assert isinstance(arr, np.ndarray) and len(arr) == 12
    assert train_split(arr, 12, 0.7) == 8                            # no groups: unmoved
    h5 = dict(paths=[str(p)], start_event=0, nevents=-1, h5_key="both", unique_bg=None)
    assert train_split(arr, 12, 0.7, h5=h5, log=lambda m: None) == 6
    lazy = EvolutionArray([str(p)], key="both", unique_bg=None)
    assert train_split(lazy, 12, 0.7, h5=h5, log=lambda m: None) == 6   # same cut
    # a window: rows 2.. of the file, as build_source(start_event=2) exposes them
    arr2, _ = build_source([str(p)], h5_key="arr", start_event=2, lazy=False)
    h5w = dict(paths=[str(p)], start_event=2, nevents=-1, h5_key="arr")
    assert train_split(arr2, 8, 0.5, h5=h5w, log=lambda m: None) == 3
    with pytest.raises(ValueError, match="row groups"):
        train_split(np.zeros((20, 1)), 20, 0.5, h5=h5w)
    # ROOT paths: nothing to read, cut as before
    assert train_split(np.zeros((12, 1)), 12, 0.7,
                       h5=dict(paths=["x.root"], h5_key="arr")) == 8


def test_manifest_warns_and_errors_on_a_split_background(tmp_path, monkeypatch):
    from glacierfno.data import fingerprint as fp

    monkeypatch.setenv("FNO4D_KEY_CACHE", "off")
    p = tmp_path / "a.h5"
    _write_pair(p, 4, reuse=2)
    log = []
    fp.record_training_data(tmp_path, [str(p)], n_total=4, n_train=1, log=log.append)
    text = "\n".join(log)
    assert "1 of them on both sides of the cut" in text
    assert "[WARN] 1 shared background(s) are in both the train and the val split" in text
    with pytest.raises(ValueError, match="shared background"):
        fp.record_training_data(tmp_path, [str(p)], n_total=4, n_train=1,
                                log=lambda m: None, mode="error")
    # a clean cut passes under error
    fp.record_training_data(tmp_path, [str(p)], n_total=4, n_train=2,
                            log=lambda m: None, mode="error")
