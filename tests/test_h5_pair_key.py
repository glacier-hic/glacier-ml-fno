"""`key=` / `unique_bg=` on EvolutionArray and build_source, on synthetic pair files.

A pair file (FastHydro PairedH5Writer, js-contrib PyJetscape PairH5Writer) has the jet
leg as `arr` and the background leg as `arr_bg`, each with its own freeze-out vectors.
PyJetscape files written with setReuseHydro also carry `diag/bg_id`, the file-local index
of the first event that used each background.

(Formerly tests of the legacy reader, read_3d_data_hdf5 / MultiH5Array; that reader was
retired and is kept as the oracle in tests/_reference_reader.py.)

Needs h5py, numpy and pyglacier; no data files.
"""

import os
import pickle
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(__file__)

h5py = pytest.importorskip("h5py")
layout = pytest.importorskip("pyglacier.evolution_layout")

from glacierfno.data.evolution_array import EvolutionArray          # noqa: E402
from glacierfno.data.sources import build_source                    # noqa: E402

# the helper writes whole-event chunks: EvolutionArray's read-speed note is not under test
pytestmark = pytest.mark.filterwarnings("ignore:.*more than one tau frame per chunk")

SHAPE = (4, 3, 3, 2, 5)            # (nFeatures, nx, ny, neta, ntau)


def _write_pair(path, n, *, reuse=1, bg_id=True, tag=0.0):
    """Event i: arr = 1000*tag + i, arr_bg = -(1000*tag + bg of i); reuse backgrounds by `reuse`."""
    first = (np.arange(n) // reuse) * reuse          # first event owning i's background
    with h5py.File(path, "w") as f:
        f.attrs.update(nevents=n, nFeatures=SHAPE[0], nx=SHAPE[1], ny=SHAPE[2],
                       neta=SHAPE[3], choose_ntau=SHAPE[4], tau_min=0.4, dtau=0.1,
                       eta_min=-0.5, deta=1.0, x_min=-1.0, dx=1.0, y_min=-1.0, dy=1.0)
        f["arr"] = np.stack([np.full(SHAPE, 1000 * tag + i, np.float32) for i in range(n)])
        f["arr_bg"] = np.stack([np.full(SHAPE, -(1000 * tag + b), np.float32) for b in first])
        f["ntau_freezeout"] = np.full(n, 5, np.int32)
        f["tau_freezeout"] = np.full(n, 0.9, np.float32)
        f["ntau_freezeout_bg"] = (3 + first % 2).astype(np.int32)
        f["tau_freezeout_bg"] = (0.6 + 0.1 * first).astype(np.float32)
        if bg_id:
            f.create_group("diag")["bg_id"] = first.astype(np.float64)
    return first


def test_freezeout_names():
    assert layout.freezeout_names("arr") == ("ntau_freezeout", "tau_freezeout")
    assert layout.freezeout_names("arr_bg") == ("ntau_freezeout_bg", "tau_freezeout_bg")
    assert layout.freezeout_names("evo") == ("ntau_freezeout_evo", "tau_freezeout_evo")


def test_default_is_unchanged(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 6, reuse=3)
    ea = EvolutionArray(str(p))
    assert ea.key == "arr" and ea.unique_bg is False and ea.n_dropped_bg == 0
    arr, _ = build_source([str(p)], lazy=False)
    assert isinstance(arr, np.ndarray) and arr.shape == (6,) + SHAPE
    assert [float(e[0, 0, 0, 0, 0]) for e in arr] == list(range(6))
    np.testing.assert_array_equal(ea.freezeout()[0], 5)


@pytest.mark.parametrize("lazy", [True, False])
def test_arr_bg_dedupes_by_default(tmp_path, lazy):
    p = tmp_path / "a.h5"
    first = _write_pair(p, 7, reuse=3)                # backgrounds owned by 0, 3, 6
    ea = EvolutionArray(str(p), key="arr_bg", unique_bg=None)
    assert ea.unique_bg is True and ea.n_dropped_bg == 4
    src, _ = build_source([str(p)], h5_key="arr_bg", lazy=lazy)
    arr = np.asarray(src)
    assert arr.shape == (3,) + SHAPE
    assert [float(-e[0, 0, 0, 0, 0]) for e in arr] == [0, 3, 6]
    # freeze-out comes from the _bg vectors, for the kept events
    keep = np.unique(first)
    ntau, tau = ea.freezeout()
    np.testing.assert_array_equal(ntau, 3 + keep % 2)
    np.testing.assert_allclose(tau, 0.6 + 0.1 * keep, rtol=1e-6)


def test_arr_bg_keep_duplicates(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 6, reuse=2)
    ea = EvolutionArray(str(p), key="arr_bg", unique_bg=False)
    assert len(ea) == 6 and ea.n_dropped_bg == 0
    assert len(build_source([str(p)], h5_key="arr_bg", unique_bg=False)[0]) == 6


def test_no_bg_id_keeps_everything(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 4, bg_id=False)                    # FastHydro / fast_data style
    ea = EvolutionArray(str(p), key="arr_bg", unique_bg=None)
    assert len(ea) == 4 and ea.n_dropped_bg == 0


def test_nan_bg_id_is_kept(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 4, reuse=2)
    with h5py.File(p, "a") as f:
        f["diag/bg_id"][1] = np.nan
    with h5py.File(p, "r") as f:
        np.testing.assert_array_equal(layout.unique_bg_indices(f, 4), [0, 1, 2])
    ea = EvolutionArray(str(p), key="arr_bg", unique_bg=True)
    assert [e for _, e in ea.source_events()] == [0, 1, 2]


def test_multifile_window_counts_kept_events(tmp_path):
    p1, p2 = tmp_path / "a.h5", tmp_path / "b.h5"
    _write_pair(p1, 6, reuse=2, tag=1)                # keeps 0, 2, 4
    _write_pair(p2, 4, reuse=2, tag=2)                # keeps 0, 2
    src, _ = build_source([str(p1), str(p2)], h5_key="arr_bg", start_event=2, nevents=2)
    got = [float(-e[0, 0, 0, 0, 0]) for e in src[0:2]]
    assert got == [1004, 2000]                        # crosses the file boundary
    assert len(src) == 2 and len(src.freezeout()[0]) == 2


def test_evolution_array_indexing_and_pickle(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 9, reuse=3)                        # keeps 0, 3, 6
    m = EvolutionArray([str(p)], key="arr_bg", unique_bg=True)
    assert len(m) == 3 and m.shape == (3,) + SHAPE
    assert float(-m[1][0, 0, 0, 0, 0]) == 3
    assert float(-m[-1][0, 0, 0, 0, 0]) == 6
    np.testing.assert_array_equal(m[0:3], m.load())
    assert [li for _, li in m.source_events()] == [0, 3, 6]
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m2.load(), m.load())
    assert "arr_bg" in repr(m)


def test_arr_with_unique_bg_selects_jet_events_too(tmp_path):
    # one jet per background: pick the jet leg of the same events as the deduped background
    p = tmp_path / "a.h5"
    _write_pair(p, 6, reuse=3)
    jet, _ = build_source([str(p)], h5_key="arr", unique_bg=True, lazy=False)
    assert [float(e[0, 0, 0, 0, 0]) for e in jet] == [0, 3]


def test_missing_key_and_freezeout(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 2)
    with pytest.raises(KeyError, match="evolutions here"):
        EvolutionArray([str(p)], key="arr_nope")
    with pytest.raises(KeyError, match="evolutions here"):
        build_source([str(p)], h5_key="arr_nope")
    with h5py.File(p, "a") as f:
        del f["ntau_freezeout_bg"]
    ea = EvolutionArray([str(p)], key="arr_bg")       # the data still reads ...
    assert len(ea) == 2 and (ea.live_lengths() == SHAPE[-1]).all()   # full length: no vector
    with pytest.raises(KeyError):                     # ... but there is no freeze-out to give
        ea.freezeout()


def test_build_source_passthrough(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 6, reuse=2)
    src, grid = build_source([str(p)], h5_key="arr_bg")
    assert len(src) == 3 and grid["dtau"] == pytest.approx(0.1)
    assert set(grid) == {"tau_min", "dtau", "eta_min", "deta", "x_min", "dx", "y_min", "dy"}


def test_the_legacy_reader_is_retired(tmp_path):
    p = tmp_path / "a.h5"
    _write_pair(p, 2)
    with pytest.raises(ValueError, match="retired"):
        build_source([str(p)], reader="legacy")
    with pytest.raises(ValueError, match="reader must be one of"):
        build_source([str(p)], reader="nope")


def test_tau_mismatch_is_padded_other_dims_refused(tmp_path):
    p1, p2, p3 = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "c.h5"
    _write_pair(p1, 2)
    _write_pair(p2, 2)
    _write_pair(p3, 2)
    with h5py.File(p2, "a") as f:                     # a second job whose events ran longer
        for k in ("arr", "arr_bg"):
            a = f[k][...]
            del f[k]
            f[k] = np.concatenate([a, np.ones(a.shape[:-1] + (2,), a.dtype)], axis=-1)
        f.attrs["choose_ntau"] = SHAPE[-1] + 2
    ea = EvolutionArray([str(p1), str(p2)], key="arr_bg", unique_bg=False)
    assert ea.shape == (4,) + SHAPE[:-1] + (SHAPE[-1] + 2,) and ea.file_ntau == [5, 7]
    assert not ea[0][..., SHAPE[-1]:].any() and ea[2][..., SHAPE[-1]:].all()
    with h5py.File(p3, "a") as f:                     # a different grid is refused
        f.attrs["nx"] = SHAPE[1] + 1
    with pytest.raises(ValueError, match="mismatch for 'nx'"):
        EvolutionArray([str(p1), str(p3)], key="arr_bg")
