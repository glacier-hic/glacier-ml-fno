"""EvolutionArray against MultiH5Array (the retired legacy reader, kept as the oracle in
tests/_reference_reader.py): the same rows, arrays, freeze-out vectors, groups and
fingerprints; plus what is new -- selections, reads into a buffer, live lengths from the
metadata, the file LRU, fork and pickling.
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("pyglacier.evolution_layout")

sys.path.insert(0, os.path.dirname(__file__))
from test_h5_shared_bg import _write_pair                       # noqa: E402

from glacierfno.data.evolution_array import EvolutionArray      # noqa: E402
from _reference_reader import MultiH5Array                      # noqa: E402

# the pair-file helper writes whole-event chunks; the warning is checked on the dAu files
pytestmark = pytest.mark.filterwarnings("ignore:.*more than one tau frame per chunk")

_DATA = os.path.join(os.path.dirname(__file__), "..", "data")
_DAU = [os.path.join(_DATA, f) for f in ("dAu_25ev_mb.h5", "dAu_25ev_mb_2.h5")]
_PROD = os.path.expanduser("~/prod/glacierfno_test/AuAu_0_10_hydro")


def _pair_files(tmp_path):
    a, b, c = tmp_path / "shared.h5", tmp_path / "full.h5", tmp_path / "nobg.h5"
    _write_pair(a, 6, reuse=3, layout="shared", tag=1)
    _write_pair(b, 5, reuse=2, layout="full", tag=2)
    _write_pair(c, 4, reuse=1, layout="full", bg_id=False, tag=3)
    return [str(a), str(b), str(c)]


def _same(ea, mh):
    assert ea.shape == mh.shape and ea.dtype == mh.dtype and len(ea) == len(mh)
    np.testing.assert_array_equal(ea.load(), mh.load())
    for i in range(len(ea)):
        np.testing.assert_array_equal(ea[i], mh[i])
    assert ea.source_rows() == mh.source_rows()
    for a, b in zip(ea.freezeout(), mh.freezeout()):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ea.row_groups(), mh.row_groups())
    assert ea.n_dropped_bg == mh.n_dropped_bg


@pytest.mark.parametrize("key,unique_bg", [("arr", False), ("arr_bg", None), ("arr_bg", False),
                                           ("both", None), ("both", {"arr": True})])
@pytest.mark.parametrize("window", [(0, None), (2, 9)])
def test_rows_match_multih5array_on_pair_files(tmp_path, key, unique_bg, window):
    paths = _pair_files(tmp_path)
    ea = EvolutionArray(paths, *window, key=key, unique_bg=unique_bg)
    mh = MultiH5Array(paths, *window, key=key, unique_bg=unique_bg)
    _same(ea, mh)


@pytest.mark.skipif(not all(map(os.path.exists, _DAU)), reason="dAu sample files not present")
def test_rows_match_on_the_dau_files_and_warn_about_their_chunks():
    with pytest.warns(RuntimeWarning, match="rechunk_h5"):
        ea = EvolutionArray(_DAU, 3, 40)
    _same(ea, MultiH5Array(_DAU, 3, 40))


def test_fingerprints_are_the_same(tmp_path):
    from glacierfno.data import fingerprint as fp
    paths = _pair_files(tmp_path)
    for k in ("arr", "both"):
        rows_mh = MultiH5Array(paths, key=k).source_rows()
        rows_ea = EvolutionArray(paths, key=k).source_rows()
        assert rows_mh == rows_ea
    assert fp.h5_rows(paths) == [(p, e) for p, e, _ in EvolutionArray(paths).source_rows()]


def test_read_selections_equal_numpy_slicing(tmp_path):
    paths = _pair_files(tmp_path)
    ea = EvolutionArray(paths, key="both")
    rng = np.random.default_rng(1)
    cases = [dict(), dict(tau=slice(1, 4)), dict(tau=slice(0, 5, 2), xy=slice(0, 2)),
             dict(channels=0), dict(channels=[0, 2]), dict(eta=slice(1, None), tau=3),
             dict(x=slice(1, 3), y=0)]
    for _ in range(3):
        i = int(rng.integers(len(ea)))
        full = ea[i]
        for c in cases:
            s = ea.selection(**c)
            want = full[s]
            got = ea.read(i, **c)
            np.testing.assert_array_equal(got, want)
            buf = np.full(want.shape, np.nan, want.dtype)
            assert ea.read(i, out=buf, **c) is buf
            np.testing.assert_array_equal(buf, want)


def test_read_batch_fills_the_buffer(tmp_path):
    paths = _pair_files(tmp_path)
    ea = EvolutionArray(paths, key="arr")
    rows = [4, 0, 7]
    want = np.stack([ea[r][..., 1:3] for r in rows])
    buf = np.empty_like(want)
    assert ea.read_batch(rows, out=buf, tau=slice(1, 3)) is buf
    np.testing.assert_array_equal(buf, want)
    np.testing.assert_array_equal(ea.read_batch(rows, tau=slice(1, 3)), want)


def test_a_small_lru_still_reads_every_file(tmp_path):
    paths = _pair_files(tmp_path)
    ea = EvolutionArray(paths, key="arr", max_open=1)
    mh = MultiH5Array(paths, key="arr")
    for i in [0, 10, 3, 14, 7, 0]:
        np.testing.assert_array_equal(ea[i], mh[i])
    assert len(ea._handles[os.getpid()]) == 1


def test_pickle_and_forked_workers(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader
    from glacierfno.data import FluidDataset
    from glacierfno.data.loader import worker_init_fn
    paths = _pair_files(tmp_path)
    ea = EvolutionArray(paths, key="both")
    ea[0]                                              # a handle in the parent
    ea2 = pickle.loads(pickle.dumps(ea))
    np.testing.assert_array_equal(ea2[3], ea[3])
    ds = FluidDataset(ea, None, None, None, None)
    ctx = "fork" if sys.platform != "darwin" else "spawn"
    one = [b.numpy() for b in DataLoader(ds, batch_size=2, num_workers=0)]
    two = [b.numpy() for b in DataLoader(ds, batch_size=2, num_workers=2,
                                          worker_init_fn=worker_init_fn,
                                          multiprocessing_context=ctx)]
    for a, b in zip(one, two):
        np.testing.assert_array_equal(a, b)


def _data_live(ea):
    out = []
    for i in range(len(ea)):
        e0 = ea.read(i, channels=0)[0]
        live = np.flatnonzero(np.abs(e0).max(axis=(0, 1, 2)) > 0)
        out.append(int(live[-1]) + 1 if live.size else 0)
    return np.array(out)


@pytest.mark.skipif(not all(map(os.path.exists, _DAU)), reason="dAu sample files not present")
def test_live_lengths_match_the_data_on_legacy_files():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ea = EvolutionArray(_DAU[:1], 0, 6)
    np.testing.assert_array_equal(ea.live_lengths(), _data_live(ea))


@pytest.mark.skipif(not os.path.isdir(_PROD), reason="the glacierfno_test production is not here")
def test_live_lengths_and_grid_on_current_glacier_files():
    import glob
    paths = sorted(glob.glob(os.path.join(_PROD, "*.h5")))[:1]     # one job's file
    ea = EvolutionArray(paths)
    np.testing.assert_array_equal(ea.live_lengths(), _data_live(ea))
    g = ea.grid
    assert (g["nx"], g["ny"], g["neta"]) == ea.shape[2:5]


def test_files_of_different_tau_length_read_padded_with_zeros(tmp_path):
    a, b = tmp_path / "short.h5", tmp_path / "long.h5"
    _write_pair(a, 3, ntau=5, layout="full", tag=1)
    _write_pair(b, 2, ntau=7, layout="full", tag=2)
    with pytest.raises(ValueError):                    # the legacy reader needs repad_h5
        MultiH5Array([str(a), str(b)])
    ea = EvolutionArray([str(a), str(b)])
    assert ea.shape[-1] == 7 and ea.file_ntau == [5, 7]
    with h5py.File(a, "r") as f:
        raw = f["arr"][1]
    row = ea[1]
    np.testing.assert_array_equal(row[..., :5], raw)
    assert not row[..., 5:].any()
    win = ea.read(1, tau=slice(3, 7))                  # straddles the file's end
    np.testing.assert_array_equal(win[..., :2], raw[..., 3:5])
    assert not win[..., 2:].any()
    buf = np.full(win.shape, np.nan, np.float32)
    ea.read(1, tau=slice(3, 7), out=buf)
    np.testing.assert_array_equal(buf, win)
    full = ea.load()
    assert full.shape == (5,) + ea.shape[1:]
    np.testing.assert_array_equal(full[1], row)
    np.testing.assert_array_equal(full[3], ea[3])      # a row of the long file, unpadded
    np.testing.assert_array_equal(ea.read_batch([0, 4], tau=slice(4, 7)),
                                  np.stack([ea[0][..., 4:7], ea[4][..., 4:7]]))
    assert (ea.live_lengths() <= 7).all()


def test_an_explicit_ntau_shorter_than_the_fluid_warns(tmp_path):
    a = tmp_path / "a.h5"
    _write_pair(a, 2, ntau=7, layout="full")
    with pytest.warns(RuntimeWarning, match="cuts events"):
        ea = EvolutionArray([str(a)], ntau=4)
    assert ea.shape[-1] == 4 and ea[0].shape[-1] == 4 and (ea.live_lengths() <= 4).all()


@pytest.mark.skipif(not os.path.isdir(_PROD), reason="the glacierfno_test production is not here")
def test_live_only_reads_change_nothing():
    import glob
    ea = EvolutionArray(sorted(glob.glob(os.path.join(_PROD, "*.h5")))[:2])
    for i in range(len(ea)):
        np.testing.assert_array_equal(ea.read(i, live_only=True), ea[i])
        np.testing.assert_array_equal(ea.read(i, tau=slice(90, None), xy=slice(10, 50), live_only=True),
                                      ea.read(i, tau=slice(90, None), xy=slice(10, 50)))
    np.testing.assert_array_equal(ea.read_batch([0, 7], live_only=True), np.stack([ea[0], ea[7]]))


@pytest.mark.parametrize("kw", [dict(spatial_factors=2, tau_stride=2),
                                dict(spatial_factors=1, tau_stride=3),
                                dict(spatial_factors=2, tau_stride=2, tau_interp="linear")])
def test_downsampled_view_reads_only_the_kept_frames_and_matches(tmp_path, kw):
    from glacierfno.downsample import DownsampledArrayView
    paths = _pair_files(tmp_path)
    ea, mh = EvolutionArray(paths, key="arr"), MultiH5Array(paths, key="arr")
    a, b = DownsampledArrayView(ea, **kw), DownsampledArrayView(mh, **kw)
    assert a.shape == b.shape
    for i in range(len(a)):
        np.testing.assert_array_equal(a[i], b[i])


def test_live_only_never_drops_data_in_files_without_the_convention(tmp_path):
    """The pair-file helper writes no freeze-out convention and counts the frames written:
    taken as legacy (+1) its live lengths are one short, so live_only must read in full."""
    paths = _pair_files(tmp_path)
    ea = EvolutionArray(paths, key="both")
    for i in range(len(ea)):
        np.testing.assert_array_equal(ea.read(i, live_only=True), ea[i])
