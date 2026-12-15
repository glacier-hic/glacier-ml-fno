"""Gates for the HDF5 writer: the file must be a drop-in for the existing training loaders."""

import os
import sys

import numpy as np
import pytest


h5py = pytest.importorskip("h5py")

pytest.importorskip("pyglacier.evolution_layout")

from glacierfno.data.dataset import live_tau_lengths                 # noqa: E402
from glacierfno.data.evolution_array import EvolutionArray           # noqa: E402
from glacierfno.data.sources import build_source                     # noqa: E402
from glacierfno.fast_data import writer                              # noqa: E402

# FnoH5Writer stores one event per chunk; EvolutionArray's read-speed note is not under test
pytestmark = pytest.mark.filterwarnings("ignore:.*more than one tau frame per chunk")

NX = NY = 8
NZ, NT, NEV = 4, 6, 2


def _attrs():
    return writer.grid_attrs(NX, NY, NZ, 0.5, 0.5, 0.5, tau_min=0.6, dtau=0.1, choose_ntau=NT)


def _event(seed=0, ntau_fo=4):
    rng = np.random.default_rng(seed)
    a = rng.random((4, NX, NY, NZ, NT)).astype(np.float32) + 0.5
    a[..., ntau_fo - 1:] = 0.0            # the measured convention: live == ntau_fo - 1
    return a


def _write(path, nev=NEV, **kw):
    with writer.FnoH5Writer(path, _attrs(), nev, force=True, **kw) as w:
        for i in range(nev):
            w.append_event(i, _event(i, 4 + i), 4 + i, 0.6 + (3 + i) * 0.1)
    return str(path)


def test_w1_the_file_loads_through_every_canonical_reader(tmp_path):
    p = _write(tmp_path / "a.h5")
    a = EvolutionArray([p])
    assert a.shape == (NEV, 4, NX, NY, NZ, NT)
    assert a.dtype == np.float32
    for k in writer.SCALAR_KEYS:
        assert k in a.attrs, f"missing required attribute {k}"
    assert a.attrs["choose_ntau"] == NT and a.attrs["nevents"] == NEV
    assert len(a) == NEV and a[0].shape == (4, NX, NY, NZ, NT)
    src, grid = build_source([p])
    assert len(src) == NEV and grid["dtau"] == pytest.approx(0.1)
    assert build_source([p], lazy=False)[0].shape == (NEV, 4, NX, NY, NZ, NT)


def test_w2_nevents_attribute_matches_the_dataset_shape(tmp_path):
    """EvolutionArray trusts the shape, older FNO4d readers (and h5_inspect's check) the
    attribute; a mismatch silently corrupts the per-event metadata slicing."""
    p = _write(tmp_path / "b.h5")
    with h5py.File(p) as f:
        assert int(f.attrs["nevents"]) == f["arr"].shape[0]
        assert f["arr"].chunks[0] == 1        # one event per chunk -> true random access
        assert f["arr"].attrs["compression"] == "blosc-zstd:3+shuffle"   # the default
        assert "keep_mantissa_bits" not in f["arr"].attrs                 # bit-exact


def test_w3_live_tau_lengths_agrees_with_ntau_freezeout(tmp_path):
    p = _write(tmp_path / "c.h5")
    a = EvolutionArray([p])
    lt = live_tau_lengths(a)
    assert list(lt) == [n - 1 for n in a.freezeout()[0]]
    assert list(a.live_lengths()) == list(lt)     # from the metadata, as from the data


def test_w4_tau_freezeout_follows_the_measured_relation(tmp_path):
    p = _write(tmp_path / "d.h5")
    a = EvolutionArray([p])
    ntau_fo, tau_fo = a.freezeout()
    assert np.allclose(tau_fo, a.attrs["tau_min"] + (ntau_fo - 1) * a.attrs["dtau"], atol=1e-5)


def test_w5_two_files_concatenate(tmp_path):
    """The multi-file consistency check is on (nFeatures, nx, ny, neta); tau may differ."""
    p1, p2 = _write(tmp_path / "e1.h5"), _write(tmp_path / "e2.h5")
    a = EvolutionArray([p1, p2])
    assert len(a) == 2 * NEV and a.file_ntau == [NT, NT]


def test_w6_extra_attributes_survive_the_round_trip(tmp_path):
    p = _write(tmp_path / "f.h5", extra_attrs={"generator": "fast_data", "answer": 42})
    attrs = EvolutionArray([p]).attrs
    assert attrs["generator"] == "fast_data" and int(attrs["answer"]) == 42


def test_w7_source_group_layout(tmp_path):
    path = str(tmp_path / "g.h5")
    S = np.zeros((4, NX, NY, NZ, NT), dtype=np.float32)
    S[..., 2] = 1.0
    drops = np.arange(16, dtype=np.float64).reshape(2, 8)
    with writer.FnoH5Writer(path, _attrs(), 1, force=True, write_source=True) as w:
        w.append_event(0, _event(), 4, 0.9, S_ev=S, P_cart=np.ones((NT, 4)), droplets=drops)
    with h5py.File(path) as f:
        assert (f["source/S"][0, ..., 0] == 0).all(), "frame 0 is the IC and carries no source"
        assert f["source/offsets"][-1] == f["source/droplets"].shape[0]
        for k in ("convention", "units", "channels", "droplet_columns"):
            assert k in f["source"].attrs
        assert f.attrs["has_source"]


def test_w8_refuses_to_clobber_and_marks_completeness(tmp_path):
    p = str(tmp_path / "h.h5")
    _write(p)
    with pytest.raises(FileExistsError):
        writer.FnoH5Writer(p, _attrs(), NEV)
    with h5py.File(p) as f:
        assert bool(f.attrs["complete"]) is True

    # an interrupted run is structurally valid but explicitly marked incomplete
    q = str(tmp_path / "i.h5")
    w = writer.FnoH5Writer(q, _attrs(), 3, force=True)
    w.append_event(0, _event(), 4, 0.9)
    w.close()
    with h5py.File(q) as f:
        assert bool(f.attrs["complete"]) is False
        assert int(f.attrs["nevents_written"]) == 1
        assert f["arr"].shape[0] == 3
