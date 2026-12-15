"""fast_data.h5_compression: filter specs, mantissa rounding, and the writers that use them.

The measurements behind the defaults are in README_h5_optim.md.
"""

import os
import sys
import warnings

import numpy as np
import pytest


h5py = pytest.importorskip("h5py")

from glacierfno.data.dataset import live_tau_lengths                 # noqa: E402
from glacierfno.fast_data import h5_compression as h5c               # noqa: E402
from glacierfno.fast_data import writer                              # noqa: E402


def _readers():
    """build_source and EvolutionArray (they need pyglacier; the spec tests do not)."""
    pytest.importorskip("pyglacier.evolution_layout")
    from glacierfno.data.evolution_array import EvolutionArray
    from glacierfno.data.sources import build_source
    return build_source, EvolutionArray


needs_plugin = pytest.mark.skipif(not h5c.HAVE_HDF5PLUGIN, reason="hdf5plugin not installed")

NX = NY = 8
NZ, NT, NEV = 4, 6, 2


def _attrs():
    return writer.grid_attrs(NX, NY, NZ, 0.5, 0.5, 0.5, tau_min=0.6, dtau=0.1, choose_ntau=NT)


def _event(seed=0, ntau_fo=4):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((4, NX, NY, NZ, NT)) * 3.0).astype(np.float32)
    a[0] = np.abs(a[0]) + 0.5                # energy density > 0 while alive
    a[..., ntau_fo - 1:] = 0.0
    return a


def _write(path, **kw):
    evs = [_event(i, 4 + i) for i in range(NEV)]
    with writer.FnoH5Writer(path, _attrs(), NEV, force=True, **kw) as w:
        for i, a in enumerate(evs):
            w.append_event(i, a, 4 + i, 0.6 + (3 + i) * 0.1)
    return str(path), np.stack(evs)


# ───────────────────────────────────────────────────────────────── specs

@pytest.mark.parametrize("spec, label", [
    ("lzf", "lzf"),
    ("gzip", "gzip:4+shuffle"),
    ("gzip:7", "gzip:7+shuffle"),
    (None, "none"),
    ("none", "none"),
])
def test_builtin_specs(spec, label):
    kw, got = h5c.h5_filter_kwargs(spec)
    assert got == label
    assert kw.get("compression") in (None, "lzf", "gzip")


@needs_plugin
@pytest.mark.parametrize("spec, keep_bits, label", [
    ("blosc-zstd", None, "blosc-zstd:3+shuffle"),
    ("blosc-lz4", None, "blosc-lz4:5+shuffle"),
    # rounding flips only the LZ family to bitshuffle: zstd was measured better with
    # byte shuffle even on rounded data (README_h5_optim.md)
    ("blosc-zstd", 12, "blosc-zstd:3+shuffle"),
    ("blosc-lz4", 12, "blosc-lz4:5+bitshuffle"),
    ("blosc-lz4", 23, "blosc-lz4:5+shuffle"),                # 23 bits = no rounding
    ("blosc-lz4+shuffle", 12, "blosc-lz4:5+shuffle"),        # explicit wins
    ("blosc-zstd:7+bitshuffle", None, "blosc-zstd:7+bitshuffle"),
])
def test_blosc_specs(spec, keep_bits, label):
    kw, got = h5c.h5_filter_kwargs(spec, keep_bits)
    assert got == label
    assert kw["compression"] == 32001              # the registered Blosc filter id


@pytest.mark.parametrize("spec", ["lzf", "gzip:6", None,
                                  pytest.param("blosc-lz4", marks=needs_plugin),
                                  pytest.param("blosc-zstd:5+bitshuffle", marks=needs_plugin)])
def test_labels_are_specs(spec):
    kw, label = h5c.h5_filter_kwargs(spec, 12)
    assert h5c.h5_filter_kwargs(label, 12) == (kw, label)


@pytest.mark.parametrize("spec", ["blosc-foo", "blosc-zstd+bits", "snappy", "gzip:x"])
def test_bad_specs_raise(spec):
    with pytest.raises(ValueError):
        h5c.h5_filter_kwargs(spec)


def test_blosc_without_hdf5plugin_falls_back_to_lzf(monkeypatch):
    monkeypatch.setattr(h5c, "HAVE_HDF5PLUGIN", False)
    with pytest.warns(RuntimeWarning, match="hdf5plugin"):
        kw, label = h5c.h5_filter_kwargs("blosc-zstd")
    assert kw == {"compression": "lzf"} and label == "lzf"


# ───────────────────────────────────────────────────────────────── rounding

@pytest.mark.parametrize("keep_bits", [1, 7, 12, 16, 22])
def test_round_mantissa_error_bound_and_invariants(keep_bits):
    rng = np.random.default_rng(3)
    a = (rng.standard_normal(200_000) * np.exp(rng.uniform(-30, 30, 200_000))).astype(np.float32)
    a[:5] = [0.0, -0.0, np.nan, np.inf, -np.inf]
    r = h5c.round_mantissa(a, keep_bits)
    assert r.dtype == np.float32
    live = np.isfinite(a) & (a != 0)
    rel = np.abs(r[live] - a[live]) / np.abs(a[live])
    assert rel.max() <= 2.0 ** -(keep_bits + 1)
    assert (np.sign(r[live]) == np.sign(a[live])).all()
    assert r[0] == 0 and r[1] == 0 and np.signbit(r[1])
    assert np.isnan(r[2]) and r[3] == np.inf and r[4] == -np.inf
    # the dropped bits really are zero -- that is what lets the shuffle filters compress
    drop = 23 - keep_bits
    assert (r[live].view(np.uint32) & np.uint32((1 << drop) - 1) == 0).all()


def test_round_mantissa_ties_to_even():
    got = h5c.round_mantissa(np.array([1.25, 1.75, 1.5, 1.2], np.float32), 1)
    assert got.tolist() == [1.0, 2.0, 1.5, 1.0]


def test_round_mantissa_noop():
    a = np.random.default_rng(0).random(100).astype(np.float32)
    assert np.array_equal(h5c.round_mantissa(a, None), a)
    assert np.array_equal(h5c.round_mantissa(a, 23), a)
    with pytest.raises(ValueError):
        h5c.round_mantissa(a, 0)


# ───────────────────────────────────────────────────────────────── writer

@pytest.mark.filterwarnings("ignore:.*more than one tau frame per chunk")
@pytest.mark.parametrize("spec", [
    "lzf", "gzip", None,
    pytest.param("blosc-zstd", marks=needs_plugin),
    pytest.param("blosc-lz4", marks=needs_plugin),
])
def test_lossless_specs_round_trip_through_the_readers(tmp_path, spec):
    build_source, EvolutionArray = _readers()
    p, ref = _write(tmp_path / "a.h5", compression=spec)
    assert np.array_equal(build_source([p], lazy=False)[0], ref)
    assert np.array_equal(EvolutionArray([p])[0:NEV], ref)
    with h5py.File(p) as f:
        assert f["arr"].attrs["compression"] == h5c.h5_filter_kwargs(spec)[1]
        assert "keep_mantissa_bits" not in f["arr"].attrs


@needs_plugin
@pytest.mark.filterwarnings("ignore:.*more than one tau frame per chunk")
def test_keep_bits_is_lossy_within_bound_and_keeps_the_schema(tmp_path):
    build_source, EvolutionArray = _readers()
    p, ref = _write(tmp_path / "k.h5", compression="blosc-zstd", keep_bits=12)
    got = build_source([p], lazy=False)[0]
    live = ref != 0
    assert (got[~live] == 0).all(), "exact zeros after freeze-out are load-bearing"
    assert (np.abs(got[live] - ref[live]) / np.abs(ref[live])).max() <= 2.0 ** -13
    assert list(live_tau_lengths(EvolutionArray([p]))) == [3, 4]
    with h5py.File(p) as f:
        assert int(f["arr"].attrs["keep_mantissa_bits"]) == 12
        assert f["arr"].attrs["max_rel_error"] == pytest.approx(2.0 ** -13)


@needs_plugin
def test_resume_keeps_the_files_keep_bits(tmp_path):
    p = str(tmp_path / "r.h5")
    w = writer.FnoH5Writer(p, _attrs(), NEV, force=True, keep_bits=10)
    w.append_event(0, _event(0), 4, 0.9)
    w.close()
    w = writer.FnoH5Writer(p, _attrs(), NEV, resume=True, keep_bits=None)
    assert w.keep_bits == 10
    w.append_event(1, _event(1, 5), 5, 1.0)
    w.close()
    ev1 = _event(1, 5)
    with h5py.File(p) as f:
        assert np.array_equal(f["arr"][1], h5c.round_mantissa(ev1, 10))


def test_config_validates_keep_bits():
    from glacierfno.fast_data.config import ConfigError, DEFAULTS, validate_config
    import copy
    cfg = copy.deepcopy(DEFAULTS)
    assert cfg["output"]["compression"] == h5c.DEFAULT
    for bad in (0, 24, 12.0, True, "12"):
        cfg["output"]["keep_bits"] = bad
        with pytest.raises(ConfigError, match="keep_bits"):
            validate_config(cfg)


@needs_plugin
def test_downsample_writes_the_requested_filter(tmp_path):
    from glacierfno.downsample import write_downsampled_h5
    src, _ = _write(tmp_path / "src.h5", compression="lzf")
    dst = str(tmp_path / "dst.h5")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_downsampled_h5(src, dst, spatial_factors=2, compression="blosc-lz4",
                             keep_bits=12, force=True)
    with h5py.File(dst) as f:
        assert f["arr"].attrs["compression"] == "blosc-lz4:5+bitshuffle"
        assert int(f["arr"].attrs["keep_mantissa_bits"]) == 12
        assert f["arr"].shape[2:5] == (NX // 2, NY // 2, NZ // 2)
        np.testing.assert_array_equal(f["ntau_freezeout"][:], [4, 5])     # tau_stride 1
    build_source, _ = _readers()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back, grid = build_source([dst], lazy=False)
    assert back.shape == (NEV, 4, NX // 2, NY // 2, NZ // 2, NT)
    assert grid["dx"] == pytest.approx(1.0)                              # 0.5 x factor 2
