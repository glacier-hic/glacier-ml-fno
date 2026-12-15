"""build_source (EvolutionArray) gives the same training batches as the retired legacy
reader (MultiH5Array via read_3d_data_hdf5, kept as the oracle in tests/_reference_reader.py):
both through build_dataloaders, with a data-driven normaliser, in trajectory mode and with
windows, with and without worker processes."""

import glob
import os
import sys
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyglacier.evolution_layout")

from glacierfno.data import build_dataloaders, build_source           # noqa: E402
from glacierfno.data.dataset import live_tau_lengths                  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _reference_reader import read_3d_data_hdf5                       # noqa: E402

_GRID_KEYS = ('tau_min', 'dtau', 'eta_min', 'deta', 'x_min', 'dx', 'y_min', 'dy')

_DAU = os.path.join(os.path.dirname(__file__), "..", "data", "dAu_25ev_mb.h5")
_PROD = sorted(glob.glob(os.path.expanduser("~/prod/glacierfno_test/AuAu_0_10_hydro/*.h5")))


def _source(paths, reader, n):
    """(source, grid): 'pyglacier' = build_source, the package's path; 'reference' = the
    legacy reader as build_source used it (its MultiH5Array and the first file's attrs)."""
    if reader == "reference":
        dat = read_3d_data_hdf5(paths if len(paths) > 1 else paths[0], nevents=n, lazy=True)
        return dat["arr"], {k: dat[k] for k in _GRID_KEYS if k in dat}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # dAu: whole-event chunks
        return build_source(paths, nevents=n, reader=reader)


def _loaders(paths, reader, windowing=None, workers=0, n=10):
    src, grid = _source(paths, reader, n)
    tr, te, norm = build_dataloaders(
        src, n_total=len(src), train_ratio=0.7, xyslice=slice(4, -4), etaslice=slice(2, -2),
        tauslice=slice(None, 30), norm_cfg={"name": "etau75_eta_3d"}, grid_params=grid,
        backend="torch", batch_size=3, test_batch_sizes=[2], num_workers=workers,
        windowing=windowing, collate_seed=5)
    return tr, te, norm, src


def _batches(loader):
    torch.manual_seed(0)
    np.random.seed(0)                       # BlockBatchSampler (Tier 2) shuffles with numpy
    return [{k: v.contiguous().numpy().copy() if hasattr(v, "numpy") else v
             for k, v in b.items()} for b in loader]


def _compare(paths, windowing=None, workers=0):
    a = _loaders(paths, "reference", windowing, workers)
    b = _loaders(paths, "pyglacier", windowing, workers)
    np.testing.assert_allclose(a[2].ref, b[2].ref, rtol=1e-6)
    for la, lb in ((a[0], b[0]), (list(a[1].values())[0], list(b[1].values())[0])):
        ba, bb = _batches(la), _batches(lb)
        assert len(ba) == len(bb) and ba
        for x, y in zip(ba, bb):
            assert x.keys() == y.keys()
            for k in x:
                np.testing.assert_allclose(x[k], y[k], rtol=2e-6, atol=1e-7, err_msg=k)
    return a, b


@pytest.mark.skipif(not os.path.exists(_DAU), reason="dAu sample file not present")
@pytest.mark.parametrize("windowing", [None, {"mode": "window", "window": 4},
                                       {"mode": "window", "window": 4, "per_sample_start": True}])
def test_same_batches_on_the_dau_file(windowing):
    _compare([_DAU], windowing)


@pytest.mark.skipif(len(_PROD) < 2, reason="the glacierfno_test production is not here")
def test_same_batches_on_glacier_files_with_workers():
    a, b = _compare(_PROD[:2], workers=2)
    ds_a, ds_b = a[0].dataset, b[0].dataset
    np.testing.assert_array_equal(live_tau_lengths(ds_a), live_tau_lengths(ds_b))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs CUDA")
@pytest.mark.skipif(not os.path.exists(_DAU), reason="dAu sample file not present")
def test_pinned_loader_as_on_a_discrete_gpu():
    """pin_memory cannot pin the stride-0 trajectory input: a pinned loader gets it dense,
    pinned, and the same batches as an unpinned one (which keeps the view)."""
    def run(pin):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            src, grid = build_source([_DAU], nevents=8, reader="pyglacier")
        tr, _, _ = build_dataloaders(
            src, n_total=len(src), train_ratio=0.75, xyslice=slice(None), etaslice=slice(None),
            tauslice=slice(None), norm_cfg={"name": "etau75_3d"}, grid_params=grid,
            backend="torch", batch_size=3, test_batch_sizes=[2], num_workers=2, pin_memory=pin)
        torch.manual_seed(0)
        out = []
        for b in tr:
            assert b["x"].is_pinned() == pin and (b["x"].stride()[-1] == 0) == (not pin)
            out.append({k: v.contiguous().numpy().copy() for k, v in b.items()})
        return out
    for a, b in zip(run(False), run(True)):
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])


def test_safe_num_workers_drops_workers_only_for_a_macos_stream():
    from glacierfno.data.loader import safe_num_workers
    assert safe_num_workers(2, remote_stream=True, platform="darwin")[0] == 0
    assert safe_num_workers(2, remote_stream=True, platform="darwin")[1]
    assert safe_num_workers(2, remote_stream=False, platform="darwin") == (2, None)
    assert safe_num_workers(2, remote_stream=True, platform="linux") == (2, None)
    assert safe_num_workers(None, remote_stream=True, platform="darwin") == (0, None)
