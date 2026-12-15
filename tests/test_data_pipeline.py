#!/usr/bin/env python
"""Tests for the unified data pipeline (glacierfno/data/) — DATA_PIPELINE_PLAN.md §15.

Covers:
  * BlockBatchSampler — every index exactly once per epoch (§10)
  * build_dataloaders batches == a per-event reference (§8, §15): the batched
    collate normalises exactly as normalising each event on its own would; the
    reference reads the events with the retired legacy reader (MultiH5Array,
    tests/_reference_reader.py), the pipeline with EvolutionArray
  * fork-safety: num_workers=4 batches == num_workers=0 (§9, §15)
  * downsample auto-bind: coarse grid wired without manual recompute (§11)

Data-backed tests are skipped automatically when the sample .h5 files
are not present (CI without the large data artifacts).
"""

import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))


_DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
_H5  = os.path.join(_DATA_DIR, 'dAu_25ev_mb.h5')
_H5b = os.path.join(_DATA_DIR, 'dAu_25ev_mb_2.h5')

_GRID = {'tau_min': 0.58, 'dtau': 0.1, 'eta_min': -5.0, 'deta': 0.3125}
_XY, _ETA, _TAU = slice(None, -1), slice(None), slice(None, -1)


# ---------------------------------------------------------------------------
# §10  locality sampler — no data needed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('block', [None, 1, 7, 10, 256])
@pytest.mark.parametrize('n,bs', [(53, 4), (40, 8), (1, 4)])
def test_block_sampler_covers_every_index_once(block, n, bs):
    from glacierfno.data import BlockBatchSampler
    s = BlockBatchSampler(n, batch_size=bs, block=block, shuffle=True)
    flat = [i for batch in s for i in batch]
    assert sorted(flat) == list(range(n))
    assert len(list(s)) == len(s)          # __len__ matches actual batch count


def test_block_sampler_drop_last():
    from glacierfno.data import BlockBatchSampler
    s = BlockBatchSampler(10, batch_size=4, block=10, shuffle=False, drop_last=True)
    batches = list(s)
    assert all(len(b) == 4 for b in batches)
    assert len(batches) == len(s) == 2     # 10 // 4, last partial dropped


# ---------------------------------------------------------------------------
# §8/§15  loader batches vs a per-event reference
# ---------------------------------------------------------------------------
def _reference_batches(norm_cfg, n_total=20, batch_size=4):
    """One event at a time, with no DataLoader: slice, normalise the event alone,
    x = its first tau repeated T-1 times, y = taus 1..T-1 (trajectory mode).
    Read with the legacy reader, the oracle."""
    from _reference_reader import MultiH5Array
    from glacierfno.norm_utils import build_normalizer

    src = MultiH5Array([_H5], global_start=0, global_stop=n_total)
    n_train = int(n_total * 0.8)
    norm = build_normalizer(norm_cfg, _GRID)
    if norm.name in ('etau75_eta_3d', 'etau75_eta_shape_3d'):
        norm.fit_lazy(src, n_train, _XY, _ETA, _TAU, chunk_size=8)
    xs, ys = [], []
    for i in range(n_train):
        ev = src[i][:, _XY, _XY, _ETA, _TAU]
        if norm.name != 'none':
            ev = norm.transform(ev[None])[0]
        T = ev.shape[-1]
        xs.append(np.repeat(ev[..., :1], T - 1, axis=-1))
        ys.append(ev[..., 1:T])
    batches = [(np.stack(xs[k:k + batch_size]), np.stack(ys[k:k + batch_size]))
               for k in range(0, n_train, batch_size)]
    return batches, norm


def _evolution_array(paths, n_total):
    """The pipeline's reader over the first n_total rows (the dAu files store whole events
    per chunk: the read-speed warning is not under test here)."""
    from glacierfno.data.evolution_array import EvolutionArray
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return EvolutionArray(paths, 0, n_total)


def _new_batches(norm_cfg, n_total=20):
    from glacierfno.norm_utils import build_normalizer
    from glacierfno.data import FluidDataset, make_collate
    from torch.utils.data import DataLoader

    src = _evolution_array([_H5], n_total)
    n_train = int(n_total * 0.8)
    norm = build_normalizer(norm_cfg, _GRID)
    if norm.name in ('etau75_eta_3d', 'etau75_eta_shape_3d'):
        norm.fit_lazy(src, n_train, _XY, _ETA, _TAU, chunk_size=8)
    ds = FluidDataset(src, np.arange(n_train), _XY, _ETA, _TAU)
    T = ds[0].shape[-1]
    dl = DataLoader(ds, batch_size=4, shuffle=False,
                    collate_fn=make_collate(norm, T, 'torch'))
    return [(b['x'].numpy(), b['y'].numpy()) for b in dl], norm


@pytest.mark.skipif(not os.path.exists(_H5), reason='sample .h5 not present')
@pytest.mark.parametrize('name', ['none', 'etau75_3d', 'etau75_eta_3d', 'etau75_eta_shape_3d'])
def test_loader_matches_per_event_reference(name):
    legacy, lnorm = _reference_batches({'name': name})
    new, nnorm = _new_batches({'name': name})
    assert len(legacy) == len(new) and len(new) > 0
    for (lx, ly), (nx_, ny_) in zip(legacy, new):
        assert lx.shape == nx_.shape
        np.testing.assert_allclose(lx, nx_, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ly, ny_, rtol=1e-6, atol=1e-6)
    if lnorm.ref is not None:
        np.testing.assert_allclose(lnorm.ref, nnorm.ref, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# §9/§15  fork-safety: multi-worker batches identical to single-process
# ---------------------------------------------------------------------------
def _val_batches(num_workers, paths, n_total=30):
    from glacierfno.data import build_dataloaders
    src = _evolution_array(paths, n_total)
    tr, te, norm = build_dataloaders(
        src, n_total=n_total, train_ratio=0.5,
        xyslice=_XY, etaslice=_ETA, tauslice=_TAU,
        norm_cfg={'name': 'etau75_eta_3d'}, grid_params=_GRID,
        backend='torch', batch_size=4, test_batch_sizes=[5],
        num_workers=num_workers, norm_chunk_size=8)
    res = next(iter(te))
    return [(b['x'].numpy(), b['y'].numpy()) for b in te[res]]


@pytest.mark.skipif(not (os.path.exists(_H5) and os.path.exists(_H5b)),
                    reason='both sample .h5 files required for multi-file fork test')
def test_fork_safety_multiworker_matches_single():
    paths = [_H5, _H5b]
    b0 = _val_batches(0, paths)
    b4 = _val_batches(4, paths)
    assert len(b0) == len(b4) and len(b0) > 0
    for (x0, y0), (x4, y4) in zip(b0, b4):
        np.testing.assert_array_equal(x0, x4)
        np.testing.assert_array_equal(y0, y4)


# ---------------------------------------------------------------------------
# §11  downsample auto-bind (coarse grid wired without manual recompute)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(_H5), reason='sample .h5 not present')
def test_downsample_autobind_shapes_and_grid():
    from glacierfno.downsample import downsampled_grid_params, parse_downsample_cfg
    from glacierfno.data import build_dataloaders

    n_total = 16
    src = _evolution_array([_H5], n_total)
    dcfg = {'spatial_factor': 2, 'tau_stride': 2}
    tr, te, norm = build_dataloaders(
        src, n_total=n_total, train_ratio=0.75,
        xyslice=_XY, etaslice=_ETA, tauslice=_TAU,
        norm_cfg={'name': 'etau75_eta_3d'}, grid_params=_GRID,
        backend='torch', batch_size=2, test_batch_sizes=[2],
        num_workers=0, downsample_cfg=dcfg, norm_chunk_size=4)

    # normalizer must have been built on the *coarse* grid (auto-bound)
    coarse = downsampled_grid_params(_GRID, **parse_downsample_cfg(dcfg))
    assert norm.dtau == pytest.approx(coarse['dtau'])
    assert norm.deta == pytest.approx(coarse['deta'])
    # a batch is produced and is finite
    b = next(iter(tr))
    assert b['x'].ndim == 6 and np.isfinite(b['x'].numpy()).all()
