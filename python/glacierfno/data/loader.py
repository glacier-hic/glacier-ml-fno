"""DataLoader construction shared by the torch and MLX backends.

A single :func:`build_dataloaders` replaces the per-backend, eager-vs-lazy
loader block in ``train_generic/train_h5.py`` (and the ROOT / GCS variants).
Also provides the locality :class:`BlockBatchSampler` (§10) and the
fork-safe :func:`worker_init_fn` (§9).  See ``DATA_PIPELINE_PLAN.md`` §10–§11.
"""

import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from ..downsample import (parse_downsample_cfg, downsampled_grid_params, effective_grid_params,
                        DownsampledArrayView)
from ..norm_utils import build_normalizer

from .dataset import FluidDataset, WindowIndexDataset, live_tau_lengths
from .collate import make_collate, resolve_windowing

# Normalizer names that need a data-driven ref fitted on the train split.
_DATA_DRIVEN = ('etau75_eta_3d', 'etau75_eta_shape_3d')


# ---------------------------------------------------------------------------
# fork-safety worker init (DATA_PIPELINE_PLAN.md §9)
# ---------------------------------------------------------------------------
def safe_num_workers(num_workers, *, remote_stream, platform=None):
    """``(num_workers, note)``: the workers this machine can run for the source.

    On macOS a forked DataLoader worker crashes (SIGSEGV in Network.framework) once it
    uses the network after the main process has (the fingerprint reads over HTTP do), so
    a streamed remote source (``remote_mode: stream``) runs without workers there.
    'spawn'/'forkserver' are no way out: their children re-run the training script, which
    has no ``__main__`` guard. ``remote_mode: download`` reads local copies and keeps
    the workers. ``note`` is None when nothing changes."""
    platform = sys.platform if platform is None else platform
    n = int(num_workers or 0)
    if n > 0 and remote_stream and platform == 'darwin':
        return 0, (f'num_workers 0 (config: {n}): on macOS forked DataLoader workers crash '
                   f'in the network stack with remote_mode: stream; use remote_mode: '
                   f'download for parallel workers')
    return n, None


def auto_pin_memory(backend):
    """pin_memory for this machine: only with a discrete CUDA GPU."""
    if backend != 'torch' or not torch.cuda.is_available():
        return False
    try:
        return not torch.cuda.get_device_properties(0).is_integrated
    except Exception:
        return True


def worker_init_fn(_worker_id):
    """Drop any lazy file handles a forked DataLoader worker inherited.

    h5py handles must not be shared across ``fork()``.  The lazy
    sources already key their handle cache by pid (so a worker reopens its own
    handles transparently); this hook is the belt-and-suspenders measure that
    clears any inherited cache before the first read.  Safe with eager ndarray
    sources (no ``reset_handles``) and never called when ``num_workers == 0``.
    """
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    src = getattr(info.dataset, 'source', None)
    # unwrap DownsampledArrayView -> base, resetting both levels if present
    for obj in (src, getattr(src, '_base', None)):
        if obj is not None and hasattr(obj, 'reset_handles'):
            obj.reset_handles()


# ---------------------------------------------------------------------------
# locality sampler (DATA_PIPELINE_PLAN.md §10)
# ---------------------------------------------------------------------------
class BlockBatchSampler(Sampler):
    """Shuffle contiguous blocks, then emit contiguous batch-size ranges.

    Each yielded batch maps to a contiguous run of rows (one ``EvolutionArray`` slice)
    instead of scattered single-event reads, trading
    looser shuffling for sequential I/O.

    Partitions ``[0, n)`` into contiguous blocks of ``block`` events, shuffles
    the block order (when ``shuffle``), and within each block yields contiguous
    slices of ``batch_size``.  Every index is yielded exactly once per epoch
    (unless ``drop_last`` drops a block's final partial batch).

    ``block=None`` falls back to standard (shuffled) single-index batching.
    """

    def __init__(self, n, batch_size, block=None, shuffle=True, drop_last=False,
                 generator=None):
        self.n = int(n)
        self.batch_size = int(batch_size)
        self.block = None if block is None else int(block)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.generator = generator
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.block is not None and self.block <= 0:
            raise ValueError("block must be positive or None")

    def _block_starts(self):
        block = self.block if self.block is not None else self.n
        block = max(block, 1)
        starts = list(range(0, self.n, block))
        if self.shuffle:
            if self.generator is not None:
                perm = torch.randperm(len(starts), generator=self.generator).tolist()
            else:
                perm = np.random.permutation(len(starts)).tolist()
            starts = [starts[i] for i in perm]
        return starts, block

    def __iter__(self):
        starts, block = self._block_starts()
        bs = self.batch_size
        for s in starts:
            end = min(s + block, self.n)
            for b in range(s, end, bs):
                batch = list(range(b, min(b + bs, end)))
                if self.drop_last and len(batch) < bs:
                    continue
                yield batch

    def __len__(self):
        block = self.block if self.block is not None else self.n
        block = max(block, 1)
        bs = self.batch_size
        total = 0
        for s in range(0, self.n, block):
            blen = min(s + block, self.n) - s
            total += blen // bs if self.drop_last else -(-blen // bs)
        return total


# ---------------------------------------------------------------------------
# build_dataloaders (DATA_PIPELINE_PLAN.md §11)
# ---------------------------------------------------------------------------
def build_dataloaders(source, *, n_total, train_ratio, xyslice, etaslice, tauslice,
                      norm_cfg, grid_params, backend, batch_size, test_batch_sizes,
                      num_workers=0, prefetch_factor=2, downsample_cfg=None,
                      locality_block=None, norm_chunk_size=64, normalizer=None,
                      windowing=None, collate_seed=0, n_train=None, pin_memory=None):
    """Build (train_loader, test_loaders, normalizer) for any backend/source.

    Used by both torch and MLX: workers do the I/O and the collate returns
    numpy for MLX (the MLX trainer converts to ``mx.array``), so MLX gets the
    same parallel prefetch as torch.

    Parameters mirror the YAML training config; see ``DATA_PIPELINE_PLAN.md``
    §11–§12.  ``downsample_cfg`` (a YAML ``downsample`` mapping) is auto-applied
    here and the coarse grid is auto-derived — removing the manual
    "recompute coarse grid params" trap.

    ``normalizer`` — pass an already-built (and, for data-driven variants,
    already-fitted) Normalizer to use it verbatim instead of building one from
    ``norm_cfg``.  Used by the resume path to reuse the checkpoint's
    ``normalizer.npz`` rather than refitting on the train split.  ``None``
    (default) builds + fits from ``norm_cfg`` as before.

    ``windowing`` — a ``{mode, window, start, loss_positions, per_sample_start}``
    mapping
    (PLAN_iterative_rollout.md §8 B', Tier 1).  ``None`` (default) is
    ``mode: trajectory``, which reproduces the previous behaviour exactly.  The
    resolved parameters are available afterwards as
    ``train_loader.collate_fn.win`` — the return signature is unchanged.  The
    grid handed to the collate is the *effective* (post-downsample) one, so a
    sampled start is labelled on the grid the model actually sees.

    ``per_sample_start: true`` (Tier 2) wraps the **train** dataset in a
    :class:`WindowIndexDataset`, making ``(event, start)`` the index space so an
    epoch covers every pair rather than one start per batch, and defaults
    ``locality_block`` to ``n_starts`` so the dataset's event cache hits.  The
    val loaders are left on whole events.

    **Call ``data.collate.validate_windowing(windowing, model_type)`` first.**
    This function does not know the model type, and an autoregressive window
    under a tau-mixing model leaks silently (§7c).

    ``pin_memory`` — ``None`` (default): on only for a discrete CUDA GPU. On an
    integrated one (the GB10's unified memory) and on MPS a pinned batch is a second
    copy in the same memory the GPU uses.

    ``n_train`` — the train/val cut; ``None`` (default) is
    ``int(n_total * train_ratio)``.  The workflow scripts pass
    ``data.split.train_split(...)``, which keeps a shared background on one side.
    """
    # 1) optional downsample wrap; the grid of what the model sees: coarsened, then cropped
    #    by the slices (origins moved to the first cell kept), for the normalizer's tau and
    #    the collate's window tau labels
    grid_params = effective_grid_params(grid_params, source.shape, downsample_cfg=downsample_cfg,
                                        xyslice=xyslice, etaslice=etaslice, tauslice=tauslice)
    dkw = parse_downsample_cfg(downsample_cfg)
    if dkw:
        source      = DownsampledArrayView(source, **dkw)

    # 2) split (index remap; no array copies)
    if n_train is None:
        n_train = int(n_total * train_ratio)
    n_train = int(n_train)

    # 3) normalizer (+ chunked fit on the train range for data-driven variants).
    #    A caller-supplied normalizer (e.g. loaded from a checkpoint) is used
    #    as-is — no rebuild, no refit.
    if normalizer is None:
        normalizer = build_normalizer(norm_cfg, grid_params)
        if normalizer.name in _DATA_DRIVEN:
            normalizer.fit_lazy(source, n_train, xyslice, etaslice, tauslice,
                                chunk_size=norm_chunk_size)
        if getattr(normalizer, 'event_scale', None):
            # s_ref of normalization.event_scale: the tau_0 frames of the training events
            lr = normalizer.fit_event_scale(source, n_train, xyslice, etaslice, tauslice,
                                            chunk_size=norm_chunk_size)
            print(f'[norm] event_scale: s_ref = {np.exp(lr):.6g} (mean log s over '
                  f'{n_train} training events)')

    # 4) datasets (raw reads) + collate
    train_ds = FluidDataset(source, np.arange(n_train),          xyslice, etaslice, tauslice)
    val_ds   = FluidDataset(source, np.arange(n_train, n_total), xyslice, etaslice, tauslice)
    probe = train_ds[0]                # read once, before any Tier-2 wrapping
    T = probe.shape[-1]                # full tau length of an event
    res = probe.shape[1]               # nx after xyslice (test_loaders key)
    del probe
    collate = make_collate(normalizer, T, backend, windowing=windowing,
                           grid_params=grid_params, seed=collate_seed)

    # 4b) Tier 2 — per-sample window starts (PLAN_iterative_rollout.md §8 B').
    # The index space becomes (event, start), so one epoch visits every pair
    # instead of one start per batch.  Only the TRAIN loader is wrapped: the val
    # loaders keep whole events, so validation stays comparable to a Tier-1 run.
    win = resolve_windowing(windowing, T)
    if win['per_sample_start']:
        starts = None
        if win['skip_freezeout']:
            # Events do not share a lifetime; a uniform index space would offer
            # windows whose target is freeze-out padding — structural zero, which
            # a relative loss divides by.  Measured 22% of pairs on the smoke
            # grid.  One pass over the split, same order as fit_lazy.
            starts = live_tau_lengths(train_ds) - win['window']
        train_ds = WindowIndexDataset(train_ds, win['n_starts'],
                                      starts_per_event=starts)
        if starts is not None and train_ds.trimmed > 0:
            print(f'[windowing] freeze-out trim (train): {len(train_ds)} of '
                  f'{len(train_ds.base) * win["n_starts"]} (event, start) pairs kept '
                  f'({train_ds.trimmed:.0%} dropped as padding)')
        # Validation gets the same index space, iterated in order (shuffle=False).
        # That makes the val loss DETERMINISTIC and padding-free: under Tier 1 it
        # is drawn from one random start per batch, so it moves epoch to epoch for
        # reasons that have nothing to do with the model, and a start landing past
        # freeze-out scores against a structural zero.
        val_starts = (live_tau_lengths(val_ds) - win['window']
                      if win['skip_freezeout'] else None)
        val_ds = WindowIndexDataset(val_ds, win['n_starts'],
                                    starts_per_event=val_starts)
        print(f'[windowing] validation: {len(val_ds)} (event, start) pairs, '
              f'deterministic order')
        if locality_block is None:
            # Event-major blocking so the dataset's size-1 cache hits: without it
            # an epoch decompresses every event up to n_starts times.  A batch is
            # then drawn from one event's block, which varies tau (the point of
            # Tier 2) but fixes the event -- the recorded trade.
            locality_block = int(max(train_ds.starts_per_event.max(), 1))

    # 5) loaders — one torch DataLoader for BOTH backends (numpy collate for MLX)
    nw = num_workers
    pin = auto_pin_memory(backend) if pin_memory is None else bool(pin_memory)
    ev_bytes = int(np.prod(train_ds.base.shape_out if hasattr(train_ds, 'base')
                           else train_ds.shape_out)) * 4
    in_flight = (nw * (prefetch_factor or 1) if nw > 0 else 0) + 2
    print(f'[loader] one batch of {batch_size}: {batch_size * ev_bytes / 2**30:.2f} GiB; '
          f'up to ~{in_flight * batch_size * ev_bytes / 2**30:.1f} GiB of batches in host '
          f'memory ({nw} workers x prefetch {prefetch_factor if nw > 0 else 0} + 2); '
          f'pin_memory={pin}')
    collate.expand_input = not pin      # a pinned loader cannot pin a stride-0 view
    common = dict(collate_fn=collate, num_workers=nw,
                  pin_memory=pin,
                  persistent_workers=(nw > 0),
                  prefetch_factor=(prefetch_factor if nw > 0 else None),
                  worker_init_fn=worker_init_fn)

    if locality_block:
        train_loader = DataLoader(
            train_ds,
            batch_sampler=BlockBatchSampler(len(train_ds), batch_size,
                                            block=locality_block, shuffle=True),
            **common)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **common)

    test_loaders = {res: DataLoader(val_ds, batch_size=tb, shuffle=False, **common)
                    for tb in test_batch_sizes}
    return train_loader, test_loaders, normalizer
