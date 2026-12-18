"""Unified ``FluidDataset`` — one class for every backend and source.

Replaced the four near-duplicate ``Dataset`` classes of the former ``fluid_datasets.py``.
**Returns raw, unnormalised numpy events** — normalisation, the
first-tau-repeat windowing and tensor conversion all move into the batched
``collate_fn`` (see ``collate.make_collate`` and ``DATA_PIPELINE_PLAN.md`` §7).

Keeps the proven index-remap + per-event slicing of the old
``_FluidDatasetH5Base`` so train/val splits and axis trimming need no extra
array copies.
"""

import numpy as np

try:                       # a torch Dataset when PyTorch is there; the inference path
    from torch.utils.data import Dataset   # (FnoPredictor's MLX backend) runs without it
except ImportError:
    class Dataset:
        """Stand-in base class without PyTorch (map-style: __len__, __getitem__)."""


class BatchRows(list):
    """What ``FluidDataset.__getitems__`` returns: a list of the batch's rows -- so any
    collate (torch's default one too) can stack them -- that are views into one array,
    ``self.whole`` ``(B, ...)``, which glacierfno's collate takes as it is."""

    def __init__(self, whole):
        super().__init__(whole[i] for i in range(len(whole)))
        self.whole = whole


def _shared_buffer(shape):
    """In a DataLoader worker: a float32 torch tensor in shared memory to read a batch into.
    The worker hands tensors to the main process through shared memory and copies any
    that are not there yet (``share_memory_``), which held each batch twice; read into
    one that is, the hand-over copies nothing. None outside a worker (no hand-over)."""
    try:
        import torch
    except ImportError:          # no PyTorch, no DataLoader workers
        return None
    if torch.utils.data.get_worker_info() is None:
        return None
    return torch.empty(shape, dtype=torch.float32).share_memory_()


class FluidDataset(Dataset):
    """Index/slice view over an ArraySource that returns raw numpy events.

    Layout of each event: ``(nFeatures, nx, ny, neta, ntau)``.

    Parameters
    ----------
    source   : ArraySource
        Any object satisfying the ArraySource protocol (ndarray, EvolutionArray,
        DownsampledArrayView, ...).
    indices  : array-like | None
        Global event indices to expose.  None = all events.  Pass
        ``np.arange(n_train)`` / ``np.arange(n_train, n_total)`` to express
        train/val splits without copying the source.
    xyslice  : slice | None
        Applied to both the nx and ny axes of each event.  None = no trim.
    etaslice : slice | None
        Applied to the neta axis.  None = no trim.
    tauslice : slice | None
        Applied to the ntau axis.  None = no trim.
    """

    def __init__(self, source, indices=None, xyslice=None, etaslice=None, tauslice=None):
        self.source  = source
        self.indices = None if indices is None else np.asarray(indices, dtype=np.intp)
        self.xy   = xyslice  if xyslice  is not None else slice(None)
        self.eta  = etaslice if etaslice is not None else slice(None)
        self.tau  = tauslice if tauslice is not None else slice(None)
        self.n    = len(self.indices) if self.indices is not None else len(source)

    def __len__(self):
        return self.n

    @property
    def shape_out(self):
        """The shape of one event as returned: ``(F, nx, ny, neta, ntau)`` after the slices."""
        f, nx, ny, ne, nt = tuple(self.source.shape[1:])
        n = lambda s, length: len(range(*s.indices(length)))      # noqa: E731
        return (f, n(self.xy, nx), n(self.xy, ny), n(self.eta, ne), n(self.tau, nt))

    def _row(self, idx):
        return int(self.indices[idx]) if self.indices is not None else int(idx)

    def __getitem__(self, idx):
        gi = self._row(idx)
        if hasattr(self.source, 'read'):                       # an EvolutionArray: the
            return self.source.read(gi, tau=self.tau, xy=self.xy, eta=self.eta,
                                    live_only=True)            # slices are the read
        ev = self.source[gi]                                   # (F, nx, ny, neta, ntau)
        return ev[:, self.xy, self.xy, self.eta, self.tau]     # raw, unnormalised, unwindowed

    def __getitems__(self, idxs):
        """A whole batch for the DataLoader's batched fetch: with an EvolutionArray one
        ``(B, F, nx, ny, neta, ntau)`` array, each row read straight into its slot (no
        list of events, no ``np.stack``); otherwise the list of events."""
        if hasattr(self.source, 'read_batch'):
            rows = [self._row(i) for i in idxs]
            sel = dict(tau=self.tau, xy=self.xy, eta=self.eta, live_only=True)
            buf = _shared_buffer((len(rows),) + self.shape_out)
            if buf is None:
                return BatchRows(self.source.read_batch(rows, **sel))
            self.source.read_batch(rows, out=buf.numpy(), **sel)
            return BatchRows(buf)
        return [self[i] for i in idxs]


class WindowIndexDataset(Dataset):
    """Per-sample window starts — Tier 2 of ``PLAN_iterative_rollout.md`` §8 B'.

    Tier 1 draws **one** window start per *batch*, in the collate.  That is
    enough for a first experiment but samples the ``(event, tau)`` space
    ``n_starts`` times more slowly than the data allows — with ``pair`` at
    ``T = 38`` an epoch covers ``n_events`` pairs out of ``n_events x 37`` — and
    every sample in a batch shares a tau, which is the ``a2`` correlation hazard
    of §5a/§5b.

    This dataset makes ``(event, start)`` the index space instead:
    ``__len__ = n_events * n_starts``, so one epoch visits every pair exactly
    once and a batch mixes tau values.  ``__getitem__`` returns the tuple
    ``(event, s)``; the collate unzips it, stacks and normalises the **whole**
    trajectories as before, and only then gathers each sample's own window.  The
    per-batch cost is unchanged: B whole events read, B whole trajectories
    normalised.

    Layout and caching
    ------------------
    The index space is **event-major** (``i = event * n_starts + s``), so
    consecutive indices share an event and a size-1 cache of the last event read
    serves them all.  Without it each epoch would decompress every event up to
    ``n_starts`` times.  Combine with ``BlockBatchSampler(block=n_starts)`` —
    which ``build_dataloaders`` sets up by default for this tier — so a batch is
    drawn from within one event's block and the cache hits.

    The trade that follows, recorded rather than hidden: an event-blocked batch
    varies tau (what Tier 2 is for) but holds the event fixed, so samples within
    a batch are correlated through their shared initial condition.  A full
    shuffle would fix that but needs a cache holding ~B normalised events
    (~82 MB each at the production grid, times B, times ``num_workers``).  Start
    event-blocked; revisit only if the event correlation shows up as a problem.

    Parameters
    ----------
    base : FluidDataset
        The underlying raw-event dataset; its slicing is applied as usual.
    n_starts : int
        Legal window starts per event, ``T - W``.  A start ``s`` yields input
        slices ``s .. s+W-1`` and target ``s+W``, so ``s`` runs
        ``0 .. n_starts-1``.
    starts_per_event : array-like | None
        Per-event override, for **freeze-out trimming**.  Events do not share a
        lifetime — the HDF5 carries a per-event ``ntau_freezeout`` and every event
        is zero-padded out to a common tau axis — so a uniform ``n_starts`` offers
        windows whose target is structural zero.  Measured on the smoke grid: 22%
        of ``(event, start)`` pairs, which a relative loss divides by, and which
        Tier 1 mostly missed only by drawing few starts.  Pass
        :func:`live_tau_lengths` minus ``W`` to exclude them.  ``None`` uses a
        uniform ``n_starts`` for every event.
    cache : bool
        Keep the last event read (default True).  Set False only to measure the
        cache's effect; it makes an event-major epoch re-read every event.
    """

    def __init__(self, base, n_starts, starts_per_event=None, cache=True):
        self.base = base
        self.n_starts = int(n_starts)
        if self.n_starts < 1:
            raise ValueError(f'n_starts must be >= 1, got {n_starts}')
        self.use_cache = bool(cache)
        self._cached_event = None          # (event_index, array)
        self.hits = 0
        self.misses = 0

        if starts_per_event is None:
            self.starts_per_event = np.full(len(base), self.n_starts, dtype=np.intp)
        else:
            sp = np.asarray(starts_per_event, dtype=np.intp)
            if sp.shape != (len(base),):
                raise ValueError(f'starts_per_event must have one entry per event '
                                 f'({len(base)}), got shape {sp.shape}')
            self.starts_per_event = np.clip(sp, 0, self.n_starts)
        if self.starts_per_event.sum() < 1:
            raise ValueError('no event offers a single usable window start — every '
                             'event is shorter than the window.')
        # Ragged event-major index: offsets[e] is where event e's starts begin.
        self.offsets = np.concatenate([[0], np.cumsum(self.starts_per_event)])

    @property
    def trimmed(self):
        """Fraction of a uniform index space dropped as freeze-out padding."""
        full = len(self.base) * self.n_starts
        return 1.0 - len(self) / full if full else 0.0

    def __len__(self):
        return int(self.offsets[-1])

    def _event(self, ev_i):
        if self.use_cache and self._cached_event is not None \
                and self._cached_event[0] == ev_i:
            self.hits += 1
            return self._cached_event[1]
        self.misses += 1
        ev = self.base[ev_i]
        if self.use_cache:
            self._cached_event = (ev_i, ev)
        return ev

    def __getitem__(self, i):
        i = int(i)
        if not 0 <= i < len(self):
            raise IndexError(f'index {i} out of range for {len(self)} (event, start) pairs')
        # Still event-major, so consecutive indices share an event and the cache
        # hits; the offsets make it ragged when events have different lifetimes.
        ev_i = int(np.searchsorted(self.offsets, i, side='right') - 1)
        return self._event(ev_i), i - int(self.offsets[ev_i])

    def __repr__(self):
        uniform = len(self.base) * self.n_starts
        extra = ('' if len(self) == uniform
                 else f', {self.trimmed:.0%} trimmed as freeze-out padding')
        return (f'WindowIndexDataset({len(self.base)} events, <= {self.n_starts} '
                f'starts each = {len(self)} samples{extra}, cache={self.use_cache})')


def live_tau_lengths(dataset, channel=0, chunk=None):
    """Number of leading tau bins each event actually populates.

    Events are zero-padded past their own freeze-out (``ntau_freezeout`` in the
    HDF5 ranges 15-39 for a nominal 39), so the tail of every trajectory is
    structural zero.  Feeding a window whose target lands there trains against a
    zero with a relative loss — a large, meaningless contribution.

    Derived from the data rather than from ``ntau_freezeout`` so it also holds for
    ROOT sources and survives ``downsample.tau_stride``.  Costs one pass over the
    split, which is the same order as a data-driven normalizer's ``fit_lazy``.

    Returns
    -------
    (n_events,) int array: ``1 + last tau index with any nonzero value``.
    """
    src = getattr(dataset, 'source', None)
    if hasattr(src, 'live_lengths') and isinstance(dataset, FluidDataset):
        rows = dataset.indices if dataset.indices is not None else np.arange(len(dataset))
        _, nx, ny, ne, nt = src.shape[1:]
        whole = (dataset.xy.indices(nx) == (0, nx, 1) and dataset.xy.indices(ny) == (0, ny, 1)
                 and dataset.eta.indices(ne) == (0, ne, 1))
        if whole and channel == 0:
            # nothing cropped: the files' freeze-out vectors say it, no data read; map
            # them through the dataset's rows and its tau slice
            start, stop, step = dataset.tau.indices(nt)
            n = len(range(start, stop, step))
            live = np.asarray(src.live_lengths())[rows]
            return np.clip((live - start + step - 1) // step, 0, n).astype(np.intp)
        # cropped: fluid may leave the crop before it freezes out, so look inside the
        # crop -- one channel, read as one hyperslab per event
        out = np.empty(len(rows), dtype=np.intp)
        for k, gi in enumerate(rows):
            ev = src.read(int(gi), channels=channel, xy=dataset.xy, eta=dataset.eta,
                          tau=dataset.tau, live_only=True)[0]
            nz = np.flatnonzero(np.abs(ev).max(axis=(0, 1, 2)) > 0)
            out[k] = int(nz[-1]) + 1 if nz.size else 0
        return out
    out = np.empty(len(dataset), dtype=np.intp)
    for i in range(len(dataset)):
        ev = dataset[i]
        live = np.abs(ev[channel]).max(axis=(0, 1, 2)) > 0     # (ntau,)
        nz = np.flatnonzero(live)
        out[i] = int(nz[-1]) + 1 if nz.size else 0
    return out
