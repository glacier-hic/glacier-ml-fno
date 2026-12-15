"""The train/val cut, kept off backgrounds shared by several rows.

Training uses rows ``[0, n_train)`` and validates on ``[n_train, n_total)``, with
``n_train = int(n_total * train_ratio)``.  In pair files several rows can share one
background:

* under hydro reuse (``diag/bg_id``) every jet leg on a background -- 15 per file in
  ``prod_AuAu_0_10_jet --reuse 15``;
* with ``h5_key: both`` the ``arr_bg`` row of an event and its ``arr`` row(s).

Such rows are identical until the first droplet deposits.  If the cut falls inside a
group, the val loss is partly measured on a background the model was trained on.
:func:`train_split` moves the cut to the nearest position no group spans
(``group_split: true``, the default), using ``EvolutionArray.row_groups()``.  For HDF5
read with ``lazy: false`` the source is a plain ndarray without it; pass the ``h5=``
arguments the source was built with and the groups are read from the files (metadata
only), so the cut is the same as with ``lazy: true``.  ROOT input, and files that share
nothing, are cut as before.
"""

from __future__ import annotations

import numpy as np

__all__ = ["row_groups", "clean_cuts", "snap_cut", "train_split"]


def row_groups(source, h5=None):
    """``source.row_groups()``, looking through wrappers (DownsampledArrayView); else,
    with ``h5 = dict(paths=, start_event=, nevents=, h5_key=, unique_bg=)`` (the
    ``build_source`` arguments) and HDF5 paths, the groups of the files' rows; else None."""
    s, seen = source, 0
    while s is not None and seen < 8:
        fn = getattr(s, "row_groups", None)
        if callable(fn):
            return np.asarray(fn())
        s = getattr(s, "_base", None)
        seen += 1
    if h5:
        paths = [str(p) for p in h5["paths"]]
        if paths and all(p.lower().endswith((".h5", ".hdf5")) for p in paths):
            from .fingerprint import h5_view
            return np.asarray(h5_view(paths, start_event=h5.get("start_event", 0),
                                      nevents=h5.get("nevents", -1),
                                      h5_key=h5.get("h5_key", "arr"),
                                      unique_bg=h5.get("unique_bg")).row_groups())
    return None


def clean_cuts(groups):
    """Boolean (n + 1,): ``out[c]`` is True when no group has rows on both sides of c."""
    groups = np.asarray(groups)
    n = len(groups)
    cover = np.zeros(n + 2, dtype=np.int64)
    if n:
        _, first = np.unique(groups, return_index=True)
        _, last_rev = np.unique(groups[::-1], return_index=True)
        last = n - 1 - last_rev
        # a group spanning rows [first, last] blocks the cuts first + 1 .. last
        np.add.at(cover, first + 1, 1)
        np.add.at(cover, last + 1, -1)
    return np.cumsum(cover)[: n + 1] == 0


def snap_cut(groups, n_train):
    """The cut nearest ``n_train`` that splits no group, strictly inside (0, n); ties go
    to the smaller train split.  ``n_train`` itself if it is clean, or if no clean
    cut exists inside."""
    n = len(groups)
    if n_train <= 0 or n_train >= n:
        return int(n_train)
    ok = clean_cuts(groups)
    if ok[n_train]:
        return int(n_train)
    inside = np.flatnonzero(ok[1:n]) + 1
    if len(inside) == 0:
        return int(n_train)
    return int(inside[np.argmin(np.abs(inside - n_train))])


def train_split(source, n_total, train_ratio, *, group_split=True, log=print, h5=None):
    """``n_train`` for rows ``[0, n_total)`` of ``source``: ``int(n_total * train_ratio)``,
    moved to the nearest cut that keeps every shared background on one side when
    ``group_split`` is on.  ``h5``: see :func:`row_groups` (needed for an eager source).
    Logs a move, and a group that cannot be kept whole."""
    n_total = int(n_total)
    n_train = int(n_total * train_ratio)
    if not group_split:
        return n_train
    groups = row_groups(source, h5)
    if groups is None:
        return n_train
    if len(groups) < n_total:
        raise ValueError(f"train_split: {len(groups)} row groups for {n_total} rows "
                         "(h5= does not describe this source)")
    groups = groups[:n_total]
    if len(groups) == 0 or len(np.unique(groups)) == len(groups):
        return n_train                          # nothing shared
    cut = snap_cut(groups, n_train)
    if cut != n_train:
        log(f"group_split: train/val cut moved {n_train} -> {cut} (of {n_total} rows) so "
            "that no background is on both sides (rows sharing one: both legs of an "
            "event, jet legs on a reused background)")
    elif 0 < n_train < n_total and not clean_cuts(groups)[n_train]:
        log(f"  [WARN] group_split: every cut inside (0, {n_total}) splits a shared "
            f"background; keeping {n_train}")
    return cut
