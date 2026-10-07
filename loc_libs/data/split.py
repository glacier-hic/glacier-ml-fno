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
(``group_split: true``, the default), using ``MultiH5Array.row_groups()``.  Sources
without it are cut as before: ROOT input, and HDF5 read with ``lazy: false`` (a plain
ndarray; the data manifest still reports a background split by the cut).  So are files
that share nothing.
"""

from __future__ import annotations

import numpy as np

__all__ = ["row_groups", "clean_cuts", "snap_cut", "train_split"]


def row_groups(source):
    """``source.row_groups()``, looking through wrappers (DownsampledArrayView), or None."""
    seen = 0
    while source is not None and seen < 8:
        fn = getattr(source, "row_groups", None)
        if callable(fn):
            return np.asarray(fn())
        source = getattr(source, "_base", None)
        seen += 1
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


def train_split(source, n_total, train_ratio, *, group_split=True, log=print):
    """``n_train`` for rows ``[0, n_total)`` of ``source``: ``int(n_total * train_ratio)``,
    moved to the nearest cut that keeps every shared background on one side when
    ``group_split`` is on.  Logs a move, and a group that cannot be kept whole."""
    n_total = int(n_total)
    n_train = int(n_total * train_ratio)
    if not group_split:
        return n_train
    groups = row_groups(source)
    if groups is None:
        return n_train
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
