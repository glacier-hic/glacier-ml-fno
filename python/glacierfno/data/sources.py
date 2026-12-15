"""ArraySource protocol and the source factory of the unified data pipeline.

This module formalises the contract that ``MultiH5Array``,
``DownsampledArrayView`` and a plain ``np.ndarray`` already satisfy, and builds
the source for a list of HDF5 files (:func:`build_source`).  See
``docs/notes/DATA_PIPELINE_PLAN.md`` §4.  The ROOT and Zarr readers were removed
(they are in the ``fno4d-final`` tag).

An *ArraySource* is any object exposing::

    .shape : tuple[int, ...]   # (nevents, nFeatures, nx, ny, neta, ntau)
    .dtype : np.dtype
    __len__()                  # nevents
    __getitem__(idx)           # int -> 5-D event; slice -> 6-D batch

Optionally it may expose ``reset_handles()`` for multi-worker fork-safety
(see ``DATA_PIPELINE_PLAN.md`` §9).
"""

import os
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

# Re-export the existing lazy sources so callers have a single import location.
from ..read_3d_hdf5 import MultiH5Array          # noqa: F401
from ..downsample import DownsampledArrayView    # noqa: F401


@runtime_checkable
class ArraySource(Protocol):
    """Structural protocol for a lazy event array.

    Used for typing/documentation only — no inheritance is required.  ``int``
    indexing returns a single 5-D event ``(nFeatures, nx, ny, neta, ntau)``;
    slice indexing returns a 6-D batch ``(N, nFeatures, nx, ny, neta, ntau)``.
    """

    shape: tuple[int, ...]
    dtype: np.dtype

    def __len__(self) -> int: ...
    def __getitem__(self, idx): ...
    # optional, used for multi-worker safety (see DATA_PIPELINE_PLAN.md §9):
    # def reset_handles(self) -> None: ...


# ---------------------------------------------------------------------------
# build_source — the source for a list of HDF5 files
# ---------------------------------------------------------------------------
_H5_EXTS = ('.h5', '.hdf5')


READERS = ('legacy', 'pyglacier')


def build_source(paths, *, lazy=True, start_event=0, nevents=-1, verbose=False,
                 h5_key='arr', unique_bg=None, reader='pyglacier', ntau=None):
    """Build the :class:`ArraySource` for one or more HDF5 files.

    ``reader``: ``'legacy'`` (:class:`MultiH5Array`, via ``read_3d_data_hdf5``) or
    ``'pyglacier'`` (:class:`~glacierfno.data.evolution_array.EvolutionArray`, on
    ``pyglacier.evolution_layout``): the same rows; the latter reads selections as one
    HDF5 hyperslab, fills batches in place, takes files of different tau length (padded
    with zero frames up to ``ntau``, default the longest) and knows each row's live frames
    without reading data.

    Parameters
    ----------
    paths       : str | list[str]
        Local ``.h5`` / ``.hdf5`` path(s), read as one logical dataset.
    lazy        : bool
        On-demand per-event reads (:class:`MultiH5Array`, True) or load all
        into a dense ``np.ndarray`` (False).
    start_event : int
        First global event index across the concatenated files.
    nevents     : int
        Cap on events read (-1 = all).
    verbose     : bool
        Forwarded to ``read_3d_data_hdf5``.
    h5_key      : str
        Evolution dataset to read (``read_3d_data_hdf5(key=)``): ``'arr'``,
        ``'arr_bg'`` for the background leg of a pair file, or ``'both'``.
    unique_bg   : bool | None
        Drop reused backgrounds (``read_3d_data_hdf5(unique_bg=)``);
        None = on for ``'arr_bg'``.

    Returns
    -------
    (source, grid_params) : tuple[ArraySource, dict]
        ``grid_params`` holds ``tau_min, dtau, eta_min, deta, x_min, dx, y_min,
        dy`` as consumed by the normalizer / downsample / coordinate helpers.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [str(paths)]
    else:
        paths = [str(p) for p in paths]
    if not paths:
        raise ValueError("build_source requires at least one file path")
    for p in paths:
        if Path(p).suffix.lower() not in _H5_EXTS:
            raise ValueError(
                f"Not an HDF5 file: {p!r} (expected {' or '.join(_H5_EXTS)}). ROOT input "
                "was removed; convert with the fno4d-final tag's read_3d_hdf5.")

    if reader not in READERS:
        raise ValueError(f"reader must be one of {READERS}, got {reader!r}")
    if reader == 'pyglacier':
        from .evolution_array import EvolutionArray
        stop = None if nevents is None or nevents < 0 else start_event + nevents
        ea = EvolutionArray(paths, start_event, stop, key=h5_key, unique_bg=unique_bg,
                            ntau=ntau)
        if verbose:
            print(f"{ea!r}; files' tau lengths {sorted(set(ea.file_ntau))}")
        g = ea.grid
        grid_params = {k: g[k] for k in
                       ('tau_min', 'dtau', 'eta_min', 'deta', 'x_min', 'dx', 'y_min', 'dy')
                       if k in g}
        return (ea if lazy else ea.load()), grid_params

    from ..read_3d_hdf5 import read_3d_data_hdf5
    h5_arg = paths if len(paths) > 1 else paths[0]
    dat = read_3d_data_hdf5(h5_arg, nevents=nevents, start_event=start_event,
                            lazy=lazy, verbose=verbose, key=h5_key,
                            unique_bg=unique_bg)
    grid_params = {k: dat[k] for k in
                   ('tau_min', 'dtau', 'eta_min', 'deta', 'x_min', 'dx', 'y_min', 'dy')
                   if k in dat}
    return dat['arr'], grid_params
