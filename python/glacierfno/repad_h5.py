'''
Grow the tau axis of FNO4d-schema HDF5 files to one common ``choose_ntau``, in place.

``arr`` is rectangular, so every file trained on together must share one
``choose_ntau`` or ``MultiH5Array`` raises ``Dimension mismatch``.  Files from
different jobs are each padded to their own longest-lived event, so a campaign
has to be reconciled once before training:

    python -m glacierfno.repad_h5 run*/*.h5                    # to the largest
    python -m glacierfno.repad_h5 run*/*.h5 --choose-ntau 200  # to a pinned extent
    python -m glacierfno.repad_h5 run*/*.h5 --dry-run

    from glacierfno.repad_h5 import repad_to
    target, changed = repad_to(paths, choose_ntau=None)

For files whose tau axis is growable (``maxshape[-1] is None``) this is a
metadata resize: no data moves, the file does not grow (the new region is
unallocated chunks that read back as the fill value, exactly 0.0), and every
event keeps its own lifetime.  Every dataset with a tau axis is grown together
-- ``arr``, a pair file's ``arr_bg``, ``source/S``, ``source/P_cart`` -- so a
pair file stays consistent and either ``key`` loads afterwards.

A PyJetscape pair file with a shared background (root attribute
``bg_layout = "shared"``, written under hydro reuse) stores each background once in
``arr_bg_store``; its ``arr_bg`` is a virtual dataset over the store (a "row view",
:func:`write_row_view`).  The store is grown like any other tau dataset and the view
is rebuilt over it afterwards; the view itself cannot be resized.

Growable: js-contrib PyJetscape ``H5BulkWriter`` / ``PairH5Writer`` (unless
written with a pinned ``choose_ntau``), FastHydro ``PairedH5Writer``, and
fast_data's ``FnoH5Writer`` (``workflow_fastdata/generate.py``).  NOT growable:
files from ``convert_root_to_hdf5`` / ``root2hdf5/root_to_hdf5.py``, which
create ``arr`` without a ``maxshape``; convert those again with a common
``--choose-ntau`` (or ``--global-ntau``) instead.

Vendored from js-contrib ``contribs/PyJetscape/python/jetscape/fno_h5_writer.py``
(``repad_to``, ``write_row_view``, ``refresh_row_views``) and ``repad_h5.py``, so FNO4d
needs nothing from js-contrib.
Needs only h5py and numpy.  See README_h5_data.md.
'''

from __future__ import annotations

import argparse
import os
import sys

try:    # registers Blosc & co. for files written with hdf5plugin filters
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

__all__ = ['repad_to', 'tau_datasets', 'write_row_view', 'refresh_row_views', 'main']

#: tau axis of every evolution dataset (nevents, nFeatures, nx, ny, neta, ntau)
EVOLUTION_TAU_AXIS = 5

#: datasets that carry the tau axis, as (path, axis), for files written before the
#: ``tau_axis`` attribute existed.  "arr" is required; the others are optional but must
#: be grown with it or the file goes inconsistent (arr longer than arr_bg).
_TAU_DATASETS = (('arr', 5), ('arr_bg', 5), ('source/S', 5), ('source/P_cart', 1))


def tau_datasets(f):
    '''(path, axis) of every dataset in open file `f` that has a tau axis.

    Datasets carrying a ``tau_axis`` attribute, plus any of the legacy
    ``_TAU_DATASETS`` present without one.  Row views (virtual datasets) are left
    out: they follow their store and are rebuilt, not resized.
    '''
    import h5py

    found = {}

    def visit(name, obj):
        if (isinstance(obj, h5py.Dataset) and 'tau_axis' in obj.attrs
                and not obj.is_virtual):
            found[name] = int(obj.attrs['tau_axis'])

    f.visititems(visit)
    for name, ax in _TAU_DATASETS:
        if name in f and name not in found and not f[name].is_virtual:
            found[name] = ax
    return sorted(found.items())


def write_row_view(f, name, store_name, rows_name):
    '''(Re)build the virtual dataset ``name``: row i is ``f[store_name][rows[i]]``.

    ``rows = f[rows_name]`` has one entry per event; rows < 0 are not mapped and
    read as 0.0, like unwritten events.  The view has the store's shape on every
    axis but the first, which is ``len(rows)``.  The source is this file (HDF5's
    ``"."``), so the file can be moved or copied whole.  Views are metadata only;
    rebuilding one is cheap, and needed whenever the store or ``rows`` changes shape.
    '''
    import h5py
    import numpy as np

    store = f[store_name]
    rows = np.asarray(f[rows_name][:], dtype=np.int64)
    layout = h5py.VirtualLayout(shape=(len(rows),) + tuple(store.shape[1:]),
                                dtype=store.dtype)
    src = h5py.VirtualSource('.', store.name, shape=store.shape, dtype=store.dtype)
    for i, r in enumerate(rows):
        if r >= 0:
            layout[i] = src[int(r)]
    if name in f:
        del f[name]
    view = f.create_virtual_dataset(name, layout, fillvalue=0.0)
    view.attrs['row_view_of'] = store.name.lstrip('/')
    view.attrs['row_view_rows'] = f[rows_name].name.lstrip('/')
    return view


def refresh_row_views(f):
    '''Rebuild every row view in ``f`` (after its store was resized).  Returns their names.'''
    import h5py

    views = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and 'row_view_of' in obj.attrs:
            views.append((name, str(obj.attrs['row_view_of']),
                          str(obj.attrs['row_view_rows'])))

    f.visititems(visit)
    for name, store, rows in views:
        write_row_view(f, name, store, rows)
    return [v[0] for v in views]


def repad_to(paths, choose_ntau=None, *, dry_run=False, verbose=True):
    '''Grow the tau axis of several files to one ``choose_ntau``, in place.

    Parameters
    ----------
    paths : str or sequence of str
        Files to reconcile.
    choose_ntau : int, optional
        Target tau extent.  Default: the largest among ``paths``.  Pinning a
        *larger* value than any file needs is free on disk, so passing the
        campaign-wide number is safe.
    dry_run : bool
        Report what would change without writing.
    verbose : bool
        Print a line per file.

    Returns
    -------
    (target, changed) : (int, list of str)
        The tau extent applied and the files that needed it.

    Raises
    ------
    ValueError
        If the files disagree on (nFeatures, nx, ny, neta) -- they could never
        be concatenated; if any file is already LONGER than the target, since
        shrinking an HDF5 dataset discards data permanently; if a file is
        internally inconsistent (its tau datasets disagree); or if a file's tau
        axis is not growable, which needs a rewrite rather than a resize.
    KeyError
        If a file has no ``arr``.
    '''
    import h5py

    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    paths = [str(p) for p in paths]
    if not paths:
        raise ValueError('repad_to: no files given')

    info = {}
    for path in paths:
        with h5py.File(path, 'r') as f:
            if 'arr' not in f:
                raise KeyError(f"repad_to: {path} has no 'arr' dataset")
            ds = f['arr']
            present = tau_datasets(f)
            extents = {name: int(f[name].shape[ax]) for name, ax in present}
            if len(set(extents.values())) > 1:
                raise ValueError(
                    f'repad_to: {path} is already inconsistent -- its tau-bearing '
                    f'datasets disagree: {extents}')
            extent = int(ds.shape[EVOLUTION_TAU_AXIS])
            info[path] = {
                'extent': extent,
                'dims': tuple(int(n) for n in ds.shape[1:EVOLUTION_TAU_AXIS]),
                'growable': all(f[name].maxshape[ax] is None for name, ax in present),
                'attr': int(f.attrs.get('choose_ntau', extent)),
                'datasets': present,
            }

    dims = {v['dims'] for v in info.values()}
    if len(dims) > 1:
        raise ValueError(
            'repad_to: files disagree on (nFeatures, nx, ny, neta) and could never be '
            'concatenated: '
            + ', '.join(f"{p}={v['dims']}" for p, v in info.items()))

    target = (max(v['extent'] for v in info.values()) if not choose_ntau
              else int(choose_ntau))

    longer = {p: v['extent'] for p, v in info.items() if v['extent'] > target}
    if longer:
        raise ValueError(
            f'repad_to: choose_ntau={target} is smaller than '
            + ', '.join(f'{p} ({n})' for p, n in longer.items())
            + '. Shrinking an HDF5 dataset discards data permanently; pass '
              f'choose_ntau >= {max(longer.values())} instead.')

    stuck = [p for p, v in info.items() if v['extent'] < target and not v['growable']]
    if stuck:
        raise ValueError(
            'repad_to: the tau axis is not growable (no maxshape) in '
            + ', '.join(stuck)
            + ' -- it was written with a pinned tau extent (e.g. convert_root_to_hdf5 / '
              'root_to_hdf5.py, or H5BulkWriter with choose_ntau > 0), so it must be '
              'rewritten rather than resized: convert again with --choose-ntau '
              f'{target} (or --global-ntau).')

    changed = []
    for path, v in info.items():
        if v['extent'] == target and v['attr'] == target:
            if verbose:
                print(f'  {path}: already at choose_ntau={target}')
            continue
        changed.append(path)
        if verbose:
            print(f"  {path}: choose_ntau {v['extent']} -> {target}"
                  + (' (dry run)' if dry_run else ''))
        if dry_run:
            continue
        with h5py.File(path, 'r+') as f:
            for name, ax in v['datasets']:
                if f[name].shape[ax] < target:
                    f[name].resize(target, axis=ax)
            refresh_row_views(f)                # e.g. arr_bg over arr_bg_store
            f.attrs['choose_ntau'] = target
    return target, changed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog='repad_h5.py',
        description='Grow the tau axis of FNO4d-schema HDF5 files to a common '
                    'choose_ntau, in place, so MultiH5Array will concatenate them.')
    ap.add_argument('paths', nargs='+', help='HDF5 files to reconcile')
    ap.add_argument('--choose-ntau', type=int, default=None, dest='choose_ntau',
                    help='target tau extent (default: the largest among the files). '
                         'Pinning larger than needed costs nothing on disk.')
    ap.add_argument('--dry-run', action='store_true', dest='dry_run',
                    help='report what would change without writing')
    args = ap.parse_args(argv)

    try:
        target, changed = repad_to(args.paths, args.choose_ntau, dry_run=args.dry_run)
    except (ValueError, OSError, KeyError) as exc:
        # These are all "your files don't line up" cases; a stack trace helps nobody.
        print(f'error: {exc}', file=sys.stderr)
        return 1
    verb = 'would be updated' if args.dry_run else 'updated'
    print(f'choose_ntau = {target}; {len(changed)} of {len(args.paths)} file(s) {verb}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
