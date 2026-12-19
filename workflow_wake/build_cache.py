#!/usr/bin/env python
# ---------------------------------------------------------------------------
# Build a droplet-windowed cache of a FastHydro wake bank for train.py
# (config keys `cache_file`, `val_cache_file`).
#
# Reading the full bank eagerly is ~126 GB after the standard crop; cut to the
# 40x32x16 droplet window it is ~20 GB, small enough to hold in RAM. Each
# event is its own HDF5 chunk, so we read and crop one event at a time (low
# memory) and process shards in parallel. Output is uncompressed float32 so
# training loads it in about a minute.
#
# --with-bg also stores the cropped background evolution (arr_bg) as `bg`,
# the extra model input for bg_input runs.
#
# Window placement and cropping come from glacierfno.wake.window, the same code the
# training script uses when it reads the shards directly, so a cached run and
# an uncached run see identical data.
#
# Usage (a bank of shards, and a separate val file):
#   python build_cache.py --hdf5-dir BANK/train --window 48 48 16 --with-bg --workers 12 \
#       --out CACHES/train_win48x48x16_tau60_bg.h5
#   python build_cache.py --hdf5-dir BANK --files val.h5 --window 48 48 16 --with-bg --workers 1 \
#       --out CACHES/val_win48x48x16_tau60_bg.h5
# ---------------------------------------------------------------------------

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filters of the bank files)
import numpy as np

from glacierfno.wake.window import GRID_KEYS, crop_window, droplet_window_origins, resolve_hdf5_files

parser = argparse.ArgumentParser(description='Build a droplet-windowed wake-bank cache')
parser.add_argument('--hdf5-dir', required=True, help='directory of the bank files')
parser.add_argument('--files', default='all', help="'all' or comma-separated shard file names")
parser.add_argument('--window', type=int, nargs=3, default=[40, 32, 16], help='(x, y, eta) cells')
parser.add_argument('--ntau', type=int, default=60, help='keep tau frames [0, ntau)')
parser.add_argument('--out', required=True)
parser.add_argument('--workers', type=int, default=8)
parser.add_argument('--with-bg', action='store_true',
                    help='also store the cropped background evolution arr_bg as dataset `bg` '
                         '(model input for bg_input runs)')
args = parser.parse_args()

# the standard crop used by every wake config: drop the last x/y/eta cell
# (65 -> 64, 33 -> 32) and keep tau frames [0, ntau)
FULL_SHAPE = (64, 64, 32)
window = tuple(args.window)


def process_shard(fn):
    with h5py.File(Path(args.hdf5_dir) / fn, 'r') as f:
        n = f['arr'].shape[0]
        grid = {k: float(f.attrs[k]) for k in GRID_KEYS}
        origins = droplet_window_origins(f, n, grid, FULL_SHAPE, window)
        S    = np.empty((n, 4, *window, args.ntau), dtype=np.float32)
        wake = np.empty_like(S)
        bg   = np.empty_like(S) if args.with_bg else None
        for e in range(n):
            ix, iy, ie = origins[e]
            sel = (e, slice(None), slice(ix, ix + window[0]), slice(iy, iy + window[1]),
                   slice(ie, ie + window[2]), slice(0, args.ntau))
            S[e]    = f['source']['S'][sel]
            b = f['arr_bg'][sel]
            wake[e] = f['arr'][sel] - b
            if bg is not None:
                bg[e] = b
    return fn, grid, origins, S, wake, bg


files = resolve_hdf5_files(args.hdf5_dir, 'all' if args.files == 'all' else args.files.split(','))
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix('.partial.h5')
print(f'{len(files)} shards -> {out}  window={window}  ntau={args.ntau}  workers={args.workers}  '
      f'with_bg={args.with_bg}')

t0 = perf_counter()
with h5py.File(tmp, 'w') as g:
    n_total = 10 * len(files)   # grown/trimmed below if a shard is not 10 events
    dS    = g.create_dataset('S',    (n_total, 4, *window, args.ntau), dtype='f4',
                             maxshape=(None, 4, *window, args.ntau), chunks=(1, 4, *window, args.ntau))
    dwake = g.create_dataset('wake', (n_total, 4, *window, args.ntau), dtype='f4',
                             maxshape=(None, 4, *window, args.ntau), chunks=(1, 4, *window, args.ntau))
    dbg = (g.create_dataset('bg', (n_total, 4, *window, args.ntau), dtype='f4',
                            maxshape=(None, 4, *window, args.ntau), chunks=(1, 4, *window, args.ntau))
           if args.with_bg else None)
    all_origins, event_file, event_index = [], [], []
    grid0 = None
    pos = 0
    with Pool(args.workers) as pool:
        # imap keeps shard order, so global event index = order in `files`
        for fn, grid, origins, S, wake, bg in pool.imap(process_shard, files):
            if grid0 is None:
                grid0 = grid
            assert grid == grid0, f'{fn}: grid differs from first shard'
            n = S.shape[0]
            if pos + n > dS.shape[0]:
                for d in (dS, dwake, dbg):
                    if d is not None:
                        d.resize(pos + n, axis=0)
            dS[pos:pos + n] = S
            dwake[pos:pos + n] = wake
            if dbg is not None:
                dbg[pos:pos + n] = bg
            all_origins.append(origins)
            event_file += [fn] * n
            event_index += list(range(n))
            pos += n
            print(f'  {fn}: {n} events  (total {pos}, {perf_counter() - t0:.0f}s)', flush=True)
    for d in (dS, dwake, dbg):
        if d is not None:
            d.resize(pos, axis=0)
    g['origins']     = np.concatenate(all_origins)
    g['event_file']  = np.array(event_file, dtype='S')
    g['event_index'] = np.array(event_index)
    g.attrs['hdf5_dir']   = args.hdf5_dir
    g.attrs['hdf5_files'] = json.dumps(files)
    g.attrs['window']     = np.array(window)
    g.attrs['ntau']       = args.ntau
    g.attrs['full_shape'] = np.array(FULL_SHAPE)
    g.attrs['has_bg']     = args.with_bg
    for k, v in grid0.items():
        g.attrs[k] = v
tmp.rename(out)
print(f'done: {pos} events in {perf_counter() - t0:.0f}s -> {out}')
