"""Droplet-centered windows: where each event's window sits and how it is cut.

Shared by workflow_wake/build_cache.py, workflow_wake/train.py (when it reads
the shards directly) and the evaluation scripts, so every consumer places the
window identically."""
from pathlib import Path

import numpy as np

GRID_KEYS = ('tau_min', 'dtau', 'eta_min', 'deta', 'x_min', 'dx', 'y_min', 'dy')


def resolve_hdf5_files(hdf5_dir, hdf5_files):
    """`hdf5_files` is either an explicit list or the string 'all', meaning every
    wake_bank_pt20*_shard*.h5 in hdf5_dir (the original bank's
    wake_bank_pt20_shardNN.h5 or the random-direction bank's
    wake_bank_pt20_randdir_shardNNN.h5, the random-position bank's
    wake_bank_pt20_randpos_shardNNN.h5), sorted, skipping shards still being
    written (*.partial.h5). Shard numbers have gaps, so never assume a
    contiguous range. Sorted order keeps shards 00-03 first, so the 40 pilot
    events keep their global indices 0-39."""
    if hdf5_files == 'all':
        return sorted(p.name for p in Path(hdf5_dir).glob('wake_bank_pt20*_shard*.h5')
                      if not p.name.endswith('.partial.h5'))
    return list(hdf5_files)


def droplet_window_origins(f, n_take, grid, full_shape, window):
    """Lower-corner (ix, iy, ieta) of a `window`-sized box centered on each
    event's energy-weighted droplet centroid, clamped to stay inside the
    (already cropped) full grid of shape `full_shape` = (nx, ny, neta).

    Fallbacks (random-position bank; never hit in the origin-start banks, whose
    caches are unchanged): if the signed droplet energies sum to <= 0 (holes
    outweigh the deposit) the centroid is weighted by |E|; with no droplet
    energy at all (a jet that leaves without depositing: S = 0 and zero wake)
    the window is centered on the jet's start point at eta = 0."""
    offsets  = f['source']['offsets'][:]
    droplets = f['source']['droplets'][:]   # columns: tau, x, y, eta, E, px, py, pz
    initiators = init_offsets = None
    origins = []
    for e in range(n_take):
        d = droplets[offsets[e]:offsets[e + 1]]
        E = d[:, 4]
        if E.sum() <= 0:
            E = np.abs(E)
        if E.sum() > 0:
            c = (np.average(d[:, 1], weights=E), np.average(d[:, 2], weights=E),
                 np.average(d[:, 3], weights=E))
        else:
            if initiators is None:
                # columns: shower, pid, pstat, px, py, pz, E, x, y, z, t
                initiators   = f['shower']['initiators'][:]
                init_offsets = f['shower']['initiator_offsets'][:]
            r = initiators[init_offsets[e]]
            c = (r[7], r[8], 0.0)
        centers = ((c[0] - grid['x_min'])   / grid['dx'],
                   (c[1] - grid['y_min'])   / grid['dy'],
                   (c[2] - grid['eta_min']) / grid['deta'])
        origins.append([min(max(int(round(c)) - w // 2, 0), n - w)
                        for c, w, n in zip(centers, window, full_shape)])
    return np.array(origins, dtype=np.int64)


def crop_window(arr, origin, window):
    """arr: (C, nx, ny, neta, ntau) -> (C, wx, wy, weta, ntau)."""
    ix, iy, ie = origin
    wx, wy, we = window
    return arr[:, ix:ix + wx, iy:iy + wy, ie:ie + we, :]
