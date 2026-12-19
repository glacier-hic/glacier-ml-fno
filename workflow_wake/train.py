#!/usr/bin/env python
# ---------------------------------------------------------------------------
# Causal FNO: jet source -> wake, on a droplet-centered window.
#
# Input: the jet's source term source/S (4 channels: Delta(tau T^{tau nu}) per
# cell and frame) and, with bg_input, the background evolution arr_bg (eps, vx,
# vy, vz; 4 more channels). Target: the wake, arr - arr_bg (eps, vx, vy, vz).
# Every event, input and target, is cut to a fixed (x, y, eta) window centered
# on the energy-weighted centroid of its droplets (glacierfno.wake.window).
#
# Training: one event per step, a random causal cutoff per sample (the input is
# zeroed after the cutoff frame) and plain MSE on frames 0..cutoff, so the
# model learns the wake at tau from the source (and medium) up to tau only.
#
# Causality note: the window position is computed from ALL of an event's
# droplets, including ones beyond a training cutoff, so where the jet sits
# inside the window encodes its future path length. To keep the model from
# reading that off, the FNO is built WITHOUT a positional embedding (default
# positional_embedding: null): spectral convs + pointwise layers are then
# translation-equivariant, so the window's offset is invisible to the model.
#
# The history of this recipe (why the window, normalization, tau padding and
# the background input) is in docs/README_wake.md.
#
# Usage (from workflow_wake/; paths in the config resolve against the working
# directory):
#   python train.py --config config_<name>.yaml
# ---------------------------------------------------------------------------

import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filters of the bank files)
import numpy as np
import yaml

parser = argparse.ArgumentParser(description='Causal FNO: source -> wake, droplet-centered window')
parser.add_argument('--config', required=True)
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

import torch
from neuralop.training import AdamW
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torch')
warnings.filterwarnings('ignore', category=UserWarning, module='neuralop')

from glacierfno.memory_utils import calculate_model_memory, reset_peak_memory, log_peak_memory
from glacierfno.training_utils import RunLog
from glacierfno.wake.data import causal_batch, channel_rms, read_normalized, stream_rms
from glacierfno.wake.model import build_wake_model
from glacierfno.wake.window import GRID_KEYS, crop_window, droplet_window_origins, resolve_hdf5_files


def _slice(val):
    return slice(None) if val is None else slice(*val)


odir                 = cfg['odir']
model_dir            = cfg.get('model_dir', odir)
hdf5_dir             = Path(cfg.get('hdf5_dir', '.'))
hdf5_files           = resolve_hdf5_files(hdf5_dir, cfg['hdf5_files'])   # list, or 'all'
cache_file           = cfg.get('cache_file', None)        # prebuilt window cache (build_windowed_wake_cache.py)
holdout_ranges       = cfg.get('holdout_ranges', None)    # [[start, stop), ...] global event indices for val
val_cache_file       = cfg.get('val_cache_file', None)    # window cache of a SEPARATE val file: train on all of cache_file
nevents_in           = cfg.get('nevents_in', -1)
n_epochs             = cfg['n_epochs']
hidden_channels      = cfg['hidden_channels']
n_modes              = cfg['n_modes']
train_ratio          = cfg.get('train_ratio', 0.8)
xyslice              = _slice(cfg.get('xyslice',  [None, -1]))
etaslice             = _slice(cfg.get('etaslice', [None, -1]))
tauslice             = _slice(cfg.get('tauslice', [None, None]))
window               = tuple(cfg['window'])                  # (wx, wy, weta) in cells
positional_embedding = cfg.get('positional_embedding', None)
domain_padding       = cfg.get('domain_padding', None)    # per-dim fraction (x, y, eta, tau), zero-pad in hidden space
seed                 = cfg.get('seed', None)              # torch weight-init seed; None = unseeded (earlier runs)
normalize            = cfg.get('normalize', False)        # divide S and wake by per-channel train-set RMS
bg_input             = cfg.get('bg_input', False)         # also feed the background evolution arr_bg (4 more channels)
ram_dtype            = cfg.get('ram_dtype', 'float32')    # in-RAM dtype of the (normalized) data; float16 halves it
lr                   = cfg['lr']
weight_decay         = cfg.get('weight_decay', 1e-4)
eval_interval        = cfg.get('eval_interval', 2)
min_cutoff_frac      = cfg.get('min_cutoff_frac', 0.0)
log_directly         = cfg.get('log_directly', True)

Path(odir).mkdir(parents=True, exist_ok=True)
Path(model_dir).mkdir(parents=True, exist_ok=True)
log = RunLog(f'{odir}/training.log' if log_directly else None)

t0 = perf_counter()
log(f'config:               {args.config}')
log(f'task:                 source/S' + (' + background arr_bg' if bg_input else '') + ' (causally truncated) -> (arr - arr_bg), masked MSE, droplet window')
log(f'hdf5_files:           {hdf5_files if len(hdf5_files) <= 8 else f"{len(hdf5_files)} files"}')
log(f'cache_file:           {cache_file}')
log(f'val_cache_file:       {val_cache_file}')
log(f'nevents_in:           {nevents_in}')
log(f'n_epochs:             {n_epochs}')
log(f'window (x,y,eta):     {window}')
log(f'positional_embedding: {positional_embedding}')
log(f'domain_padding:       {domain_padding}')
log(f'seed:                 {seed}')
log(f'normalize:            {normalize}')
log(f'bg_input:             {bg_input}')
log(f'ram_dtype:            {ram_dtype}')
log(f'lr:                   {lr}')

# ---------------------------------------------------------------------------
# data: same events/crop as the full-grid baseline, then cut each event down
# to its droplet window (done per file to keep peak memory low)
# ---------------------------------------------------------------------------
assert ram_dtype in ('float32', 'float16'), f'ram_dtype {ram_dtype!r}'
assert ram_dtype == 'float32' or (cache_file and val_cache_file and normalize), \
    'ram_dtype float16 is only implemented for normalized cache_file + val_cache_file runs'
n_val_file = 0
prenormalized = False   # True once the float16 path has already applied the scales
if cache_file and val_cache_file:
    # train on every event of cache_file, validate on every event of
    # val_cache_file (val events live in their own file). Both are read
    # straight into one preallocated array -- val events go last -- so there
    # is no concatenation copy (1000+ events at 40x40x16 is ~50 GB).
    assert not holdout_ranges, 'holdout_ranges and val_cache_file are exclusive'
    with h5py.File(cache_file, 'r') as g, h5py.File(val_cache_file, 'r') as gv:
        assert json.loads(g.attrs['hdf5_files']) == hdf5_files, 'cache was built from different shards'
        for c in (g, gv):
            assert tuple(c.attrs['window']) == window, f'cache window {tuple(c.attrs["window"])} != {window}'
            assert tauslice == slice(None, int(c.attrs['ntau'])), 'cache tau crop differs from tauslice'
        grid = {k: float(g.attrs[k]) for k in GRID_KEYS}
        assert grid == {k: float(gv.attrs[k]) for k in GRID_KEYS}, 'train and val grids differ'
        n_tr = g['S'].shape[0] if nevents_in <= 0 else min(nevents_in, g['S'].shape[0])
        n_val_file = gv['S'].shape[0]
        n_loaded = n_tr + n_val_file
        S_all    = np.empty((n_loaded,) + g['S'].shape[1:], dtype=ram_dtype)
        wake_all = np.empty_like(S_all)
        bg_all   = np.empty_like(S_all) if bg_input else None
        names = (('S', S_all), ('wake', wake_all)) + ((('bg', bg_all),) if bg_input else ())
        if ram_dtype == 'float32':
            for name, A in names:
                g[name].read_direct(A, np.s_[:n_tr], np.s_[:n_tr])
                gv[name].read_direct(A, np.s_[:], np.s_[n_tr:])
        else:
            # float16 can neither hold the raw values (wake RMS ~0.02 with
            # small tails would lose them to underflow) nor be normalized in
            # place without a float32 copy of everything, so: one pass for the
            # train RMS (train = all of cache_file), then read, divide and cast
            # a few events at a time (glacierfno.wake.data.read_normalized).
            # Normalized spikes are a few hundred to ~1600, far inside
            # float16's range (read_normalized checks).
            scales = {}
            for name, A in names:
                scales[name] = stream_rms(g[name], n_tr).astype(np.float32)
                amax = read_normalized([(g[name], n_tr, 0), (gv[name], n_val_file, n_tr)],
                                       scales[name], A)
                log(f'{name}: normalized |max| per channel {np.round(amax, 1)} (float16 in RAM)')
            S_scale, wake_scale = scales['S'], scales['wake']
            if bg_input:
                bg_scale = scales['bg']
            prenormalized = True
        origins_all = np.concatenate([g['origins'][:n_tr], gv['origins'][:]])
        val_source = {'hdf5_dir': gv.attrs['hdf5_dir'], 'hdf5_files': json.loads(gv.attrs['hdf5_files'])}
    log(f'val file: {val_source}')
elif cache_file:
    # the full 500-event bank: ~126 GB on the full grid, ~20 GB windowed, so
    # it is read from a prebuilt window cache instead of the shards
    with h5py.File(cache_file, 'r') as g:
        assert json.loads(g.attrs['hdf5_files']) == hdf5_files, 'cache was built from different shards'
        assert tuple(g.attrs['window']) == window, f'cache window {tuple(g.attrs["window"])} != {window}'
        assert tauslice == slice(None, int(g.attrs['ntau'])), 'cache tau crop differs from tauslice'
        n_loaded = g['S'].shape[0] if nevents_in <= 0 else min(nevents_in, g['S'].shape[0])
        S_all       = g['S'][:n_loaded]
        wake_all    = g['wake'][:n_loaded]
        if bg_input:
            assert 'bg' in g, 'bg_input needs a cache built with --with-bg'
            bg_all  = g['bg'][:n_loaded]
        origins_all = g['origins'][:n_loaded]
        grid = {k: float(g.attrs[k]) for k in GRID_KEYS}
else:
    assert not bg_input, 'bg_input is only implemented for cache_file runs'
    S_pieces, wake_pieces, origin_pieces = [], [], []
    n_loaded = 0
    grid = {}
    for fn in hdf5_files:
        if nevents_in > 0 and n_loaded >= nevents_in:
            break
        with h5py.File(hdf5_dir / fn, 'r') as f:
            n_file = f['arr'].shape[0]
            n_take = n_file if nevents_in <= 0 else min(n_file, nevents_in - n_loaded)
            if n_loaded == 0:
                grid = {k: float(f.attrs[k]) for k in GRID_KEYS}
            S    = f['source']['S'][:n_take][:, :, xyslice, xyslice, etaslice, tauslice]
            wake = (f['arr'][:n_take] - f['arr_bg'][:n_take])[:, :, xyslice, xyslice, etaslice, tauslice]
            origins = droplet_window_origins(f, n_take, grid, S.shape[2:5], window)
            S_pieces.extend(crop_window(S[e], origins[e], window) for e in range(n_take))
            wake_pieces.extend(crop_window(wake[e], origins[e], window) for e in range(n_take))
            origin_pieces.append(origins)
            n_loaded += n_take
            del S, wake
    S_all    = np.stack(S_pieces).astype(np.float32)
    wake_all = np.stack(wake_pieces).astype(np.float32)
    origins_all = np.concatenate(origin_pieces)
    del S_pieces, wake_pieces
if not bg_input:
    bg_all = None
log(f'Loaded {n_loaded} events. Windowed: S {S_all.shape}  wake {wake_all.shape}'
    + (f'  bg {bg_all.shape}' if bg_input else ''))

n_total = S_all.shape[0]
ntau    = S_all.shape[-1]
if n_val_file:
    train_idx = np.arange(n_total - n_val_file)
    val_idx   = np.arange(n_total - n_val_file, n_total)
elif holdout_ranges:
    # explicit held-out events, e.g. the 8 pilot val events (32-39) plus the
    # tail of the bank, so pilot-val numbers stay directly comparable
    is_val = np.zeros(n_total, dtype=bool)
    for a, b in holdout_ranges:
        is_val[a:b] = True
    train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
else:
    n_train   = int(n_total * train_ratio)
    train_idx = np.arange(n_train)
    val_idx   = np.arange(n_train, n_total)
n_train = len(train_idx)
log(f'total events: {n_total}  ->  train={n_train}  val={len(val_idx)}  ntau={ntau}')

# Unnormalized, the stuck runs plateau at a train MSE only ~15% below that of
# predicting zero everywhere: wake RMS is ~0.02 (spikes ~100x that), S RMS
# ~0.03 (spikes ~360x), and d_eps alone is ~92% of the loss. Scale each channel
# by its train-set RMS -- no mean subtraction, so zero stays zero and the
# causal masking / zero-outside-window conventions are unchanged.
if normalize and not prenormalized:
    S_scale    = channel_rms(S_all, train_idx).astype(np.float32)
    wake_scale = channel_rms(wake_all, train_idx).astype(np.float32)
    S_all    /= S_scale[None, :, None, None, None, None]
    wake_all /= wake_scale[None, :, None, None, None, None]
    if bg_input:
        # background eps spans ~1e-7..30 GeV/fm^3 and v up to ~1; RMS scaling
        # (no mean subtraction) like S, so zero stays zero after the cutoff
        bg_scale = channel_rms(bg_all, train_idx).astype(np.float32)
        bg_all  /= bg_scale[None, :, None, None, None, None]
elif not normalize:
    S_scale    = np.ones(S_all.shape[1], dtype=np.float32)
    wake_scale = np.ones(wake_all.shape[1], dtype=np.float32)
    if bg_input:
        bg_scale = np.ones(bg_all.shape[1], dtype=np.float32)
log(f'S scale (per channel):    {S_scale}')
log(f'wake scale (per channel): {wake_scale}')
if bg_input:
    log(f'bg scale (per channel):   {bg_scale}')
# reference for spotting the near-zero-output plateau: masked MSE of an
# all-zero prediction, averaged over uniformly drawn cutoffs
_y2 = np.stack([(wake_all[i].astype(np.float32)**2).mean(axis=(0, 1, 2, 3)) for i in train_idx])   # (n_train, T)
log(f'zero-prediction train MSE: {(np.cumsum(_y2, axis=1) / ntau).mean():.4g}')

# the eval script needs each event's window placement to paste predictions
# back into the full grid, and the scales to undo the normalization
# with a separate val file, val event val_idx[i] is event i of that file
np.savez(f'{model_dir}/window_origins.npz', origins=origins_all, window=np.array(window),
         train_idx=train_idx, val_idx=val_idx, S_scale=S_scale, wake_scale=wake_scale,
         **({'bg_scale': bg_scale} if bg_input else {}),
         **({'val_file_dir': val_source['hdf5_dir'],
             'val_file_names': np.array(val_source['hdf5_files'])} if n_val_file else {}))

if seed is not None:
    torch.manual_seed(seed)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
log(f'Using device: {device}')

# index by global event number instead of copying the train/val subsets
S_t    = torch.from_numpy(S_all)
wake_t = torch.from_numpy(wake_all)
bg_t   = torch.from_numpy(bg_all) if bg_input else None

min_cutoff = int(round(min_cutoff_frac * (ntau - 1)))

# ---------------------------------------------------------------------------
# model / optimizer
# ---------------------------------------------------------------------------
model = build_wake_model(cfg, device)
log(f'Model memory usage: {calculate_model_memory(model):.2f} MB')

optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
mse_loss = torch.nn.MSELoss()


reset_peak_memory(cuda=True)
rng = np.random.default_rng(0)

for epoch in range(n_epochs):
    model.train()
    t_ep = perf_counter()
    order = rng.permutation(n_train)
    running = 0.0
    for pos in order:
        cutoff = int(rng.integers(min_cutoff, ntau))
        x, y, mask = causal_batch(S_t, wake_t, train_idx[pos], cutoff, device, bg_t)
        optimizer.zero_grad()
        pred = model(x)
        loss = mse_loss(pred * mask, y * mask)
        loss.backward()
        optimizer.step()
        running += loss.item()
    scheduler.step()
    log(f'[{epoch}] time={perf_counter() - t_ep:.2f}, avg_mse={running / n_train:.4g}')

    if epoch % eval_interval == 0 or epoch == n_epochs - 1:
        model.eval()
        eval_mse = []
        with torch.no_grad():
            for gi in val_idx:
                cutoff = int(rng.integers(min_cutoff, ntau))
                x, y, mask = causal_batch(S_t, wake_t, gi, cutoff, device, bg_t)
                pred = model(x)
                eval_mse.append(mse_loss(pred * mask, y * mask).item())
        log(f'Eval: mse={np.mean(eval_mse):.4g}')

    checkpoint_freq = cfg.get('checkpoint_freq', None)
    if checkpoint_freq and (epoch + 1) % checkpoint_freq == 0:
        torch.save(model.state_dict(), f'{model_dir}/checkpoint_epoch{epoch+1}_state_dict.pt')
        log(f'checkpoint saved: {model_dir}/checkpoint_epoch{epoch+1}_state_dict.pt')

torch.save(model.state_dict(), f'{model_dir}/last_model_state_dict.pt')
log(f'saved {model_dir}/last_model_state_dict.pt')
log_peak_memory(log, cuda=True)
log(f'\ntotal time: {perf_counter() - t0:.1f}s')
