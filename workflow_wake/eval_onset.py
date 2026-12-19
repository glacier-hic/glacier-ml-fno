#!/usr/bin/env python3
"""Onset check of a wake run (train.py): the causal prediction at every tau
frame, on the run's validation events, on the full grid.

For every val event and every frame idx, the input is truncated after idx and
the prediction at idx is compared with the truth: RMS of the energy-density
wake (pred and true), and their spatial correlation. The model only predicts
inside each event's droplet window; outside it the prediction is taken to be
exactly zero. The windowed prediction is pasted back into a zero full-grid
volume and every RMS is computed over the full 64x64x32 volume. (Truth outside
the window is NOT zeroed: any wake the window misses counts against the model.)

Writes onset_<run>/: onset_curves.npz (tau, val_idx, pred_amp, true_amp, corr:
what compare_runs.py and plot_performance.py read), causal_onset_check.png and
eta-midplane snapshots of the first three val events.

Usage (from workflow_wake/; paths in the config resolve against the working
directory):
  python eval_onset.py --config config_<name>.yaml
"""
import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filters of the bank files)
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from glacierfno.wake.model import eval_dir, load_wake_run
from glacierfno.wake.window import GRID_KEYS, resolve_hdf5_files

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('--config', required=True, help="the run's training config")
args = parser.parse_args()

with open(args.config) as f:
    tcfg = yaml.safe_load(f)

BANK = Path(tcfg['hdf5_dir'])
odir = eval_dir(tcfg, 'onset')
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model, win = load_wake_run(tcfg, device)
print(f'Loaded checkpoint: {sum(p.numel() for p in model.parameters()):,} params')


def _slice(v):
    return slice(None) if v is None else slice(*v)


xyslice  = _slice(tcfg.get('xyslice',  [None, -1]))
etaslice = _slice(tcfg.get('etaslice', [None, -1]))
tauslice = _slice(tcfg.get('tauslice', [None, None]))
nevents_in = tcfg.get('nevents_in', -1)

origins, window, val_indices = win['origins'], tuple(int(w) for w in win['window']), win['val_idx']
wx, wy, we = window
# per-channel normalization scales (all ones for runs trained without normalize)
S_scale    = win['S_scale'][:, None, None, None, None] if 'S_scale' in win else 1.0
wake_scale = win['wake_scale'][:, None, None, None, None] if 'wake_scale' in win else 1.0
# bg_input runs also take the background evolution arr_bg as channels 4-7
bg_input   = bool(tcfg.get('bg_input', False))
bg_scale   = win['bg_scale'][:, None, None, None, None] if bg_input else None

# ---------------------------------------------------------------------------
# reload the pilot events on the FULL grid (needed for full-volume truth)
# ---------------------------------------------------------------------------
if 'val_file_names' in win:
    # val events live in their own file (config key val_cache_file): val
    # event k is event k of that file, so read it whole, in file order
    val_dir, val_files, val_global = Path(str(win['val_file_dir'])), [str(n) for n in win['val_file_names']], set()
    nevents_in = -1
else:
    val_dir, val_files, val_global = BANK, resolve_hdf5_files(BANK, tcfg['hdf5_files']), set(val_indices)

# which (file, event) pairs are val events; keep the original global indexing
to_read, n_loaded = [], 0
for fn in val_files:
    if nevents_in > 0 and n_loaded >= nevents_in:
        break
    with h5py.File(val_dir / fn, 'r') as f:
        n_file = f['arr'].shape[0]
        if n_loaded == 0:
            grid = {k: float(f.attrs[k]) for k in GRID_KEYS}
            cropped = f['arr'][0:1, :, xyslice, xyslice, etaslice, tauslice].shape[1:]
    n_take = n_file if nevents_in <= 0 else min(n_file, nevents_in - n_loaded)
    to_read += [(fn, e) for e in range(n_take) if not val_global or n_loaded + e in val_global]
    n_loaded += n_take

# one event at a time into preallocated arrays: a full-file read holds every
# event uncropped (all 145 frames), ~39 GB per array for 120 events
S_full    = np.empty((len(to_read),) + cropped, np.float32)   # (n_val, 4, 64, 64, 32, T)
wake_full = np.empty_like(S_full)
bg_full   = np.empty_like(S_full) if bg_input else None
crop = (slice(None), xyslice, xyslice, etaslice, tauslice)
for k, (fn, e) in enumerate(to_read):
    with h5py.File(val_dir / fn, 'r') as f:
        S_full[k] = f['source']['S'][e][crop]
        bg_k = f['arr_bg'][e][crop]
        wake_full[k] = f['arr'][e][crop] - bg_k
        if bg_input:
            bg_full[k] = bg_k
ntau = S_full.shape[-1]
print(f'val events: {list(val_indices)}  full-grid shape {wake_full.shape}  window {window}')

def predict_full(k, cutoff=None):
    """Windowed prediction for val event k, pasted into a zero full-grid volume."""
    ix, iy, ie = origins[val_indices[k]]
    x = S_full[k, :, ix:ix + wx, iy:iy + wy, ie:ie + we] / S_scale
    if bg_input:
        x = np.concatenate([x, bg_full[k, :, ix:ix + wx, iy:iy + wy, ie:ie + we] / bg_scale])
    x = torch.from_numpy(x[None].astype(np.float32))
    if cutoff is not None:
        x[..., cutoff + 1:] = 0.0
    with torch.no_grad():
        p = model(x.to(device)).cpu().numpy()[0] * wake_scale
    out = np.zeros_like(wake_full[k])
    out[:, ix:ix + wx, iy:iy + wy, ie:ie + we] = p
    return out


# ---------------------------------------------------------------------------
# metric 1: full-info single-shot ratio (kept for continuity; the input then
# includes the whole future source, so it is not the causal number)
# ---------------------------------------------------------------------------
sq_err = sum(np.sum((predict_full(k)[0] - wake_full[k, 0]).astype(np.float64)**2)
             for k in range(len(val_indices)))
rmse  = np.sqrt(sq_err / wake_full[:, 0].size)
scale = np.sqrt(np.mean(wake_full[:, 0].astype(np.float64)**2))
print(f'[full-info] energy-density wake RMSE: {rmse:.4g}  true wake RMS: {scale:.4g}  '
     f'ratio: {rmse/scale:.3f}')

# fraction of the val events' summed |wake| that falls inside their windows
in_win = sum(np.abs(wake_full[k, 0, ix:ix + wx, iy:iy + wy, ie:ie + we]).sum()
             for k, (ix, iy, ie) in enumerate(origins[val_indices]))
print(f'fraction of |wake| inside windows (val): {in_win / np.abs(wake_full[:, 0]).sum():.4f}')

# ---------------------------------------------------------------------------
# metric 2 (the one that matters): causal onset check at EVERY tau index.
# Input truncated at idx, read the prediction at idx, RMS over the full grid.
# ---------------------------------------------------------------------------
pred_amp = np.zeros((len(val_indices), ntau))
true_amp = np.zeros((len(val_indices), ntau))
corr     = np.zeros((len(val_indices), ntau))
for k in range(len(val_indices)):
    for idx in range(ntau):
        p = predict_full(k, cutoff=idx)[0, ..., idx]
        t = wake_full[k, 0, ..., idx]
        pred_amp[k, idx] = np.sqrt(np.mean(p**2))
        true_amp[k, idx] = np.sqrt(np.mean(t**2))
        denom = np.sqrt((p**2).sum() * (t**2).sum())
        corr[k, idx] = (p * t).sum() / denom if denom > 0 else np.nan

tau_coords = grid['tau_min'] + grid['dtau'] * (1 + np.arange(ntau))
check_indices = sorted(set(int(round(f * (ntau - 1))) for f in
                           [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))
print('\ntau (fm/c)   true RMS(eps)   pred RMS(eps) [causal]   pred/true   spatial corr')
for idx in check_indices:
    t, p = true_amp[:, idx].mean(), pred_amp[:, idx].mean()
    print(f'{tau_coords[idx]:8.2f}   {t:12.4g}   {p:12.4g}   '
         f'{p / t if t > 0 else float("nan"):10.3f}   {np.nanmean(corr[:, idx]):8.3f}')

np.savez(odir / 'onset_curves.npz', tau=tau_coords, val_idx=val_indices, pred_amp=pred_amp,
         true_amp=true_amp, corr=corr)

fig, (ax, axc) = plt.subplots(2, 1, figsize=(7, 7), sharex=True,
                              gridspec_kw={'height_ratios': [3, 1.3]})
ax.plot(tau_coords, true_amp.mean(0), '-', color='black', label='true wake RMS')
ax.plot(tau_coords, pred_amp.mean(0), '-', color='crimson',
        label=f'windowed pred (h={tcfg["hidden_channels"]}, causal input)')
ax.axvline(0.5 + 1.0, color='gray', linestyle=':', label='tau0 + tau_delay')
ax.set_ylabel('RMS energy-density wake [GeV/fm^3]\n(over full 64x64x32 grid)')
ax.set_title(f'Droplet-windowed causal source->wake: onset check\n'
            f'(window {window}, pad {tcfg.get("domain_padding")}, full-info ratio={rmse/scale:.2f})')
ax.legend(fontsize=8)
axc.plot(tau_coords, np.nanmean(corr, 0), '-', color='crimson')
axc.axhline(0, color='gray', lw=0.5)
axc.set_ylim(-0.2, 1.0)
axc.set_ylabel('spatial corr\n(pred vs true)')
axc.set_xlabel('tau (fm/c)')
fig.savefig(odir / 'causal_onset_check.png', dpi=130, bbox_inches='tight')
plt.close(fig)
print(f'\nsaved {odir / "causal_onset_check.png"}')

# ---------------------------------------------------------------------------
# spatial snapshots (eta midplane of the window), causal inputs
# ---------------------------------------------------------------------------
i_taus = [check_indices[2], check_indices[len(check_indices) // 2], check_indices[-1]]
for k in range(min(3, len(val_indices))):
    ix, iy, ie = origins[val_indices[k]]
    ieta = ie + we // 2
    extent = [grid['x_min'] + ix * grid['dx'], grid['x_min'] + (ix + wx) * grid['dx'],
              grid['y_min'] + iy * grid['dy'], grid['y_min'] + (iy + wy) * grid['dy']]
    truth = [wake_full[k, 0, ix:ix + wx, iy:iy + wy, ieta, it] for it in i_taus]
    preds = [predict_full(k, cutoff=it)[0, ix:ix + wx, iy:iy + wy, ieta, it] for it in i_taus]
    vmax = max(1e-6, np.abs(np.stack(truth)).max())
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for col, it in enumerate(i_taus):
        im = axes[0, col].imshow(truth[col].T, origin='lower', cmap='RdBu_r',
                                 vmin=-vmax, vmax=vmax, extent=extent)
        axes[0, col].set_title(f'true wake  tau={tau_coords[it]:.2f} fm/c')
        axes[1, col].imshow(preds[col].T, origin='lower', cmap='RdBu_r',
                            vmin=-vmax, vmax=vmax, extent=extent)
        axes[1, col].set_title(f'pred wake (causal)  tau={tau_coords[it]:.2f} fm/c')
        axes[0, col].set_xlabel('x [fm]'); axes[1, col].set_xlabel('x [fm]')
    axes[0, 0].set_ylabel('y [fm]'); axes[1, 0].set_ylabel('y [fm]')
    fig.colorbar(im, ax=axes[:, -1], shrink=0.8, label='delta eps [GeV/fm^3]')
    fig.suptitle(f'Droplet-windowed causal source->wake -- val event {k}')
    fig.savefig(odir / f'causal_wake_event{k}_eps.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'saved {odir / f"causal_wake_event{k}_eps.png"}')

print('Done.')
