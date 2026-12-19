#!/usr/bin/env python3
"""Performance summary plots for a wake run (train.py), on its held-out val events.

Figures (in performance_<run>/):
  1_amplitude_vs_tau.png      mean wake RMS, truth vs model (+ an older model), ratio panel
  2_correlation_vs_tau.png    per-event spatial correlation, median and 16-84% band
  3_model_history.png         pred/true and correlation vs tau across runs (--history; skipped without)
  4_per_event.png             per-event distributions; dependence on deposited energy / lobes
  5_channels_vs_tau.png       all four channels (eps, vx, vy, vz): pred/true and correlation
  6_snapshot_<kind>.png       truth / pred / residual at four tau, eta-summed energy density,
                              for the best, median and worst val event (by correlation)
  7_channels_snapshot.png     all four channels at tau = 4.5, median event, eta slice

Figures 1-4 use the onset_curves.npz eval_onset.py writes to onset_<run>/ (full 64x64x32
grid, energy density): run it first. Figures 5-7 run the model on the window cache, so
they are scored inside each event's window.

Usage (from workflow_wake/; paths in the config resolve against the working directory):
  python plot_performance.py --config config_<name>.yaml --label "current" \
      --older onset_<older run> --older-label "older" \
      --history onset_<run a>="label a" onset_<run b>="label b"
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

from glacierfno.wake.data import val_cache_index
from glacierfno.wake.model import eval_dir, load_wake_run

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('--config', required=True, help="the run's training config")
parser.add_argument('--label', default='current model', help='legend label of the run')
parser.add_argument('--older', default=None,
                    help='onset_<run>/ dir of a model to compare against in figures 1-2')
parser.add_argument('--older-label', default='older model')
parser.add_argument('--history', nargs='*', default=[], metavar='DIR=LABEL',
                    help='onset_<run>/ dirs (and labels) for figure 3')
args = parser.parse_args()

# house colors by role (ROOT kOrange+7 / kAzure+1 / kViolet+1; 4th = aqua), validated
# with the dataviz validator: normal-vision dE >= 22, CVD dE >= 9 on white
C_TRUTH, C_MODEL, C_OLDER, C_ALT = '#ff6600', '#3399ff', '#9933ff', '#1baf7a'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2})
CHANNELS = ['energy density ε', 'v$_x$', 'v$_y$', 'v$_z$']

tcfg = yaml.safe_load(open(args.config))
run_dir = eval_dir(tcfg, 'onset')                           # onset_curves.npz of eval_onset.py
odir = eval_dir(tcfg, 'performance')
rng = np.random.default_rng(0)


def load_curves(path):
    return dict(np.load(Path(path) / 'onset_curves.npz'))


def boot_ratio(pred, true, n=1000):
    """ratio of event-mean curves, with a 68% bootstrap band over events."""
    idx = rng.integers(0, len(pred), (n, len(pred)))
    r = pred[idx].mean(1) / np.where(true[idx].mean(1) > 0, true[idx].mean(1), np.nan)
    return pred.mean(0) / np.where(true.mean(0) > 0, true.mean(0), np.nan), *np.nanpercentile(r, [16, 84], axis=0)


def band(ax, x, lo, hi, color):
    ax.fill_between(x, lo, hi, color=color, alpha=0.22, lw=0)


cur = load_curves(run_dir)
old = load_curves(args.older) if args.older else None
tau, nval = cur['tau'], len(cur['val_idx'])
onset = 0.5 + 1.0                                           # tau0 + liquefier tau_delay

# ---------------------------------------------------------------------------
# 1. amplitude vs tau, ratio panel
# ---------------------------------------------------------------------------
fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True,
                              gridspec_kw={'height_ratios': [2.2, 1], 'hspace': 0.08})
for d, c, ls, lab in [(cur, C_MODEL, '-', args.label)] + ([(old, C_OLDER, '--', args.older_label)] if old else []):
    m, se = d['pred_amp'].mean(0), d['pred_amp'].std(0) / np.sqrt(nval)
    ax.plot(tau, m, color=c, ls=ls, label=f'FNO: {lab}')
    band(ax, tau, m - se, m + se, c)
    r, lo, hi = boot_ratio(d['pred_amp'], d['true_amp'])
    axr.plot(tau, r, color=c, ls=ls)
    band(axr, tau, lo, hi, c)
m, se = cur['true_amp'].mean(0), cur['true_amp'].std(0) / np.sqrt(nval)
ax.plot(tau, m, color=C_TRUTH, label='FastHydro truth')
band(ax, tau, m - se, m + se, C_TRUTH)
for a in (ax, axr):
    a.axvline(onset, color=MUTED, ls=':', lw=1)
ax.text(onset + 0.05, ax.get_ylim()[1] * 0.04, 'τ$_0$ + τ$_{delay}$', color=MUTED, fontsize=8)
ax.set_ylabel('RMS wake Δε [GeV/fm³]\n(event mean, full 64×64×32 grid)')
ax.legend(loc='lower right')
ax.set_title(f'Wake amplitude vs τ: {nval} held-out events (bands: ±1 s.e. / 68% bootstrap)',
             fontsize=10, loc='left')
axr.axhline(1, color=MUTED, ls='--', lw=1)
axr.set_ylim(0.3, 1.2)
axr.set_ylabel('pred / true')
axr.set_xlabel('τ [fm/c]')
fig.savefig(odir / '1_amplitude_vs_tau.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. spatial correlation vs tau
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4))
valid = tau >= 1.2
for d, c, ls, lab in [(cur, C_MODEL, '-', args.label)] + ([(old, C_OLDER, '--', args.older_label)] if old else []):
    cc = d['corr'][:, valid]
    ax.plot(tau[valid], np.nanmedian(cc, 0), color=c, ls=ls, label=f'FNO: {lab}')
    band(ax, tau[valid], *np.nanpercentile(cc, [16, 84], axis=0), c)
ax.axvline(onset, color=MUTED, ls=':', lw=1)
ax.set_ylim(0.5, 1.0)
ax.set_xlim(tau[0], tau[-1])
ax.set_xlabel('τ [fm/c]')
ax.set_ylabel('spatial correlation, pred vs true Δε')
ax.set_title(f'Per-event spatial correlation: median and 16–84% band over {nval} events',
             fontsize=10, loc='left')
ax.legend(loc='lower left')
fig.savefig(odir / '2_correlation_vs_tau.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. model history: pred/true and corr vs tau across the bank runs
# ---------------------------------------------------------------------------
HIST_STYLES = [(C_OLDER, '--'), (C_ALT, '-.'), (C_MODEL, '-'), (C_MODEL, ':')]
hist = [(*h.split('=', 1), *HIST_STYLES[i % len(HIST_STYLES)]) for i, h in enumerate(args.history)]
hist = [(path, c, ls, lab) for path, lab, c, ls in hist]
fig, (ax, axc) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True,
                              gridspec_kw={'hspace': 0.08})
for path, c, ls, lab in hist:
    if not (Path(path) / 'onset_curves.npz').exists():
        print(f'figure 3: no {path}/onset_curves.npz, skipped')
        continue
    d = load_curves(path)
    ax.plot(tau, d['pred_amp'].mean(0) / d['true_amp'].mean(0), color=c, ls=ls, label=lab)
    axc.plot(tau[valid], np.nanmean(d['corr'][:, valid], 0), color=c, ls=ls)
for a in (ax, axc):
    a.axvline(onset, color=MUTED, ls=':', lw=1)
ax.axhline(1, color=MUTED, ls='--', lw=1)
ax.set_ylim(0.3, 1.15)
ax.set_ylabel('pred / true RMS Δε')
ax.legend(loc='lower left', ncol=2)
ax.set_title(f'Model history on the {nval}-event val set', fontsize=10, loc='left')
axc.set_ylim(0.6, 1.0)
axc.set_ylabel('mean spatial correlation')
axc.set_xlabel('τ [fm/c]')
if hist:
    fig.savefig(odir / '3_model_history.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# per-event metrics + event properties (deposited energy, lobe count)
# ---------------------------------------------------------------------------
late = tau > 2.2
ev_ratio = cur['pred_amp'][:, late].sum(1) / cur['true_amp'][:, late].sum(1)
ev_corr = np.nanmean(cur['corr'][:, valid], 1)
val_idx = cur['val_idx']

# each val event's source file and event number, from the window cache
cache_path, local = val_cache_index(tcfg, {'val_idx': val_idx})
with h5py.File(cache_path, 'r') as g:
    hdf5_dir = Path(g.attrs['hdf5_dir'])
    sources = [(g['event_file'][i].decode(), int(g['event_index'][i])) for i in local]


E_dep = np.empty(nval)
droplets = {}
for k, (fn, e) in enumerate(sources):
    with h5py.File(hdf5_dir / fn, 'r') as f:
        E_dep[k] = f['diag/E_droplets'][e]
        off = f['source/offsets'][:]
        droplets[k] = f['source/droplets'][off[e]:off[e + 1]]


def n_lobes(dr, link=1.5, min_frac=0.15):
    """droplet clusters in xy (single linkage) holding > min_frac of the deposited energy"""
    from scipy.cluster.hierarchy import fcluster, linkage
    d = dr[dr[:, 4] > 0]
    if len(d) < 2:
        return 1
    lab = fcluster(linkage(d[:, 1:3], 'single'), t=link, criterion='distance')
    frac = np.array([d[lab == l, 4].sum() for l in np.unique(lab)]) / d[:, 4].sum()
    return max(1, int((frac > min_frac).sum()))


lobes = np.array([n_lobes(droplets[k]) for k in range(nval)])

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={'wspace': 0.3})
axs[0].hist(ev_corr, bins=np.linspace(0.75, 1.0, 26), color=C_MODEL, rwidth=0.85)
axs[0].axvline(np.median(ev_corr), color=INK, ls='--', lw=1)
axs[0].set_xlabel('mean spatial correlation, τ ≥ 1.2')
axs[0].set_ylabel('events')
axs[0].set_title(f'Per-event correlation (median {np.median(ev_corr):.3f})', fontsize=10, loc='left')
axs[1].hist(ev_ratio, bins=np.linspace(0.6, 1.4, 33), color=C_MODEL, rwidth=0.85)
axs[1].axvline(1, color=INK, ls='--', lw=1)
axs[1].set_xlabel('pred / true RMS Δε, summed over τ > 2.2')
axs[1].set_title(f'Per-event amplitude (median {np.median(ev_ratio):.3f})', fontsize=10, loc='left')
for nl, mk in [(1, 'o'), (2, 's'), (3, '^')]:
    sel = np.minimum(lobes, 3) == nl
    axs[2].scatter(E_dep[sel], ev_corr[sel], s=28, marker=mk, color=C_MODEL, alpha=0.75,
                   edgecolors='white', linewidths=0.6,
                   label=f'{nl}{"+" if nl == 3 else ""} lobe{"s" if nl > 1 else ""} (n={sel.sum()}, '
                         f'median {np.median(ev_corr[sel]):.3f})')
axs[2].set_xlabel('energy deposited by droplets [GeV]')
axs[2].set_ylabel('mean spatial correlation, τ ≥ 1.2')
axs[2].set_title('Correlation vs deposited energy and lobe count', fontsize=10, loc='left')
axs[2].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=1)
fig.suptitle(f'{args.label}: per-event spread over {nval} held-out events', x=0.07, ha='left',
             fontsize=11, y=1.02)
fig.savefig(odir / '4_per_event.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# model + window cache for figures 5-7
# ---------------------------------------------------------------------------
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model, win = load_wake_run(tcfg, device)
S_scale = win['S_scale'][:, None, None, None, None]
wake_scale = win['wake_scale'][:, None, None, None, None]
bg_input = bool(tcfg.get('bg_input', False))          # + background evolution as channels 4-7

with h5py.File(cache_path, 'r') as g:
    S_val = np.stack([g['S'][i] for i in local])       # (nval, 4, wx, wy, we, T), raw units
    # normalized model input: S (and the background, for bg_input runs)
    X_val = (S_val / S_scale).astype(np.float32)
    if bg_input:
        X_val = np.concatenate([X_val, np.stack([g['bg'][i] for i in local]) /
                                win['bg_scale'][:, None, None, None, None]], axis=1).astype(np.float32)
    W_val = np.stack([g['wake'][i] for i in local])
    grid = {k: float(g.attrs[k]) for k in ('x_min', 'dx', 'y_min', 'dy')}


def predict(k, cutoff):
    x = torch.from_numpy(X_val[k][None].copy())
    x[..., cutoff + 1:] = 0.0
    with torch.no_grad():
        return model(x.to(device)).cpu().numpy()[0] * wake_scale


# 5. every channel, every 0.5 fm/c
t_idx = np.arange(9, len(tau), 5)                          # tau = 1.5, 2.0, ..., 6.5
ch_pred = np.zeros((nval, 4, len(t_idx)))
ch_true = np.zeros_like(ch_pred)
ch_corr = np.full_like(ch_pred, np.nan)
for k in range(nval):
    for j, it in enumerate(t_idx):
        p, t = predict(k, it)[..., it], W_val[k][..., it]
        for c in range(4):
            ch_pred[k, c, j] = np.sqrt(np.mean(p[c]**2))
            ch_true[k, c, j] = np.sqrt(np.mean(t[c]**2))
            den = np.sqrt((p[c]**2).sum() * (t[c]**2).sum())
            if den > 0:
                ch_corr[k, c, j] = (p[c] * t[c]).sum() / den
np.savez(odir / 'channel_metrics.npz', tau=tau[t_idx], pred=ch_pred, true=ch_true, corr=ch_corr)

fig, axs = plt.subplots(2, 4, figsize=(14, 5.5), sharex=True, sharey='row',
                        gridspec_kw={'hspace': 0.1, 'wspace': 0.08})
for c in range(4):
    r, lo, hi = boot_ratio(ch_pred[:, c], ch_true[:, c])
    axs[0, c].plot(tau[t_idx], r, color=C_MODEL)
    band(axs[0, c], tau[t_idx], lo, hi, C_MODEL)
    axs[0, c].axhline(1, color=MUTED, ls='--', lw=1)
    axs[0, c].set_title(CHANNELS[c], fontsize=10)
    axs[1, c].plot(tau[t_idx], np.nanmedian(ch_corr[:, c], 0), color=C_MODEL)
    band(axs[1, c], tau[t_idx], *np.nanpercentile(ch_corr[:, c], [16, 84], axis=0), C_MODEL)
    axs[1, c].set_xlabel('τ [fm/c]')
axs[0, 0].set_ylim(0.6, 1.2)
axs[1, 0].set_ylim(0.5, 1.0)
axs[0, 0].set_ylabel('pred / true RMS\n(68% bootstrap)')
axs[1, 0].set_ylabel('spatial correlation\n(median, 16–84%)')
fig.suptitle(f'{args.label}: all four output channels, {nval} held-out events '
             f'(scored inside the droplet window)', x=0.07, ha='left', fontsize=11)
fig.savefig(odir / '5_channels_vs_tau.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# 6. snapshots: best / median / worst event by correlation
wx, wy, we = (int(w) for w in win['window'])
order = np.argsort(ev_corr)
picks = {'worst': order[0], 'median': order[nval // 2], 'best': order[-1]}
SNAP_TAU = [1.8, 3.0, 4.5, 6.4]
s_idx = [int(np.argmin(abs(tau - t))) for t in SNAP_TAU]
for kind, k in picks.items():
    ix, iy, _ = win['origins'][val_idx[k]]
    extent = [grid['x_min'] + ix * grid['dx'], grid['x_min'] + (ix + wx) * grid['dx'],
              grid['y_min'] + iy * grid['dy'], grid['y_min'] + (iy + wy) * grid['dy']]
    truth = [W_val[k][0, ..., it].sum(2) for it in s_idx]
    preds = [predict(k, it)[0, ..., it].sum(2) for it in s_idx]
    vmax = np.abs(np.stack(truth)).max()
    fig, axs = plt.subplots(3, 4, figsize=(15, 9.6), sharex=True, sharey=True,
                            gridspec_kw={'hspace': 0.18, 'wspace': 0.06})
    dr = droplets[k]
    for j, it in enumerate(s_idx):
        d = dr[(dr[:, 0] <= tau[it]) & (dr[:, 4] > 0)]
        cc = cur['corr'][k, it]
        for r, (img, lab) in enumerate([(truth[j], 'truth'), (preds[j], 'FNO'),
                                        (preds[j] - truth[j], 'FNO − truth')]):
            im = axs[r, j].imshow(img.T, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                                  extent=extent)
            axs[r, j].scatter(d[:, 1], d[:, 2], s=10 + 30 * d[:, 4] / dr[:, 4].max(),
                              facecolors='none', edgecolors=INK, lw=0.6)
            axs[r, j].grid(False)
            axs[r, j].set_title(f'{lab}, τ = {tau[it]:.1f}' + (f'  (corr {cc:.2f})' if r == 1 else ''),
                                fontsize=9)
        axs[2, j].set_xlabel('x [fm]')
        axs[2, j].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, prune='both'))
    for r in range(3):
        axs[r, 0].set_ylabel('y [fm]')
    fig.colorbar(im, ax=axs, shrink=0.6, label='η-summed Δε [GeV/fm³] (same scale in every panel)')
    fn, e = sources[k]
    fig.suptitle(f'{kind.capitalize()} held-out event by correlation: bank event {val_idx[k]} '
                 f'({fn} #{e}), mean corr {ev_corr[k]:.3f}, deposited {E_dep[k]:.1f} GeV; '
                 f'circles = droplets deposited so far', x=0.07, ha='left', fontsize=11)
    fig.savefig(odir / f'6_snapshot_{kind}.png', dpi=120, bbox_inches='tight')
    plt.close(fig)

# 7. all four channels at tau = 4.5, median event, eta slice through the window middle
k = picks['median']
it = int(np.argmin(abs(tau - 4.5)))
ix, iy, _ = win['origins'][val_idx[k]]
extent = [grid['x_min'] + ix * grid['dx'], grid['x_min'] + (ix + wx) * grid['dx'],
          grid['y_min'] + iy * grid['dy'], grid['y_min'] + (iy + wy) * grid['dy']]
p, t = predict(k, it)[..., we // 2, it], W_val[k][..., we // 2, it]
fig, axs = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True, sharey=True,
                        gridspec_kw={'hspace': 0.15, 'wspace': 0.25})
for c in range(4):
    vmax = np.abs(t[c]).max()
    for r, (img, lab) in enumerate([(t[c], 'truth'), (p[c], 'FNO')]):
        im = axs[r, c].imshow(img.T, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax, extent=extent)
        axs[r, c].grid(False)
        axs[r, c].set_title(f'{CHANNELS[c]}: {lab}', fontsize=9)
    fig.colorbar(im, ax=axs[:, c], shrink=0.75)
    axs[1, c].set_xlabel('x [fm]')
axs[0, 0].set_ylabel('y [fm]')
axs[1, 0].set_ylabel('y [fm]')
fig.suptitle(f'All channels at τ = {tau[it]:.1f} fm/c, η slice through the window centre: '
             f'median event (bank event {val_idx[k]}); Δε in GeV/fm³, velocities dimensionless',
             x=0.07, ha='left', fontsize=11)
fig.savefig(odir / '7_channels_snapshot.png', dpi=120, bbox_inches='tight')
plt.close(fig)

print(f'saved figures to {odir}/')
print(f'median per-event corr {np.median(ev_corr):.3f}, late ratio {np.median(ev_ratio):.3f}')
for c in range(4):
    print(f'{CHANNELS[c]:18s} pred/true (event-mean) {ch_pred[:, c].mean() / ch_true[:, c].mean():.3f}  '
          f'median corr {np.nanmedian(ch_corr[:, c]):.3f}')
