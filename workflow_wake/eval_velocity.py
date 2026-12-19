#!/usr/bin/env python3
"""Velocity-wake evaluation of wake runs (train.py): how well the predicted medium velocity
perturbation dv = v_jet - v_bg (channels 1-3: Cartesian lab vx, vy, vz) matches
FastHydro, on the held-out events.

Components are taken in each event's JET frame, so the numbers mean the same
thing for every bank (all jets along +x, or random directions):
    dv_par   transverse, along the jet's azimuth phi (from shower/initiators)
    dv_perp  transverse, perpendicular to it
    dv_z     longitudinal (lab z)
Per event and tau (causal input: source truncated at that frame) it records
    RMS pred and true of each component, and their spatial correlation
    vector correlation   sum(p.t) / sqrt(sum|p|^2 sum|t|^2) over the 3-vector field
    relative L2 error    sqrt(sum|p - t|^2 / sum|t|^2)
    direction error      |t|^2-weighted mean angle between p and t, over cells
                         with |t| > 5% of that frame's max |t| (degrees)
    peak |dv|            max over cells, pred and true
    integrated dv_par    sum over cells, pred and true (net flow along the jet)
Scored inside each event's droplet window (from the window cache); dv is zero
outside the medium, and the window holds >= 99.4% of |dv| on the original bank
(40x32x16) and 95.7-99.8% per component on the random-direction bank (40x40).

Several configs can be given; the first is the "current" model, the rest are
overlaid for comparison. Metrics are cached in velocity_<run>/velocity_metrics.npz
(use --force to recompute).

Usage (from workflow_wake/; paths in the configs resolve against the working
directory):
  python eval_velocity.py --config config_<current>.yaml --label "current" \
      --config config_<older>.yaml --label "older"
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
from glacierfno.wake.model import eval_dir, load_wake_run, run_name

parser = argparse.ArgumentParser()
parser.add_argument('--config', action='append', required=True,
                    help='training config(s); the first is the current model')
parser.add_argument('--label', action='append', default=None,
                    help='legend label per config (default: derived from the config name)')
parser.add_argument('--tau-stride', type=int, default=1, help='evaluate every n-th tau frame')
parser.add_argument('--batch', type=int, default=6, help='causal cutoffs per forward pass')
parser.add_argument('--force', action='store_true', help='recompute cached metrics')
args = parser.parse_args()

# house colors by role: current model azure, older violet, third aqua; truth orange
C_TRUTH, COLORS, STYLES = '#ff6600', ['#3399ff', '#9933ff', '#1baf7a'], ['-', '--', '-.']
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2})
COMP = ['Δv$_\\parallel$ (along jet)', 'Δv$_\\perp$ (transverse, ⊥ jet)', 'Δv$_z$ (longitudinal)']
DIR_FRAC = 0.05
assert len(args.config) <= len(COLORS), f'at most {len(COLORS)} configs'
rng = np.random.default_rng(0)


def default_label(name):
    lab = name.replace('_causal_wake_windowed_', ' ').replace('_norm', '')
    return lab.replace('h32_', 'h32 ').replace('taupad25', 'τ pad 0.25').replace('_', ' ')


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def load_val(tcfg, win):
    """val events from the window cache(s): normalized model input X (S, plus
    the background evolution for bg_input runs), wake (raw units), jet azimuth
    and rapidity (from shower/initiators of the source file)."""
    path, local = val_cache_index(tcfg, win)
    with h5py.File(path, 'r') as g:
        X = (np.stack([g['S'][i] for i in local]) / win['S_scale'][:, None, None, None, None]).astype(np.float32)
        if tcfg.get('bg_input', False):
            X = np.concatenate([X, np.stack([g['bg'][i] for i in local]) /
                                win['bg_scale'][:, None, None, None, None]], axis=1).astype(np.float32)
        W = np.stack([g['wake'][i] for i in local])
        src_dir = Path(g.attrs['hdf5_dir'])
        ev_file = [g['event_file'][i].decode() for i in local]
        ev_idx = [int(g['event_index'][i]) for i in local]
        grid = {k: float(g.attrs[k]) for k in ('x_min', 'dx', 'y_min', 'dy', 'tau_min', 'dtau')}
    phi, y = np.zeros(len(local)), np.zeros(len(local))
    for k, (fn, e) in enumerate(zip(ev_file, ev_idx)):
        with h5py.File(src_dir / fn, 'r') as f:
            off = f['shower/initiator_offsets'][:]
            ini = f['shower/initiators'][off[e]:off[e + 1]]
        px, py, pz, E = ini[:, 3:7].sum(0)                # one initiator per event in these banks
        phi[k], y[k] = np.arctan2(py, px), 0.5 * np.log((E + pz) / (E - pz))
    return X, W, phi, y, grid, ev_file, ev_idx


def jet_frame(v, phi):
    """(3, ...) lab (vx, vy, vz) -> (par, perp, z) for jet azimuth phi."""
    c, s = np.cos(phi), np.sin(phi)
    return np.stack([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])


def compute(config):
    tcfg = yaml.safe_load(open(config))
    name = run_name(tcfg)
    odir = eval_dir(tcfg, 'velocity')
    out = odir / 'velocity_metrics.npz'
    if out.exists() and not args.force:
        print(f'{name}: using cached {out}')
        return name, odir, dict(np.load(out))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model, win = load_wake_run(tcfg, device)
    X, W, phi, y, grid, ev_file, ev_idx = load_val(tcfg, win)
    wake_scale = win['wake_scale'][:, None, None, None, None]

    n, T = X.shape[0], X.shape[-1]
    t_idx = np.arange(0, T, args.tau_stride)
    tau = grid['tau_min'] + grid['dtau'] * (1 + t_idx)
    nt = len(t_idx)
    m = {k: np.full((n, nt), np.nan) for k in
         ('vec_corr', 'rel_l2', 'dir_err', 'peak_pred', 'peak_true', 'int_par_pred', 'int_par_true')}
    m['rms_pred'] = np.zeros((n, 3, nt))
    m['rms_true'] = np.zeros((n, 3, nt))
    m['corr'] = np.full((n, 3, nt), np.nan)
    for k in range(n):
        x0 = torch.from_numpy(X[k])
        for b in range(0, nt, args.batch):
            its = t_idx[b:b + args.batch]
            x = x0[None].repeat(len(its), 1, 1, 1, 1, 1)
            for j, it in enumerate(its):
                x[j, ..., it + 1:] = 0.0
            with torch.no_grad():
                pb = model(x.to(device)).cpu().numpy()
            for j, it in enumerate(its):
                jj = b + j
                p = jet_frame(pb[j, 1:, ..., it] * wake_scale[1:, ..., 0], phi[k])
                t = jet_frame(W[k, 1:, ..., it], phi[k])
                for c in range(3):
                    m['rms_pred'][k, c, jj] = np.sqrt(np.mean(p[c]**2))
                    m['rms_true'][k, c, jj] = np.sqrt(np.mean(t[c]**2))
                    den = np.sqrt((p[c]**2).sum() * (t[c]**2).sum())
                    if den > 0:
                        m['corr'][k, c, jj] = (p[c] * t[c]).sum() / den
                pp, tt = (p**2).sum(0), (t**2).sum(0)              # |p|^2, |t|^2 per cell
                if tt.sum() > 0:
                    m['vec_corr'][k, jj] = (p * t).sum() / np.sqrt(pp.sum() * tt.sum()) if pp.sum() > 0 else 0
                    m['rel_l2'][k, jj] = np.sqrt(((p - t)**2).sum() / tt.sum())
                    sel = tt > (DIR_FRAC * np.sqrt(tt.max()))**2
                    cosang = (p * t).sum(0)[sel] / np.sqrt(pp[sel] * tt[sel] + 1e-30)
                    m['dir_err'][k, jj] = np.degrees(np.average(np.arccos(np.clip(cosang, -1, 1)),
                                                                weights=tt[sel]))
                m['peak_pred'][k, jj], m['peak_true'][k, jj] = np.sqrt(pp.max()), np.sqrt(tt.max())
                m['int_par_pred'][k, jj], m['int_par_true'][k, jj] = p[0].sum(), t[0].sum()
        if k % 20 == 0:
            print(f'  {name}: event {k + 1}/{n}', flush=True)
    m.update(tau=tau, phi=phi, y=y, val_idx=win['val_idx'], ev_file=np.array(ev_file),
             ev_idx=np.array(ev_idx))
    np.savez(out, **m)
    return name, odir, m


runs = [compute(c) for c in args.config]
labels = args.label or [default_label(n) for n, _, _ in runs]
name0, odir, cur = runs[0]
tau, nval = cur['tau'], len(cur['phi'])
onset = 0.5 + 1.0                                           # tau0 + liquefier tau_delay


def boot_ratio(pred, true, n=1000):
    idx = rng.integers(0, len(pred), (n, len(pred)))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = pred[idx].mean(1) / true[idx].mean(1)
        return pred.mean(0) / true.mean(0), *np.nanpercentile(r, [16, 84], axis=0)


def band(ax, x, lo, hi, color):
    ax.fill_between(x, lo, hi, color=color, alpha=0.22, lw=0)


def vline(ax):
    ax.axvline(onset, color=MUTED, ls=':', lw=1)


valid = tau >= 1.2
title_sfx = f'{nval} held-out events, jet frame, scored in the droplet window'

# ---------------------------------------------------------------------------
# V1: per-component amplitude and correlation vs tau
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True, sharey='row',
                        gridspec_kw={'hspace': 0.1, 'wspace': 0.08})
for (name, _, d), lab, col, ls in zip(runs, labels, COLORS, STYLES):
    for c in range(3):
        r, lo, hi = boot_ratio(d['rms_pred'][:, c], d['rms_true'][:, c])
        axs[0, c].plot(tau[valid], r[valid], color=col, ls=ls, label=lab if c == 0 else None)
        band(axs[0, c], tau[valid], lo[valid], hi[valid], col)
        cc = d['corr'][:, c, valid]
        axs[1, c].plot(tau[valid], np.nanmedian(cc, 0), color=col, ls=ls)
        band(axs[1, c], tau[valid], *np.nanpercentile(cc, [16, 84], axis=0), col)
for c in range(3):
    axs[0, c].axhline(1, color=MUTED, ls='--', lw=1)
    axs[0, c].set_title(COMP[c], fontsize=10)
    axs[1, c].set_xlabel('τ [fm/c]')
    vline(axs[0, c]); vline(axs[1, c])
axs[0, 0].set_ylim(0.5, 1.3)
axs[1, 0].set_ylim(0.4, 1.0)
axs[0, 0].set_ylabel('pred / true RMS\n(68% bootstrap)')
axs[1, 0].set_ylabel('spatial correlation\n(median, 16–84%)')
axs[0, 0].legend(loc='lower left', fontsize=9)
fig.suptitle(f'Medium velocity wake by component: {title_sfx}', x=0.07, ha='left', fontsize=11)
fig.savefig(odir / 'V1_components_vs_tau.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# V2: vector-field metrics vs tau
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True, gridspec_kw={'hspace': 0.12, 'wspace': 0.22})
panels = [('vec_corr', 'vector correlation (median, 16–84%)', (0.4, 1.0), None),
          ('rel_l2', 'relative L2 error |p − t| / |t|\n(median, 16–84%)', (0, 1.0), None),
          ('dir_err', f'flow direction error [deg]\n(|Δv|²-weighted, |Δv| > {DIR_FRAC:.0%} of max)',
           (0, 60), None),
          ('peak', 'peak |Δv|: pred / true (68% bootstrap)', (0.5, 1.3), 1.0)]
for (name, _, d), lab, col, ls in zip(runs, labels, COLORS, STYLES):
    for ax, (key, ylab, ylim, ref) in zip(axs.flat, panels):
        if key == 'peak':
            r, lo, hi = boot_ratio(d['peak_pred'], d['peak_true'])
            ax.plot(tau[valid], r[valid], color=col, ls=ls, label=lab)
            band(ax, tau[valid], lo[valid], hi[valid], col)
        else:
            v = d[key][:, valid]
            ax.plot(tau[valid], np.nanmedian(v, 0), color=col, ls=ls, label=lab)
            band(ax, tau[valid], *np.nanpercentile(v, [16, 84], axis=0), col)
for ax, (key, ylab, ylim, ref) in zip(axs.flat, panels):
    ax.set_ylabel(ylab)
    ax.set_ylim(*ylim)
    vline(ax)
    if ref is not None:
        ax.axhline(ref, color=MUTED, ls='--', lw=1)
for ax in axs[1]:
    ax.set_xlabel('τ [fm/c]')
axs[0, 0].legend(loc='lower left', fontsize=9)
fig.suptitle(f'Velocity-wake vector field: {title_sfx}', x=0.07, ha='left', fontsize=11)
fig.savefig(odir / 'V2_vector_metrics_vs_tau.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# V3: per-event spread (current model)
# ---------------------------------------------------------------------------
late = tau >= 2.0
ev_vc = np.nanmean(cur['vec_corr'][:, late], 1)
ev_dir = np.nanmean(cur['dir_err'][:, late], 1)
ev_int = cur['int_par_pred'][:, late].sum(1) / cur['int_par_true'][:, late].sum(1)
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={'wspace': 0.3})
axs[0].hist(ev_vc, bins=np.linspace(0.5, 1.0, 26), color=COLORS[0], rwidth=0.85)
axs[0].axvline(np.median(ev_vc), color=INK, ls='--', lw=1)
axs[0].set_xlabel('mean vector correlation, τ ≥ 2')
axs[0].set_ylabel('events')
axs[0].set_title(f'Vector correlation (median {np.median(ev_vc):.3f})', fontsize=10, loc='left')
axs[1].hist(ev_int, bins=np.linspace(0.5, 1.5, 41), color=COLORS[0], rwidth=0.85)
axs[1].axvline(1, color=INK, ls='--', lw=1)
axs[1].set_xlabel('integrated Δv$_\\parallel$ pred / true, τ ≥ 2')
axs[1].set_title(f'Net flow along the jet (median {np.median(ev_int):.3f})', fontsize=10, loc='left')
if np.ptp(cur['y']) > 0.1:                               # random-direction bank: vs rapidity
    axs[2].scatter(cur['y'], ev_vc, s=28, color=COLORS[0], alpha=0.75, edgecolors='white', linewidths=0.6)
    axs[2].set_xlabel('jet rapidity y')
    axs[2].set_title('Vector correlation vs jet rapidity', fontsize=10, loc='left')
    axs[2].set_ylabel('mean vector correlation, τ ≥ 2')
else:
    axs[2].scatter(ev_dir, ev_vc, s=28, color=COLORS[0], alpha=0.75, edgecolors='white', linewidths=0.6)
    axs[2].set_xlabel('mean flow direction error [deg], τ ≥ 2')
    axs[2].set_ylabel('mean vector correlation, τ ≥ 2')
    axs[2].set_title(f'Direction error vs vector correlation (median {np.median(ev_dir):.1f}°)',
                     fontsize=10, loc='left')
fig.suptitle(f'{labels[0]}: per-event velocity-wake accuracy over {nval} held-out events',
             x=0.07, ha='left', fontsize=11, y=1.02)
fig.savefig(odir / 'V3_per_event.png', dpi=140, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# V4: flow snapshot, median event by vector correlation: dv_T arrows over d eps
# ---------------------------------------------------------------------------
tcfg = yaml.safe_load(open(args.config[0]))
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model, win = load_wake_run(tcfg, device)
X, W, phi, y, grid, ev_file, ev_idx = load_val(tcfg, win)
wx, wy, we = (int(w) for w in win['window'])
k = int(np.argsort(ev_vc)[nval // 2])
ix, iy, _ = win['origins'][win['val_idx'][k]]
xs = grid['x_min'] + (ix + np.arange(wx) + 0.5) * grid['dx']
ys = grid['y_min'] + (iy + np.arange(wy) + 0.5) * grid['dy']
SNAP = [3.0, 4.5, 6.0]
fig, axs = plt.subplots(2, 3, figsize=(15, 8.4), sharex=True, sharey=True,
                        gridspec_kw={'hspace': 0.15, 'wspace': 0.05})
full_tau = grid["tau_min"] + grid["dtau"] * (1 + np.arange(X.shape[-1]))
snaps = []
for t_snap in SNAP:
    it = int(np.argmin(abs(full_tau - t_snap)))
    x = torch.from_numpy(X[k][None].copy())
    x[..., it + 1:] = 0.0
    with torch.no_grad():
        p = model(x.to(device)).cpu().numpy()[0] * win['wake_scale'][:, None, None, None, None]
    snaps.append((it, W[k][..., we // 2, it], p[..., we // 2, it]))
vmax = max(np.abs(t[0]).max() for _, t, _ in snaps)
vscale = max(np.sqrt(t[1]**2 + t[2]**2).max() for _, t, _ in snaps)
step = 2
for j, (it, t, p) in enumerate(snaps):
    for r, (fld, lab) in enumerate([(t, 'truth'), (p, 'FNO')]):
        ax = axs[r, j]
        im = ax.imshow(fld[0].T, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                       extent=[xs[0] - grid['dx'] / 2, xs[-1] + grid['dx'] / 2,
                               ys[0] - grid['dy'] / 2, ys[-1] + grid['dy'] / 2], alpha=0.85)
        vx, vy = fld[1][::step, ::step], fld[2][::step, ::step]
        mag = np.sqrt(vx**2 + vy**2)
        keep = mag > 0.03 * vscale
        X, Y = np.meshgrid(xs[::step], ys[::step], indexing='ij')
        ax.quiver(X[keep], Y[keep], vx[keep], vy[keep], color=INK, scale=vscale * 12,
                  width=0.004, headwidth=3.5)
        ax.grid(False)
        vc = cur['vec_corr'][k, np.argmin(abs(tau - full_tau[it]))]
        ax.set_title(f'{lab}, τ = {full_tau[it]:.1f}' + (f'  (vector corr {vc:.2f})' if r == 1 else ''),
                     fontsize=9)
    axs[1, j].set_xlabel('x [fm]')
axs[0, 0].set_ylabel('y [fm]')
axs[1, 0].set_ylabel('y [fm]')
fig.colorbar(im, ax=axs, shrink=0.6, label='Δε [GeV/fm³] (η slice through the window centre)')
fig.suptitle(f'Transverse flow wake (arrows: Δv$_x$, Δv$_y$, one scale for all panels, longest = '
             f'{vscale:.3f}c) over Δε: median event by vector correlation, {ev_file[k]} #{ev_idx[k]}, '
             f'jet φ = {np.degrees(phi[k]):.0f}°, y = {y[k]:+.2f}', x=0.07, ha='left', fontsize=10)
fig.savefig(odir / 'V4_flow_snapshot.png', dpi=120, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
print(f'\nsaved figures to {odir}/   (τ ≥ 2 fm/c averages, {nval} events)')
print(f'{"run":34s} {"RMS p/t par":>11s} {"perp":>6s} {"z":>6s} {"corr par":>9s} {"perp":>6s} {"z":>6s} '
      f'{"vec corr":>9s} {"rel L2":>7s} {"dir err":>8s} {"peak p/t":>9s} {"int par p/t":>11s}')
for (name, _, d), lab in zip(runs, labels):
    sel = d['tau'] >= 2.0
    rr = [d['rms_pred'][:, c, sel].mean() / d['rms_true'][:, c, sel].mean() for c in range(3)]
    cc = [np.nanmedian(d['corr'][:, c, sel]) for c in range(3)]
    print(f'{lab:34s} {rr[0]:11.3f} {rr[1]:6.3f} {rr[2]:6.3f} {cc[0]:9.3f} {cc[1]:6.3f} {cc[2]:6.3f} '
          f'{np.nanmedian(d["vec_corr"][:, sel]):9.3f} {np.nanmedian(d["rel_l2"][:, sel]):7.3f} '
          f'{np.nanmedian(d["dir_err"][:, sel]):7.1f}° '
          f'{d["peak_pred"][:, sel].mean() / d["peak_true"][:, sel].mean():9.3f} '
          f'{d["int_par_pred"][:, sel].sum() / d["int_par_true"][:, sel].sum():11.3f}')
