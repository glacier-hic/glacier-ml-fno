#!/usr/bin/env python

# ---------------------------------------------------------------------------
# workflow_torch/eta_profile_precheck.py — offline eta-profile projection.
#
#   python eta_profile_precheck.py [--config config.yaml] [--odir ./out_precheck]
#
# Step 0 of PLAN_next_steps.md §2, "also here, because it is free and could
# reorder everything below it"; specified in PLAN_learned_norm_deviations.md
# under "Cheap pre-check, no model code required".
#
# No model code and no training.  It reads the train split once through the same
# chunked accumulator the data-driven normalizers use
# (``Normalizer._ref_per_event``, reached through ``accumulate_chunked``), then
# least-squares projects the resulting log reference table onto the fixed
# (phi_j, psi_k) envelope basis (``glacierfno/envelope_basis.py``).
#
# It answers three questions before any envelope code is written:
#
#   Q1  Is a 2-3 term psi_k(eta) basis expressive enough?
#       -> the `ladder` block: residual rms in natural-log units as terms are
#          added.  If rms is already small at 2-3 terms, the fixed basis is
#          enough and D8's "2-3 coefficients" holds.  If it is still large at 5,
#          the envelope cannot represent this data's eta profile and the plan
#          needs revisiting *before* the model work, not after.
#
#   Q2  How much does the eta profile vary event to event -- i.e. what would a
#       *learned per-event* b_k buy over the existing dataset-averaged table?
#       -> the `per_event` block: the spread of each event's own coefficients,
#          and the residual of each event against the dataset-averaged fit.  If
#          the spread is small the averaged table already captures it and a
#          learned per-event envelope buys nothing; if it is large, that spread
#          is the headroom.
#
#   Q3  What should the coefficients be initialised to?
#       -> `a` and `b` of the mean fit.  a[1] is the effective Bjorken exponent;
#          a[1] != 1 means the usual a_1 = 1 init starts off the data.
#
# Output: <odir>/eta_profile_precheck.json  (+ .svg figure unless --no-figure).
# Record the numbers in PLAN_learned_norm_deviations.md.
# ---------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml


from glacierfno.data import build_source, train_split                           # noqa: E402
from glacierfno.downsample import (DownsampledArrayView, downsampled_grid_params, effective_grid_params,  # noqa: E402
                        parse_downsample_cfg)
from glacierfno.envelope_basis import project_log_ref                           # noqa: E402
from glacierfno.norm_utils import Normalizer, accumulate_chunked                # noqa: E402


def _slice(val):
    return slice(None) if val is None else slice(*val)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description='Offline eta-profile projection onto the fixed envelope basis')
parser.add_argument('--config', default='config.yaml', metavar='FILE',
                    help='training YAML — the data keys are reused verbatim')
parser.add_argument('--odir', default=None, metavar='DIR',
                    help="output directory (default: the config's odir)")
parser.add_argument('--max-eta-terms', type=int, default=5,
                    help='longest psi_k ladder to fit (default: 5)')
parser.add_argument('--tau-terms', type=int, default=3,
                    help='number of phi_j terms in ln tau (default: 3, per D8)')
parser.add_argument('--min-live-frac', type=float, default=0.5,
                    help='fit only tau bins where at least this fraction of '
                         'events is still live, i.e. not yet frozen out '
                         '(default: 0.5)')
parser.add_argument('--no-figure', action='store_true')
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

input_dir   = cfg.get('input_dir', '../data')
input_files = cfg.get('input_files', [])
nevents_in  = cfg.get('nevents_in', -1)
start_event = cfg.get('start_event', 0)
h5_key      = cfg.get('h5_key', 'arr')      # [HDF5] 'arr' | 'arr_bg' | 'both' (pair files)
unique_bg   = cfg.get('unique_bg', None)   # [HDF5] drop reused backgrounds; None = on for arr_bg
reader      = cfg.get('reader', 'pyglacier') # pyglacier (EvolutionArray), the only reader
ntau        = cfg.get('ntau', None)         # [pyglacier] tau length; None = the longest file's
group_split = cfg.get('group_split', True) # [HDF5] the cut train.py makes
train_ratio = cfg.get('train_ratio', 0.8)
xyslice     = _slice(cfg.get('xyslice',  [None, None]))
etaslice    = _slice(cfg.get('etaslice', [None, None]))
tauslice    = _slice(cfg.get('tauslice', [None, None]))
chunk_size  = cfg.get('norm_chunk_size', 64)
downsample_cfg = cfg.get('downsample')
odir = Path(args.odir if args.odir else cfg.get('odir', './out_precheck'))
odir.mkdir(parents=True, exist_ok=True)

from glacierfno.remote import resolve_inputs                                   # noqa: E402
source_paths = resolve_inputs(
    input_files, data_source=cfg.get('data_source', 'local'), input_dir=input_dir,
    remote_mode=cfg.get('remote_mode', 'download'),
    cache_dir=cfg.get('cache_dir', cfg.get('local_data_dir', './data')),
    gcs_key_file=cfg.get('gcs_key_file'))

# ---------------------------------------------------------------------------
# source + effective grid (mirrors build_dataloaders' own ordering)
# ---------------------------------------------------------------------------
t0 = perf_counter()
source, grid_params = build_source(source_paths, lazy=True, start_event=start_event,
                                   nevents=nevents_in, verbose=True,
                                   h5_key=h5_key, unique_bg=unique_bg,
                                   reader=reader, ntau=ntau)
grid_params = effective_grid_params(grid_params, source.shape, downsample_cfg=downsample_cfg,
                                    xyslice=xyslice, etaslice=etaslice, tauslice=tauslice)
dkw = parse_downsample_cfg(downsample_cfg)
if dkw:
    source = DownsampledArrayView(source, **dkw)

n_total = len(source) if nevents_in is None or nevents_in <= 0 else min(nevents_in, len(source))
n_train = train_split(source, n_total, train_ratio, group_split=group_split)
if n_train < 1:
    raise SystemExit(f'train split is empty (n_total={n_total}, train_ratio={train_ratio})')
print(f'events: {n_total} total -> {n_train} train (the split the ref is fitted on)')

# ---------------------------------------------------------------------------
# per-event (eta, tau) profiles — one chunked pass, the normalizer's own math
# ---------------------------------------------------------------------------
probe = Normalizer('etau75_eta_3d', grid_params, {})

_chunks = []


def _keep_and_sum(chunk):
    """Stash each chunk's per-event profiles, return the sum accumulate_chunked
    wants.  One pass over the data serves both the averaged table (Q1/Q3) and the
    per-event spread (Q2)."""
    profiles = probe._ref_per_event(chunk)
    _chunks.append(profiles)
    return profiles.sum(axis=0)


ref_naive = np.maximum(
    accumulate_chunked(source, n_train, xyslice, etaslice, tauslice,
                       _keep_and_sum, chunk_size=chunk_size),
    1e-6)                                              # identical to fit_lazy's ref
per_event = np.concatenate(_chunks, axis=0)            # (n_train, neta, ntau)
print(f'per-event profiles: {per_event.shape}   read in {perf_counter() - t0:.1f}s')

n_eta, n_tau = ref_naive.shape
# Physical coordinates of the *sliced* grid.  The slices keep a contiguous run
# from `start`, so the origin shifts by start bins and the spacing is unchanged.
def _slice_start(sl, axis):
    st = 0 if sl.start is None else int(sl.start)
    if st < 0:
        raise SystemExit(f'{axis}slice with a negative start is not supported here '
                         f'— the physical grid origin becomes ambiguous.')
    if sl.step not in (None, 1):
        raise SystemExit(f'{axis}slice with step {sl.step} is not supported here '
                         f'— use the downsample config instead.')
    return st


tau = grid_params['tau_min'] + grid_params['dtau'] * (_slice_start(tauslice, 'tau')
                                                      + np.arange(n_tau))
eta = grid_params['eta_min'] + grid_params['deta'] * (_slice_start(etaslice, 'eta')
                                                      + np.arange(n_eta))
print(f'tau: [{tau[0]:.3f} .. {tau[-1]:.3f}] ({n_tau} bins)   '
      f'eta: [{eta[0]:.3f} .. {eta[-1]:.3f}] ({n_eta} bins)')

# ---------------------------------------------------------------------------
# freeze-out padding — must be masked out, or the fit measures the padding
# ---------------------------------------------------------------------------
# Events do not all live the same length: the HDF5 carries a per-event
# `ntau_freezeout` and every event is zero-padded out to a common tau axis.  A
# padded cell has ed == 0, so the reference floors it at eps and log(eps) =
# -13.8 — an outlier no smooth basis can follow, and one that would otherwise
# dominate the residual and drag every coefficient with it.  Liveness is derived
# from the profiles themselves rather than from `ntau_freezeout`.
live = per_event.max(axis=1) > 0                       # (n_events, n_tau)
n_live = live.sum(axis=0)
live_frac = n_live / len(per_event)
live_len = live.sum(axis=1)

print(f'\n--- freeze-out padding ---')
print(f'  per-event live tau bins: min={live_len.min()} max={live_len.max()} '
      f'mean={live_len.mean():.1f}  of {n_tau}')
print(f'  padded fraction of the tau axis: {1 - live_len.mean() / n_tau:.1%}')
print(f'  tau bins with no live event at all: {int((n_live == 0).sum())}')

MIN_LIVE_FRAC = args.min_live_frac
keep_tau = live_frac >= MIN_LIVE_FRAC
if keep_tau.sum() < 3:
    raise SystemExit(f'only {int(keep_tau.sum())} tau bins reach the '
                     f'--min-live-frac {MIN_LIVE_FRAC} threshold')
print(f'  fitting on tau bins with live fraction >= {MIN_LIVE_FRAC}: '
      f'{int(keep_tau.sum())}/{n_tau} '
      f'(tau {tau[keep_tau][0]:.3f} .. {tau[keep_tau][-1]:.3f})')

# Mean over the LIVE events per tau bin, not over all events — averaging real
# values with structural zeros biases the table down wherever any event has
# already frozen out, which is most of the tau axis.
ref_mean = per_event.sum(axis=0) / np.maximum(n_live, 1)[None, :]
mask = np.broadcast_to(keep_tau[None, :], ref_mean.shape) & (ref_mean > 0)

_naive_frac = float(np.mean(np.abs(np.log(np.maximum(ref_mean, 1e-12))
                                   - np.log(ref_naive))[mask]))
print(f'  live-masked mean vs the naive all-event mean (what fit_lazy stores): '
      f'mean |dlog| = {_naive_frac:.4g} over the fitted cells')
if _naive_frac > 0.05:
    print('  NOTE: the data-driven normalizers fit `ref` with the naive mean, so '
          'their reference is biased low wherever events have frozen out.  Out '
          'of scope for step 0 — record it for the envelope work (step 3).')

# ---------------------------------------------------------------------------
# Q1 — the ladder: how many psi_k terms does the eta profile need?
# ---------------------------------------------------------------------------
VARIANTS = [('even_poly', False), ('even_poly', True), ('logcosh', True)]
ladder = []
for kind, odd in VARIANTS:
    for k in range(0, args.max_eta_terms + 1):
        fit = project_log_ref(ref_mean, tau, eta, args.tau_terms, k,
                              eta_kind=kind, eta_odd=odd, mask=mask)
        ladder.append({'eta_kind': kind, 'odd': odd, 'n_eta_terms': k,
                       'rms': fit.rms, 'max_abs': fit.max_abs, 'r2': fit.r2,
                       'a': fit.a.tolist(), 'b': fit.b.tolist()})

print('\n--- Q1  psi_k ladder on the dataset-averaged table '
      '(residual in natural-log units) ---')
print(f'{"basis":<18}{"K":>3}{"rms":>12}{"max":>12}{"r2":>10}')
for row in ladder:
    name = f"{row['eta_kind']}{'+odd' if row['odd'] else ''}"
    print(f"{name:<18}{row['n_eta_terms']:>3}{row['rms']:>12.4g}"
          f"{row['max_abs']:>12.4g}{row['r2']:>10.5f}")

# Pick the reference fit: the plan's 2-3 term basis, with odd terms (d+Au is
# forward/backward asymmetric, so a purely even psi cannot tilt).
N_ETA_REF = min(3, args.max_eta_terms)
mean_fit = project_log_ref(ref_mean, tau, eta, args.tau_terms, N_ETA_REF,
                           eta_kind='even_poly', eta_odd=True, mask=mask)
print(f'\n--- Q3  reference coefficients (phi: {args.tau_terms} terms, '
      f'psi: {N_ETA_REF} even+odd terms) ---')
print(f'  {mean_fit}')
# ref is max_xy(ed^0.75 * tau), i.e. already tau-weighted, so a[1] is the
# *residual* tau slope left over after the etau75 normalization -- not the raw
# Bjorken exponent.  Unwind it so the number is comparable to ed ~ tau^(-4/3).
_ed_exponent = (-mean_fit.a[1] - 1.0) / 0.75
print(f'  a[1] = {mean_fit.a[1]:+.4f}  -> ref ~ tau^{-mean_fit.a[1]:+.4f}')
print(f'  ref = max_xy(ed^0.75 * tau), so this implies ed ~ tau^{_ed_exponent:+.4f} '
      f'(ideal Bjorken: -1.3333)')
print(f'  a[1] = 0 would mean the existing etau75 normalization already removes '
      f'the whole tau trend; the residual slope is what an envelope still has to '
      f'earn (D2/D7).')

# ---------------------------------------------------------------------------
# Q2 — event-to-event spread: what a learned per-event b_k would buy
# ---------------------------------------------------------------------------
per_a, per_b, per_rms, mean_fit_rms = [], [], [], []
for ev, ev_live in zip(per_event, live):
    # Each event is masked by its OWN freeze-out, intersected with the shared
    # fitted tau window, so the two residuals below are comparable cell for cell.
    ev_mask = np.broadcast_to((ev_live & keep_tau)[None, :], ev.shape) & (ev > 0)
    if ev_mask.sum() < args.tau_terms + N_ETA_REF:
        continue                       # an event that froze out before the window
    f = project_log_ref(ev, tau, eta, args.tau_terms, N_ETA_REF,
                        eta_kind='even_poly', eta_odd=True, mask=ev_mask,
                        tau0=mean_fit.tau0, eta_scale=mean_fit.eta_scale)
    per_a.append(f.a); per_b.append(f.b); per_rms.append(f.rms)
    # The same cells, scored against the DATASET-AVERAGED fit: the error a
    # learned per-event envelope would remove, down to the event's own fit rms.
    mean_fit_rms.append(f.rms_against(mean_fit.log_fit))

per_a, per_b = np.asarray(per_a), np.asarray(per_b)
per_rms, mean_fit_rms = np.asarray(per_rms), np.asarray(mean_fit_rms)

print('\n--- Q2  event-to-event spread of the per-event fit ---')
print(f'{"coef":<8}{"mean":>12}{"std":>12}{"min":>12}{"max":>12}{"std/|mean|":>12}')
for j in range(per_a.shape[1]):
    m, sd = per_a[:, j].mean(), per_a[:, j].std()
    print(f'{"a[%d]" % j:<8}{m:>12.4f}{sd:>12.4f}{per_a[:, j].min():>12.4f}'
          f'{per_a[:, j].max():>12.4f}{abs(sd / m) if m else float("nan"):>12.3f}')
for k in range(per_b.shape[1]):
    m, sd = per_b[:, k].mean(), per_b[:, k].std()
    print(f'{"b[%d]" % k:<8}{m:>12.4f}{sd:>12.4f}{per_b[:, k].min():>12.4f}'
          f'{per_b[:, k].max():>12.4f}{abs(sd / m) if m else float("nan"):>12.3f}')

print(f'\n  per-event fit residual rms      : {per_rms.mean():.4g} '
      f'(mean over {len(per_rms)} events)')
print(f'  vs the dataset-averaged fit rms : {mean_fit_rms.mean():.4g}')
headroom = mean_fit_rms.mean() - per_rms.mean()
print(f'  headroom for a learned per-event envelope: {headroom:.4g} '
      f'({100 * headroom / mean_fit_rms.mean():.1f}% of the averaged-fit error)')

# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
out = {
    'config': str(args.config),
    'n_events_total': int(n_total), 'n_events_train': int(n_train),
    'grid': {k: float(v) for k, v in grid_params.items()},
    'n_eta': int(n_eta), 'n_tau': int(n_tau),
    'freezeout': {
        'live_tau_bins_min': int(live_len.min()),
        'live_tau_bins_max': int(live_len.max()),
        'live_tau_bins_mean': float(live_len.mean()),
        'padded_fraction': float(1 - live_len.mean() / n_tau),
        'min_live_frac': float(MIN_LIVE_FRAC),
        'fitted_tau_bins': int(keep_tau.sum()),
        'fitted_tau_range': [float(tau[keep_tau][0]), float(tau[keep_tau][-1])],
        'mean_abs_dlog_vs_naive_mean': float(_naive_frac),
    },
    'tau_range': [float(tau[0]), float(tau[-1])],
    'eta_range': [float(eta[0]), float(eta[-1])],
    'tau_terms': int(args.tau_terms),
    'ladder': ladder,
    'reference_fit': {
        'n_eta_terms': int(N_ETA_REF), 'eta_kind': 'even_poly', 'odd': True,
        'implied_ed_tau_exponent': float(_ed_exponent),
        'a': mean_fit.a.tolist(), 'b': mean_fit.b.tolist(),
        'rms': mean_fit.rms, 'max_abs': mean_fit.max_abs, 'r2': mean_fit.r2,
        'tau0': mean_fit.tau0, 'eta_scale': mean_fit.eta_scale,
    },
    'per_event': {
        'n_events_fitted': int(len(per_a)),
        'a_mean': per_a.mean(0).tolist(), 'a_std': per_a.std(0).tolist(),
        'b_mean': per_b.mean(0).tolist(), 'b_std': per_b.std(0).tolist(),
        'fit_rms_mean': float(per_rms.mean()),
        'against_mean_fit_rms_mean': float(mean_fit_rms.mean()),
        'headroom_rms': float(headroom),
    },
}
json_path = odir / 'eta_profile_precheck.json'
json_path.write_text(json.dumps(out, indent=2))
print(f'\nresults  →  {json_path}')
np.savez(odir / 'eta_profile_ref.npz', ref_mean=ref_mean, ref_naive=ref_naive,
         per_event=per_event, live=live, mask=mask, tau=tau, eta=eta)
print(f'tables   →  {odir / "eta_profile_ref.npz"}')

if not args.no_figure:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for kind, odd in VARIANTS:
        rows = [r for r in ladder if r['eta_kind'] == kind and r['odd'] == odd]
        ax[0, 0].semilogy([r['n_eta_terms'] for r in rows], [r['rms'] for r in rows],
                          'o-', label=f"{kind}{'+odd' if odd else ''}")
    ax[0, 0].set(xlabel='number of psi_k terms', ylabel='residual rms (ln units)',
                 title='Q1: is a 2-3 term eta basis enough?')
    ax[0, 0].axvline(3, ls=':', c='k'); ax[0, 0].legend(); ax[0, 0].grid(alpha=.3)

    # residual is nan outside the mask, so masked-out cells render blank
    im = ax[0, 1].imshow(mean_fit.residual, aspect='auto', origin='lower',
                         extent=[tau[0], tau[-1], eta[0], eta[-1]], cmap='RdBu_r')
    ax[0, 1].set(xlabel='tau [fm/c]', ylabel='eta',
                 title=f'residual of the reference fit (rms={mean_fit.rms:.3g})')
    fig.colorbar(im, ax=ax[0, 1])

    for k in range(per_b.shape[1]):
        ax[1, 0].hist(per_b[:, k], bins=min(20, max(5, len(per_b) // 2)),
                      alpha=.55, label=f'b[{k}]')
    ax[1, 0].set(xlabel='per-event coefficient', ylabel='events',
                 title='Q2: event-to-event spread of b_k')
    ax[1, 0].legend(); ax[1, 0].grid(alpha=.3)

    kt = keep_tau
    ax[1, 1].plot(eta, np.log(ref_mean[:, kt]).mean(1), 'k-', lw=2, label='mean log ref')
    ax[1, 1].plot(eta, mean_fit.log_fit[:, kt].mean(1), 'r--', lw=2, label='fit')
    for ev, ev_live in list(zip(per_event, live))[:min(12, len(per_event))]:
        sel = ev_live & kt
        if sel.sum():
            ax[1, 1].plot(eta, np.log(np.maximum(ev[:, sel], 1e-30)).mean(1),
                          c='C0', alpha=.25, lw=.8)
    ax[1, 1].set(xlabel='eta', ylabel='<log ref>_tau',
                 title='eta profile: fit vs individual events')
    ax[1, 1].legend(); ax[1, 1].grid(alpha=.3)

    fig.tight_layout()
    fig_path = odir / 'eta_profile_precheck.svg'
    fig.savefig(fig_path)
    print(f'figure   →  {fig_path}')
