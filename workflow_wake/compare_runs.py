#!/usr/bin/env python3
"""Compare wake runs on their onset curves (eval_onset.py's onset_<run>/onset_curves.npz).

For each run, averaged over its val events (energy density, full 64x64x32 grid,
causal input):
  pre-onset         mean predicted RMS before tau = 1.1 fm/c (should be ~0)
  onset pred/true   mean of pred/true RMS over 1.2 <= tau <= 2.2
  tau>2.2 pred/true the same after the onset
  corr(>=1.2)       mean spatial correlation, tau >= 1.2
  corr(onset)       the same over 1.2 <= tau <= 2.2
  jitter            mean |frame-to-frame change| of the predicted RMS, tau > 2.2
and a pred/true table at selected tau. Only runs evaluated on the same val
events are comparable; the script says when they are not.

Usage (from workflow_wake/):
  python compare_runs.py onset_<run a> onset_<run b> ... [--tau 1.5 3 4 5 6 6.5]
"""
import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('dirs', nargs='+', help='onset_<run>/ directories')
parser.add_argument('--tau', type=float, nargs='*', default=[1.2, 1.5, 1.8, 2.2, 3, 4, 5, 6, 6.5],
                    help='tau values (fm/c) for the pred/true table')
args = parser.parse_args()


def summarize(name, d):
    tau = d['tau']
    p, t, c = d['pred_amp'].mean(0), d['true_amp'].mean(0), d['corr']
    m, late = (tau >= 1.2) & (tau <= 2.2), tau > 2.2
    print(f'  {name:40s} n={len(d["val_idx"]):3d}  pre-onset {p[tau < 1.1].mean():.5f}  '
          f'onset pred/true {(p[m] / t[m]).mean():.3f}  tau>2.2 pred/true {(p[late] / t[late]).mean():.3f}  '
          f'corr(>=1.2) {np.nanmean(c[:, tau >= 1.2]):.3f}  corr(onset) {np.nanmean(c[:, m]):.3f}  '
          f'jitter {np.abs(np.diff(p[late])).mean():.5f}')


data = {Path(d).name: dict(np.load(Path(d) / 'onset_curves.npz')) for d in args.dirs}
ref = next(iter(data.values()))['val_idx']
if not all(np.array_equal(d['val_idx'], ref) for d in data.values()):
    print('NOTE: the runs were evaluated on different val events; compare with care.\n')

print('#### onset metrics, all val events of each run')
for k, d in data.items():
    summarize(k, d)

print('\n#### pred/true RMS energy-density wake at tau (fm/c)')
print(f'  {"":40s}' + ''.join(f'{t:>8g}' for t in args.tau))
for k, d in data.items():
    tau, p, t = d['tau'], d['pred_amp'].mean(0), d['true_amp'].mean(0)
    idx = [int(np.argmin(abs(tau - x))) for x in args.tau]
    print(f'  {k:40s}' + ''.join(f'{p[i] / t[i]:8.3f}' for i in idx))
