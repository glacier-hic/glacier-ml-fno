#!/usr/bin/env python

# ---------------------------------------------------------------------------
# workflow_torch/evaluate.py — standalone PyTorch FNO evaluation (CLI, no notebook).
#
# Usage:
#   python evaluate.py [--config config_eval.yaml]
#
# Reuses the training config for the model architecture + data slicing, loads a
# checkpoint, runs batched inference through the SHARED pipeline
# (glacierfno.eval.iter_inference → FluidDataset + collate, bit-identical to the
# train-time windowing/normalizer), and scores it batch by batch: each batch is
# reduced into the metrics (model_eval.StreamingModelEval), the error summary, the
# field diagnostics and predictions.h5, then dropped.  Peak memory is one batch, so
# any number of events can be scored (the whole-array ModelEval held every event
# in float32 and float64 at once and ran out of memory on the GB10 at 40 events).
#
# Reused building blocks:
#   glacierfno/eval.py   iter_inference, compute_grid_coords
#   glacierfno/inference.py  load_normalizer, load_run_model (shared with FnoPredictor)
#   glacierfno/data      build_source (HDF5)
#   glacierfno/remote.py resolve_inputs (local, OSDF or GCS)
#   model_builder.py   build_model (same selector as train.py/resume.py)
#   model_eval.py      StreamingModelEval (ModelEval's metric suite + dashboard,
#                      accumulated per batch; same numbers as its numpy backend)
#
# Eval config keys (see config_eval.yaml):
#   train_config     : path to the run's training config.yaml (architecture,
#                      slicing, normalization, downsample).
#   model_dir        : checkpoint directory (default: train_config's model_dir/odir).
#   checkpoint_type  : best | last | checkpoint_N
#   checkpoint_epoch : N                         [checkpoint_N only]
#   data_source      : local | osdf | gcs   (default: the training run's when
#                      scoring its files, else local; gcs_download = gcs)
#   remote_mode      : download | stream    (likewise)
#   cache_dir        : where remote files are fetched (likewise; local_data_dir)
#   eval_input_files : optional override file list (else train_config's inputs)
#   eval_input_dir   : directory (or remote URI) for eval_input_files
#   use_train_split  : true → score the held-out val split of the training files
#   nevents          : cap on events read (-1 = all)
#   active_threshold : ε mask (GeV/fm³) for normalized metrics; default 0.3,
#                      0 = off.  Without it the freeze-out padding makes every
#                      relative metric divide by structural zero (nRMSE ~ 700).
#   eval_batch_size  : events per batch, for the forward pass and the scoring: memory
#                      grows with it (about 5 GB per event on the 64x64x32x112 grid)
#   metric_backend   : numpy (float64 on the CPU, the reference) | torch (float32 on
#                      the GPU, several times faster, ~1e-5 from numpy); per batch either way
#   odir             : output dir for metrics_eval.json + figures
#   save_figures     : true → write dashboard, nRMSE heat map, contour and error-map PNGs
#   save_predictions : false | true | N | all → write odir/predictions.h5 (prediction and
#                      truth in physical units) of the first 10 / N / all scored events,
#                      for the plots and the viewers notebooks/eval_viewer.* (glacierfno.eval_store)
#   error_summary    : true → odir/error_summary.{npz,json}: |pred - true| maps over
#                      (eta, tau) and (x, y), per-event errors and the worst cells, over
#                      ALL scored events (a few MB); the viewers use it
#   vacuum_fill      : null (default) | e_min: where the PREDICTED e < e_min, vx = vy = 0
#                      and vz = tanh(eta_s) (Bjorken) before scoring and storing; for
#                      models trained with vacuum_velocity_mask, whose velocities there
#                      are unconstrained
#   error_summary_v_cut : auto (default) | e_min | null: velocity errors of cells with
#                      true e below it count as 0 in the error summary; auto = the
#                      training config's vacuum_velocity_mask e_min, if set
#   velocity_limit   : null (default) | v_max: predicted |v| > v_max scaled down to v_max
#                      (direction kept) before scoring and storing.  The fraction of
#                      predicted |v| > 1 (in matter, in vacuum, all) is always reported
#                      (metrics_eval.json "causality")
#   eval_overlap     : exclude | report | error | off (default exclude): events that
#                      are the same collision as a training event of this run (by
#                      model_dir/data_manifest.json, written by train.py) are left out
#                      of the scores / only reported / refused.  Catches test files made
#                      with the training data's seeds.  Recorded in metrics_eval.json.
# ---------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# parse args + configs
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='Evaluate a trained FNO (torch) checkpoint')
parser.add_argument('--config', default='config_eval.yaml', metavar='FILE',
                    help='YAML eval configuration file (default: config_eval.yaml)')
args = parser.parse_args()

with open(args.config) as f:
    eval_cfg = yaml.safe_load(f)

_train_cfg_path = Path(eval_cfg['train_config'])
if not _train_cfg_path.exists():
    raise FileNotFoundError(f"train_config not found: {_train_cfg_path.resolve()}")
with open(_train_cfg_path) as f:
    train_cfg = yaml.safe_load(f)

# the training run's data source is the default when its files are scored
_src_cfg    = train_cfg if not eval_cfg.get('eval_input_files') else {}
data_source = eval_cfg.get('data_source', _src_cfg.get('data_source', 'local'))
remote_mode = eval_cfg.get('remote_mode', _src_cfg.get('remote_mode', 'download'))

# ---------------------------------------------------------------------------
# torch + glacierfno imports
# ---------------------------------------------------------------------------
import torch
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torch')
warnings.filterwarnings('ignore', category=UserWarning, module='neuralop')

sys.path.insert(0, str(Path(__file__).parent))      # for the local _model helper
from glacierfno.downsample import parse_downsample_cfg, effective_grid_params, DownsampledArrayView
from glacierfno.data import build_source, train_split
from glacierfno.data.fingerprint import check_eval_overlap
from glacierfno.eval import (iter_inference, compute_grid_coords,
                             limit_speed, SpeedCheck, fill_vacuum)
from glacierfno.data import validate_windowing
from glacierfno.rollout import growing_prefix_rollout, teacher_forced, rollout_gap
from glacierfno.inference import load_normalizer, load_run_model

from glacierfno.remote import parse_source, resolve_inputs

data_source, remote_mode = parse_source(data_source, remote_mode)
gcs_key_file = eval_cfg.get('gcs_key_file', _src_cfg.get('gcs_key_file'))

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def _slice(val):
    return slice(None) if val is None else slice(*val)

# architecture + data prep come from the TRAINING config
hidden_channels = train_cfg['hidden_channels']
n_modes         = train_cfg['n_modes']
model_type      = train_cfg.get('model_type', 'fno')
causal_cfg      = train_cfg.get('causal_fno4d', {})
loglo_cfg       = train_cfg.get('loglo_tau_eta', {})
# Windowing comes from the TRAINING config — it decides the tau-grid labeling,
# so evaluating under a different one reads coordinates the weights never saw.
windowing       = train_cfg.get('windowing')
validate_windowing(windowing, model_type,
                   loglo_cfg if model_type == 'loglo_tau_eta' else causal_cfg)
windowing_mode  = (windowing or {}).get('mode', 'trajectory')
train_ratio     = train_cfg.get('train_ratio', 0.8)
xyslice         = _slice(train_cfg.get('xyslice',  [None, None]))
etaslice        = _slice(train_cfg.get('etaslice', [None, None]))
tauslice        = _slice(train_cfg.get('tauslice', [None, None]))
downsample_cfg  = train_cfg.get('downsample')

# eval-specific
model_dir        = Path(eval_cfg.get('model_dir',
                                     train_cfg.get('model_dir', train_cfg.get('odir', './checkpoints'))))
checkpoint_type  = eval_cfg.get('checkpoint_type', 'best')
checkpoint_epoch = int(eval_cfg.get('checkpoint_epoch', 10))
use_train_split  = eval_cfg.get('use_train_split', True)
nevents          = int(eval_cfg.get('nevents', -1))
# the evolution the model was trained on, so the held-out split is the same events
h5_key           = eval_cfg.get('h5_key', train_cfg.get('h5_key', 'arr'))
unique_bg        = eval_cfg.get('unique_bg', train_cfg.get('unique_bg', None))
reader           = eval_cfg.get('reader', train_cfg.get('reader', 'pyglacier'))
ntau             = eval_cfg.get('ntau', train_cfg.get('ntau', None))
group_split      = train_cfg.get('group_split', True)   # the training run's cut
# Default 0.3 GeV/fm^3, not 0.  Events are zero-padded past their own freeze-out,
# so with no mask every RELATIVE metric divides by structural zero: measured
# nRMSE ~ 700 and cRMSE_e0 ~ 1e11 on the step-0d baselines, against 0.448 and
# 0.039 at 0.3.  model_eval.py documents this failure at the top of its own file
# and names 0.1-0.5 as the sensible band (just above the QCD freeze-out energy
# density ~0.3 at T_c ~ 155 MeV).  A config that omits the key used to get the
# meaningless numbers silently.  Set it to 0 to disable the mask deliberately.
active_threshold = eval_cfg.get('active_threshold', 0.3)
active_threshold = float(active_threshold) if active_threshold and active_threshold > 0 else None
print(f'active_threshold: {active_threshold if active_threshold else "OFF"}'
      + ('' if active_threshold else
         '  [WARN] relative metrics (nRMSE, cRMSE, vRMSE, fRMSE) will be '
         'dominated by freeze-out padding and can read 1e11 — see model_eval.py'))
eval_batch_size  = int(eval_cfg.get('eval_batch_size', 8))
metric_backend   = eval_cfg.get('metric_backend', 'numpy')
odir             = Path(eval_cfg.get('odir', './out_eval'))
save_figures     = eval_cfg.get('save_figures', True)
# prediction and truth on disk for glacierfno.eval_plots / notebooks/eval_viewer.*:
# false (default), true (the first 10 scored events), N or 'all'
from glacierfno.eval_store import save_predictions_count
save_predictions = eval_cfg.get('save_predictions', False)
save_predictions_count(save_predictions, 10 ** 9)          # refuse a bad value early
# error maps, per-event errors and worst cells over all scored events (small)
do_error_summary = bool(eval_cfg.get('error_summary', True))
# field-level diagnostics (glacierfno.field_diagnostics): vz bias odd/even in eta,
# dS/deta and dE/deta per tau, transverse power, freeze-out cells -> odir/diag/
diag_cfg         = eval_cfg.get('field_diagnostics') or {}
do_diag          = bool(diag_cfg.get('enabled', False)) if isinstance(diag_cfg, dict) else bool(diag_cfg)
if not isinstance(diag_cfg, dict):
    diag_cfg = {}
eval_overlap     = eval_cfg.get('eval_overlap', 'exclude')
# |v| <= velocity_limit: rescale predicted superluminal velocities (direction kept) before
# scoring and storing; null = off (the raw network output is scored).  The counts of
# |v| > 1 are reported either way (metrics_eval.json, "causality").
velocity_limit   = eval_cfg.get('velocity_limit')
# vacuum_fill: e_min -> where the PREDICTED e < e_min, velocities set to Bjorken flow
# (vx = vy = 0, vz = tanh eta_s) before scoring and storing; null = off
vacuum_fill      = eval_cfg.get('vacuum_fill')
if vacuum_fill is not None:
    vacuum_fill = float(vacuum_fill)
# error_summary_v_cut: velocity errors of cells with true e below it count as 0 in the
# error summary (maps, worst cells, per-event errors).  'auto' (default): the training
# config's vacuum_velocity_mask e_min if set (velocities below it were never trained),
# else none; a number; or null
_esc = eval_cfg.get('error_summary_v_cut', 'auto')
if velocity_limit is not None:
    velocity_limit = float(velocity_limit)
    if not 0 < velocity_limit <= 1:
        raise ValueError(f'velocity_limit must be in (0, 1]; got {velocity_limit}')
if _esc == 'auto':
    from glacierfno.vacuum_mask import parse_vacuum_mask
    error_summary_v_cut = parse_vacuum_mask(train_cfg.get('vacuum_velocity_mask'))
else:
    error_summary_v_cut = None if _esc in (None, False, 0) else float(_esc)
# rollout scoring (PLAN_iterative_rollout.md §8 D / §9) — off by default because
# it costs ~T^2/2 per-slice passes on top of the one-pass evaluation.
rollout_cfg      = eval_cfg.get('rollout', {}) or {}
do_rollout       = bool(rollout_cfg.get('enabled', False))
rollout_events   = int(rollout_cfg.get('n_events', 4))
rollout_steps    = rollout_cfg.get('n_steps')
rollout_batch    = int(rollout_cfg.get('batch_size', 1))
cache_dir        = eval_cfg.get('cache_dir', eval_cfg.get('local_data_dir',
                   _src_cfg.get('cache_dir', _src_cfg.get('local_data_dir', './cache/eval_data'))))
overwrite_cache  = eval_cfg.get('overwrite_cache', False)

# data source: separate eval files, or the training files (+ held-out split)
if eval_cfg.get('eval_input_files'):
    input_files = eval_cfg['eval_input_files']
    input_dir   = eval_cfg.get('eval_input_dir', '.')
    using_eval_files = True
else:
    input_files = train_cfg['input_files']
    input_dir   = train_cfg.get('input_dir', '.')
    using_eval_files = False

odir.mkdir(parents=True, exist_ok=True)
t0 = perf_counter()

print(f'eval_config:     {args.config}')
print(f'train_config:    {_train_cfg_path}')
print(f'model_dir:       {model_dir}')
print(f'checkpoint_type: {checkpoint_type}'
      + (f' (epoch {checkpoint_epoch})' if checkpoint_type == 'checkpoint_N' else ''))
print(f'model_type:      {model_type}')
print(f'input type:      {"override eval files" if using_eval_files else "training files"}')
print(f'use_train_split: {use_train_split}')

# ---------------------------------------------------------------------------
# resolve input paths
# ---------------------------------------------------------------------------
print(f'data_source:     {data_source}' + ('' if data_source == 'local' else f'  ({remote_mode})'))
source_paths = resolve_inputs(input_files, data_source=data_source, input_dir=input_dir,
                              remote_mode=remote_mode, cache_dir=cache_dir,
                              overwrite=overwrite_cache, gcs_key_file=gcs_key_file)

# ---------------------------------------------------------------------------
# build source, apply downsample, materialise the test split
# ---------------------------------------------------------------------------
source, grid_params = build_source(source_paths, lazy=True,
                                   nevents=nevents, verbose=True,
                                   h5_key=h5_key, unique_bg=unique_bg, reader=reader, ntau=ntau)
# the grid the model saw: coarsened, then cropped (the slices move the origins to the
# first cell kept), for the model's embedding grid and the rollout's tau
grid_params = effective_grid_params(grid_params, source.shape, downsample_cfg=downsample_cfg,
                                    xyslice=xyslice, etaslice=etaslice, tauslice=tauslice)
_dkw = parse_downsample_cfg(downsample_cfg)
if _dkw:
    source      = DownsampledArrayView(source, **_dkw)
    print(f'downsample:      {_dkw}')

n_total = len(source) if nevents is None or nevents <= 0 else min(nevents, len(source))
n_train = train_split(source, n_total, train_ratio, group_split=group_split)

if use_train_split and not using_eval_files:
    lo, hi = n_train, n_total
    if hi <= lo:
        raise ValueError(f"Empty val split (n_train={n_train}, n_total={n_total}); "
                         "set use_train_split: false or lower train_ratio.")
    print(f'Scoring held-out val split: events [{lo}, {hi})  ({hi - lo} events)')
else:
    lo, hi = 0, n_total
    print(f'Scoring all events: [{lo}, {hi})  ({hi - lo} events)')

# Are any of these events the same collision as a training event?  (A test file made
# with the training data's seeds, or a val split that no longer matches training.)
keep_rows, overlap_info = check_eval_overlap(
    model_dir, source_paths, lo, hi, nevents=nevents, h5_key=h5_key, unique_bg=unique_bg,
    mode=eval_overlap)
# the source row of each scored event, for predictions.h5
event_rows = np.arange(lo, hi) if keep_rows is None else np.arange(lo, hi)[keep_rows]

# The scored events, read lazily batch by batch with the same xy/eta/tau trims
# training used (FluidDataset, as in training), so the model sees an identical grid
# and memory does not grow with the number of events.
from types import SimpleNamespace
from glacierfno.data import FluidDataset
event_ds = FluidDataset(source, indices=event_rows, xyslice=xyslice, etaslice=etaslice,
                        tauslice=tauslice)
n_scored = len(event_ds)
if n_scored == 0:
    raise ValueError('no events to score (all excluded by eval_overlap?)')
ev_shape = tuple(event_ds.shape_out)                    # (C, nx, ny, neta, full_T)
data_shape = SimpleNamespace(shape=(n_scored,) + ev_shape)
print(f'scored events:   {n_scored}, each {ev_shape}')

# ---------------------------------------------------------------------------
# normalizer (loaded — must match the trained model)
# ---------------------------------------------------------------------------
normalizer = load_normalizer(model_dir)      # refuses a missing normalizer.npz
print(f'normalizer:      {normalizer}')

# ---------------------------------------------------------------------------
# device + model
# ---------------------------------------------------------------------------
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'device:          {device}')

# (B, C, nx, ny, neta, T-1) — the model input window after the first-tau repeat.
sample_x_shape = (1,) + ev_shape[:-1] + (ev_shape[-1] - 1,)
# built, grid-checked and loaded as glacierfno.inference.FnoPredictor does
model, ckpt_path = load_run_model(
    train_cfg, model_dir, sample_x_shape=sample_x_shape, grid_params=grid_params,
    device=device, checkpoint=checkpoint_type, checkpoint_epoch=checkpoint_epoch, log=print)
n_params = sum(p.numel() for p in model.parameters())
print(f'model:           {n_params:,} params loaded from {ckpt_path.name}')

# ---------------------------------------------------------------------------
# batched inference (shared pipeline) + physical-unit reconstruction
# ---------------------------------------------------------------------------
# The one-pass metrics must score the model on the task it was trained for.
# A windowed/pair-trained model is still a one-step operator and is T-independent,
# so teacher forcing over the whole trajectory (= `autoregressive`) is its natural
# one-pass score; a trajectory-trained model keeps the IC-repeat input.
eval_windowing_mode = 'trajectory' if windowing_mode == 'trajectory' else 'autoregressive'
if eval_windowing_mode != windowing_mode:
    print(f"one-pass inference: scoring a '{windowing_mode}'-trained model with "
          f"'{eval_windowing_mode}' windowing (teacher forcing over the full "
          f"trajectory) — a short window cannot be assembled into one")
    if model_type.startswith('causal'):
        print('  [WARN] this model mixes tau causally and was trained on windows '
              'shorter than the trajectory, so its temporal conv now sees real '
              'history where training gave it left padding.  Treat the one-pass '
              'numbers with care and prefer the rollout curve.')
coords = compute_grid_coords(data_shape, grid_params)
eta_coords     = coords['eta_coords']
tau_out_coords = coords['tau_out_coords']
out_shape = ev_shape[:-1] + (ev_shape[-1] - 1,)          # (C, nx, ny, neta, T) per event
channel_names = ['ε', 'vx', 'vy', 'vz']

# ---------------------------------------------------------------------------
# one pass over the events, batch by batch: every output is reduced per batch
# (metrics, error summary, field diagnostics, predictions.h5), so peak memory is a
# batch, not the scored set.  The numbers equal those of the whole-array functions
# (ModelEval, compute_error_summary, field_diagnostics, save_predictions).
# ---------------------------------------------------------------------------
from glacierfno.model_eval import StreamingModelEval
from glacierfno.eval_store import ErrorSummaryAccumulator
from glacierfno.field_diagnostics import FieldDiagnosticsAccumulator
# numpy: float64 on the CPU (the reference); torch: float32 on the GPU, faster, ~1e-5 apart
evaluator = StreamingModelEval(out_shape, tau_coords=tau_out_coords, eta_coords=eta_coords,
                               channel_names=channel_names, active_threshold=active_threshold,
                               backend=metric_backend,
                               device=str(device) if metric_backend == 'torch' else None)
print(f'metric_backend:  {metric_backend}' + (f' ({device})' if metric_backend == 'torch' else
                                              ' (float64)'))
# the error summary is also what error_map.png is drawn from
err_acc = (ErrorSummaryAccumulator(coords, channel_names=channel_names, event_index=event_rows,
                                   k=20, v_cut=error_summary_v_cut)
           if (do_error_summary or save_figures) else None)
if error_summary_v_cut:
    print(f'error summary:   velocity errors counted only where true e >= '
          f'{error_summary_v_cut:g}')
diag_acc = (FieldDiagnosticsAccumulator(
    eta_coords, tau_out_coords,
    weight_threshold=float(diag_cfg.get('weight_threshold', active_threshold or 0.3)),
    e_fo=float(diag_cfg.get('e_fo', 0.18)),
    eta_window=float(diag_cfg.get('eta_window', 3.0)),
    x=coords['x_coords'], y=coords['y_coords'],
    midrap_eta=float(diag_cfg.get('midrap_eta', 1.0)),
    edge_eta=float(diag_cfg.get('edge_eta', 4.0))) if do_diag else None)
_n_save = save_predictions_count(save_predictions, n_scored)
writer = None
if _n_save:
    from glacierfno.eval_store import (PredictionsWriter, PREDICTIONS_FILE,
                                       predictions_size_gib)
    print(f'saving predictions: {_n_save} of {n_scored} scored events, '
          f'~{predictions_size_gib(out_shape, _n_save):.1f} GiB uncompressed '
          f'(LZF saves ~25%)')
    writer = PredictionsWriter(
        odir / PREDICTIONS_FILE, out_shape, _n_save, coords, event_index=event_rows,
        channel_names=channel_names,
        meta={'model_dir': str(model_dir), 'checkpoint': str(ckpt_path),
              'checkpoint_type': checkpoint_type, 'train_config': str(_train_cfg_path),
              'eval_config': str(args.config), 'model_type': model_type,
              'input_files': [str(p) for p in source_paths],
              'split': 'val' if (use_train_split and not using_eval_files) else 'all',
              'vacuum_fill': vacuum_fill, 'velocity_limit': velocity_limit},
        train_config_yaml=yaml.safe_dump(train_cfg, sort_keys=False))
first_event = None                                       # event 0 for contours.png
speed_check = SpeedCheck(e_active=active_threshold or 0.3)
# fireball_mre: the fireball-weighted mean relative error of e, T, P and the Milne four-velocity
# (S. Lee et al.'s TC-QGP metric, at e > 1e-3 GeV/fm^3; also at 0.05 and 0.3 and per |eta_s|
# window).  The eval config's  fireball_mre: false  turns it off; {e_cuts: [...],
# eta_windows: [[0, 1], ...]} changes the cuts.  T and P need the file's EoS table.
_fm_cfg = eval_cfg.get('fireball_mre', {})
mre_acc = None
if _fm_cfg is not False:
    from glacierfno.eval import EosTable, FireballMRE
    _fm_cfg = _fm_cfg if isinstance(_fm_cfg, dict) else {}
    _eos = None
    try:
        import re as _re
        import h5py as _h5py
        with _h5py.File(str(source_paths[0]), 'r') as _f:
            _a = dict(_f.attrs)
        _sv = lambda v: v.decode() if isinstance(v, bytes) else str(v)   # noqa: E731
        _eos_id = _sv(_a.get('eos', '')).strip()
        if not _eos_id:
            _m = _re.search(r'<EOS>\s*(\d+)\s*</EOS>', _sv(_a.get('prod_user_xml', '')))
            _eos_id = _m.group(1) if _m else ''
        if _eos_id:
            _eos = EosTable.for_eos(_eos_id)
    except Exception as _err:                       # noqa: BLE001
        print(f'fireball_mre:    no EoS table ({type(_err).__name__}: {_err}): T and P skipped')
    mre_acc = FireballMRE(eta_coords, eos=_eos,
                          e_cuts=_fm_cfg.get('e_cuts', (1e-3, 0.05, 0.3)),
                          eta_windows=_fm_cfg.get('eta_windows',
                                                  ((0.0, 1.0), (1.0, 3.0), (3.0, 99.0))))
if vacuum_fill is not None:
    print(f'vacuum_fill:     where the predicted e < {vacuum_fill:g}: vx = vy = 0, '
          f'vz = tanh(eta_s)')
if velocity_limit is not None:
    print(f'velocity_limit:  predicted |v| > {velocity_limit} scaled down to it (direction kept)')

print(f'Running batched inference (windowing: {eval_windowing_mode}), '
      f'{n_scored} events in batches of {eval_batch_size}, scoring each batch ...')
_t_inf = perf_counter()
_t_red = 0.0
_next_report = 0.1
for _pos, _pred_b, _true_b in iter_inference(
        model, 'torch', device, source, normalizer, batch_size=eval_batch_size,
        windowing={'mode': eval_windowing_mode}, indices=event_rows,
        xyslice=xyslice, etaslice=etaslice, tauslice=tauslice):
    _t0 = perf_counter()
    speed_check.add(_pred_b, _true_b)                    # the raw output, before any limit
    if vacuum_fill is not None:
        fill_vacuum(_pred_b, eta_coords, vacuum_fill)
    if velocity_limit is not None:
        limit_speed(_pred_b, velocity_limit)
    if mre_acc is not None:
        mre_acc.add(_pred_b, _true_b)
    if writer is not None and not writer.full:
        writer.write(_pred_b, _true_b)
    if err_acc is not None:
        err_acc.add(_pred_b, _true_b)
    if diag_acc is not None:
        diag_acc.add(_pred_b, _true_b)
    evaluator.add(_pred_b, _true_b)
    if save_figures and first_event is None:
        first_event = (np.array(_pred_b[:1]), np.array(_true_b[:1]))
    _t_red += perf_counter() - _t0
    _done = _pos + _pred_b.shape[0]
    if _done / n_scored >= _next_report or _done == n_scored:
        print(f'  {_done}/{n_scored} events  ({perf_counter() - _t_inf:.0f}s, '
              f'of which scoring {_t_red:.0f}s)', flush=True)
        while _next_report <= _done / n_scored:
            _next_report += 0.1
    del _pred_b, _true_b
if evaluator.N != n_scored:
    raise RuntimeError(f'scored {evaluator.N} events, expected {n_scored}')
print(f'pred/true: {n_scored} events of {out_shape}')

if writer is not None:
    _pred_path = writer.close()
    print(f'predictions → {_pred_path}  ({_n_save} events, '
          f'{_pred_path.stat().st_size / 2**30:.2f} GiB)')
err_arrays = err_info = None
if err_acc is not None:
    from glacierfno.eval_store import save_error_summary
    err_arrays, err_info = err_acc.result()
    if do_error_summary:
        _err_path = save_error_summary(odir, err_arrays, err_info)
        print(f'error summary → {_err_path} (+ .json)  ({n_scored} events)')

# ---------------------------------------------------------------------------
# rollout vs teacher forcing (PLAN_iterative_rollout.md §8 D, gate §9)
# ---------------------------------------------------------------------------
# The headline number: how far the model drifts when fed its own predictions.
# A teacher-forced curve that stays flat while the rollout curve climbs with tau
# IS the exposure bias, and its size is the budget §8 E has to work with.
rollout_summary = None
if do_rollout:
    from glacierfno.data.collate import TAU_SAFE_MODEL_TYPES
    if model_type not in TAU_SAFE_MODEL_TYPES:
        raise ValueError(
            f"rollout.enabled with model_type {model_type!r} is meaningless: it "
            f"mixes tau non-causally, so feeding it a growing prefix does not "
            f"correspond to any training-time computation.  Tau-safe types: "
            f"{TAU_SAFE_MODEL_TYPES}.")
    n_ev = min(rollout_events, n_scored)
    ev = np.ascontiguousarray(np.stack([np.asarray(event_ds[i]) for i in range(n_ev)]))
    n_st = None if rollout_steps is None else int(rollout_steps)
    print(f'\nRollout: {n_ev} event(s), growing prefix '
          f'({"full trajectory" if n_st is None else f"{n_st} steps"}) ...')
    _t_roll = perf_counter()
    pred_roll = growing_prefix_rollout(
        model, ev, normalizer, device, n_steps=n_st, batch_size=rollout_batch,
        tau_min=grid_params['tau_min'], dtau=grid_params['dtau'])
    pred_tf = teacher_forced(
        model, ev, normalizer, device, n_steps=n_st, batch_size=rollout_batch,
        tau_min=grid_params['tau_min'], dtau=grid_params['dtau'])
    truth = ev[..., 1:1 + pred_roll.shape[-1]]
    gap = rollout_gap(pred_roll, pred_tf, truth)
    print(f'  done in {perf_counter() - _t_roll:.1f}s')
    _n_all = len(gap['rollout'])
    _last = gap['last_step_reported']
    print(f"  tau steps reported: {gap['n_steps_reported']}/{_n_all} "
          f"(the rest are past freeze-out, where the truth is structurally zero "
          f"and a relative error would divide by it)")
    print(f'  per-tau relative error of the volume-averaged e (channel 0):')
    print(f'    {"k":>4}{"tau":>9}{"live":>7}{"teacher":>12}{"rollout":>12}{"gap":>12}')
    _tau_roll = grid_params['tau_min'] + grid_params['dtau'] * (1 + np.arange(_n_all))
    for k in range(_last + 1):
        if k % max(1, (_last + 1) // 10) == 0 or k == _last:
            print(f"    {k:>4}{_tau_roll[k]:>9.3f}{gap['live_frac'][k]:>7.0%}"
                  f"{gap['teacher'][k]:>12.4g}{gap['rollout'][k]:>12.4g}"
                  f"{gap['gap'][k]:>12.4g}")
    print(f"  final gap (k={_last}): {gap['final_gap']:.4g}   "
          f"mean gap: {gap['mean_gap']:.4g}")
    rollout_summary = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                       for k, v in gap.items()}
    rollout_summary['n_events'] = int(n_ev)
    rollout_summary['tau'] = _tau_roll.tolist()
    del ev, pred_roll, pred_tf, truth

# ---------------------------------------------------------------------------
# metrics (model_eval.ModelEval)
# ---------------------------------------------------------------------------
# (evaluator: StreamingModelEval, filled in the pass above)
summary = evaluator.summary()

print(f'\n=== Metric summary (mean over C, η, τ) — '
      f'active_threshold={active_threshold if active_threshold else "OFF"}, '
      f'active_frac={summary.get("active_frac", float("nan")):.4f} ===')
if summary.get('active_frac', 1.0) >= 1.0 and active_threshold:
    print('  [WARN] active_frac = 1: the mask excluded nothing.  Check that the '
          'threshold is in the same units as channel 0 (GeV/fm^3).')
for k, v in summary.items():
    print(f'  {k:<12} {v:.6g}')

# Per-field breakdown.  summary() collapses over channels, so the D3 guard of
# PLAN_learned_norm.md — "velocities must not degrade" — cannot be read from it.
# rmse()/max_error()/nrmse() are all (C, neta, T); reduce over (neta, tau).
per_field = {
    'RMSE':     evaluator.rmse().mean(axis=(1, 2)),
    'MaxError': evaluator.max_error().max(axis=(1, 2)),
    'nRMSE':    evaluator.nrmse().mean(axis=(1, 2)),
}
print('\n=== Per-field (mean over η, τ; MaxError is a max) ===')
print('  ' + 'metric'.ljust(10) + ''.join(n.rjust(14) for n in evaluator.channel_names))
for name, arr in per_field.items():
    print('  ' + name.ljust(10) + ''.join(f'{v:14.6g}' for v in arr))

metrics_path = odir / 'metrics_eval.json'
_out = dict(summary)
_out['data_overlap'] = overlap_info
_out['causality'] = dict(speed_check.result(), velocity_limit=velocity_limit,
                         vacuum_fill=vacuum_fill)
_c = _out['causality']
print(f"\n|v| > 1 predicted (before any limit): {_c['superluminal_frac_active']:.2%} of the cells "
      f"with true e > {_c['e_active']:g}, {_c['superluminal_frac_vacuum']:.2%} with e < "
      f"{_c['e_vacuum']:g}, {_c['superluminal_frac_all']:.2%} of all; largest |v| in matter "
      f"{_c['v_max_active']:.4f}")
if mre_acc is not None:
    _out['fireball_mre'] = _fm = mre_acc.result()
    print(f"\nFireball MRE (sum|pred - true| / sum|true| over cells with true e > cut, mean over "
          f"frames and {_fm['n_events']} events; Milne four-velocity; {_fm['superluminal_frac']:.2%} "
          f"of the cells above {_fm['e_cuts'][0]:g} predicted at or past c, reined in first):")
    _fl = [k for k in ('e', 'T', 'P', 'ux', 'uy', 'tau_ueta') if k in _fm[f"{_fm['e_cuts'][0]:g}"]]
    print('  e cut      ' + ''.join(f'{k:>10s}' for k in _fl) + '   MRE_ideal')
    for _cut in _fm['e_cuts']:
        _b = _fm[f'{_cut:g}']
        print(f'  > {_cut:<8g}' + ''.join(f'{100 * _b[k]:9.1f}%' for k in _fl)
              + f'{100 * _b["MRE_ideal"]:10.1f}%')
_out['per_field'] = {m: {n: float(v) for n, v in zip(evaluator.channel_names, arr)}
                     for m, arr in per_field.items()}
if rollout_summary is not None:
    # Kept under its own key: these are per-tau drift curves, not the one-pass
    # scalars ModelEval reports, and conflating them would misread both.
    _out['rollout'] = rollout_summary
with open(metrics_path, 'w') as f:
    json.dump(_out, f, indent=2)
print(f'\nsummary → {metrics_path}')

if do_diag:
    from glacierfno.field_diagnostics import save_field_diagnostics
    _arr, _dsum = diag_acc.result()
    save_field_diagnostics(_arr, _dsum, odir / 'diag', title=str(model_dir),
                           figures=save_figures)
    print('\n=== Field diagnostics (prediction vs truth) ===')
    for k, v in _dsum.items():
        print(f'  {k:<24} {v}')
    print(f'diagnostics → {odir / "diag"}')
    del _arr

# ---------------------------------------------------------------------------
# figures (optional)
# ---------------------------------------------------------------------------
if save_figures:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    _ieta     = int(np.argmin(np.abs(eta_coords - 0.0)))      # η closest to 0
    _itau_3fm = int(np.argmin(np.abs(tau_out_coords - 3.0)))  # τ closest to 3 fm/c

    fig_dash = evaluator.plot_dashboard(channel=0, ieta=_ieta, itau=_itau_3fm)
    _dash_path = odir / 'dashboard.png'
    fig_dash.savefig(_dash_path, dpi=120, bbox_inches='tight')
    plt.close(fig_dash)
    print(f'dashboard → {_dash_path}')

    nrmse = evaluator.nrmse()
    fig2, axes2 = plt.subplots(1, evaluator.C, figsize=(5 * evaluator.C, 3.5))
    if evaluator.C == 1:
        axes2 = [axes2]
    for c, ax in enumerate(axes2):
        im = ax.pcolormesh(tau_out_coords, eta_coords, nrmse[c], cmap='hot_r', shading='auto')
        plt.colorbar(im, ax=ax, label='nRMSE')
        ax.set_xlabel('τ (fm/c)'); ax.set_ylabel('η')
        ax.set_title(f'nRMSE — {evaluator.channel_names[c]}')
    fig2.suptitle('nRMSE heat map (η × τ)', fontsize=12)
    fig2.tight_layout()
    _nrmse_path = odir / 'nrmse_heatmap.png'
    fig2.savefig(_nrmse_path, dpi=120, bbox_inches='tight')
    plt.close(fig2)
    print(f'nRMSE map → {_nrmse_path}')

    # contours of e at eta ~ 0 for the first event, and where the worst e errors sit
    from glacierfno.eval_store import EvalPredictions
    from glacierfno import eval_plots
    # the first event's fields for the contours; the error map from the error summary
    # over all scored events
    _errors = dict(err_arrays, **err_info)
    _ep = EvalPredictions.from_arrays(first_event[0], first_event[1], coords,
                                      channel_names=channel_names,
                                      event_index=event_rows[:1], errors=_errors,
                                      label=model_dir.parent.name
                                      if model_dir.name == 'checkpoints' else model_dir.name)
    for _name, _fig in (
            ('contours.png', eval_plots.plot_contours(_ep, event=0, channel=0,
                                                      plane=('x', 'y'), at={'eta': 0.0})),
            ('error_map.png', eval_plots.plot_error_map(_ep, channel=0,
                                                        keep=('eta', 'tau')))):
        _fig.savefig(odir / _name, dpi=120, bbox_inches='tight')
        plt.close(_fig)
        print(f'{_name.split(".")[0]:<9} → {odir / _name}')
    del _ep

print(f'\ntotal time: {perf_counter() - t0:.1f}s')
