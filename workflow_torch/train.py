#!/usr/bin/env python

# ---------------------------------------------------------------------------
# workflow_torch/train.py — unified PyTorch FNO training on the new data
# pipeline (glacierfno.data): glacier's HDF5 files, local or remote, model selector.
#
# Usage:
#   python train.py [--config config.yaml]
#
# Highlights:
#   * Input is read lazily through glacierfno.data.build_source (EvolutionArray over
#     the HDF5 files; h5_key picks arr / arr_bg / both of a pair file).
#   * Datasets, train/val split, normalisation, first-tau windowing and the
#     DataLoaders are all built by the single build_dataloaders() entry point
#     (docs/notes/DATA_PIPELINE_PLAN.md §11): normalisation + windowing run in a
#     batched collate, data-driven normalizers fit chunked on the train split,
#     and downsample/locality are auto-applied from the YAML.
#
# Config keys that select the execution mode:
#   data_source : local | osdf | gcs      (glacierfno/remote.py; gcs_download = gcs)
#   remote_mode : download (default: once into cache_dir) | stream (h5py over HTTP)
#   output_prefix : osdf:///<namespace>/... or gs://... to upload logs + checkpoints
#   model_type  : fno | causal_fno4d | causal_fno4d_tau_eta | loglo_tau_eta
#
# See config.yaml for the full key list.
# ---------------------------------------------------------------------------

import argparse
import gc
import sys
import multiprocessing as _mp
from pathlib import Path
from time import perf_counter

import yaml

# DataLoader workers must use 'fork' (DATA_PIPELINE_PLAN.md §9): the lazy
# sources key their handle cache by pid so a forked worker reopens its own
# handles, and fork copies this already-running script instead of re-importing
# it (which 'spawn' does — re-executing the whole training script per worker).
try:
    _mp.set_start_method('fork')
except RuntimeError:
    pass  # already set by an earlier import

# ---------------------------------------------------------------------------
# parse args and load config
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='Train FNO (torch) on the new data pipeline')
parser.add_argument('--config', default='config.yaml', metavar='FILE',
                    help='YAML configuration file (default: config.yaml)')
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

data_source = cfg.get('data_source', 'local')     # local | osdf | gcs
remote_mode = cfg.get('remote_mode', 'download')  # download | stream (remote sources)

# ---------------------------------------------------------------------------
# torch / neuralop imports
# ---------------------------------------------------------------------------
import torch
from neuralop import Trainer
from neuralop.training import AdamW
from neuralop import LpLoss
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torch')
warnings.filterwarnings('ignore', category=UserWarning, module='neuralop')

# Reproducibility: `seed` seeds Python, numpy and torch (weight init, the shuffling
# sampler) and the collate's window-start sampler.  null/absent = unseeded, as before.
seed = cfg.get('seed')
if seed is not None:
    import random
    import numpy as _np
    seed = int(seed)
    random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)          # also seeds every CUDA device

sys.path.insert(0, str(Path(__file__).parent))      # for the local _model helper
from glacierfno.memory_utils import calculate_model_memory, reset_peak_memory, log_peak_memory
from glacierfno.training_utils import (RunLog, patch_trainer_logging, patch_trainer_checkpoint,
                            LastPositionLoss,
                            save_last_checkpoint)
from glacierfno.parse_training_log import TrainingHistory
from glacierfno.lr_schedule import parse_lr_schedule, describe_lr_schedule, build_torch_scheduler
from glacierfno.h1_periodic import parse_h1_periodic, describe_h1_periodic, build_torch_h1_loss
from glacierfno.norm_utils import N_FIELDS, extra_input_channels
from glacierfno.vacuum_mask import parse_vacuum_mask, describe_vacuum_mask, VacuumMaskedLoss
from glacierfno.downsample import parse_downsample_cfg, downsampled_grid_params, effective_grid_params
from glacierfno.data import build_source, build_dataloaders, validate_windowing, train_split
from glacierfno.data.loader import safe_num_workers
from glacierfno.data.fingerprint import record_training_data
from _model import build_model

from glacierfno.remote import parse_source, resolve_inputs, upload_dir

# ---------------------------------------------------------------------------
# remote data and outputs (glacierfno/remote.py)
# ---------------------------------------------------------------------------
data_source, remote_mode = parse_source(data_source, remote_mode)
gcs_key_file      = cfg.get('gcs_key_file', None)
gcs_show_progress = cfg.get('gcs_show_progress', None)
# upload logs + checkpoints at the end: osdf:///<namespace>/... or gs://...
output_prefix     = cfg.get('output_prefix', cfg.get('gcs_output_prefix', None))

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def _slice(val):
    return slice(None) if val is None else slice(*val)

odir            = cfg['odir']
model_dir       = cfg.get('model_dir', odir)
input_dir       = cfg.get('input_dir', '.')
input_files     = cfg['input_files']
lazy            = cfg.get('lazy', True)
nevents_in      = cfg.get('nevents_in', -1)
start_event     = cfg.get('start_event', 0)
h5_key          = cfg.get('h5_key', 'arr')      # [HDF5] 'arr' | 'arr_bg' | 'both' (pair files)
unique_bg       = cfg.get('unique_bg', None)   # [HDF5] drop reused backgrounds; None = on for arr_bg
reader          = cfg.get('reader', 'pyglacier') # pyglacier (EvolutionArray), the only reader
ntau            = cfg.get('ntau', None)         # [pyglacier] tau length; None = the longest file's
group_split     = cfg.get('group_split', True) # [HDF5] keep a shared background on one side of the cut
# [HDF5] fingerprint every train/val event, warn about collisions repeated in the inputs
# (e.g. two files made with the same seeds) and write model_dir/data_manifest.json, which
# evaluate.py checks test events against: warn (default) | error (train/val leak) | off
duplicate_check = cfg.get('duplicate_check', 'warn')

cache_dir       = cfg.get('cache_dir', cfg.get('local_data_dir', './data'))  # remote downloads
overwrite_cache = cfg.get('overwrite_cache', False)
n_epochs        = cfg['n_epochs']
h1_periodic     = parse_h1_periodic(cfg.get('h1_periodic'))  # x, y, eta, tau; checked before the data loads
vacuum_e_min    = parse_vacuum_mask(cfg.get('vacuum_velocity_mask'))   # None = off
if vacuum_e_min is not None and (cfg.get('windowing') or {}).get('mode', 'trajectory') != 'trajectory':
    raise ValueError('vacuum_velocity_mask needs windowing.mode trajectory')
# the validation loss that picks best_model_state_dict.pt: l2 (default) or h1
best_metric     = str(cfg.get('best_metric', 'l2')).lower()
if best_metric not in ('l2', 'h1'):
    raise ValueError(f"best_metric must be 'l2' or 'h1'; got {cfg.get('best_metric')!r}")
batch_size      = cfg['batch_size']
hidden_channels = cfg['hidden_channels']
n_modes         = cfg['n_modes']
log_directly    = cfg.get('log_directly', True)
checkpoint_freq = cfg.get('checkpoint_freq', None)
min_save_epoch  = cfg.get('min_save_epoch', None)
train_ratio     = cfg.get('train_ratio', 0.8)
xyslice         = _slice(cfg.get('xyslice',  [None, None]))
etaslice        = _slice(cfg.get('etaslice', [None, None]))
tauslice        = _slice(cfg.get('tauslice', [None, None]))
lr              = cfg['lr']
weight_decay    = cfg.get('weight_decay', 1e-4)
test_batch_sizes = cfg.get('test_batch_sizes', [10])
eval_interval   = cfg.get('eval_interval', 2)
save_last       = cfg.get('save_last', True)
norm_cfg        = cfg.get('normalization', {'name': 'none'})
norm_chunk_size = cfg.get('norm_chunk_size', 64)
model_type      = cfg.get('model_type', 'fno')      # fno | causal_fno4d | causal_fno4d_tau_eta | loglo_tau_eta
causal_cfg      = cfg.get('causal_fno4d', {})       # extra kwargs for CausalFNO4D variants
loglo_cfg       = cfg.get('loglo_tau_eta', {})      # extra kwargs for LogLoTauEta

# windowing (PLAN_iterative_rollout.md §8 B', Tier 1).  Absent / null keeps the
# `trajectory` default, i.e. exactly the previous behaviour.  Validated here,
# before anything is read: an autoregressive window under a tau-mixing model
# leaks silently, so it must fail at config time, not after an epoch of ~0 loss.
windowing       = cfg.get('windowing')
validate_windowing(windowing, model_type,
                   loglo_cfg if model_type == 'loglo_tau_eta' else causal_cfg)

# loader / downsample (DATA_PIPELINE_PLAN.md §11–§12)
downsample_cfg  = cfg.get('downsample')
loader_cfg      = cfg.get('loader', {}) or {}
num_workers     = loader_cfg.get('num_workers', cfg.get('num_workers', 0))
num_workers, _nw_note = safe_num_workers(
    num_workers, remote_stream=(data_source != 'local' and remote_mode == 'stream'))
prefetch_factor = loader_cfg.get('prefetch_factor', 2)
locality_block  = loader_cfg.get('locality_block')
pin_memory      = loader_cfg.get('pin_memory')     # None = on only for a discrete CUDA GPU

# ---------------------------------------------------------------------------
# output dirs + logging
# ---------------------------------------------------------------------------
_odir_created_msg = None
if not Path(odir).exists():
    Path(odir).mkdir(parents=True, exist_ok=True)
    _odir_created_msg = f"[INFO] created odir '{odir}' (did not exist)"
    print(_odir_created_msg)

log = RunLog(f'{odir}/training.log' if log_directly else None)
if _odir_created_msg and log._f:
    log._f.write(_odir_created_msg + '\n')
    log._f.flush()

if not Path(model_dir).exists():
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    log(f"[INFO] created model_dir '{model_dir}' (did not exist)")

t0 = perf_counter()

# ---------------------------------------------------------------------------
# resolve input paths: local files, remote files fetched into cache_dir, or URIs
# ---------------------------------------------------------------------------
source_paths = resolve_inputs(input_files, data_source=data_source, input_dir=input_dir,
                              remote_mode=remote_mode, cache_dir=cache_dir,
                              overwrite=overwrite_cache, gcs_key_file=gcs_key_file, log=log)

# ---------------------------------------------------------------------------
# configuration summary
# ---------------------------------------------------------------------------
log(f'config:           {args.config}')
log(f'backend:          torch')
log(f'data_source:      {data_source}' + ('' if data_source == 'local' else f'  ({remote_mode})'))
log(f'input_dir:        {input_dir}')
log(f'input_files:      {input_files}')
if data_source != 'local' and remote_mode == 'download':
    log(f'cache_dir:        {cache_dir}')
    log(f'overwrite_cache:  {overwrite_cache}')
if data_source == 'gcs':
    log(f'gcs_key_file:     {gcs_key_file}')
log(f'lazy:             {lazy}')
log(f'nevents_in:       {nevents_in}')
log(f'start_event:      {start_event}')
log(f'n_epochs:         {n_epochs}')
log(f'batch_size:       {batch_size}')
log(f'hidden_channels:  {hidden_channels}')
log(f'checkpoint_freq:  {checkpoint_freq}')
log(f'min_save_epoch:   {min_save_epoch}')
log(f'n_modes:          {n_modes}')
log(f'train_ratio:      {train_ratio}')
log(f'xyslice:          {xyslice}')
log(f'etaslice:         {etaslice}')
log(f'tauslice:         {tauslice}')
log(f'AdamW lr:         {lr}')
log(f'AdamW weight_decay: {weight_decay}')
log(f'test_batch_sizes: {test_batch_sizes}')
log(f'num_workers:      {num_workers}')
if _nw_note:
    log(_nw_note)
log(f'eval_interval:    {eval_interval}')
log(f'model_dir:        {model_dir}')
log(f'seed:             {seed}')
log(f'normalization:    {norm_cfg}')
log(f'model_type:       {model_type}')
log(f'windowing:        {windowing if windowing else "trajectory (default)"}')
if model_type.startswith('causal'):
    log(f'causal_fno4d cfg: {causal_cfg}')
if model_type == 'loglo_tau_eta':
    log(f'loglo_tau_eta cfg: {loglo_cfg}')
if output_prefix:
    log(f'output_prefix:    {output_prefix}')

# ---------------------------------------------------------------------------
# build the lazy source via the unified factory
# ---------------------------------------------------------------------------
log(f'\nBuilding source from {len(source_paths)} file(s)  lazy={lazy} ...')
source, grid_params = build_source(
    source_paths, lazy=lazy, start_event=start_event, nevents=nevents_in,
    verbose=True, h5_key=h5_key, unique_bg=unique_bg, reader=reader, ntau=ntau)
log(f'source:      {type(source).__name__}  shape={tuple(source.shape)}')
log(f'grid_params: {grid_params}')

# build_source already limited the window to nevents_in; min() is a safeguard.
n_total = len(source) if nevents_in is None or nevents_in <= 0 else min(nevents_in, len(source))
n_train = train_split(source, n_total, train_ratio, group_split=group_split, log=log,
                      h5=dict(paths=source_paths, start_event=start_event, nevents=nevents_in,
                              h5_key=h5_key, unique_bg=unique_bg))
log(f'total events used: {n_total}  →  train={n_train}  val={n_total - n_train}')

# which collisions this run trains and validates on (glacierfno/data/fingerprint.py)
record_training_data(model_dir, source_paths, n_total=n_total,
                     n_train=n_train, start_event=start_event,
                     nevents=nevents_in, h5_key=h5_key, unique_bg=unique_bg,
                     mode=duplicate_check, log=log,
                     extra_settings={'config': str(args.config),
                                     'input_files': [str(f) for f in input_files]})

# Effective grid for grid-aware models (Normalizer/loaders apply the same
# downsample internally; mirror it here so the embedding uses the coarse grid).
_dkw = parse_downsample_cfg(downsample_cfg)
# coarsened, then cropped: the slices move the origins to the first cell kept
grid_params_eff = effective_grid_params(grid_params, source.shape, downsample_cfg=downsample_cfg,
                                        xyslice=xyslice, etaslice=etaslice, tauslice=tauslice)

# ---------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
log(f'Using device: {device}')

# ---------------------------------------------------------------------------
# split + normalisation + datasets + loaders (single unified builder, §11)
# ---------------------------------------------------------------------------
log(f'num_workers={num_workers}  prefetch_factor={prefetch_factor}  '
    f'locality_block={locality_block}  downsample={bool(downsample_cfg)}')

train_loader, test_loaders, normalizer = build_dataloaders(
    source, n_total=n_total, train_ratio=train_ratio,
    xyslice=xyslice, etaslice=etaslice, tauslice=tauslice,
    norm_cfg=norm_cfg, grid_params=grid_params,
    backend='torch', batch_size=batch_size, test_batch_sizes=test_batch_sizes,
    num_workers=num_workers, prefetch_factor=prefetch_factor,
    downsample_cfg=downsample_cfg, locality_block=locality_block,
    norm_chunk_size=norm_chunk_size, windowing=windowing, n_train=n_train, pin_memory=pin_memory,
    collate_seed=(seed or 0))

# Presets resolve to one parameterized window; log what was actually built.
win = train_loader.collate_fn.win
log(f'windowing resolved: {win}')

log(f'normalizer:      {normalizer}')
if normalizer.ref is not None:
    log(f'[norm] data-driven ref shape={normalizer.ref.shape}')

normalizer_path = f'{model_dir}/normalizer.npz'
normalizer.save(normalizer_path)
log(f'normalizer  →  {normalizer_path}')

test_resolutions = list(test_loaders.keys())
_sample = next(iter(train_loader))
# (B, C, nx, ny, neta, W) — W is T-1 under `trajectory`/`autoregressive` and the
# configured window otherwise, so the tau embedding must read it from the sample
# rather than assume T-1.
_sample_x_shape = tuple(_sample['x'].shape)
log(f'batch x shape: {_sample_x_shape}  y shape: {tuple(_sample["y"].shape)}')
del _sample
gc.collect()

# ---------------------------------------------------------------------------
# model (selector: fno | causal_fno4d | causal_fno4d_tau_eta)
# ---------------------------------------------------------------------------
model = build_model(
    model_type, n_modes=n_modes, hidden_channels=hidden_channels, device=device,
    sample_x_shape=_sample_x_shape, grid_params=grid_params_eff,
    causal_cfg=causal_cfg, loglo_cfg=loglo_cfg,
    domain_padding=cfg.get('domain_padding'),
    output_gate=cfg.get('output_gate'), factorization=cfg.get('factorization'),
    rank=float(cfg.get('rank', 1.0) or 1.0),
    model_dir=model_dir, save_embedding=True, log=log,
    windowing_mode=win['mode'],
    in_channels=N_FIELDS + extra_input_channels(norm_cfg))   # 5 with normalization.event_scale

memory_usage = calculate_model_memory(model)
log(f'Model memory usage: {memory_usage:.2f} MB')

# ---------------------------------------------------------------------------
# optimizer, losses, trainer
# ---------------------------------------------------------------------------
optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
lr_spec = parse_lr_schedule(cfg.get('lr_schedule'), n_epochs)
log(f'lr_schedule:      {describe_lr_schedule(lr_spec, n_epochs)}')
scheduler = build_torch_scheduler(optimizer, lr_spec)

l2loss = LpLoss(d=4, p=2)
# h1_periodic: per-axis periodicity of the H1 loss's finite differences (default: all
# periodic, neuralop's choice).  One-sided at the eta and tau edges keeps the gradient
# term from differencing the two ends of a non-periodic axis (glacierfno/h1_periodic.py).
log(f'h1 loss:          {describe_h1_periodic(h1_periodic)}')
h1loss = build_torch_h1_loss(h1_periodic)
train_loss  = h1loss
eval_losses = {'h1': h1loss, 'l2': l2loss}
# vacuum_velocity_mask: leave vx, vy, vz of near-vacuum cells (true e < e_min) out of the
# training and validation losses (glacierfno/vacuum_mask.py); trajectory windowing only
log(f'velocity mask:    {describe_vacuum_mask(vacuum_e_min)}')
if vacuum_e_min is not None:
    if win['mode'] != 'trajectory':
        raise ValueError(f"vacuum_velocity_mask needs windowing.mode trajectory; got {win['mode']!r}")
    train_loss  = VacuumMaskedLoss(train_loss, normalizer, vacuum_e_min)
    eval_losses = {k: VacuumMaskedLoss(v, normalizer, vacuum_e_min) for k, v in eval_losses.items()}

if win['loss_positions'] == 'last':
    # The collate emits one target slice; the model still returns all W.
    train_loss  = LastPositionLoss(train_loss)
    eval_losses = {k: LastPositionLoss(v) for k, v in eval_losses.items()}
    log('loss positions: last only — losses wrapped in LastPositionLoss')

trainer = Trainer(model=model, n_epochs=n_epochs,
                  device=device,
                  wandb_log=False,
                  eval_interval=eval_interval,
                  use_distributed=False,
                  verbose=True)

history = TrainingHistory()
patch_trainer_logging(trainer, log, history=history)

if checkpoint_freq is not None and checkpoint_freq > 0:
    patch_trainer_checkpoint(trainer, Trainer, checkpoint_freq, model_dir)

save_best_key = f'{test_resolutions[0]}_{best_metric}'
log(f'best checkpoint:  lowest validation {best_metric.upper()} ({save_best_key})')

# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
reset_peak_memory(cuda=True)

trainer.train(train_loader=train_loader,
              test_loaders=test_loaders,
              optimizer=optimizer,
              scheduler=scheduler,
              regularizer=False,
              save_dir=model_dir,
              save_best=save_best_key,
              min_save_epoch=min_save_epoch or 0,
              training_loss=train_loss,
              eval_losses=eval_losses)

if save_last:
    save_last_checkpoint(trainer, optimizer, scheduler, n_epochs, model_dir,
                         config_path=args.config)

log_peak_memory(log, cuda=True)

# Shut down DataLoader workers explicitly so interpreter exit is immediate.
log('Shutting down DataLoader workers ...')
del train_loader
test_loaders.clear()
gc.collect()

_title_parts = [f'FNO Training ({model_type})']
if lazy:
    _title_parts.append('lazy')
if data_source != 'local':
    _title_parts.append(f'{data_source} {remote_mode}')
_title = _title_parts[0] + (f' ({", ".join(_title_parts[1:])})' if len(_title_parts) > 1 else '')

history.save(f'{odir}/metrics.json')
history.plot(save_path=f'{odir}/training_curves.svg', title=_title)
log(f'metrics   → {odir}/metrics.json')
log(f'curves    → {odir}/training_curves.svg')
log(f'total time: {perf_counter() - t0:.1f}s')

# ---------------------------------------------------------------------------
# upload outputs (optional): OSDF or GCS
# ---------------------------------------------------------------------------
if output_prefix:
    log(f'Uploading outputs to {output_prefix}')
    if log._f:
        log._f.flush()
    for _fname in ['optimizer.pt', 'scheduler.pt', 'regularizer.pt']:
        _p = Path(model_dir) / _fname
        if _p.exists():
            _p.unlink()
            log(f'Removed {_fname} from {model_dir} before upload (redundant: resume state is in last_model.pt)')
    upload_dir(odir, f'{output_prefix}/logs', gcs_key_file=gcs_key_file,
               show_progress=gcs_show_progress, log=log)
    upload_dir(model_dir, f'{output_prefix}/checkpoints', gcs_key_file=gcs_key_file,
               show_progress=gcs_show_progress, log=log)
    log(f'Upload complete → {output_prefix}')
