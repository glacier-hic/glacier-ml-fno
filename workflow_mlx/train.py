#!/usr/bin/env python
# ---------------------------------------------------------------------------
# workflow_mlx/train.py — a plain MLX training test (Apple silicon, Metal).
#
#   python train.py --config config.yaml
#
# The plain FNO, trajectory windowing only (frame 0 -> frames 1..T-1): the
# MLX path of the former train_generic/train_h5.py on the current data path.
# The full MLX workflow (resume, evaluate, all model types and windowing
# modes) will mirror workflow_torch/; see README.md and PLAN_train_mlx.md.
#
# Data, remote and output keys are workflow_torch's (config.yaml documents
# them): data_source local | osdf | gcs, remote_mode download | stream,
# input_dir / input_files, reader, h5_key, output_prefix.
# ---------------------------------------------------------------------------

import argparse
import gc
import multiprocessing as _mp
import sys
from pathlib import Path
from time import perf_counter

import yaml

# DataLoader workers must use 'fork' (as in workflow_torch/train.py): the lazy
# sources key their handle cache by pid, and 'spawn' would re-run this script
# in every worker.
try:
    _mp.set_start_method('fork')
except RuntimeError:
    pass

parser = argparse.ArgumentParser(description='Train a plain FNO with MLX (test)')
parser.add_argument('--config', default='config.yaml', metavar='FILE',
                    help='YAML configuration file (default: config.yaml)')
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

from neuralop_mlx import Trainer, LpLoss, AdamW
from glacierfno.lr_schedule import parse_lr_schedule, describe_lr_schedule, make_lr_fn
from glacierfno.h1_periodic import parse_h1_periodic, describe_h1_periodic, build_mlx_h1_loss
from neuralop_mlx.models import FNO
from neuralop_mlx.utils import count_model_params

from glacierfno.memory_utils import calculate_model_memory, reset_peak_memory, log_peak_memory
from glacierfno.training_utils import (RunLog, patch_trainer_logging, patch_trainer_checkpoint,
                                       save_last_checkpoint)
from glacierfno.parse_training_log import TrainingHistory
from glacierfno.data import build_source, build_dataloaders, train_split
from glacierfno.data.loader import safe_num_workers
from glacierfno.data.fingerprint import record_training_data
from glacierfno.remote import parse_source, resolve_inputs, upload_dir

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def _slice(val):
    return slice(None) if val is None else slice(*val)


model_type = cfg.get('model_type', 'fno')
windowing = cfg.get('windowing')
if model_type != 'fno':
    sys.exit(f"workflow_mlx/train.py trains the plain FNO only (model_type: fno), "
             f"not {model_type!r}; the full MLX workflow is planned (README.md)")
if windowing and (windowing if isinstance(windowing, str) else windowing.get('mode')) \
        not in (None, 'trajectory'):
    sys.exit("workflow_mlx/train.py trains trajectory windowing only; the full MLX "
             "workflow is planned (README.md)")

data_source, remote_mode = parse_source(cfg.get('data_source', 'local'),
                                        cfg.get('remote_mode', 'download'))
gcs_key_file    = cfg.get('gcs_key_file', None)
output_prefix   = cfg.get('output_prefix', None)

odir            = cfg['odir']
model_dir       = cfg.get('model_dir', odir)
input_dir       = cfg.get('input_dir', '.')
input_files     = cfg['input_files']
cache_dir       = cfg.get('cache_dir', './data')
overwrite_cache = cfg.get('overwrite_cache', False)
nevents_in      = cfg.get('nevents_in', -1)
start_event     = cfg.get('start_event', 0)
h5_key          = cfg.get('h5_key', 'arr')
unique_bg       = cfg.get('unique_bg', None)
reader          = cfg.get('reader', 'pyglacier')
ntau            = cfg.get('ntau', None)
group_split     = cfg.get('group_split', True)
duplicate_check = cfg.get('duplicate_check', 'warn')

n_epochs        = cfg['n_epochs']
batch_size      = cfg['batch_size']
hidden_channels = cfg['hidden_channels']
n_modes         = cfg['n_modes']
lr              = cfg['lr']
weight_decay    = cfg.get('weight_decay', 1e-4)
train_ratio     = cfg.get('train_ratio', 0.8)
xyslice         = _slice(cfg.get('xyslice',  [None, None]))
etaslice        = _slice(cfg.get('etaslice', [None, None]))
tauslice        = _slice(cfg.get('tauslice', [None, None]))
test_batch_sizes = cfg.get('test_batch_sizes', [10])
eval_interval   = cfg.get('eval_interval', 2)
checkpoint_freq = cfg.get('checkpoint_freq', None)
min_save_epoch  = cfg.get('min_save_epoch', None)
save_last       = cfg.get('save_last', True)
log_directly    = cfg.get('log_directly', True)
norm_cfg        = cfg.get('normalization', {'name': 'none'})
if (norm_cfg or {}).get('event_scale') not in (None, False, 'none', 'None', 'null'):
    raise SystemExit('normalization.event_scale: train in workflow_torch (MLX training takes the 4 fields only; '
                     'MLX inference of such a run works)')
norm_chunk_size = cfg.get('norm_chunk_size', 64)
downsample_cfg  = cfg.get('downsample')
seed            = cfg.get('seed', None)   # int: same init, shuffle and losses run to run

loader_cfg      = cfg.get('loader', {}) or {}
num_workers     = loader_cfg.get('num_workers', 0)
num_workers, _nw_note = safe_num_workers(
    num_workers, remote_stream=(data_source != 'local' and remote_mode == 'stream'))
prefetch_factor = loader_cfg.get('prefetch_factor', 2)
locality_block  = loader_cfg.get('locality_block')

# ---------------------------------------------------------------------------
# output dirs + logging
# ---------------------------------------------------------------------------
Path(odir).mkdir(parents=True, exist_ok=True)
Path(model_dir).mkdir(parents=True, exist_ok=True)
log = RunLog(f'{odir}/training_mlx.log' if log_directly else None)
t0 = perf_counter()

source_paths = resolve_inputs(input_files, data_source=data_source, input_dir=input_dir,
                              remote_mode=remote_mode, cache_dir=cache_dir,
                              overwrite=overwrite_cache, gcs_key_file=gcs_key_file, log=log)

log(f'config:           {args.config}')
log(f'backend:          mlx (plain FNO, trajectory: a training test)')
log(f'data_source:      {data_source}' + ('' if data_source == 'local' else f'  ({remote_mode})'))
log(f'input_files:      {input_files}')
log(f'reader:           {reader}')
log(f'n_epochs:         {n_epochs}')
log(f'batch_size:       {batch_size}')
log(f'hidden_channels:  {hidden_channels}')
log(f'n_modes:          {n_modes}')
log(f'xyslice / etaslice / tauslice: {xyslice} {etaslice} {tauslice}')
log(f'AdamW lr:         {lr}   weight_decay: {weight_decay}')
log(f'num_workers:      {num_workers}')
if _nw_note:
    log(_nw_note)
log(f'normalization:    {norm_cfg}')
log(f'seed:             {seed}')
log(f'model_dir:        {model_dir}')
if output_prefix:
    log(f'output_prefix:    {output_prefix}')

if seed is not None:
    import mlx.core as mx
    import numpy as np
    import torch
    mx.random.seed(seed)        # model init
    torch.manual_seed(seed)     # the DataLoader shuffle
    np.random.seed(seed)

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
source, grid_params = build_source(
    source_paths, lazy=True, start_event=start_event, nevents=nevents_in,
    verbose=True, h5_key=h5_key, unique_bg=unique_bg, reader=reader, ntau=ntau)
log(f'source:      {type(source).__name__}  shape={tuple(source.shape)}')
n_total = len(source) if nevents_in is None or nevents_in <= 0 else min(nevents_in, len(source))
n_train = train_split(source, n_total, train_ratio, group_split=group_split, log=log,
                      h5=dict(paths=source_paths, start_event=start_event, nevents=nevents_in,
                              h5_key=h5_key, unique_bg=unique_bg))
log(f'total events used: {n_total}  ->  train={n_train}  val={n_total - n_train}')
record_training_data(model_dir, source_paths, n_total=n_total, n_train=n_train,
                     start_event=start_event, nevents=nevents_in, h5_key=h5_key,
                     unique_bg=unique_bg, mode=duplicate_check, log=log,
                     extra_settings={'config': str(args.config), 'backend': 'mlx',
                                     'input_files': [str(f) for f in input_files]})

# torch DataLoader workers for MLX too: trajectory batches come as torch tensors
# in shared memory, and the MLX Trainer takes them as numpy views (x broadcast in MLX)
train_loader, test_loaders, normalizer = build_dataloaders(
    source, n_total=n_total, train_ratio=train_ratio,
    xyslice=xyslice, etaslice=etaslice, tauslice=tauslice,
    norm_cfg=norm_cfg, grid_params=grid_params,
    backend='mlx', batch_size=batch_size, test_batch_sizes=test_batch_sizes,
    num_workers=num_workers, prefetch_factor=prefetch_factor,
    downsample_cfg=downsample_cfg, locality_block=locality_block,
    norm_chunk_size=norm_chunk_size, n_train=n_train)
log(f'normalizer:  {normalizer}')
normalizer.save(f'{model_dir}/normalizer.npz')

test_resolutions = list(test_loaders.keys())
_sample = next(iter(train_loader))
log(f'batch x shape: {tuple(_sample["x"].shape)}  y shape: {tuple(_sample["y"].shape)}')
del _sample
gc.collect()

# ---------------------------------------------------------------------------
# model, optimizer, trainer
# ---------------------------------------------------------------------------
model = FNO(in_channels=4, out_channels=4, n_modes=n_modes,
            hidden_channels=hidden_channels, projection_channel_ratio=2)
log(f'Model memory usage: {calculate_model_memory(model, count_fn=count_model_params):.2f} MB')

optimizer = AdamW(lr=lr, weight_decay=weight_decay)
# per epoch, the same curve as workflow_torch (glacierfno.lr_schedule, YAML lr_schedule);
# mlx.optimizers.cosine_decay would count batches, not epochs (neuralop_mlx.training.schedules)
lr_spec = parse_lr_schedule(cfg.get('lr_schedule'), n_epochs)
log(f'lr_schedule:      {describe_lr_schedule(lr_spec, n_epochs)}')
scheduler = make_lr_fn(lr_spec, lr)
h1_periodic = parse_h1_periodic(cfg.get('h1_periodic'))     # as in workflow_torch
if cfg.get('vacuum_velocity_mask'):
    raise NotImplementedError('vacuum_velocity_mask is implemented in workflow_torch only')
if cfg.get('output_gate') not in (None, False, 'none'):
    raise NotImplementedError('output_gate (GatedFNO) is implemented in workflow_torch only')
if cfg.get('factorization') not in (None, False, 'none', 'dense'):
    raise NotImplementedError('factorization: MLX trains dense spectral weights only (a '
                              'factorized torch checkpoint still loads for inference, densified)')
# the validation loss that picks best_model_state_dict.pt: l2 (default) or h1
best_metric = str(cfg.get('best_metric', 'l2')).lower()
if best_metric not in ('l2', 'h1'):
    raise ValueError(f"best_metric must be 'l2' or 'h1'; got {cfg.get('best_metric')!r}")
log(f'h1 loss:          {describe_h1_periodic(h1_periodic)}')
l2loss, h1loss = LpLoss(d=4, p=2), build_mlx_h1_loss(h1_periodic)

trainer = Trainer(model=model, n_epochs=n_epochs, device='gpu', wandb_log=False,
                  eval_interval=eval_interval, use_distributed=False, verbose=True)
history = TrainingHistory()
patch_trainer_logging(trainer, log, history=history)
if checkpoint_freq:
    patch_trainer_checkpoint(trainer, Trainer, checkpoint_freq, model_dir, optimizer=optimizer)

reset_peak_memory(mlx=True)
trainer.train(train_loader=train_loader, test_loaders=test_loaders,
              optimizer=optimizer, scheduler=scheduler, regularizer=False,
              save_dir=model_dir, save_best=f'{test_resolutions[0]}_{best_metric}',
              min_save_epoch=min_save_epoch or 0,
              training_loss=h1loss, eval_losses={'h1': h1loss, 'l2': l2loss})
if save_last:
    save_last_checkpoint(trainer, optimizer, scheduler, n_epochs, model_dir,
                         config_path=args.config)
log_peak_memory(log, mlx=True)

history.save(f'{odir}/metrics_mlx.json')
history.plot(save_path=f'{odir}/training_curves_mlx.svg',
             title=f'FNO training (MLX test, {data_source})')
log(f'metrics   -> {odir}/metrics_mlx.json')
log(f'total time: {perf_counter() - t0:.1f}s')

if output_prefix:
    log(f'Uploading outputs to {output_prefix}')
    upload_dir(odir, f'{output_prefix}/logs', gcs_key_file=gcs_key_file, log=log)
    upload_dir(model_dir, f'{output_prefix}/checkpoints', gcs_key_file=gcs_key_file, log=log)
    log(f'Upload complete -> {output_prefix}')
