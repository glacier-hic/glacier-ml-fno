#!/usr/bin/env python

# ---------------------------------------------------------------------------
# workflow_torch/resume.py — resume PyTorch FNO training from a checkpoint.
# Same data pipeline, data sources and model selector as train.py.
#
# Usage:
#   python resume.py [--config config_resume.yaml]
#
# It restores model weights, optimizer + scheduler state and the epoch counter,
# then runs the remaining epochs up to total_epochs.  The normalizer is loaded
# from the checkpoint directory and reused verbatim (build_dataloaders is given
# normalizer=... so it neither rebuilds nor refits), guaranteeing the resumed
# run sees the same transform as the original.
#
# Resume-specific YAML keys (all others match config.yaml):
#
#   total_epochs        : 200
#       Final epoch target.  remaining = total_epochs − resume_epoch.
#   resume_model_source : local | remote             (gcs_download = remote)
#   resume_model_dir    : ./checkpoints | osdf:///fno4hic/runs/run01/checkpoints
#                         | gs://bucket/run/checkpoints
#       Directory holding the saved checkpoint.  Defaults to model_dir.
#   local_model_cache   : ./cache/checkpoints        [remote only]
#   checkpoint_type     : last | periodic
#       'last'     — last_model.pt (model + optimizer + scheduler + epoch).
#       'periodic' — checkpoint_N/ subdir written by checkpoint_freq
#                    (model weights only; optimizer restarts from configured lr).
#   checkpoint_epoch    : 50                          [periodic only]
# ---------------------------------------------------------------------------

import argparse
import gc
import json
import sys
import multiprocessing as _mp
from pathlib import Path
from time import perf_counter

import yaml

try:
    _mp.set_start_method('fork')
except RuntimeError:
    pass

# ---------------------------------------------------------------------------
# parse args and load config
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='Resume FNO (torch) training on the new data pipeline')
parser.add_argument('--config', default='config_resume.yaml', metavar='FILE',
                    help='YAML configuration file (default: config_resume.yaml)')
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

data_source = cfg.get('data_source', 'local')     # local | osdf | gcs
remote_mode = cfg.get('remote_mode', 'download')  # download | stream (remote sources)

# --- resume-specific config ------------------------------------------------
resume_model_source = cfg.get('resume_model_source', 'local')
checkpoint_type     = cfg.get('checkpoint_type', 'last')
checkpoint_epoch    = cfg.get('checkpoint_epoch', None)
total_epochs        = int(cfg['total_epochs'])

if resume_model_source == 'gcs_download':          # the former name
    resume_model_source = 'remote'
if resume_model_source not in ('local', 'remote'):
    raise ValueError(
        f"resume_model_source must be 'local' or 'remote', got: {resume_model_source!r}")
if checkpoint_type not in ('last', 'periodic'):
    raise ValueError(f"checkpoint_type must be 'last' or 'periodic', got: {checkpoint_type!r}")
if checkpoint_type == 'periodic' and checkpoint_epoch is None:
    raise ValueError("checkpoint_type is 'periodic' but checkpoint_epoch is not set.")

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

sys.path.insert(0, str(Path(__file__).parent))      # for the local _model helper
from glacierfno.memory_utils import calculate_model_memory, reset_peak_memory, log_peak_memory
from glacierfno.training_utils import (RunLog, patch_trainer_logging, patch_trainer_checkpoint,
                            save_last_checkpoint, load_last_checkpoint,
                            LastPositionLoss, verify_embedding_grid)
from glacierfno.parse_training_log import TrainingHistory
from glacierfno.lr_schedule import parse_lr_schedule, describe_lr_schedule, build_torch_scheduler
from glacierfno.h1_periodic import parse_h1_periodic, describe_h1_periodic, build_torch_h1_loss
from glacierfno.norm_utils import N_FIELDS, extra_input_channels
from glacierfno.vacuum_mask import parse_vacuum_mask, describe_vacuum_mask, VacuumMaskedLoss
from glacierfno.norm_utils import build_normalizer, Normalizer
from glacierfno.downsample import parse_downsample_cfg, downsampled_grid_params, effective_grid_params
from glacierfno.data import build_source, build_dataloaders, validate_windowing, train_split
from glacierfno.data.loader import safe_num_workers
from glacierfno.data.fingerprint import record_training_data
from _model import build_model, tau_grid_origin

from glacierfno.remote import parse_source, resolve_inputs, upload_dir, fetch_dir, configure

# ---------------------------------------------------------------------------
# remote data and outputs (glacierfno/remote.py)
# ---------------------------------------------------------------------------
data_source, remote_mode = parse_source(data_source, remote_mode)
gcs_key_file      = cfg.get('gcs_key_file', None)
gcs_show_progress = cfg.get('gcs_show_progress', None)
output_prefix     = cfg.get('output_prefix', cfg.get('gcs_output_prefix', None))
configure(gcs_key_file)

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def _slice(val):
    return slice(None) if val is None else slice(*val)

odir              = cfg['odir']
model_dir         = cfg.get('model_dir', odir)
input_dir         = cfg.get('input_dir', '.')
input_files       = cfg['input_files']
lazy              = cfg.get('lazy', True)
nevents_in        = cfg.get('nevents_in', -1)
start_event       = cfg.get('start_event', 0)
h5_key            = cfg.get('h5_key', 'arr')      # [HDF5] 'arr' | 'arr_bg' | 'both' (pair files)
unique_bg         = cfg.get('unique_bg', None)   # [HDF5] drop reused backgrounds; None = on for arr_bg
reader            = cfg.get('reader', 'pyglacier') # pyglacier (EvolutionArray), the only reader
ntau              = cfg.get('ntau', None)         # [pyglacier] tau length; None = the longest file's
group_split       = cfg.get('group_split', True) # [HDF5] as train.py: no background on both sides
duplicate_check   = cfg.get('duplicate_check', 'warn')   # as train.py: warn | error | off
cache_dir         = cfg.get('cache_dir', cfg.get('local_data_dir', './data'))  # remote downloads
local_model_cache = cfg.get('local_model_cache', './cache/checkpoints')
overwrite_cache   = cfg.get('overwrite_cache', False)
batch_size        = cfg['batch_size']
hidden_channels   = cfg['hidden_channels']
n_modes           = cfg['n_modes']
log_directly      = cfg.get('log_directly', True)
checkpoint_freq   = cfg.get('checkpoint_freq', None)
min_save_epoch    = cfg.get('min_save_epoch', None)
train_ratio       = cfg.get('train_ratio', 0.8)
xyslice           = _slice(cfg.get('xyslice',  [None, None]))
etaslice          = _slice(cfg.get('etaslice', [None, None]))
tauslice          = _slice(cfg.get('tauslice', [None, None]))
lr                = cfg['lr']
weight_decay      = cfg.get('weight_decay', 1e-4)
test_batch_sizes  = cfg.get('test_batch_sizes', [10])
eval_interval     = cfg.get('eval_interval', 2)
save_last         = cfg.get('save_last', True)
norm_cfg          = cfg.get('normalization', {'name': 'none'})
norm_chunk_size   = cfg.get('norm_chunk_size', 64)
model_type        = cfg.get('model_type', 'fno')
causal_cfg        = cfg.get('causal_fno4d', {})
loglo_cfg         = cfg.get('loglo_tau_eta', {})

# Windowing must match the run being resumed — a different mode shifts the tau
# grid by one dtau and the embedding then reads coordinates the weights never
# saw.  Validated here and cross-checked against embedding_grid.json below.
windowing         = cfg.get('windowing')
validate_windowing(windowing, model_type,
                   loglo_cfg if model_type == 'loglo_tau_eta' else causal_cfg)

downsample_cfg  = cfg.get('downsample')
loader_cfg      = cfg.get('loader', {}) or {}
num_workers     = loader_cfg.get('num_workers', cfg.get('num_workers', 0))
num_workers, _nw_note = safe_num_workers(
    num_workers, remote_stream=(data_source != 'local' and remote_mode == 'stream'))
prefetch_factor = loader_cfg.get('prefetch_factor', 2)
locality_block  = loader_cfg.get('locality_block')
pin_memory        = loader_cfg.get('pin_memory')     # None = on only for a discrete CUDA GPU

_resume_model_dir_raw = cfg.get('resume_model_dir', model_dir)

# ---------------------------------------------------------------------------
# output dirs + logging (append mode to preserve prior training history)
# ---------------------------------------------------------------------------
_odir_created_msg = None
if not Path(odir).exists():
    Path(odir).mkdir(parents=True, exist_ok=True)
    _odir_created_msg = f"[INFO] created odir '{odir}' (did not exist)"
    print(_odir_created_msg)


class _AppendRunLog(RunLog):
    """RunLog variant that opens the log file in append mode."""
    def __init__(self, path=None):
        import atexit
        self._f = open(path, 'a') if path else None
        if self._f:
            atexit.register(self.close)


log = _AppendRunLog(f'{odir}/training.log' if log_directly else None)
log('\n' + '=' * 72)
log('RESUME RUN')
log('=' * 72)
if _odir_created_msg and log._f:
    log._f.write(_odir_created_msg + '\n'); log._f.flush()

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
log(f'config:              {args.config}')
log(f'backend:             torch')
log(f'data_source:         {data_source}' + ('' if data_source == 'local' else f'  ({remote_mode})'))
if _nw_note:
    log(_nw_note)
log(f'input_files:         {input_files}')
log(f'lazy:                {lazy}')
log(f'nevents_in:          {nevents_in}')
log(f'total_epochs:        {total_epochs}')
log(f'batch_size:          {batch_size}')
log(f'hidden_channels:     {hidden_channels}')
log(f'n_modes:             {n_modes}')
log(f'train_ratio:         {train_ratio}')
log(f'model_dir:           {model_dir}')
log(f'normalization:       {norm_cfg}')
log(f'model_type:          {model_type}')
log(f'windowing:           {windowing if windowing else "trajectory (default)"}')
log(f'resume_model_source: {resume_model_source}')
log(f'resume_model_dir:    {_resume_model_dir_raw}')
log(f'checkpoint_type:     {checkpoint_type}')
if checkpoint_type == 'periodic':
    log(f'checkpoint_epoch:    {checkpoint_epoch}')

# ---------------------------------------------------------------------------
# resolve checkpoint directory (fetch from the OSDF or GCS if remote)
# ---------------------------------------------------------------------------
if resume_model_source == 'remote':
    _remote = str(_resume_model_dir_raw).rstrip('/')
    _cache = Path(local_model_cache)
    if checkpoint_type == 'periodic':
        _remote = f'{_remote}/checkpoint_{checkpoint_epoch}'
        _cache = _cache / f'checkpoint_{checkpoint_epoch}'
    log(f'Fetching checkpoint directory {_remote} → {_cache}')
    ckpt_dir = fetch_dir(_remote, _cache, overwrite=overwrite_cache, log=log)
else:  # local
    ckpt_dir = (Path(_resume_model_dir_raw) / f'checkpoint_{checkpoint_epoch}'
                if checkpoint_type == 'periodic' else Path(_resume_model_dir_raw))

if not ckpt_dir.exists():
    raise FileNotFoundError(
        f"Checkpoint directory not found: {ckpt_dir.resolve()}\n"
        f"  resume_model_dir={_resume_model_dir_raw}, checkpoint_type={checkpoint_type}"
        + (f", checkpoint_epoch={checkpoint_epoch}" if checkpoint_type == 'periodic' else ""))
log(f'Checkpoint dir: {ckpt_dir.resolve()}')

# ---------------------------------------------------------------------------
# build source
# ---------------------------------------------------------------------------
log(f'\nBuilding source from {len(source_paths)} file(s)  lazy={lazy} ...')
source, grid_params = build_source(
    source_paths, lazy=lazy, start_event=start_event, nevents=nevents_in,
    verbose=True, h5_key=h5_key, unique_bg=unique_bg, reader=reader, ntau=ntau)
log(f'source:      {type(source).__name__}  shape={tuple(source.shape)}')
log(f'grid_params: {grid_params}')

n_total = len(source) if nevents_in is None or nevents_in <= 0 else min(nevents_in, len(source))
n_train = train_split(source, n_total, train_ratio, group_split=group_split, log=log,
                      h5=dict(paths=source_paths, start_event=start_event, nevents=nevents_in,
                              h5_key=h5_key, unique_bg=unique_bg))
log(f'total events used: {n_total}  →  train={n_train}  val={n_total - n_train}')

# the manifest of the resumed run keeps its train rows: the model has seen those too
record_training_data(model_dir, source_paths, n_total=n_total,
                     n_train=n_train, start_event=start_event,
                     nevents=nevents_in, h5_key=h5_key, unique_bg=unique_bg,
                     mode=duplicate_check, log=log,
                     resume_from=[ckpt_dir] + ([ckpt_dir.parent]
                                               if checkpoint_type == 'periodic' else [])
                                 + [Path(model_dir)],
                     extra_settings={'config': str(args.config),
                                     'input_files': [str(f) for f in input_files],
                                     'resumed_from': str(_resume_model_dir_raw)})

_dkw = parse_downsample_cfg(downsample_cfg)
# coarsened, then cropped: the slices move the origins to the first cell kept
grid_params_eff = effective_grid_params(grid_params, source.shape, downsample_cfg=downsample_cfg,
                                        xyslice=xyslice, etaslice=etaslice, tauslice=tauslice)

# ---------------------------------------------------------------------------
# normalizer — load from checkpoint and reuse verbatim (no rebuild / refit)
# ---------------------------------------------------------------------------
_norm_candidates = [ckpt_dir / 'normalizer.npz', Path(model_dir) / 'normalizer.npz']
_norm_path = next((p for p in _norm_candidates if p.exists()), None)
if _norm_path is not None:
    log(f'Loading normalizer from checkpoint: {_norm_path}')
    normalizer = Normalizer.load(str(_norm_path))
else:
    log('[WARN] normalizer.npz not found in checkpoint or model_dir — building fresh from norm_cfg.')
    normalizer = None     # build_dataloaders will build + fit from norm_cfg

# ---------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
log(f'Using device: {device}')

# ---------------------------------------------------------------------------
# split + datasets + loaders (reuse loaded normalizer)
# ---------------------------------------------------------------------------
train_loader, test_loaders, normalizer = build_dataloaders(
    source, n_total=n_total, train_ratio=train_ratio,
    xyslice=xyslice, etaslice=etaslice, tauslice=tauslice,
    norm_cfg=norm_cfg, grid_params=grid_params,
    backend='torch', batch_size=batch_size, test_batch_sizes=test_batch_sizes,
    num_workers=num_workers, prefetch_factor=prefetch_factor,
    downsample_cfg=downsample_cfg, locality_block=locality_block,
    norm_chunk_size=norm_chunk_size, normalizer=normalizer, windowing=windowing,
    n_train=n_train, pin_memory=pin_memory)

win = train_loader.collate_fn.win
log(f'windowing resolved: {win}')

log(f'normalizer: {normalizer}')
# Re-save so model_dir stays in sync with the resumed weights.
normalizer.save(f'{model_dir}/normalizer.npz')
log(f'normalizer  →  {model_dir}/normalizer.npz')

test_resolutions = list(test_loaders.keys())
_sample = next(iter(train_loader))
_sample_x_shape = tuple(_sample['x'].shape)
log(f'batch x shape: {_sample_x_shape}  y shape: {tuple(_sample["y"].shape)}')
del _sample
gc.collect()

# ---------------------------------------------------------------------------
# model (selector — must match the checkpoint's architecture)
# ---------------------------------------------------------------------------
from glacierfno.training_utils import load_embedding_grid
_recorded = next((g for g in (load_embedding_grid(d) for d in
                              (ckpt_dir, Path(_resume_model_dir_raw), Path(model_dir)))
                  if g is not None), None)
model = build_model(
    model_type, n_modes=n_modes, hidden_channels=hidden_channels, device=device,
    sample_x_shape=_sample_x_shape, grid_params=grid_params_eff,
    causal_cfg=causal_cfg, loglo_cfg=loglo_cfg,
    domain_padding=cfg.get('domain_padding'),
    output_gate=cfg.get('output_gate'), factorization=cfg.get('factorization'),
    rank=float(cfg.get('rank', 1.0) or 1.0),
    model_dir=model_dir, save_embedding=False, log=log,
    windowing_mode=win['mode'], recorded_grid=_recorded,
    in_channels=N_FIELDS + extra_input_channels(norm_cfg))   # 5 with normalization.event_scale

if model_type in ('causal_fno4d_tau_eta', 'loglo_tau_eta'):
    # Same candidate order as normalizer.npz above: train.py writes both to
    # model_dir, so a periodic checkpoint subdirectory will not hold the grid.
    _grid_dir = next((d for d in (ckpt_dir, Path(_resume_model_dir_raw), Path(model_dir))
                      if (d / 'embedding_grid.json').exists()), ckpt_dir)
    verify_embedding_grid(
        _grid_dir, windowing_mode=win['mode'],
        tau_origin=tau_grid_origin(grid_params_eff['tau_min'],
                                   grid_params_eff['dtau'], win['mode']),
        dtau=grid_params_eff['dtau'], eta_min=grid_params_eff['eta_min'],
        deta=grid_params_eff['deta'], log=log)

memory_usage = calculate_model_memory(model)
log(f'Model memory usage: {memory_usage:.2f} MB')

# ---------------------------------------------------------------------------
# optimizer, losses, trainer
# ---------------------------------------------------------------------------
optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
# The schedule TYPE must be the original run's (lr_schedule as in its config.yaml); its
# period and position come back from the checkpoint's scheduler state.  `n_epochs` (the
# original run's) resolves a `cosine` period the same way train.py did.
lr_spec = parse_lr_schedule(cfg.get('lr_schedule'), cfg.get('n_epochs', total_epochs))
scheduler = build_torch_scheduler(optimizer, lr_spec)

l2loss = LpLoss(d=4, p=2)
# The loss must be the original run's: h1_periodic as in its config (absent = all periodic).
h1_periodic = parse_h1_periodic(cfg.get('h1_periodic'))
# the validation loss that picks best_model_state_dict.pt: l2 (default) or h1
best_metric = str(cfg.get('best_metric', 'l2')).lower()
if best_metric not in ('l2', 'h1'):
    raise ValueError(f"best_metric must be 'l2' or 'h1'; got {cfg.get('best_metric')!r}")
log(f'h1 loss:          {describe_h1_periodic(h1_periodic)}')
h1loss = build_torch_h1_loss(h1_periodic)
train_loss  = h1loss
eval_losses = {'h1': h1loss, 'l2': l2loss}
vacuum_e_min = parse_vacuum_mask(cfg.get('vacuum_velocity_mask'))   # as in the original run
# vacuum_velocity_mask: leave vx, vy, vz of near-vacuum cells (true e < e_min) out of the
# training and validation losses (glacierfno/vacuum_mask.py); trajectory windowing only
log(f'velocity mask:    {describe_vacuum_mask(vacuum_e_min)}')
if vacuum_e_min is not None:
    if win['mode'] != 'trajectory':
        raise ValueError(f"vacuum_velocity_mask needs windowing.mode trajectory; got {win['mode']!r}")
    train_loss  = VacuumMaskedLoss(train_loss, normalizer, vacuum_e_min)
    eval_losses = {k: VacuumMaskedLoss(v, normalizer, vacuum_e_min) for k, v in eval_losses.items()}

if win['loss_positions'] == 'last':
    train_loss  = LastPositionLoss(train_loss)
    eval_losses = {k: LastPositionLoss(v) for k, v in eval_losses.items()}
    log('loss positions: last only — losses wrapped in LastPositionLoss')

trainer = Trainer(model=model, n_epochs=total_epochs,
                  device=device,
                  wandb_log=False,
                  eval_interval=eval_interval,
                  use_distributed=False,
                  verbose=True)

history = TrainingHistory()
patch_trainer_logging(trainer, log, history=history)

if checkpoint_freq is not None and checkpoint_freq > 0:
    patch_trainer_checkpoint(trainer, Trainer, checkpoint_freq, model_dir)

save_best_key = f'{test_resolutions[0]}_{best_metric}'   # as in the original run
log(f'best checkpoint:  lowest validation {best_metric.upper()} ({save_best_key})')

# ---------------------------------------------------------------------------
# load checkpoint and determine resume epoch
# ---------------------------------------------------------------------------
log('\n--- Loading checkpoint ---')
if checkpoint_type == 'last':
    resume_epoch = load_last_checkpoint(trainer, optimizer, scheduler, ckpt_dir)
else:  # periodic: checkpoint_freq's checkpoint_N/ (glacierfno.training_utils.patch_trainer_checkpoint)
    # The hook saves at the START of epoch N, so checkpoint_N/ holds the state after
    # epochs 0..N-1: training continues at epoch N (it used to continue at N+1).
    # The PyTorch trainer writes it with neuralop's save_training_state:
    # best_model_state_dict.pt (model_state_dict.pt without save_best), optimizer.pt,
    # scheduler.pt, manifest.pt; it was looked for as last_model.pt / best_model.safetensors.
    _last_pt = ckpt_dir / 'last_model.pt'
    _sd_path = next((ckpt_dir / _n for _n in ('best_model_state_dict.pt', 'model_state_dict.pt')
                     if (ckpt_dir / _n).exists()), None)
    _sf_path = ckpt_dir / 'best_model.safetensors'
    if _last_pt.exists():
        resume_epoch = load_last_checkpoint(trainer, optimizer, scheduler, ckpt_dir)
    elif _sd_path is not None or _sf_path.exists():
        if _sd_path is not None:
            model.load_state_dict(torch.load(_sd_path, map_location=device, weights_only=False))
            log(f'Torch model weights loaded from {_sd_path}')
        else:
            from safetensors.torch import load_file as _sf_load
            model.load_state_dict(_sf_load(str(_sf_path)))
            log(f'Torch model weights loaded from {_sf_path}')
        for _name, _obj in (('optimizer.pt', optimizer), ('scheduler.pt', scheduler)):
            if (ckpt_dir / _name).exists():
                _obj.load_state_dict(torch.load(ckpt_dir / _name, map_location=device,
                                                weights_only=False))
                log(f'{_name[:-3]} state loaded from {ckpt_dir / _name}')
            else:
                log(f'[WARN] no {_name} in {ckpt_dir}: the {_name[:-3]} restarts from the config')
        _state_f = ckpt_dir / 'state.json'
        if _state_f.exists():
            with open(_state_f) as _fs:
                resume_epoch = int(json.load(_fs).get('epoch', checkpoint_epoch))
        else:
            resume_epoch = int(checkpoint_epoch)
    else:
        raise FileNotFoundError(
            f"No recognized model file in periodic checkpoint dir: {ckpt_dir}\n"
            "Expected one of: best_model_state_dict.pt, model_state_dict.pt, "
            "best_model.safetensors, last_model.pt")

remaining_epochs = total_epochs - resume_epoch
if remaining_epochs <= 0:
    log(f'[INFO] Already at or past epoch {resume_epoch - 1} (total_epochs={total_epochs}). '
        'Increase total_epochs to continue.')
    sys.exit(0)

trainer.n_epochs = remaining_epochs
_T = getattr(scheduler, 'T_max', None) or getattr(scheduler, 'T_0', None)
log(f'lr_schedule: {lr_spec["name"]}, period {_T} (restored), '
    f'lr now {optimizer.param_groups[0]["lr"]:.4g}')
if lr_spec['name'] != 'cosine_restarts' and _T is not None and _T < total_epochs:
    log(f'[WARN] the cosine period ({_T} epochs, from the checkpoint) ends before '
        f'total_epochs={total_epochs}: past epoch {_T} the learning rate rises again. '
        'To continue with restarts, train the original run with lr_schedule: '
        'cosine_restarts (docs: Training -> Learning-rate schedule).')
log(f'Resuming from epoch {resume_epoch}  →  training {remaining_epochs} more epochs '
    f'(target total: {total_epochs})')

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
    save_last_checkpoint(trainer, optimizer, scheduler, total_epochs, model_dir,
                         config_path=args.config)

log_peak_memory(log, cuda=True)

log('Shutting down DataLoader workers ...')
del train_loader
test_loaders.clear()
gc.collect()

_title_parts = [f'FNO Resume ({model_type})']
if lazy:
    _title_parts.append('lazy')
if data_source != 'local':
    _title_parts.append(f'{data_source} {remote_mode}')
_title = _title_parts[0] + (f' ({", ".join(_title_parts[1:])})' if len(_title_parts) > 1 else '')

history.save(f'{odir}/metrics_resume.json')
history.plot(save_path=f'{odir}/training_curves_resume.svg', title=_title)
log(f'metrics   → {odir}/metrics_resume.json')
log(f'curves    → {odir}/training_curves_resume.svg')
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
