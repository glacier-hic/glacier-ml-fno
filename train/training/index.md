# Training: workflow_torch

`workflow_torch/train.py` trains one model from one YAML file, and `resume.py` continues it. Both build everything through the same shared pieces as evaluation: `build_source` for the files, `build_dataloaders` for split, normalization, windowing and loaders, and `_model.build_model` for the network. This page lists what they do, in order, every config key, and the files they leave behind.

## What train.py does

1. **Reads the config** and checks the windowing against the model type (`validate_windowing`): a combination that would let the model read its own target is rejected before any data is read ([Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md)).
1. **Resolves the inputs**: local paths, or OSDF / GCS files downloaded once into `cache_dir` or streamed ([Remote data](https://glacier-hic.github.io/glacier-ml-fno/data/remote/index.md)).
1. **Opens the files lazily** with `build_source`, an `EvolutionArray` over all files, and takes the grid (`$\tau_{\min}$`, `$\Delta\tau$`, `$\eta_{\min}$`, `$\Delta\eta$`, `$x_{\min}$`, ...) from them ([The reader](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md)).
1. **Cuts train from validation** with `train_split`: rows `[0, n_train)` train, `n_train = int(n_total * train_ratio)`, moved so that no shared background sits on both sides ([Train, test and overlap](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md)).
1. **Fingerprints every train and validation event** and writes `model_dir/data_manifest.json`.
1. **Builds the normalizer and the loaders** with `build_dataloaders`: a data-driven normalizer is fitted on the training rows; a batched collate normalizes each batch in place and cuts `x` and `y`. The normalizer is saved as `model_dir/normalizer.npz`.
1. **Builds the model** for the first batch's shape (for the default: `x` and `y` of shape `(1, 4, 64, 64, 32, 111)`).
1. **Trains** with neuraloperator's `Trainer`: AdamW, a cosine learning-rate schedule with `T_max = 30` epochs, `H1Loss(d=4)` as the training loss, `H1Loss` and `LpLoss(d=4, p=2)` on the validation split every `eval_interval` epochs ([Losses](https://glacier-hic.github.io/glacier-ml-fno/norm/losses/index.md)). The epoch with the lowest validation `$L^2$` is saved as `best_model_state_dict.pt`.
1. **Saves** `last_model.pt` (model, optimizer, scheduler, epoch) and a copy of the config, writes `metrics.json` and `training_curves.svg`, logs the peak memory, and uploads `odir` and `model_dir` if `output_prefix` is set.

The first lines of a run's log show what was built; from the default configuration on the GB10:

```text
source:      EvolutionArray  shape=(10, 4, 64, 64, 32, 112)
grid_params: {'tau_min': 0.5, 'dtau': 0.1, 'eta_min': -4.84375, 'deta': 0.3125, 'x_min': -12.20625, 'dx': 0.3875, 'y_min': -12.20625, 'dy': 0.3875}
total events used: 10  →  train=8  val=2
data manifest → checkpoints/data_manifest.json  (8 train, 2 val rows)
windowing resolved: {'mode': 'trajectory', 'window': 111, 'start': 'zero', 'loss_positions': 'all', 'n_starts': 1, 'per_sample_start': False, 'skip_freezeout': True}
normalizer:      Normalizer(name='none', tau_min=0.5, dtau=0.1, alpha=1.0, ref=None)
batch x shape: (1, 4, 64, 64, 32, 111)  y shape: (1, 4, 64, 64, 32, 111)
Model memory usage: 1152.01 MB
[0] time=35.40, avg_loss=4.0001, train_err=4.0001
Eval: 64_h1=3.9497, 64_l2=3.9655
peak CPU memory (RSS): 2.03 GB
peak CUDA memory:      31.43 GB
total time: 50.2s
```

## Config keys

[`config.yaml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_torch/config.yaml) documents every key inline; the full table across all scripts is in [Config keys](https://glacier-hic.github.io/glacier-ml-fno/reference/config/index.md). "Default" is the value when the key is absent; a key with an empty default must be given.

### Data

| key                            | default             | meaning                                                                             |
| ------------------------------ | ------------------- | ----------------------------------------------------------------------------------- |
| `data_source`                  | `local`             | `local`, `osdf` or `gcs`; the shipped config uses `osdf`                            |
| `remote_mode`                  | `download`          | remote only: `download` (once into `cache_dir`) or `stream` (byte ranges over HTTP) |
| `input_dir`                    | `.`                 | directory or remote URI prepended to each input file                                |
| `input_files`                  |                     | list of `.h5` files, concatenated in order                                          |
| `nevents_in`, `start_event`    | `-1`, `0`           | how many rows to use (−1 = all), the first global row                               |
| `h5_key`                       | `arr`               | `arr`, `arr_bg` (background leg of a pair file) or `both` (both legs as rows)       |
| `unique_bg`                    | `null`              | drop events on an already used background; `null` = on for `arr_bg`                 |
| `group_split`                  | `true`              | keep a shared background on one side of the train/val cut                           |
| `duplicate_check`              | `warn`              | fingerprint check: `warn`, `error` (stop on a train/val leak), `off`                |
| `lazy`                         | `true`              | read per batch; `false` loads all events into memory                                |
| `reader`, `ntau`               | `pyglacier`, `null` | the only reader; the τ length (`null` = the longest file's)                         |
| `cache_dir`, `overwrite_cache` | `./data`, `false`   | where remote files land; refetch                                                    |
| `gcs_key_file`                 |                     | GCS service-account key                                                             |

### Normalization, grid and windowing

| key                               | default        | meaning                                                                                                                                                         |
| --------------------------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `normalization.name`              | `none`         | `none`, `etau75_3d`, `etau75_eta_3d`, `etau75_eta_shape_3d`, `cosh_etau75_3d` ([Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/index.md))     |
| `normalization.alpha`             | `1.0`          | exponent of `cosh_etau75_3d`                                                                                                                                    |
| `norm_chunk_size`                 | `64`           | events per chunk when fitting a data-driven table from a non-lazy source                                                                                        |
| `downsample`                      | off            | `spatial_factor`, `tau_stride`, `reduce`: coarsen the grid before the slices ([Downsampling](https://glacier-hic.github.io/glacier-ml-fno/data/tools/index.md)) |
| `train_ratio`                     | `0.8`          | fraction of rows for training                                                                                                                                   |
| `xyslice`, `etaslice`, `tauslice` | `[null, null]` | Python slices `[start, stop]` of the grid; `[null, -1]` drops the last bin                                                                                      |
| `windowing`                       | `trajectory`   | how `x`/`y` are cut from an event ([Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md))                                          |

### Model

| key                             | default | meaning                                                                                                                                 |
| ------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `model_type`                    | `fno`   | `fno`, `causal_fno4d`, `causal_fno4d_tau_eta`, `loglo_tau_eta` ([Models](https://glacier-hic.github.io/glacier-ml-fno/models/index.md)) |
| `hidden_channels`               |         | width of the FNO layers (16 in the shipped config)                                                                                      |
| `n_modes`                       |         | Fourier modes `[x, y, eta, tau]` (`[32, 32, 16, 16]`); one key for all model types, the τ entry unused by the causal and LOGLO models   |
| `causal_fno4d`, `loglo_tau_eta` | `{}`    | extra arguments of those models                                                                                                         |

### Training, loader, output

| key                      | default          | meaning                                                                                                                 |
| ------------------------ | ---------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `n_epochs`               |                  | epochs to train (1 in the shipped config)                                                                               |
| `batch_size`             |                  | events per training batch (1)                                                                                           |
| `lr`, `weight_decay`     | required, `1e-4` | AdamW (`8e-3` in the shipped config)                                                                                    |
| `eval_interval`          | `2`              | validate every this many epochs                                                                                         |
| `test_batch_sizes`       | `[10]`           | one validation loader per entry (`[2]` in the shipped config)                                                           |
| `checkpoint_freq`        | `null`           | write `checkpoint_<epoch>/` every this many epochs                                                                      |
| `min_save_epoch`         | `null`           | no best-model saves before this epoch                                                                                   |
| `save_last`              | `true`           | write `last_model.pt`; needed to resume                                                                                 |
| `loader.num_workers`     | `0`              | DataLoader worker processes (4 in the shipped config)                                                                   |
| `loader.prefetch_factor` | `2`              | batches queued per worker                                                                                               |
| `loader.pin_memory`      | `null`           | `null` = on only for a discrete CUDA GPU ([Memory](https://glacier-hic.github.io/glacier-ml-fno/train/memory/index.md)) |
| `loader.locality_block`  | `null`           | `BlockBatchSampler` block size for sequential reads                                                                     |
| `odir`, `model_dir`      | required, `odir` | logs and metrics; checkpoints (`./out`, `./checkpoints`)                                                                |
| `log_directly`           | `true`           | also write the console log to `odir/training.log`                                                                       |
| `output_prefix`          |                  | `osdf:///...` or `gs://...`: upload `odir` and `model_dir` after the run                                                |

## The files it writes

From the default configuration (151 M parameters, 302 M real numbers; the sizes scale with the model):

| file                                                                     | where       | content                                                                                                                                   |
| ------------------------------------------------------------------------ | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `training.log`                                                           | `odir`      | the configuration summary and every epoch's losses                                                                                        |
| `metrics.json`, `training_curves.svg`                                    | `odir`      | the per-epoch losses (`train`: `avg_loss`, `train_err`; `eval`: `64_h1`, `64_l2`), plotted                                                |
| `best_model_state_dict.pt`                                               | `model_dir` | weights of the best validation epoch (1.2 GB)                                                                                             |
| `best_model_metadata.pkl`, `manifest.pt`, `optimizer.pt`, `scheduler.pt` | `model_dir` | the rest of neuraloperator's best-model save (`optimizer.pt` 2.4 GB)                                                                      |
| `last_model.pt`                                                          | `model_dir` | model, optimizer and scheduler state and the epoch, for resuming (3.6 GB)                                                                 |
| `config.yaml`                                                            | `model_dir` | a copy of the training config                                                                                                             |
| `normalizer.npz`                                                         | `model_dir` | the normalization and its fitted table ([Data-driven references](https://glacier-hic.github.io/glacier-ml-fno/norm/data-driven/index.md)) |
| `data_manifest.json`                                                     | `model_dir` | the train and validation events with their fingerprints ([overlap](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md))  |
| `embedding_grid.json`                                                    | `model_dir` | the τ/η grid of the models with a coordinate embedding                                                                                    |
| `checkpoint_<N>/`                                                        | `model_dir` | periodic saves, with `checkpoint_freq`                                                                                                    |

Before an upload with `output_prefix`, `optimizer.pt`, `scheduler.pt` and `regularizer.pt` are deleted from `model_dir`: the resume state is in `last_model.pt`.

## Resuming: resume.py

`resume.py` restores a run and trains it up to `total_epochs`. Its config, [`config_resume.yaml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_torch/config_resume.yaml), repeats the training config (the data, slicing, model and optimizer keys must match the original run) and adds:

| key                   | default               | meaning                                                                  |
| --------------------- | --------------------- | ------------------------------------------------------------------------ |
| `total_epochs`        |                       | the final epoch count; the run trains `total_epochs − resume_epoch` more |
| `resume_model_source` | `local`               | `local`, or `remote` for an `osdf://` / `gs://` `resume_model_dir`       |
| `resume_model_dir`    | `model_dir`           | where the checkpoint is                                                  |
| `checkpoint_type`     | `last`                | `last` (`last_model.pt`) or `periodic` (`checkpoint_<N>/`)               |
| `checkpoint_epoch`    |                       | N, for `periodic`                                                        |
| `local_model_cache`   | `./cache/checkpoints` | download target for a remote checkpoint                                  |

What it keeps from the original run:

- **The normalizer**, loaded from `normalizer.npz` in the checkpoint directory or `model_dir` and passed to `build_dataloaders` unchanged: never refit. The `normalization:` block of the resume config is used only if no file is found.
- **The training events.** The new `data_manifest.json` keeps the original run's train rows as well, since the model has seen them.
- **The τ/η grid** of embedding models, checked against `embedding_grid.json` (`verify_embedding_grid`).
- **Optimizer, scheduler and epoch** from `last_model.pt`, or with `checkpoint_type: periodic` from `checkpoint_<N>/`: the weights (`best_model_state_dict.pt`, or `model_state_dict.pt` without `save_best`), `optimizer.pt` and `scheduler.pt`. A missing optimizer or scheduler file is reported and that part restarts from the config. If the run is already at `total_epochs`, it says so and stops.

`checkpoint_<N>/` is written at the start of epoch N and holds the state after epochs 0 … N−1, so a periodic resume continues at epoch N:

```yaml
# config_resume.yaml
checkpoint_type: periodic
checkpoint_epoch: 2        # checkpoint_2/: trained epochs 0 and 1; resumes at epoch 2
total_epochs: 30
```
