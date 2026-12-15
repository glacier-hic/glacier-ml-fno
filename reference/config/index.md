# Config keys

Every key of the four YAML configs: `workflow_torch/config.yaml` (`train.py`), `config_resume.yaml` (`resume.py`), `config_eval.yaml` (`evaluate.py`) and `workflow_mlx/config.yaml` (the MLX training test). The configs in the repository are templates with comments; the guides are [Training: workflow_torch](https://glacier-hic.github.io/glacier-ml-fno/train/training/index.md), [Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md), [Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md) and [MLX training (test)](https://glacier-hic.github.io/glacier-ml-fno/mlx/training/index.md).

Each table has two default columns. **In the config** is what the file in the repository sets (*commented* when the line is there but commented out, empty when the key is not in the file). **If missing** is what the script uses when the key is absent; *required* means the script stops without it. The two differ in places, for instance `data_source` (`osdf` in the configs, `local` if missing) and `test_batch_sizes` (`[2]` and `[10]`).

## workflow_torch/config.yaml

Read by `train.py`. `resume.py` reads the same keys ([below](#workflow_torchconfig_resumeyaml)).

### Remote data and outputs

| key                 | in the config   | if missing                                    | meaning                                                                                                                                                                                |
| ------------------- | --------------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data_source`       | `osdf`          | `local`                                       | where the input files are: `local`, `osdf`, `gcs` (`gcs_download` is read as `gcs` + `download`)                                                                                       |
| `remote_mode`       | `download`      | `download`                                    | `download`: copy each file once into `cache_dir`, then read from disk; `stream`: read byte ranges over HTTP, no copy                                                                   |
| `cache_dir`         | `../data/cache` | `./data` (or the former key `local_data_dir`) | downloads land in `cache_dir/osdf/...` or `cache_dir/gs/...`, mirroring the remote path                                                                                                |
| `overwrite_cache`   | `false`         | `false`                                       | fetch again although a copy with the remote size is there                                                                                                                              |
| `gcs_key_file`      | *commented*     | none                                          | GCS service-account key                                                                                                                                                                |
| `gcs_show_progress` | *commented*     | none                                          | progress display of GCS uploads                                                                                                                                                        |
| `output_prefix`     | *commented*     | none (or the former key `gcs_output_prefix`)  | after the run, upload `odir` to `<prefix>/logs` and `model_dir` to `<prefix>/checkpoints`: `osdf:///<namespace>/...` (through GLACIER's `js_osdf.py`, after its `login`) or `gs://...` |

### Output

| key         | in the config   | if missing | meaning                                                                                                                     |
| ----------- | --------------- | ---------- | --------------------------------------------------------------------------------------------------------------------------- |
| `odir`      | `./out`         | *required* | log (`training.log`), metrics, training curves                                                                              |
| `model_dir` | `./checkpoints` | `odir`     | `best_model_state_dict.pt`, `last_model.pt`, `normalizer.npz`, `data_manifest.json`, `embedding_grid.json`, `checkpoint_N/` |

### Input data

| key               | in the config                                     | if missing  | meaning                                                                                                                                 |
| ----------------- | ------------------------------------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `input_dir`       | `osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro` | `.`         | prefix of each input file: a directory or a remote URI                                                                                  |
| `input_files`     | the two files of the test production              | *required*  | files read as one data set, in this order; a full URI is taken as it is                                                                 |
| `nevents_in`      | `-1`                                              | `-1`        | events to use across all files; `-1` = all                                                                                              |
| `start_event`     | `0`                                               | `0`         | first global event index                                                                                                                |
| `h5_key`          | *commented* (`arr`)                               | `arr`       | evolution of a pair file: `arr` (jet leg), `arr_bg` (background leg), `both` (the two legs as separate rows, interleaved per event)     |
| `unique_bg`       | *commented* (`null`)                              | `null`      | drop events that reuse an earlier background; `null` = on for `arr_bg`, off for `arr`; or per key, `{arr_bg: true, arr: true}`          |
| `group_split`     | *commented* (`true`)                              | `true`      | move the train/validation cut so no background is on both sides                                                                         |
| `duplicate_check` | *commented* (`warn`)                              | `warn`      | fingerprint every train and validation event and write `data_manifest.json`: `warn`, `error` (stop on a train/validation leak) or `off` |
| `lazy`            | `true`                                            | `true`      | `true`: read per batch; `false`: load all events into memory                                                                            |
| `reader`          | `pyglacier`                                       | `pyglacier` | `EvolutionArray`, the only reader; `legacy` raises (retired, in the tag `fno4d-final`)                                                  |
| `ntau`            | *commented* (`null`)                              | `null`      | τ length of the array; `null` = the longest file's; frames past a file's end read as 0                                                  |

### Normalization

| key                   | in the config | if missing | meaning                                                                                                                                                     |
| --------------------- | ------------- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `normalization.name`  | `none`        | `none`     | `none`, `etau75_3d`, `etau75_eta_3d`, `etau75_eta_shape_3d`, `cosh_etau75_3d` ([Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/index.md)) |
| `normalization.alpha` |               | `1.0`      | exponent of cosh(η), read by `cosh_etau75_3d` only                                                                                                          |
| `norm_chunk_size`     | `64`          | `64`       | events per chunk when the data-driven reference is fitted                                                                                                   |

### Downsampling

The whole `downsample:` block is commented out in the config; without it the grid is not changed. It is applied before the slices ([Downsampling, repadding, rechunking](https://glacier-hic.github.io/glacier-ml-fno/data/tools/index.md)).

| key                          | if missing | meaning                                                                                         |
| ---------------------------- | ---------- | ----------------------------------------------------------------------------------------------- |
| `downsample.spatial_factor`  | `1`        | one integer factor for nx, ny, neta                                                             |
| `downsample.spatial_factors` | none       | `[fx, fy, feta]`, overrides `spatial_factor`                                                    |
| `downsample.spatial_target`  | none       | trilinear resampling to this shape instead (`0` or `null` keeps an axis); overrides the factors |
| `downsample.tau_stride`      | `1`        | τ stride (1 = off; may be fractional with `tau_interp: linear`)                                 |
| `downsample.tau_interp`      | `skip`     | `skip` (keep every k-th frame) or `linear` (X-SCAPE's linear interpolation)                     |
| `downsample.reduce`          | `mean`     | `mean` (block average) or `subsample`                                                           |
| `downsample.boundary`        | `crop`     | an axis not divisible by the factor: `crop` or `pad`                                            |
| `downsample.pad_mode`        | `edge`     | with `boundary: pad`: a `numpy.pad` mode (`edge`, `reflect`, `zero`, ...)                       |
| `downsample.side`            | `end`      | where cropped or padded cells go: `end` or `both`                                               |

### Slices and split

| key           | in the config  | if missing | meaning                                                                                                             |
| ------------- | -------------- | ---------- | ------------------------------------------------------------------------------------------------------------------- |
| `train_ratio` | `0.8`          | `0.8`      | fraction of events for training (moved by `group_split`)                                                            |
| `xyslice`     | `[null, null]` | full axis  | `[start, stop]` on x and y; `[null, -1]` drops the last bin of an odd MUSIC-style grid (FNO4d's 65 × 65 × 33 files) |
| `etaslice`    | `[null, null]` | full axis  | `[start, stop]` on η                                                                                                |
| `tauslice`    | `[null, null]` | full axis  | `[start, stop]` on τ                                                                                                |

### Windowing

The `windowing:` block is commented out in the config; without it the mode is `trajectory`. The combination with `model_type` is checked before any data is read ([Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md)).

| key                          | if missing   | meaning                                                                                                                                                       |
| ---------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `windowing.mode`             | `trajectory` | `trajectory` (x = u₀ repeated T−1 times), `autoregressive` (x = steps 0..T−2), `window` (W steps from a start s), `pair` (a window of 1 with a sampled start) |
| `windowing.window`           | `null`       | W, for `mode: window` only (1 ≤ W ≤ T−1)                                                                                                                      |
| `windowing.start`            | `zero`       | `zero` or `random` (Tier 1: one start per batch)                                                                                                              |
| `windowing.loss_positions`   | `all`        | `all` (every position is a training signal) or `last` (the last only; exempt from the leakage check)                                                          |
| `windowing.per_sample_start` | `false`      | `true` (Tier 2): every sample its own start, the data set becomes (event, start); no `start` key needed; refused for `trajectory` and `autoregressive`        |
| `windowing.skip_freezeout`   | `true`       | with `per_sample_start`: drop windows whose target is freeze-out padding                                                                                      |

A mode other than `trajectory` with `loss_positions: all` needs a τ-safe `model_type` (`causal_fno4d`, `causal_fno4d_tau_eta`, `loglo_tau_eta`): plain `fno` mixes τ and would read the target from its input. A causal model at a window of 1 (`pair`) is refused too.

### Model

| key               | in the config      | if missing | meaning                                                                                                                                 |
| ----------------- | ------------------ | ---------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `model_type`      | `fno`              | `fno`      | `fno`, `causal_fno4d`, `causal_fno4d_tau_eta`, `loglo_tau_eta` ([Models](https://glacier-hic.github.io/glacier-ml-fno/models/index.md)) |
| `hidden_channels` | `16`               | *required* | width of the FNO layers                                                                                                                 |
| `n_modes`         | `[32, 32, 16, 16]` | *required* | Fourier modes `[x, y, eta, tau]`, one key for every model type; `fno` uses all four, the causal and LOGLO models the first three        |
| `causal_fno4d`    | *commented*        | `{}`       | keyword arguments of `CausalFNO4D` / `CausalFNO4DTauEta`, below                                                                         |
| `loglo_tau_eta`   | *commented*        | `{}`       | keyword arguments of `LogLoTauEta`, below                                                                                               |

`causal_fno4d:` (the config's commented example sets `n_layers: 7`, `tau_max: 12.4`, `eta_max: 5.0`); the defaults are the constructor's, except `eta_max`:

| key                  | if missing       | meaning                                                                                                                                                                                                                                                                         |
| -------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `n_layers`           | `7`              | depth; with kernel 2 and doubling dilation the temporal receptive field is 2^`n_layers` steps                                                                                                                                                                                   |
| `t_kernel_size`      | `2`              | kernel of the causal τ convolution                                                                                                                                                                                                                                              |
| `dilation_schedule`  | `double`         | `double` or `constant`                                                                                                                                                                                                                                                          |
| `factorization`      | `tucker`         | factorization of the spectral weights                                                                                                                                                                                                                                           |
| `rank`               | `0.05`           | factorization rank                                                                                                                                                                                                                                                              |
| `tau_max`, `eta_max` | `12.4`, the grid | scales of the sinusoidal τ/η embedding; `causal_fno4d_tau_eta` only. A missing `eta_max` is the value in `embedding_grid.json` (resume, evaluation), else the η grid's outer edge; a missing `tau_max` the recorded value, else 12.4. A warning if a span reaches 2 × the scale |

`loglo_tau_eta:` (the config's commented example sets `patch_size`, `n_layers`, `causal`, `tau_max`, `eta_max`, `hfp_noise_alpha`, `use_checkpoint`, `n_modes_spatial`); the defaults are the constructor's, except `eta_max`:

| key                                  | if missing                   | meaning                                                                                             |
| ------------------------------------ | ---------------------------- | --------------------------------------------------------------------------------------------------- |
| `n_modes_spatial`                    | the first three of `n_modes` | global spectral modes (x, y, η)                                                                     |
| `patch_size`                         | `[16, 16, 8]`                | patch of the local branch; must divide the grid after downsampling                                  |
| `n_modes_local`                      | `patch_size`                 | modes kept per patch (an ablation override)                                                         |
| `n_layers`                           | `7`                          | depth                                                                                               |
| `causal`                             | `false`                      | `true` adds the dilated causal τ convolution; refused at a window of 1                              |
| `t_kernel_size`, `dilation_schedule` | `2`, `double`                | of that convolution                                                                                 |
| `tau_max`, `eta_max`                 | `12.4`, the grid             | embedding scales, as for `causal_fno4d`                                                             |
| `hfp_noise_alpha`                    | `0.025`                      | high-frequency-adaptive input noise during training; 0 = off                                        |
| `hfp_pool`                           | `4`                          | pooling kernel and stride of the high-frequency extractor                                           |
| `use_local_branch`, `use_hfp_branch` | `true`, `true`               | switch the two LOGLO branches (the 2 × 2 of the LOGLO plan)                                         |
| `branch_sum`                         | `mean`                       | how the three branches combine: `mean` or `sum` (the paper's; grows with the branch count at depth) |
| `local_branch`                       | `spectral`                   | `spectral`; `cno` is reserved and raises                                                            |
| `use_delta_tau`                      | `false`                      | two extra input channels embedding the local Δτ (changes the state dict)                            |
| `factorization`, `rank`              | `tucker`, `0.05`             | of the spectral weights                                                                             |
| `use_checkpoint`                     | `false`                      | gradient checkpointing of each block                                                                |
| `cno_cfg`                            | `null`                       | reserved for `local_branch: cno`                                                                    |

### Training

| key                | in the config | if missing | meaning                                            |
| ------------------ | ------------- | ---------- | -------------------------------------------------- |
| `n_epochs`         | `1`           | *required* | epochs                                             |
| `batch_size`       | `1`           | *required* | training batch size                                |
| `test_batch_sizes` | `[2]`         | `[10]`     | validation batch size(s)                           |
| `eval_interval`    | `2`           | `2`        | validate every N epochs                            |
| `checkpoint_freq`  | `null`        | `null`     | write `checkpoint_N/` every N epochs; `null` = off |
| `min_save_epoch`   | `null`        | `null` (0) | no best-model save before this epoch               |
| `save_last`        | `true`        | `true`     | write `last_model.pt`, needed to resume            |
| `lr`               | `8.0e-3`      | *required* | AdamW learning rate (cosine annealing, `T_max=30`) |
| `weight_decay`     | `1.0e-4`      | `1e-4`     | AdamW weight decay                                 |
| `log_directly`     | `true`        | `true`     | write `odir/training.log`                          |

### Loader

| key                      | in the config        | if missing                         | meaning                                                                                                          |
| ------------------------ | -------------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `loader.num_workers`     | `4`                  | `0` (or a top-level `num_workers`) | DataLoader workers; 0 = read in the main process. A streamed remote source on macOS runs with 0                  |
| `loader.prefetch_factor` | `2`                  | `2`                                | batches each worker reads ahead                                                                                  |
| `loader.pin_memory`      | *commented* (`null`) | `null`                             | `null` = on only for a discrete CUDA GPU (off on the GB10 and on MPS)                                            |
| `loader.locality_block`  | *commented* (`256`)  | `null`                             | `BlockBatchSampler` block size for sequential reads; with `per_sample_start` it defaults to the number of starts |

## workflow_torch/config_resume.yaml

Read by `resume.py`. The data, model, optimizer and loader keys are those of `train.py`, with the same defaults if missing, and must match the original run; `n_epochs` is not read. The config in the repository repeats the training config's values. The normalizer is loaded from the checkpoint directory; `normalization` is used only when the checkpoint has no `normalizer.npz`. The log is appended to.

| key                   | in the config   | if missing            | meaning                                                                                                          |
| --------------------- | --------------- | --------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `total_epochs`        | `5`             | *required*            | the final epoch; the run trains the epochs left after the checkpoint's                                           |
| `resume_model_source` | `local`         | `local`               | `local`, or `remote` when `resume_model_dir` is an `osdf://` or `gs://` URI (`gcs_download` is read as `remote`) |
| `resume_model_dir`    | `./checkpoints` | `model_dir`           | the directory of the checkpoint                                                                                  |
| `checkpoint_type`     | `last`          | `last`                | `last` (`last_model.pt`) or `periodic` (`checkpoint_N/`)                                                         |
| `checkpoint_epoch`    | *commented*     | none                  | N of `checkpoint_N/`; required for `periodic`                                                                    |
| `local_model_cache`   | *commented*     | `./cache/checkpoints` | where a remote checkpoint is downloaded                                                                          |

## workflow_torch/config_eval.yaml

Read by `evaluate.py`. The architecture and the data preparation come from the training config named by `train_config` (`hidden_channels`, `n_modes`, `model_type`, `causal_fno4d`, `loglo_tau_eta`, `windowing`, `train_ratio`, the slices, `downsample`, `group_split`, and `input_dir`/`input_files` when the training files are scored), so they always match the model. The normalizer is `normalizer.npz` from the model directory; without it the script stops.

| key                                     | in the config        | if missing                                                               | meaning                                                                                                                                                                                                   |
| --------------------------------------- | -------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `train_config`                          | `./config.yaml`      | *required*                                                               | the training config of the run                                                                                                                                                                            |
| `model_dir`                             | `./checkpoints`      | the training config's `model_dir`, else its `odir`                       | the checkpoint directory                                                                                                                                                                                  |
| `checkpoint_type`                       | `best`               | `best`                                                                   | `best` (`best_model_state_dict.pt`), `last` (`last_model.pt`), `checkpoint_N`                                                                                                                             |
| `checkpoint_epoch`                      | *commented*          | `10`                                                                     | N for `checkpoint_N`                                                                                                                                                                                      |
| `data_source`                           | *commented*          | the training run's when its files are scored, else `local`               | `local`, `osdf`, `gcs`                                                                                                                                                                                    |
| `remote_mode`                           |                      | the training run's when its files are scored, else `download`            | `download` or `stream`                                                                                                                                                                                    |
| `use_train_split`                       | `true`               | `true`                                                                   | `true`: score the held-out validation split of the training files                                                                                                                                         |
| `eval_input_files`                      | *commented*          | none                                                                     | separate files to score instead                                                                                                                                                                           |
| `eval_input_dir`                        | *commented*          | `.`                                                                      | their directory or remote URI                                                                                                                                                                             |
| `nevents`                               | `-1`                 | `-1`                                                                     | cap on events read; `-1` = all                                                                                                                                                                            |
| `eval_overlap`                          | `exclude`            | `exclude`                                                                | events the model was trained on (by the run's `data_manifest.json`): `exclude`, `report`, `error`, `off` ([Train, test and overlap](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md)) |
| `h5_key`, `unique_bg`, `reader`, `ntau` |                      | the training config's                                                    | as for training                                                                                                                                                                                           |
| `cache_dir`                             | *commented*          | the training run's (when its files are scored), else `./cache/eval_data` | remote downloads                                                                                                                                                                                          |
| `overwrite_cache`                       |                      | `false`                                                                  | fetch again                                                                                                                                                                                               |
| `gcs_key_file`                          | *commented*          | the training run's (when its files are scored)                           | GCS key                                                                                                                                                                                                   |
| `active_threshold`                      | `0.3`                | `0.3`                                                                    | energy-density mask in GeV/fm³ for the relative metrics; `0` = off                                                                                                                                        |
| `eval_batch_size`                       | `8`                  | `8`                                                                      | inference batch size                                                                                                                                                                                      |
| `metric_backend`                        | `numpy`              | `numpy`                                                                  | `numpy` or `torch` (FFT metrics on the GPU)                                                                                                                                                               |
| `odir`                                  | `./out_eval`         | `./out_eval`                                                             | `metrics_eval.json`, `dashboard.png`, `nrmse_heatmap.png`                                                                                                                                                 |
| `save_figures`                          | `true`               | `true`                                                                   | write the figures                                                                                                                                                                                         |
| `rollout.enabled`                       | *commented*          | `false`                                                                  | score a growing-prefix rollout against teacher forcing; needs a τ-safe `model_type`; costs ~T²/2 slice passes                                                                                             |
| `rollout.n_events`                      | *commented* (`4`)    | `4`                                                                      | events to roll                                                                                                                                                                                            |
| `rollout.n_steps`                       | *commented* (`null`) | `null`                                                                   | steps; `null` = the whole trajectory                                                                                                                                                                      |
| `rollout.batch_size`                    | *commented* (`1`)    | `1`                                                                      | rollout batch size                                                                                                                                                                                        |

## workflow_mlx/config.yaml

Read by `workflow_mlx/train.py`, the plain MLX training test. The data, remote and output keys mean what they mean for `workflow_torch`; the table lists what the file sets and what the MLX script uses if a key is missing.

| key                                                                  | in the config                                     | if missing                          | meaning                                                                                            |
| -------------------------------------------------------------------- | ------------------------------------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| `data_source`                                                        | `osdf`                                            | `local`                             | as above                                                                                           |
| `remote_mode`                                                        | `download`                                        | `download`                          | as above                                                                                           |
| `input_dir`                                                          | `osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro` | `.`                                 | as above                                                                                           |
| `input_files`                                                        | the two files of the test production              | *required*                          | as above                                                                                           |
| `cache_dir`                                                          | `../data/cache`                                   | `./data`                            | as above                                                                                           |
| `overwrite_cache`, `gcs_key_file`, `output_prefix`                   |                                                   | `false`, none, none                 | as above                                                                                           |
| `reader`                                                             | `pyglacier`                                       | `pyglacier`                         | as above                                                                                           |
| `h5_key`                                                             | *commented* (`arr`)                               | `arr`                               | as above                                                                                           |
| `unique_bg`, `ntau`, `start_event`, `group_split`, `duplicate_check` |                                                   | `null`, `null`, `0`, `true`, `warn` | as above                                                                                           |
| `nevents_in`                                                         | `-1`                                              | `-1`                                | as above                                                                                           |
| `odir`                                                               | `./out`                                           | *required*                          | `training_mlx.log`, `metrics_mlx.json`, `training_curves_mlx.svg`                                  |
| `model_dir`                                                          | `./checkpoints`                                   | `odir`                              | `best_model.safetensors`, `last_model.safetensors`, `normalizer.npz`, `data_manifest.json`         |
| `model_type`                                                         | `fno`                                             | `fno`                               | `fno` only; anything else is refused                                                               |
| `windowing`                                                          |                                                   | trajectory                          | `trajectory` only; anything else is refused                                                        |
| `n_modes`                                                            | `[8, 8, 8, 8]`                                    | *required*                          | Fourier modes                                                                                      |
| `hidden_channels`                                                    | `16`                                              | *required*                          | width                                                                                              |
| `xyslice`                                                            | `[16, 48]`                                        | full axis                           | crop to 32 × 32                                                                                    |
| `etaslice`                                                           | `[8, 24]`                                         | full axis                           | crop to 16                                                                                         |
| `tauslice`                                                           | `[0, 40]`                                         | full axis                           | the first 40 frames                                                                                |
| `normalization.name`                                                 | `etau75_3d`                                       | `none`                              | as above                                                                                           |
| `norm_chunk_size`, `downsample`                                      |                                                   | `64`, none                          | as above                                                                                           |
| `n_epochs`                                                           | `3`                                               | *required*                          | epochs                                                                                             |
| `batch_size`                                                         | `2`                                               | *required*                          | training batch size                                                                                |
| `test_batch_sizes`                                                   | `[2]`                                             | `[10]`                              | validation batch size(s)                                                                           |
| `train_ratio`                                                        | `0.8`                                             | `0.8`                               | training fraction                                                                                  |
| `lr`                                                                 | `0.001`                                           | *required*                          | AdamW learning rate at epoch 0; cosine annealing per epoch with `T_max` 30, as in `workflow_torch` |
| `weight_decay`                                                       | `0.0001`                                          | `1e-4`                              | AdamW weight decay                                                                                 |
| `eval_interval`                                                      | `1`                                               | `2`                                 | validate every N epochs                                                                            |
| `checkpoint_freq`, `min_save_epoch`                                  |                                                   | none, none                          | as above                                                                                           |
| `save_last`                                                          | `true`                                            | `true`                              | write the last model, optimizer state and `last_state.json`                                        |
| `log_directly`                                                       |                                                   | `true`                              | write the log file                                                                                 |
| `seed`                                                               | `0`                                               | `null`                              | seeds MLX (model init), torch (shuffle) and numpy; `null` = a different run each time              |
| `loader.num_workers`                                                 | `2`                                               | `0`                                 | DataLoader workers (no top-level fallback)                                                         |
| `loader.prefetch_factor`                                             | `1`                                               | `2`                                 | batches each worker reads ahead                                                                    |
| `loader.locality_block`                                              |                                                   | `null`                              | as above                                                                                           |

`lazy` and `loader.pin_memory` are not read by the MLX script: the source is always lazy and the batches stay on the host.
