# Quick start: train on the test production

The default configs of `workflow_torch/` train a 4D FNO on GLACIER's Au+Au 0–10 % hydro test production and evaluate it on the events held out from training. The data come from the OSDF on the first run, with no login. On the GB10 the training takes about 50 s, the evaluation about 15 s. The run checks that the whole chain works on your machine: the data access, the reader, the model, the checkpoints and the metrics. One epoch on eight events is not a physics model.

You need the environment from [Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md), activated.

## 1. Train

```bash
cd workflow_torch
python train.py --config config.yaml
```

The scripts resolve the paths in their configs relative to the directory you run them from; the defaults assume `workflow_torch/`. What the default [`config.yaml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_torch/config.yaml) asks for:

| Key                                        | Default                                           | Meaning                                                       |
| ------------------------------------------ | ------------------------------------------------- | ------------------------------------------------------------- |
| `data_source`, `remote_mode`               | `osdf`, `download`                                | copy the files from the OSDF once, then read them from disk   |
| `input_dir`                                | `osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro` | the test production: 2 files, 10 events of 64 × 64 × 32 × 112 |
| `cache_dir`                                | `../data/cache`                                   | where the copies go: `data/cache/` at the repository root     |
| `train_ratio`                              | `0.8`                                             | 8 events for training, 2 for validation                       |
| `normalization`                            | `none`                                            | the fields as they are in the files                           |
| `model_type`, `hidden_channels`, `n_modes` | `fno`, `16`, `[32, 32, 16, 16]`                   | the plain 4D FNO; modes in (x, y, ηs, τ)                      |
| windowing                                  | (none: `trajectory`)                              | input: the τ0 frame repeated; target: the 111 later frames    |
| `n_epochs`, `batch_size`                   | `1`, `1`                                          | one pass over the 8 training events                           |
| `odir`, `model_dir`                        | `./out`, `./checkpoints`                          | logs and weights                                              |

On the first run the two files, about 590 MB each, are fetched into `data/cache/osdf/fno4hic/test/glacierfno/AuAu_0_10_hydro/`; later runs find them there (`cached`). The log, from a run on the GB10:

```text
Fetching 2 file(s) into ../data/cache ...
  cached   ../data/cache/osdf/fno4hic/test/glacierfno/AuAu_0_10_hydro/AuAu_0_10_glacierfno_test_0001.h5
  cached   ../data/cache/osdf/fno4hic/test/glacierfno/AuAu_0_10_hydro/AuAu_0_10_glacierfno_test_0002.h5
...
source:      EvolutionArray  shape=(10, 4, 64, 64, 32, 112)
grid_params: {'tau_min': 0.5, 'dtau': 0.1, 'eta_min': -4.84375, 'deta': 0.3125, 'x_min': -12.20625, 'dx': 0.3875, 'y_min': -12.20625, 'dy': 0.3875}
total events used: 10  →  train=8  val=2
data manifest → checkpoints/data_manifest.json  (8 train, 2 val rows)
Using device: cuda:0
batch x shape: (1, 4, 64, 64, 32, 111)  y shape: (1, 4, 64, 64, 32, 111)
Model memory usage: 1152.01 MB
[0] time=35.40, avg_loss=4.0001, train_err=4.0001
Eval: 64_h1=3.9497, 64_l2=3.9655
peak CPU memory (RSS): 2.03 GB
peak CUDA memory:      31.43 GB
total time: 50.2s
```

The model has 151 million parameters as PyTorch counts them, a complex weight once (302 million real numbers, 1.15 GB); with a full 64 × 64 × 32 × 111 trajectory per sample, the GPU's peak memory was 31.4 GB. Without CUDA, `train.py` runs on the CPU.

### What the run writes

| File                                                           | In             | What it is                                                                                                                                                                                                             |
| -------------------------------------------------------------- | -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `training.log`                                                 | `out/`         | the config summary, per-epoch training and evaluation metrics, memory and time                                                                                                                                         |
| `metrics.json`                                                 | `out/`         | the same metrics, per epoch, as JSON                                                                                                                                                                                   |
| `training_curves.svg`                                          | `out/`         | loss and errors per epoch                                                                                                                                                                                              |
| `best_model_state_dict.pt`                                     | `checkpoints/` | the weights with the lowest L² validation loss (1.2 GB here)                                                                                                                                                           |
| `best_model_metadata.pkl`                                      | `checkpoints/` | the model's constructor arguments                                                                                                                                                                                      |
| `last_model.pt`, `optimizer.pt`, `scheduler.pt`, `manifest.pt` | `checkpoints/` | the last epoch's resumable state (`save_last: true`; 3.6 GB and 2.4 GB for the first two)                                                                                                                              |
| `normalizer.npz`                                               | `checkpoints/` | the normalizer, for the inverse transform at inference                                                                                                                                                                 |
| `data_manifest.json`                                           | `checkpoints/` | a fingerprint of every training and validation event, which `evaluate.py` uses to keep trained events out of the test ([Train, test and overlap](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md)) |
| `config.yaml`                                                  | `checkpoints/` | the config of the run                                                                                                                                                                                                  |

One run takes about 7 GB of disk in `checkpoints/`; `checkpoint_freq` adds a resumable `checkpoint_<epoch>/` every N epochs.

## 2. Evaluate

```bash
python evaluate.py --config config_eval.yaml
```

[`config_eval.yaml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_torch/config_eval.yaml) points at the training config (`train_config: ./config.yaml`) for the architecture and the data preparation, loads the best checkpoint (`checkpoint_type: best`) and, with `use_train_split: true`, scores the validation events of the training files. It masks cells below ε = 0.3 GeV/fm³ (`active_threshold`) for the normalized metrics. From the same run:

```text
Scoring held-out val split: events [8, 10)  (2 events)
eval overlap: 2 events fingerprinted in 0.0 s against .../checkpoints/data_manifest.json (8 train, 2 val rows)
  note: 2 of 2 events were in the run's val split (used for model selection, not for training)
  none of these events was trained on
model:           150,998,708 params loaded from best_model_state_dict.pt
Running batched inference (windowing: trajectory) ...
pred:  (2, 4, 64, 64, 32, 111)
ModelEval: active_mask set — 11.5% of cells are active

=== Metric summary (mean over C, η, τ) — active_threshold=0.3, active_frac=0.1147 ===
  nRMSE        2.44451
  ...
summary → ./out_eval/metrics_eval.json
dashboard → ./out_eval/dashboard.png
nRMSE map → ./out_eval/nrmse_heatmap.png

total time: 16.2s
```

| File in `out_eval/` | What it is                                                                                                                                                         |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `metrics_eval.json` | every scalar metric (nRMSE, RMSE, MaxError, bRMSE, cRMSE, vRMSE, fRMSE low/mid/high, MELR, WLR, the active fraction), the per-channel errors and the overlap check |
| `dashboard.png`     | the evaluation dashboard of one channel                                                                                                                            |
| `nrmse_heatmap.png` | nRMSE over ηs and τ                                                                                                                                                |

An nRMSE of 2.4 after one epoch says the chain runs, nothing about the method. What the metrics mean and how to read them: [Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md).

## 3. Go on from here

- **Train longer.** `python resume.py --config config_resume.yaml` continues from `checkpoints/last_model.pt` up to `total_epochs` (5 in the default), with the saved normalizer.
- **Your own files.** Set `data_source: local`, `input_dir` and `input_files` in `config.yaml`, or point `input_dir` at another OSDF folder ([Remote data](https://glacier-hic.github.io/glacier-ml-fno/data/remote/index.md)). Pair files take `h5_key` ([The reader](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md)).
- **A normalization and another model.** `normalization.name` (`etau75_3d`, `etau75_eta_3d`, ...) and `model_type` (`causal_fno4d`, `causal_fno4d_tau_eta`, `loglo_tau_eta`): [Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/index.md), [Models](https://glacier-hic.github.io/glacier-ml-fno/models/index.md).
- **Every key** of the configs: [Training: workflow_torch](https://glacier-hic.github.io/glacier-ml-fno/train/training/index.md) and [Config keys](https://glacier-hic.github.io/glacier-ml-fno/reference/config/index.md).
