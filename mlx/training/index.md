# MLX training (test)

`workflow_mlx/train.py` trains the plain FNO with MLX on Apple silicon, in trajectory mode (frame 0 → frames 1..T−1), on the same data path as `workflow_torch`: GLACIER's HDF5 files, local, on the OSDF or on GCS, read by `EvolutionArray`. **It is a training test, not the MLX workflow.** It is there to develop and check the MLX stack on a Mac; train production models with [`workflow_torch`](https://glacier-hic.github.io/glacier-ml-fno/train/training/index.md).

## Run it

```bash
cd workflow_mlx
python train.py --config config.yaml
```

The default `config.yaml` reads two files (10 events) of the GLACIER Au+Au 0–10 % hydro test production from the OSDF (`osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro`, a public namespace), downloads them once into `../data/cache`, and crops each event from 64 × 64 × 32 × 112 to 32 × 32 × 16 × 40:

| setting       | value                                                                                                      |
| ------------- | ---------------------------------------------------------------------------------------------------------- |
| model         | `model_type: fno`, `n_modes: [8, 8, 8, 8]`, `hidden_channels: 16`                                          |
| crop          | `xyslice: [16, 48]`, `etaslice: [8, 24]`, `tauslice: [0, 40]`                                              |
| normalization | `etau75_3d`                                                                                                |
| training      | 3 epochs, `batch_size: 2`, `lr: 0.001`, `weight_decay: 0.0001`, `train_ratio: 0.8`, evaluation every epoch |
| seed          | `seed: 0` (MLX init, the torch shuffle and numpy)                                                          |
| loader        | `num_workers: 2`, `prefetch_factor: 1`                                                                     |

Every key is listed on [Config keys](https://glacier-hic.github.io/glacier-ml-fno/reference/config/#workflow_mlxconfigyaml). The data, remote and output keys are those of `workflow_torch/config.yaml`.

## What it writes

| file                                                                                  | content                                                                                                                                              |
| ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `out/training_mlx.log`                                                                | the run log                                                                                                                                          |
| `out/metrics_mlx.json`, `out/training_curves_mlx.svg`                                 | losses per epoch, as numbers and as a plot                                                                                                           |
| `checkpoints/best_model.safetensors`                                                  | the model with the lowest validation L²                                                                                                              |
| `checkpoints/last_model.safetensors`, `last_optimizer.safetensors`, `last_state.json` | the last epoch (`save_last: true`)                                                                                                                   |
| `checkpoints/normalizer.npz`                                                          | the fitted normalizer                                                                                                                                |
| `checkpoints/data_manifest.json`                                                      | the fingerprints of the train and validation events ([Train, test and overlap](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md)) |

`output_prefix: osdf:///...` or `gs://...` uploads `out/` and `checkpoints/` at the end, as in `workflow_torch`.

## What it refuses

- `model_type` other than `fno`, and any windowing other than `trajectory`: the script stops with a message.
- No resume and no evaluation script yet.

## The learning rate

The script reads `lr_schedule` as `workflow_torch` does ([Learning-rate schedule](https://glacier-hic.github.io/glacier-ml-fno/train/training/#learning-rate-schedule)) and hands the `Trainer` `glacierfno.lr_schedule.make_lr_fn(spec, lr)`, the closed form of the same PyTorch scheduler (`CosineAnnealingLR` or `CosineAnnealingWarmRestarts`), epoch for epoch: the `Trainer` sets the rate at the start of every epoch and logs it (`lr=`). `neuralop_mlx.training.cosine_annealing(lr, T_max)` stays available for a fixed period. MLX's own `mlx.optimizers.cosine_decay` counts optimizer updates, not epochs: handed to the optimizer with `decay_steps=30`, it reaches zero after 30 batches, at 10 batches per epoch within the fourth epoch.

```python
from neuralop_mlx.training import Trainer, cosine_annealing

trainer.train(train_loader, test_loaders, optimizer,
              scheduler=cosine_annealing(1e-3, T_max=30))   # lr(epoch), stepped per epoch
```

`scheduler` takes a callable `lr(epoch)` or an object with `.step()`, which is called after each epoch. `train(start_epoch=N)` continues the curve at epoch N. A callable together with an optimizer that already holds an MLX schedule is refused, since the two would fight over the rate.

## How the batches reach MLX

The batches come from the same torch DataLoader as in `workflow_torch` (`build_dataloaders(..., backend="mlx")`). In trajectory mode a DataLoader worker reads each batch into a torch tensor in shared memory; `y` is a view of it and `x` is frame 0 expanded along τ with stride 0. The MLX `Trainer` takes them as numpy views and broadcasts the input frame inside MLX (`mx.broadcast_to`), so the host never holds a repeated copy of `x`.

Before this change the MLX collate built `x` with `np.repeat` and returned numpy, which a worker hands over by pickling. Measured on a Mac with `tools/bench_reader.py --backend mlx`, batch 4 of 64 × 64 × 32 × 112 (0.87 GiB):

|                                         | main process | per worker | batches/s |
| --------------------------------------- | ------------ | ---------- | --------- |
| numpy collate, pickled                  | 6.22 GiB     | 4.32 GiB   | 0.44      |
| shared-memory batches, broadcast in MLX | 2.77 GiB     | 2.40 GiB   | 0.61      |

DataLoader workers are forked, as in `workflow_torch`: the lazy sources keep their file handles per process, and `spawn` would run the script again in every worker. On macOS a streamed remote source (`remote_mode: stream`) runs without workers, because a forked worker crashes once it reads over the network after the main process has; the log says so.

## Reproducible runs

`seed: N` seeds MLX (the model initialization), torch (the DataLoader shuffle) and numpy. Without it, runs with 2 workers and with 0 workers differed at epoch 0 by 0.2–0.3 in the loss: both hand the trainer identical batches, so the difference was the clock-seeded MLX initialization and the shuffle.

Measured on a Mac (Metal) with the default config, `seed: 0`, average training loss per epoch:

| `num_workers` | epoch 0 | epoch 1 | epoch 2 |
| ------------- | ------- | ------- | ------- |
| 2             | 8.3120  | 8.0275  | 7.8255  |
| 0             | 8.3272  | 8.0173  | 7.8278  |

Each setting repeats its numbers exactly from run to run. Both take the same batch order in epoch 0; in later epochs the order differs (persistent workers draw from the torch generator differently), so the two rows are close but not equal. A run took about 7–8 s.

## Next

The full MLX workflow will mirror `workflow_torch`: `train.py`, `resume.py` and `evaluate.py` with the same config keys, all model types (`fno_tau_eta`, `causal_fno4d`, `causal_fno4d_tau_eta`, `loglo_tau_eta`) and all windowing modes. `workflow_mlx/_model.py` already builds every model type; what remains is on [Porting status](https://glacier-hic.github.io/glacier-ml-fno/mlx/porting/#the-mlx-workflow-to-come).
