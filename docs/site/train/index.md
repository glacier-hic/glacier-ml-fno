# Train and evaluate

Three command-line scripts in [`workflow_torch/`](https://github.com/glacier-hic/glacier-ml-fno/tree/main/workflow_torch)
cover the life of a model: `train.py` trains it, `resume.py` continues a run to more epochs,
and `evaluate.py` scores a checkpoint in physical units on events the model was not trained on.
Each reads one YAML file, and all three build the data path and the model the same way, so a
checkpoint, its normalizer and its scores always belong together.

```mermaid
flowchart LR
  H5[("evolution HDF5<br/>local · OSDF · GCS")] --> TR["train.py<br/>config.yaml"]
  TR --> MD[("model_dir<br/>best_model_state_dict.pt · last_model.pt<br/>normalizer.npz · data_manifest.json")]
  TR --> OD[("odir<br/>training.log · metrics.json<br/>training_curves.svg")]
  MD --> RS["resume.py<br/>config_resume.yaml"]
  RS --> MD
  MD --> EV["evaluate.py<br/>config_eval.yaml"]
  H5 --> EV
  EV --> OE[("out_eval<br/>metrics_eval.json<br/>dashboard.png · nrmse_heatmap.png")]
```

```bash
cd workflow_torch
python train.py    --config config.yaml           # train; checkpoints in model_dir
python resume.py   --config config_resume.yaml    # continue from last_model.pt or checkpoint_N/
python evaluate.py --config config_eval.yaml      # metrics and figures on held-out events
```

The shipped configs train a plain 4D FNO (`hidden_channels: 16`, `n_modes: [32, 32, 16, 16]`)
on the full 64×64×32 grid of the GLACIER Au+Au 0–10% hydro test production, read from the
OSDF (2 files, 10 events, 8 for training and 2 for validation), for one epoch. On the GB10 that
epoch takes about 35 s, the whole run 50 s at a peak of 31 GB of CUDA memory, and the
evaluation of the two validation events 16 s. The walk-through is on
[Quick start](../start/quickstart.md).

| page | what it covers |
|---|---|
| [Training: workflow_torch](training.md) | what `train.py` and `resume.py` do, every config key, the files they write |
| [Windowing](windowing.md) | how `x` and `y` are cut from an event: the one-shot `trajectory` default, and the windowed modes for one-step models |
| [Evaluation and metrics](evaluation.md) | `evaluate.py`, its config, the metrics of `ModelEval` and the freeze-out mask |
| [Train, test and overlap](overlap.md) | event fingerprints, `data_manifest.json`, and how evaluation keeps training events out of the score |
| [Memory on unified-memory GPUs](memory.md) | where the memory goes on the GB10, the loader settings, measured reader footprints, how to use less |

Normalization, which every one of these steps depends on, has its own section:
[Normalization](../norm/index.md). The MLX trainer for Apple Silicon is on
[MLX training](../mlx/training.md).
