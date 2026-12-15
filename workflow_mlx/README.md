# workflow_mlx — MLX training (a test for now)

**`train.py` is a plain training test, not the MLX workflow.** It trains the plain FNO
(`neuralop_mlx`) in trajectory mode (frame 0 → frames 1..T-1) with MLX on Apple silicon,
on the same data path as `workflow_torch` (glacier's HDF5 files, local / OSDF / GCS, the
`pyglacier` reader). It is there to develop and check the MLX stack on a Mac; train
production models with `workflow_torch`.

The full MLX implementation will come and mirror `workflow_torch`: `train.py`,
`resume.py` and `evaluate.py` with the same config keys, all model types
(`causal_fno4d`, `causal_fno4d_tau_eta`, `loglo_tau_eta`, `fno_tau_eta`) and all windowing
modes. What exists and what is missing: [PLAN_train_mlx.md](PLAN_train_mlx.md).

```bash
cd workflow_mlx
python train.py --config config.yaml
```

`config.yaml` reads two files of the GLACIER AuAu 0–10% hydro test production from the
OSDF (downloaded once into `cache_dir`) and crops them so a run takes a minute or two.
Outputs: `out/training_mlx.log`, `out/metrics_mlx.json`, `out/training_curves_mlx.svg`,
and in `checkpoints/` the best and last model (safetensors), `normalizer.npz` and
`data_manifest.json`.

Limits of the test:
- `model_type: fno` and trajectory windowing only; anything else is refused;
- no resume and no evaluation script;
- the MLX port is experimental ([../docs/PORTING_NOTES.md](../docs/PORTING_NOTES.md)):
  use it for development, not for physics.

Batches come from the same torch DataLoader as in `workflow_torch`: in trajectory mode
they arrive as torch tensors in shared memory, and the MLX `Trainer` takes them as numpy
views and broadcasts the repeated input frame inside MLX, so the host never holds a
materialised copy of x.

`_model.py` builds all five model types for the coming workflow.
