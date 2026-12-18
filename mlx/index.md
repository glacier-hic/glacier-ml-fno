# MLX and C++

glacier-ml-fno has a second stack for Apple silicon: `neuralop_mlx`, a port of the FNO models to [Apple MLX](https://github.com/ml-explore/mlx), and `neuralop_mlx_cpp`, a C++ library that runs a trained FNO on Metal without Python. **Inference on MLX is checked against CUDA** and used by GLACIER's Mac wheel (1.3.0 on): `FnoPredictor` with `backend='mlx'` ([Inference on Apple silicon](https://glacier-hic.github.io/glacier-ml-fno/mlx/inference/index.md)). Training on MLX and the C++ library are **experimental**: train production models with the PyTorch stack ([Training: workflow_torch](https://glacier-hic.github.io/glacier-ml-fno/train/training/index.md)).

| stack       | package                                                      | back end              | status                                                                                                                           |
| ----------- | ------------------------------------------------------------ | --------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| PyTorch     | `neuralop` (the fork in `external/neuraloperator-4d-2.0.0/`) | CUDA, CPU             | production                                                                                                                       |
| MLX         | `neuralop_mlx` (`python/neuralop_mlx/`)                      | Metal (Apple silicon) | inference: `FnoPredictor`'s MLX backend, against CUDA fp32 to 3–4e-7, no PyTorch needed; training: experimental, to be validated |
| C++ / Metal | `neuralop_mlx_cpp` (`cpp/neuralop_mlx_cpp/`)                 | Metal (CPU on Linux)  | experimental: matches PyTorch to 1e-7, no physics tests yet                                                                      |

## Why a port

When the port started, PyTorch's MPS back end on a Mac did not support the complex FFTs an FNO needs (`rfftn`, `irfftn`, `fftshift`/`ifftshift`), and complex `torch.einsum` failed there, so Tucker-factorized weights did not work either. MLX has these FFTs on Metal. (With PyTorch 2.11, MPS runs the dense FNO's forward pass, to 5e-7 of CUDA, checked 2026-12-18; MLX is faster and needs no PyTorch.) The port stores each complex weight as two float32 arrays, which also keeps MLX's AdamW away from complex gradients ([Porting status](https://glacier-hic.github.io/glacier-ml-fno/mlx/porting/#traps-found-during-the-port)).

The port is an independent reimplementation that follows the PyTorch code as closely as possible, not a mechanical translation of upstream neuraloperator.

## What exists

| part                                                                                              | what it does                                                                                                                                      | status                                                                                            |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `neuralop_mlx` models                                                                             | `FNO`, `FNOTauEta`, `CausalFNO4D`, `CausalFNO4DTauEta`, `LogLoTauEta`                                                                             | forward checked against PyTorch: ~5e-7 relative for the three 4D models                           |
| `neuralop_mlx` training                                                                           | `Trainer`, `AdamW`, `LpLoss`, `H1Loss`, `CombinedTemporalLoss`                                                                                    | a training step updates every parameter; loss decreases; physics not validated                    |
| weight transfer                                                                                   | `load_from_torch`, `load_causal_fno4d_from_torch`, `load_loglo_from_torch`: a PyTorch checkpoint, Tucker factors densified, into an MLX model     | exact                                                                                             |
| `workflow_mlx/train.py`                                                                           | a plain MLX training test: the plain FNO, trajectory windowing, on the same data path as `workflow_torch`                                         | [MLX training (test)](https://glacier-hic.github.io/glacier-ml-fno/mlx/training/index.md)         |
| `glacierfno.model_builder_mlx`                                                                    | builds all five model types (moved from `workflow_mlx/_model.py`, which re-exports it); the τ/η embedding scales as the PyTorch builder sets them | tested against the torch factory                                                                  |
| `FnoPredictor(backend='mlx')`, `glacierfno-export-mlx`, `glacierfno-fetch`, `glacierfno-selftest` | inference of a trained run on Metal, no PyTorch; the MLX weights of a PyTorch run; the offered runs; an environment's check                       | [Inference on Apple silicon](https://glacier-hic.github.io/glacier-ml-fno/mlx/inference/index.md) |
| `cpp/neuralop_mlx_cpp`                                                                            | C++ inference of a trained FNO on Metal                                                                                                           | [C++ inference](https://glacier-hic.github.io/glacier-ml-fno/mlx/cpp/index.md)                    |

The full MLX workflow (`train.py`, `resume.py`, `evaluate.py` with the keys and model types of `workflow_torch`) is planned in [`workflow_mlx/PLAN_train_mlx.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_mlx/PLAN_train_mlx.md) ([Porting status](https://glacier-hic.github.io/glacier-ml-fno/mlx/porting/#the-mlx-workflow-to-come)).

## Install and test

On a Mac (Apple silicon), `tools/install/install.sh` adds the `mlx` extra by itself; by hand, `pip install -e "python[osdf,mlx]"` from the repository root ([Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md)). Run the MLX code with the Python of that environment, the `venv/` the script makes (`source venv/bin/activate`). Install `python/` as a whole, not `python/neuralop_mlx/` on its own: its `pyproject.toml` lists both packages.

```bash
python -m pytest tests/test_weight_transfer.py tests/test_layers_mlx.py \
    tests/test_fno_model_mlx.py tests/test_training_mlx.py \
    tests/test_compare_torch_mlx.py tests/test_causal_fno_4d_mlx.py \
    tests/test_loglo_tau_eta_mlx.py tests/test_compare_causal_loglo_torch_mlx.py \
    tests/test_workflow_model_mlx.py
# 219 passed
```

Without MLX the suite skips these modules. On Linux, MLX's CPU wheel (`pip install "mlx[cpu]"` in the venv) runs them as well; that is how they were checked on the GB10 (219 passed).

## Pages

- **[MLX training (test)](https://glacier-hic.github.io/glacier-ml-fno/mlx/training/index.md):** `workflow_mlx/train.py`, its config, its outputs, what was measured on a Mac.
- **[C++ inference](https://glacier-hic.github.io/glacier-ml-fno/mlx/cpp/index.md):** build `neuralop_mlx_cpp`, export the weights, run `fno_infer`, use the library from C++.
- **[Porting status](https://glacier-hic.github.io/glacier-ml-fno/mlx/porting/index.md):** what is ported and tested, what is not, the traps found on the way, the plan for the full MLX workflow, and the `neuralop_mlx` API.
