# Inference on Apple silicon

From glacierfno 0.5.0, `FnoPredictor` runs a trained run on a Mac with **MLX on Metal and no PyTorch**: the network in `neuralop_mlx`, the normalization and the physical output in the same numpy code as on CUDA. GLACIER's Mac wheel (1.3.0 on) installs it by default, and glacier-contrib's PyFnoHydro3d runs the live 3+1D FNO hydro with it, unchanged.

```python
from glacierfno.inference import FnoPredictor
p = FnoPredictor.from_run("~/Library/Caches/glacierfno/U800_s2")   # backend='auto': MLX on a Mac
evo = p.predict(ic, grid=grid, n_tau=112)    # physical in, physical out, as on CUDA
p.info["backend"], p.device                  # 'mlx', mlx:gpu
```

## The backend

| `backend`          | where                                                                                                                                     | the weights                                                                                             |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `'auto'` (default) | MLX on a Mac with mlx installed when no `device` is named; PyTorch otherwise (a named `device`, e.g. `'cpu'` or `'cuda:0'`, is PyTorch's) |                                                                                                         |
| `'mlx'`            | Metal (`device=None` or `'gpu'`) or the CPU (`device='cpu'`)                                                                              | `best_model.safetensors` (`last_model.safetensors` for `checkpoint='last'`) in the run's `checkpoints/` |
| `'torch'`          | CUDA or the CPU                                                                                                                           | `best_model_state_dict.pt`                                                                              |

The MLX backend imports neither PyTorch nor the neuraloperator fork (`glacierfno.data` and the inference path import without them). It covers `fno`, `causal_fno4d`, `causal_fno4d_tau_eta` and `loglo_tau_eta`, factorized runs included (their Tucker factors are densified); a run with `domain_padding` or `output_gate` is refused (`backend='torch'` then).

**PyTorch runs in fp32** (`glacierfno.eval.fp32_math`, around the forward pass of `FnoPredictor` and `evaluate.py`): PyTorch enables TF32 for cuDNN convolutions by default, and on the GB10 (cuDNN 9.19, cu130) that moved every prediction by about 4e-4 rel. L2 in e (up to 0.45 % in cells near the switching temperature). With TF32 off the GB10, the GH200, the CPU and MLX agree to below 1e-6.

## The weights: `glacierfno-export-mlx`

A PyTorch-trained run gets its MLX weights once, where PyTorch and mlx are installed (a Mac):

```bash
glacierfno-export-mlx runs/larger_check/MV_s2           # -> checkpoints/best_model.safetensors (+ .json)
glacierfno-export-mlx runs/larger_check/MV_s2 --checkpoint last
```

It builds the run's PyTorch model and its MLX twin, copies the weights, and runs one forward pass of both: more than 1e-5 apart (rel. L2) and nothing is written. The JSON beside the file records the source checkpoint and its sha256, the parity, the weights' sha256 and the versions. Runs trained with `workflow_mlx` save `best_model.safetensors` themselves.

## The offered runs: `glacierfno-fetch`

| run           | what                                                                                                                     | on the OSDF                                                                  |
| ------------- | ------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| **`U800_s2`** | **the default:** Au+Au 0–10 %, 800 training events, four-velocity target (u^x, u^y, τu^η), vacuum velocity mask          | `osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check/U800_s2/checkpoints/` |
| `U400_s2`     | the same on 400 training events                                                                                          | `…/AuAu_0_10_v1/larger_check/U400_s2/checkpoints/`                           |
| `MX400_s1`    | 0–10 % and 30–40 % (400 + 400 events), for 0–40 %: interpolation only (its v2 at 0–10 % is 6 % low: use `U800_s2` there) | `…/AuAu_mixed_v1/larger_check/MX400_s1/checkpoints/`                         |
| `U_s2`        | 0–10 %, 160 training events, four-velocity target                                                                        | `…/AuAu_0_10_v1/larger_check/U_s2/checkpoints/`                              |
| `MV_s2`       | 0–10 %, 160 training events, vz − tanh(η_s) target (the earlier default)                                                 | `…/AuAu_0_10_v1/larger_check/MV_s2/checkpoints/`                             |

All are Au+Au at 200 GeV from the larger check ([Choosing a model](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/#auau-the-four-velocity-target-and-more-data)); use a model inside the centralities it was trained on ([Centrality](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/#centrality-interpolation-not-extrapolation)). The first is the default (`glacierfno.models.DEFAULT`). `glacierfno-fetch RUN` downloads what inference needs, the config, the normalizer and the MLX weights (1.2 GB; not the PyTorch checkpoints), into `$GLACIERFNO_CACHE` (default `~/Library/Caches/glacierfno` on a Mac) and checks the weights' sha256 against their export record; `--list` shows the offered and the cached runs. GLACIER's Mac wheel calls it as `glacier-fetch-data fno RUN`, into `~/Library/Caches/xscape/fno`.

## Checking an environment: `glacierfno-selftest`

A few seconds, no data: a tiny run (written as `glacierfno-export-mlx` writes one) predicted on Metal and on the CPU (finite, the input as frame 0, both devices agreeing), `backend='auto'` choosing MLX, whether PyTorch is installed (not needed), whether PyFnoHydro3d imports, the cached runs. GLACIER's `glacier-selftest` runs it; `GLACIERFNO_SELFTEST_CPU_ONLY=1` on a machine without usable Metal (a GitHub runner).

## Checked (2026-12-18, M3 Max)

|                                                                                               | result                                                                                             |
| --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| MLX against the GB10's evaluation (CUDA, batch 2), MV_s2 and U_s2, test file 0001             | 3–4e-7 rel. L2 in e                                                                                |
| PyTorch on the Mac's CPU and on MPS, the same                                                 | 4e-7 and 5e-7 (PyTorch 2.11: MPS runs the dense FNO)                                               |
| the live route (PyFnoHydro3d in X-SCAPE) on the GB10's hand-off frames, MLX against CUDA fp32 | 3.3–3.9e-7; from the same evolutions the surfaces are identical, the hadrons within sampling noise |
| time per event (64×64×32 grid, 112 frames)                                                    | MLX 0.95–1.6 s (mlx 0.33 / 0.31); the GB10 1.6 s                                                   |

A Mac job makes other events than a Linux one from the same seed (3dMCGlauber's random numbers), so a comparison of the live route is stage by stage, on the same input. The weights' MLX version is pinned in GLACIER's lock: mlx 0.31 and 0.33 differ by ~3e-7 in the output.
