# glacier-ml-fno — Fourier neural operators for GLACIER's hydro evolutions

<p align="center">
  <a href="https://glacier-hic.github.io/glacier-ml-fno/"><b>Documentation</b></a> ·
  <a href="https://glacier-hic.github.io/glacier-ml-fno/start/install/">Install</a> ·
  <a href="https://glacier-hic.github.io/glacier-ml-fno/start/quickstart/">Quick start</a> ·
  <a href="https://glacier-hic.github.io/glacier-ml-fno/models/">Models</a> ·
  <a href="https://glacier-hic.github.io/glacier-ml-fno/norm/">Normalization</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="https://glacier-hic.github.io/glacier-ml-fno/about/credits/">Citing</a>
</p>

The website, **[GLACIER FNO](https://glacier-hic.github.io/glacier-ml-fno/)**, has the full documentation: why and how the models were
extended, the normalizations, the data pipeline, training and evaluation, MLX and C++, the Python
API and every config key. This README is the overview. The 3+1D work is in progress; the published
work is the 2+1D surrogate of [Stewart and Putschke, Phys. Rev. C 113, 014904 (2026)](https://doi.org/10.1103/jsh8-6tm7).

Surrogate models of the 3+1D hydrodynamic evolution of heavy-ion collisions: 4D Fourier neural
operators (FNO) trained on the evolution files that [GLACIER](https://github.com/glacier-hic/glacier)
productions write. Formerly **FNO4d**; its last state is the tag `fno4d-final`.

How it fits with GLACIER:

| Repository | Role |
|---|---|
| [glacier](https://github.com/glacier-hic/glacier) (`pyglacier`) | produces the training data (MUSIC hydro, pair files) and owns their format: `pyglacier.evolution_layout` describes the files for readers |
| **glacier-ml-fno** (`glacierfno`) | reads them lazily, trains and evaluates the models |
| [glacier-contrib](https://github.com/glacier-hic/glacier-contrib) | runs trained models inside X-SCAPE (PyFNOHydro, FnoHydro) |

Two training stacks:

| Stack | Package | Backend | Status |
|---|---|---|---|
| PyTorch | `neuralop` (minimal fork in `external/neuraloperator-4d-2.0.0/`) | CUDA, CPU | production |
| MLX | `neuralop_mlx` (`python/neuralop_mlx/`) | Metal (Apple silicon) | experimental: inference checked against PyTorch, training to be validated |
| C++ / Metal | `neuralop_mlx_cpp` | Metal (CPU on Linux) | experimental: the FNO matches PyTorch to 1e-7 (`tests/test_export_cpp.py`), no physics tests yet |

The PyTorch FNO is a **minimal fork** of [neuraloperator](https://github.com/neuraloperator/neuraloperator)
by Kossaifi, Kovachki, Li et al.; all credit for it goes to its authors
([Credits and Attribution](#credits-and-attribution)). The MLX port follows it as closely as
possible; use it to develop on a Mac, not for physics, until it is validated
([docs/PORTING_NOTES.md](docs/PORTING_NOTES.md)).

---

## Table of Contents

- [Install](#install)
- [Data](#data)
- [Train, resume, evaluate](#train-resume-evaluate)
- [Model evaluation](#model-evaluation)
- [Packages](#packages)
- [Tests](#tests)
- [Porting status (PyTorch → MLX)](#porting-status-pytorch--mlx)
- [Credits and Attribution](#credits-and-attribution)
- [Repository layout](#repository-layout)
- [τ/η Positional Embedding — `FNOTauEta`](#τη-positional-embedding--fnotaueta)
- [Causal FNO — `CausalFNO4D` / `CausalFNO4DTauEta`](#causal-fno--causalfno4d--causalfno4dtaueta)
- [LOGLO trunk — `LogLoTauEta`](#loglo-trunk--loglotaueta)
- [Trajectory vs. autoregressive](#trajectory-vs-autoregressive--two-operators-two-inference-paths)
- Guides: [docs/](docs/) — training ([README_train.md](docs/README_train.md)), the data pipeline
  ([README_data_pipeline.md](docs/README_data_pipeline.md)), the HDF5 files
  ([README_h5_data.md](docs/README_h5_data.md)), memory on unified-memory GPUs
  ([README_unified_memory.md](docs/README_unified_memory.md)), evaluation
  ([README_eval.md](docs/README_eval.md)), losses, normalisation, MLX; plans and results in
  [docs/notes/](docs/notes/)

---

## Install

On the GB10 and similar machines, in the `js_fno` conda env that GLACIER sets up (it has torch
for the GPU and pyglacier from a glacier checkout):

```bash
git clone https://github.com/glacier-hic/glacier-ml-fno.git
cd glacier-ml-fno
conda activate js_fno
bash tools/install/install.sh            # venv/ on top of the env; --gcs adds Google Cloud Storage
source venv/bin/activate
```

`tools/install/install.sh` makes `venv/` with `--system-site-packages` (or installs into a named
conda env with `--conda`), keeps the torch it finds or installs the CUDA build that matches the
driver, then installs `python/` editable — the `glacierfno` package and `neuralop_mlx`, with the
dependencies and extras of [python/pyproject.toml](python/pyproject.toml) (`osdf`; `mlx` on
macOS; `gcs` with `--gcs`) — and the vendored `external/neuraloperator-4d-2.0.0`. pyglacier must
provide `pyglacier.evolution_layout`: a glacier checkout of `main` does (since glacier PR #13);
otherwise the script installs glacier's `python/` at the commit it pins.

- `tools/install/install_full.sh`: a fully isolated venv or conda env (`--torch VERSION` pins torch).
- `tools/install/check_install.sh`, `check_install_full.sh`: dry runs of the two, nothing installed.
- `tools/install_kernel.sh` (a Jupyter kernel), `tools/install_marimo.sh`, `tools/setup_nbstripout.sh`.
- By hand: `pip install -e "python[osdf,train]"` after torch, and `pip install -e external/neuraloperator-4d-2.0.0`.

Check: `python -c "import glacierfno.data, glacierfno.remote, neuralop, torch; print(torch.cuda.is_available())"`.

**On a cluster or a cloud GPU instance** (Lambda, ...) the image needs no install, for training
and for running a model in GLACIER (it is GLACIER's production image plus PyTorch and glacierfno):
`ghcr.io/glacier-hic/glacier-ml-fno:cu126` (V100 … H100, GH200) and `:cu130` (+ Blackwell, the
GB10), amd64 and arm64, with Docker or Apptainer, the OSDF tools included
([packaging/container/README.md](packaging/container/README.md),
[the website](https://glacier-hic.github.io/glacier-ml-fno/start/container/)):

```bash
IMAGE=ghcr.io/glacier-hic/glacier-ml-fno:cu126          # 1. cu130 for Blackwell and the GB10
mkdir -p ~/fno-runs/test01/.config ~/.config/js_osdf && cd ~/fno-runs/test01   # 2. a run dir (/work)
docker run --rm -it --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$PWD:/work" -v "$HOME/.config/js_osdf:/work/.config/js_osdf" "$IMAGE"   # 3. a shell inside
glacier-fno-init                                        # 4. the configs, into /work
glacier-fno-check                                       # 5. GPU, shared memory, the OSDF
fno-train                                               # 6. one epoch on the public test production
fno-evaluate                                            # 7. the held-out events
glacier-osdf ls test/glacierfno/AuAu_0_10_hydro         # 8. the OSDF by hand (login, upload, download)
```

Each step explained, the OSDF upload test, Apptainer and SLURM, and building the image yourself
(before it is published, or for a branch): [the website's Container page](https://glacier-hic.github.io/glacier-ml-fno/start/container/#step-by-step-a-first-run).

---

## Data

Training data are GLACIER's hydro-evolution HDF5 files: hydro-only files from
`production/prod_hydro` and pair files (`arr` = jet leg, `arr_bg` = background leg) from the
jet-wake productions, each `(events, 4, nx, ny, neta, ntau)` with channels (e, vx, vy, vz). The
format is glacier's: `pyglacier.evolution_layout`, and [docs/README_h5_data.md](docs/README_h5_data.md).

**Reader.** `reader: pyglacier` (the default, and the only one) reads through `EvolutionArray`
([python/glacierfno/data/evolution_array.py](python/glacierfno/data/evolution_array.py)): every
slice of a sample (crop, τ range, channels) is one HDF5 read, a batch is read straight into one
buffer (in a DataLoader worker, in shared memory), frames after freeze-out are not read, and files
of different τ length — each production job writes its own — are padded with zero frames (`ntau:`
sets the length). `h5_key: arr | arr_bg | both` picks the evolution of a pair file, `unique_bg`
keeps a reused background once. The legacy reader (`reader: legacy`, `MultiH5Array`) was
retired; it is in the tag `fno4d-final`, and kept in `tests/_reference_reader.py` as the test
oracle.

**Where the files are** (`data_source`, [python/glacierfno/remote.py](python/glacierfno/remote.py)):

| `data_source` | `input_dir` | Notes |
|---|---|---|
| `local` | a directory | |
| `osdf` | `osdf:///fno4hic/...` | the OSDF, through pelicanfs; a public namespace reads without login |
| `gcs` | `gs://bucket/...` | `bash tools/install/install.sh --gcs`; `gcs_key_file` |

`remote_mode: download` (default) copies each file once into `cache_dir`
(`cache_dir/osdf/fno4hic/...`); `remote_mode: stream` reads byte ranges over HTTP with no local
copy. `output_prefix: osdf:///<namespace>/...` or `gs://...` uploads the logs and checkpoints at
the end (to the OSDF through glacier's `tools/remote_transfer/js_osdf.py`, after its `login`).

**Older files** (the FNO4d data files, fast_data output) store a whole event per HDF5 chunk, so
any crop or τ window decompresses the whole event; rewrite them once with
`python -m pyglacier.rechunk_h5 FILES -o DIR`. ROOT input is gone (in the tag `fno4d-final`).

**Memory and speed** (GB10, 40 events of 64×64×32×112, batch 8 = 1.7 GiB, 2 workers):

| | Peak per worker | Main process | Batches/s |
|---|---|---|---|
| FNO4d (`fno4d-final`) | 7.4 GiB | 14.5 GiB | 0.02 |
| glacierfno, `reader: pyglacier` | 2.4 GiB | 4.2 GiB | 0.39 |

`pin_memory` is on only for a discrete CUDA GPU (on the GB10's unified memory and on MPS a
pinned batch is a second copy); `python tools/bench_reader.py FILES` measures your own setup.

---

## Train, resume, evaluate

```bash
cd workflow_torch
python train.py    --config config.yaml           # train; checkpoints in model_dir
python resume.py   --config config_resume.yaml    # continue from last_model.pt or checkpoint_N
python evaluate.py --config config_eval.yaml      # metrics and figures on held-out events
```

The configs train on the GLACIER AuAu 0–10% hydro test production on the OSDF (2 files, 10
events, a public namespace: no login needed), downloaded once into `../data/cache`; point
`data_source`, `input_dir` and `input_files` at your own files. Each `config*.yaml` documents
its keys. The main ones: the data (`data_source`, `input_dir`,
`input_files`, `h5_key`, `reader`), the slices (`xyslice`, `etaslice`, `tauslice`), `downsample`,
`normalization` (`none`, `etau75_3d`, `etau75_eta_3d`, `etau75_eta_shape_3d`, `cosh_etau75_3d`),
`model_type` (`fno`, `causal_fno4d`, `causal_fno4d_tau_eta`, `loglo_tau_eta`), `windowing`
(trajectory by default, or autoregressive windows), and `loader` (`num_workers`,
`prefetch_factor`, `pin_memory`). Every run writes `data_manifest.json` next to its checkpoints:
the fingerprint of each train and validation event, which `evaluate.py` uses to keep trained
events out of the test ([docs/README_data_overlap.md](docs/README_data_overlap.md)).
Details: [workflow_torch/README.md](workflow_torch/README.md), [docs/README_train.md](docs/README_train.md).

---

## Model evaluation

`python/glacierfno/model_eval.py` provides a framework-agnostic `ModelEval` class that
computes the complete evaluation battery recommended for neural fluid-dynamics
surrogates.  It works on raw NumPy arrays and has no dependency on PyTorch or MLX.

### Metric categories

| Category | Metrics | What they catch |
|---|---|---|
| **Pointwise** | nRMSE, RMSE | Overall field accuracy — the headline number |
| **Pointwise** | MaxError | Worst-case local failure (freeze-out surface spikes) |
| **Pointwise** | bRMSE | Accuracy at the domain boundary (freeze-out proxy) |
| **Pointwise** | cRMSE | Violations of global energy-momentum conservation (ε channel) |
| **Pointwise** | vRMSE | Whether spatial contrast (not just mean level) is reproduced |
| **Spectral** | fRMSE (low/mid/high) | Scale-resolved errors; catches FNO over-smoothing |
| **Spectral** | MELR | Spectral energy bias (negative = over-smooth; positive = freeze-out leakage) |
| **Spectral** | WLR | Spectral shape distortion independent of total energy |
| **Spectral** | Spectral error map | 2-D Fourier-space failure pattern |
| **Spectral** | Energy spectrum | log-log E(K) cascade fidelity over time |
| **Temporal** | AR rollout | Error accumulation under autoregressive stepping |

Standard training losses (L² or H¹) collapse all of the above into a single scalar
that conflates scales and locations.  A model that predicts bulk flow correctly but
destroys sub-nucleon eccentricity fluctuations will appear "good" by nRMSE while
producing wrong flow harmonics v₃ and higher.  The spectral metrics are the
quantitative check.

### Quick usage

```python
import numpy as np
from glacierfno.model_eval import ModelEval

# pred, true: (N, C, nx, ny, neta, T)  — physical units, initial condition excluded
ev = ModelEval(
    pred             = model_out_phys,
    true             = y_true_phys,
    tau_coords       = tau_out_coords,   # fm/c
    eta_coords       = eta_coords,
    channel_names    = ['ε', 'vx', 'vy', 'vz'],
    active_threshold = 0.3,  # mask freeze-out cells (≈ T_c → ε_c ≈ 0.3 GeV/fm³)
)

# All scalar metrics at once
print(ev.summary())
# {'nRMSE': 0.084, 'MaxError': 0.31, 'bRMSE': 0.087,
#  'cRMSE_e0': 0.021,      ← ε channel only — conservation law test
#  'cRMSE_all': 0.035,     ← all channels, L1-floored denominator
#  'fRMSE_low': 0.070, 'fRMSE_mid': 0.086, 'fRMSE_high': 0.123,
#  'MELR': -0.152, 'WLR': 0.087,
#  'active_frac': 0.215}   ← 21.5 % of cells above freeze-out threshold

# 2×3 dashboard figure
fig = ev.plot_dashboard(channel=0, ieta=0)
fig.savefig('dashboard.pdf', bbox_inches='tight')

# Save for reporting
import json
with open('out/metrics_eval.json', 'w') as f:
    json.dump(ev.summary(), f, indent=2)
```

> **Sparse-field note:** without `active_threshold`, normalized metrics (nRMSE,
> vRMSE, fRMSE) can reach thousands on real hydro data because the many freeze-out
> zero cells collapse the denominator.  Set `active_threshold` to the QCD crossover
> energy density (≈ 0.3 GeV/fm³) to restrict averages to the hot active core.
> The marimo notebooks expose this as an interactive slider (default 0.3).

The `fRMSE_high` being noticeably larger than `fRMSE_low` and a negative `MELR`
are the standard FNO signature of high-frequency over-smoothing.  A positive `MELR`
indicates the model is leaking predictions into freeze-out cells.

### Minimum publication checklist

```
active_frac        — quote so readers know what fraction of the field was evaluated
nRMSE              — headline pointwise accuracy
fRMSE low/mid/high — scale-resolved error; exposes smoothing invisible to nRMSE
MELR               — signed spectral energy bias (negative = over-smooth; positive = leakage)
cRMSE_e0           — energy conservation test (ε channel only)
AR rollout curve   — nRMSE vs τ under autoregressive stepping (1-step models)
```

Add v₂/v₃/⟨pT⟩ (via Cooper-Frye freeze-out, not yet automated) as the final
physics gate.

### Documentation

Full mathematical definitions, physical motivation, code examples, and API
reference: **[README_eval_metric.md](docs/README_eval_metric.md)**

---

## Packages

### `neuralop_mlx` — MLX FNO (Apple Silicon)

```python
from neuralop_mlx.models import FNO
import mlx.core as mx

model = FNO(
    n_modes=[32, 32, 16, 16],   # 4D
    in_channels=4,
    out_channels=4,
    hidden_channels=16,
    n_layers=4,
    positional_embedding="grid",
)

x   = mx.array(...)            # shape: (batch, channels, d0, d1, d2, d3)
out = model(x)
mx.eval(out)                   # MLX is lazy — materialise before reading
```

**Weight transfer from a trained PyTorch model:**

```python
from neuralop_mlx import load_from_torch

mlx_model = load_from_torch("best_model_state_dict.pt", mlx_model)
# also accepts a live torch.nn.Module or a {'model_state_dict': …} dict
```

**Losses and optimiser:**

```python
from neuralop_mlx import LpLoss, H1Loss, AdamW

loss_fn = LpLoss(d=4, p=2)           # relative L2 over 4 spatial dims
loss_fn = H1Loss(d=4)                # Sobolev H1 loss

optimizer = AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
```

### `neuralop_mlx_cpp` — C++ inference library (Apple Silicon)

A C++ / Metal inference library that runs trained FNO models without Python at inference
time; it links MLX's C++ library (`libmlx`, from the MLX package it was built against; copy it
along to run elsewhere). The weights are a `.safetensors` file: `workflow_mlx` writes one in
the right layout, a PyTorch checkpoint is exported once. The architecture comes from the
training YAML or the exported JSON.

> **Export a PyTorch checkpoint first** (`workflow_torch` writes `.pt` files). The script needs
> the Python `neuralop_mlx` package (MLX), and builds a plain `FNO`:
> ```bash
> python cpp/neuralop_mlx_cpp/tools/export_weights.py \
>     --pt workflow_torch/checkpoints/best_model_state_dict.pt \
>     --train-config workflow_torch/config.yaml \
>     --out best_model_cpp.safetensors --config-out best_model_cpp.json
> ```

**Source:** [cpp/neuralop_mlx_cpp/](cpp/neuralop_mlx_cpp) — see [cpp/neuralop_mlx_cpp/README.md](cpp/neuralop_mlx_cpp/README.md) for full build and usage instructions.

**Quick start:**

```bash
# from the repository root, in the environment with mlx (as cpp/neuralop_mlx_cpp/README.md)
cmake -DMLX_DIR=$(python -c "import importlib.util, os; sp=importlib.util.find_spec('mlx'); print(os.path.join(list(sp.submodule_search_locations)[0],'share','cmake','MLX'))") \
      -DCMAKE_BUILD_TYPE=Release -S cpp/neuralop_mlx_cpp -B cpp/neuralop_mlx_cpp/build
cmake --build cpp/neuralop_mlx_cpp/build --target fno_infer -j
cd cpp/neuralop_mlx_cpp/build

# Run inference (Metal kernel, default) on a seeded random input: batch 1, grid 64x64x32x64
./fno_infer ../../../best_model_cpp.safetensors ../../../best_model_cpp.json 1 64 64 32 64

# The matmul contraction instead of the Metal kernel (still on the GPU, not the CPU)
./fno_infer --cpu ../../../best_model_cpp.safetensors ../../../best_model_cpp.json 1 64 64 32 64

# A fixed input (key "x" of a safetensors file), the input and output written out
./fno_infer --input x.safetensors --output y.safetensors \
            ../../../best_model_cpp.safetensors ../../../best_model_cpp.json
```

On Linux the library builds and runs with the `mlx[cpu]` wheel (no Metal), which is how
`tests/test_export_cpp.py` checks it: `NEURALOP_CPP_BIN=<build>/fno_infer python -m pytest
tests/test_export_cpp.py`.

**Key features:**
- Reads weights from `.safetensors` exported by `tools/export_weights.py` (one-time Python step)
- Accepts the training YAML as-is; unknown keys are silently ignored
- Two spectral contraction back-ends: custom Metal kernel (default) or reshape + batched matmul
  (`--cpu`, which still runs on MLX's default device, the GPU on a Mac)
- Runtime `--cpu` flag allows comparing both paths without recompiling; `--seed`, `--input`
  and `--output` make runs comparable
- CMake auto-detects Metal toolchain availability; falls back to matmul path if absent

> **Note:** The custom Metal kernel and the MLX matmul path both execute on the Apple GPU.
> At `hidden_channels=16` (a 4D FNO, n_modes 8, grid 32×32×16×40) both take about 56 ms on a
> Mac, where Python MLX takes about 42 ms with the same weights: the C++ library is not faster
> yet. A gain of the custom kernel at `hidden_channels ≥ 64` is expected but not measured.

## Tests

```bash
python -m pytest -q          # from the repository root
```

On the GB10: 463 passed, 48 skipped (the MLX tests, without mlx), 1 expected failure (the
four-momentum conservation of the `fast_data` deposit in the Bjorken-flow frame, an open
problem; see `tests/test_fast_data_deposit.py`). `tests/_reference_reader.py` is the retired
legacy reader, kept as the independent reference the reader tests compare against. Some tests use the
FNO4d sample files in `data/` or the GLACIER test production
(`osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro`, downloaded to
`~/prod/glacierfno_test/AuAu_0_10_hydro`) and skip without them.
With MLX (on a Mac, or the `mlx[cpu]` wheel on Linux) and a built C++ library
(`NEURALOP_CPP_BIN=cpp/neuralop_mlx_cpp/build/fno_infer`): 690 passed, 2 skipped on the GB10;
669 passed, 17 skipped on a Mac (Metal; at PR #6, before the two version tests).

## Porting status (PyTorch → MLX)

| Component | Status |
|---|---|
| `FNO` (dense weights, N-dimensional) | ✅ Ported, tested |
| `SpectralConvND`, `FNOBlocks`, `ChannelMLP` | ✅ Ported, tested |
| `GridEmbeddingND`, skip connections | ✅ Ported, tested |
| `Trainer`, `AdamW`, `LpLoss`, `H1Loss` | ✅ Ported, tested |
| `load_from_torch` (weight migration) | ✅ Ported, tested |
| `TFNO` (Tucker/CP/TT factorized) | ❌ Blocked — no `tltorch` in MLX |
| `UNO`, `RNO` | ❌ Not yet ported |
| `SFNO`, DISCO layers (`LocalNO`) | ❌ Blocked — depends on `torch_harmonics` |
| `FNOGNO`, `GINO`, `CODANO` | ❌ Blocked — requires scatter ops (not in MLX) |

---

## Credits and Attribution

### `neuraloperator` — PyTorch package

The PyTorch FNO implementation in [external/neuraloperator-4d-2.0.0/](external/neuraloperator-4d-2.0.0) is a
**minimal fork** of the upstream [neuraloperator](https://github.com/neuraloperator/neuraloperator)
library by Kossaifi, Kovachki, Li, et al.  The specific modifications are documented in:

- [external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dPlan.md](external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dPlan.md) — implementation plan
- [external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dImplementation.md](external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dImplementation.md) — detailed record of every change made

See also [Fork modifications to neuraloperator](#fork-modifications-to-neuraloperator) for a
log of all changes made to this fork, including post-initial modifications.

For full documentation, tutorials, and the upstream API reference see the
[neuraloperator documentation site](https://neuraloperator.github.io/dev/index.html).

If you use the PyTorch FNO in your work, please cite the upstream library papers:

**Library paper** ([arXiv:2412.10354](https://arxiv.org/abs/2412.10354))
```bibtex
@article{kossaifi2025librarylearningneuraloperators,
  author  = {Jean Kossaifi and Nikola Kovachki and Zongyi Li and David Pitt and
             Miguel Liu-Schiaffini and Robert Joseph George and Boris Bonev and
             Kamyar Azizzadenesheli and Julius Berner and Valentin Duruisseaux and
             Anima Anandkumar},
  title   = {A Library for Learning Neural Operators},
  journal = {arXiv preprint arXiv:2412.10354},
  year    = {2025},
}
```

**FNO practical guide** ([arXiv:2512.01421](https://arxiv.org/abs/2512.01421))
```bibtex
@article{duruisseaux2025guide,
  author  = {Valentin Duruisseaux and Jean Kossaifi and Anima Anandkumar},
  title   = {Fourier Neural Operators Explained: A Practical Perspective},
  journal = {arXiv preprint arXiv:2512.01421},
  year    = {2025},
}
```

**Neural operator theory** ([arXiv:2108.08481](https://arxiv.org/abs/2108.08481))
```bibtex
@article{kovachki2023neuraloperator,
  author    = {Nikola Kovachki and Zongyi Li and Burigede Liu and
               Kamyar Azizzadenesheli and Kaushik Bhattacharya and
               Andrew Stuart and Anima Anandkumar},
  title     = {Neural Operator: Learning Maps Between Function Spaces
               with Applications to PDEs},
  journal   = {Journal of Machine Learning Research},
  volume    = {24},
  number    = {1},
  articleno = {89},
  year      = {2023},
}
```

### Fork modifications to neuraloperator

All changes to the local fork are listed here in addition to the `doc4dImp/`
documents, so that deviations from upstream are visible in one place.

#### 1. Four-dimensional differentiation and loss (initial fork)

The `FiniteDiff` class and the `H1Loss` / `LpLoss` losses were extended from
2D/3D to 4D (x, y, η, τ) to support the heavy-ion collision field data.
Details: [Fno4dImplementation.md](external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dImplementation.md).

#### 2. `min_save_epoch` — native parameter on `Trainer.train()`

**File:** `external/neuraloperator-4d-2.0.0/neuralop/training/trainer.py`

**Problem.** A monkey-patch in `python/glacierfno/training_utils.py`
(`patch_trainer_min_save_epoch`) guarded the `trainer.checkpoint()` call
before epoch `min_save_epoch`.  However, `best_metric_value` is a local
variable inside `Trainer.train()` that was updated from epoch 0 regardless.
This meant an early unstable minimum could be recorded, making the first
eligible save after the guard lifted impossible to trigger — the guard blocked
the write but not the tracker update.

**Fix.** `min_save_epoch` is now a first-class parameter of `Trainer.train()`
(default `0`, no restriction).  Both the tracker update and the checkpoint
write are gated by a single condition:

```python
# Before (upstream behaviour)
if eval_metrics[save_best] < best_metric_value:
    best_metric_value = eval_metrics[save_best]
    self.checkpoint(save_dir)

# After (this fork)
if epoch >= min_save_epoch and eval_metrics[save_best] < best_metric_value:
    best_metric_value = eval_metrics[save_best]
    self.checkpoint(save_dir)
```

`train()` signature change:

```python
# Before
def train(self, ..., save_best: int = None,
          save_dir: Union[str, Path] = "./ckpt", ...):

# After
def train(self, ..., save_best: int = None, min_save_epoch: int = 0,
          save_dir: Union[str, Path] = "./ckpt", ...):
```

`patch_trainer_min_save_epoch` has been removed from `python/glacierfno/training_utils.py`
entirely.  All training scripts pass the value directly:

```python
trainer.train(...,
              save_best=save_best_key,
              min_save_epoch=min_save_epoch or 0,
              ...)
```

Config key (`min_save_epoch` in YAML) is unchanged.

---

### `neuralop_mlx` — MLX port (experimental)

> **Warning:** The MLX port (`neuralop_mlx/`) is **experimental**.  The API may change, not
> all upstream `neuraloperator` features are ported (see [Porting status](#porting-status-pytorch--mlx)),
> and it has not been validated on the same range of datasets as the PyTorch stack.

The MLX port is an independent reimplementation of the FNO and its training infrastructure in
[Apple MLX](https://github.com/ml-explore/mlx), written to match the behaviour of the PyTorch
stack on Apple Silicon.  It is not a mechanical translation of the upstream `neuraloperator`
source.  Weight transfer from trained PyTorch checkpoints is supported via `load_from_torch`
(see [README_mlx.md](docs/README_mlx.md) and [PORTING_NOTES.md](docs/PORTING_NOTES.md)).

---

## Repository layout

```
python/
  pyproject.toml            the distribution glacierfno: dependencies and extras (osdf, gcs, mlx, test)
  glacierfno/               the package
    data/                   build_source, EvolutionArray, FluidDataset, collate, loaders, split,
                            event fingerprints
    remote.py               OSDF / GCS data and uploads
    norm_utils.py, NormFn3d.py, NormFn.py, envelope_basis.py    normalisation
    LossFn.py, training_utils.py, rollout.py, eval.py, model_eval.py, memory_utils.py,
    parse_training_log.py, downsample.py, repad_h5.py, h5_inspect.py, gcs_utils.py,
    contour_v_plot.py, skinnycontour.py
    fast_data/              MC-Glauber + Milne FV hydro and the CausalLiquefier port
                            (vendored verbatim by glacier-contrib's FastHydro)
  neuralop_mlx/             the MLX port
external/
  neuraloperator-4d-2.0.0/  the vendored PyTorch fork (MIT; its own pyproject.toml)
cpp/
  neuralop_mlx_cpp/         the C++/Metal inference library (experimental)
workflow_torch/             train.py, resume.py, evaluate.py, their configs, check_overlap.py,
                            eta_profile_precheck.py
workflow_mlx/               the MLX model factory and its plan
workflow_wake/              the causal jet source -> wake FNO (docs/README_wake.md)
tools/
  install/                  install.sh, install_full.sh, check_install.sh, check_install_full.sh
  bench_reader.py           memory and speed of the data path
  install_kernel.sh, install_marimo.sh, setup_nbstripout.sh
tests/                      pytest suite
docs/                       guides (README_*.md); notes/ plans and results; addition_drafts/
data/                       local data (gitignored)
AGENTS.md, CLAUDE.md        notes for AI coding assistants (CLAUDE.md imports AGENTS.md)
```

The license is GPL-3.0-or-later ([LICENSE](LICENSE)); `external/neuraloperator-4d-2.0.0/` keeps
its own MIT license.

## τ/η Positional Embedding — `FNOTauEta`

### Why it helps

`NormFn3d` normalisation (variants `etau75_*`, `cosh_etau75_*`, …) rescales
fields by their τ- and η-dependent envelope, removing the dominant Bjorken
cooling (`e(τ) ∝ τ^{−4/3}`) and forward-rapidity suppression
(`e(η) ∝ 1/cosh(η)`) from the input.  After normalisation the FNO no longer
has an amplitude cue to locate itself along these axes.  Without explicit
positional information the same spectral kernels are applied at early and late
proper time, and at mid-rapidity and forward rapidity, even though the physics
(cooling rate, longitudinal gradients, collective flow) differs qualitatively
across both.

`FNOTauEta` injects sinusoidal coordinate information at two complementary
depths:

1. **Input concatenation** — four extra channels (`sin`, `cos` for τ and η)
   are appended before the lifting MLP so the very first projection already
   sees the coordinate.
2. **Per-block additive bias** — a small `Linear(2 → C)` adds a τ- or
   η-dependent bias after every FNO layer, refreshing the positional signal
   through depth.

Parameter overhead is negligible: `n_layers × 4 × hidden_channels` extra
weights.

### Available in all three backends

| Backend | Module |
|---------|--------|
| PyTorch | `from neuralop.models import FNOTauEta` |
| MLX | `from neuralop_mlx.models import FNOTauEta` |
| C++ / MLX | `#include "fno_tau_eta.h"` (see `cpp/neuralop_mlx_cpp/README.md`) |

### PyTorch — training

```python
import torch
from neuralop.models import FNOTauEta
from neuralop.models.fno_tau_eta import make_tau_tensor, make_eta_tensor

model = FNOTauEta(
    in_channels=4,          # e.g. ed, vx, vy, vz
    out_channels=4,
    hidden_channels=32,
    n_modes=(8, 8, 4, 6),  # (mx, my, m_eta, m_tau)
    n_layers=6,
    tau_max=12.4,           # fm/c  — must match NormFn3d tau_max
    eta_max=4.0,            # |η|   — must match NormFn3d eta_max
).cuda()

# Reconstruct coordinate tensors from NormFn3d metadata
tau = make_tau_tensor(tau_min=0.4, dtau=0.076, n_tau=128, device="cuda")
eta = make_eta_tensor(eta_min=-4.0, deta=0.25,  n_eta=32,  device="cuda")

# Training loop
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
for x_batch, y_batch in train_loader:
    pred = model(x_batch, tau=tau, eta=eta)
    loss = criterion(pred, y_batch)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

# Save — tau_max / eta_max are stored in state_dict['_metadata'] via BaseModel
torch.save({"state_dict": model.state_dict()}, "ckpt.pt")
```

### PyTorch — inference / resume

```python
ckpt = torch.load("ckpt.pt", map_location="cpu")
meta = ckpt["state_dict"]["_metadata"]
model = FNOTauEta(
    in_channels=meta["in_channels"],
    out_channels=meta["out_channels"],
    hidden_channels=meta["hidden_channels"],
    n_modes=meta["n_modes"],
    n_layers=meta["n_layers"],
    tau_max=meta["tau_max"],
    eta_max=meta["eta_max"],
)
model.load_state_dict(ckpt["state_dict"])
model.eval()
```

`tau` and `eta` coordinate tensors are **not** stored in the model checkpoint — `_metadata` only holds the constructor kwargs (`tau_max`, `eta_max`).  The physical grid parameters (`tau_min`, `dtau`, `eta_min`, `deta`) are not persisted automatically; `NormFn3d` is stateless and takes them as arguments on every call.  You must track them yourself (e.g. in your training YAML or read them from the grid parameters `glacierfno.data.build_source` returns).  Two options at inference time:

**Option A — the grid stored in the model**

A model constructed with `tau_min`, `dtau`, `eta_min` and `deta` builds the physical grid
itself when `tau` and `eta` are left out (`make_tau_tensor` / `make_eta_tensor`). Without those
four, leaving them out raises `ValueError`: there is no linspace fallback.

```python
with torch.no_grad():
    pred = model(x)          # tau=None, eta=None → the model's own tau_min/dtau, eta_min/deta
```

**Option B — exact physical grid from your data / config**

```python
from neuralop.models.fno_tau_eta import make_tau_tensor, make_eta_tensor

# grid params come from the data files (build_source) or your training config
from glacierfno.data import build_source
_, grid = build_source(["path/to/file.h5"])
tau = make_tau_tensor(tau_min=grid["tau_min"], dtau=grid["dtau"], n_tau=x.shape[-1])
eta = make_eta_tensor(eta_min=grid["eta_min"], deta=grid["deta"], n_eta=x.shape[-2])

with torch.no_grad():
    pred = model(x, tau=tau, eta=eta)
```

See `docs/README_mlx.md` for the MLX equivalent and `cpp/neuralop_mlx_cpp/README.md` for
C++ inference.

---

## Causal FNO — `CausalFNO4D` / `CausalFNO4DTauEta`

### Physical motivation

A standard 4D FNO treats all axes $(X, Y, Z, \tau)$ symmetrically: one joint
FFT, one block of spectral weights, the same mode truncation on every axis.
For the proper-time axis that assumption breaks in three ways:

- **Periodicity** — the FFT assumes the signal wraps around; $\tau_0$ (initial
  condition) and $\tau_\text{max}$ (freeze-out) have nothing to do with each
  other.
- **Two-sided receptive field** — the spectral convolution can mix information
  from later $\tau$ into earlier $\tau$, violating causality at the
  representation level.
- **Non-stationarity** — early-time gradients are orders of magnitude larger
  than late-time gradients; a single set of spectral weights must compromise
  between regimes.

`CausalFNO4D` addresses these structurally:

- **3D SpectralConv** over $(X, Y, Z)$ per timestep (T folded into the batch),
  keeping the global spatial receptive field and Tucker factorisation.
- **Causal dilated Conv1d** along $\tau$ with a left-only zero pad:
  output at $\tau$ depends only on inputs at $\tau' \leq \tau$.  Causality is
  a hard structural property — not trained-in or regularised.

With kernel size $K=2$ and a doubling dilation schedule the temporal
receptive field after $L$ layers is $2^L$ timesteps:

| `n_layers` | Temporal receptive field |
|-----------:|-------------------------:|
| 4          | 16  τ-steps              |
| 5          | 32  τ-steps              |
| 6          | 64  τ-steps              |
| 7          | 128 τ-steps  ← covers T=128 |
| 8          | 256 τ-steps  ← covers T=150 with margin |

`CausalFNO4DTauEta` adds the same two-part sinusoidal $\tau$/$\eta$ embedding
as `FNOTauEta` (input concatenation + per-block bias refresh), giving the
network explicit positional information along both axes.

Full architecture details and parameter-mapping table from TFNO:
see [`docs/addition_drafts/CausalFNO4d/README_causal_4d.md`](docs/addition_drafts/CausalFNO4d/README_causal_4d.md).

### Choosing parameters

- **`n_modes_spatial`** — 3-tuple $(m_x, m_y, m_z)$; same considerations as
  TFNO spatial modes.  Drop the $\tau$ entry: e.g. TFNO `(8,8,8,6)` → `(8,8,8)`.
- **`n_layers`** — sets both depth and temporal receptive field.  Use 7 for
  $T=128$, 8 for $T \leq 150$.
- **`t_kernel_size`** — default 2 (binary-tree connections, most efficient).
  Raise to 3 or 4 for more taps per layer at the cost of more parameters.
- **`dilation_schedule`** — `"double"` (recommended) for exponential RF growth;
  `"constant"` for a strictly local Markovian model.
- **`factorization`, `rank`** — forwarded to SpectralConv; same semantics as
  TFNO.  Tucker + rank 0.05 is the recommended default.
- **`tau_max`, `eta_max`** (`CausalFNO4DTauEta` only) — reference scales for
  the sinusoidal embedding; match to your physical grid.

Check coverage after construction:

```python
print(model.temporal_receptive_field)   # must be >= T in your dataset
```

### PyTorch — training

Set `model_type` in your YAML config and optionally provide a `causal_fno4d`
block with extra kwargs:

```yaml
# config.yaml
model_type: causal_fno4d_tau_eta   # fno | causal_fno4d | causal_fno4d_tau_eta

n_modes: [8, 8, 8, 8]   # only first 3 entries used for causal_fno4d*

causal_fno4d:
  n_layers: 7
  t_kernel_size: 2
  dilation_schedule: double
  factorization: tucker
  rank: 0.05
  tau_max: 12.4   # fm/c  — causal_fno4d_tau_eta only
  eta_max: 4.0    #        — causal_fno4d_tau_eta only
```

Then run the training script as usual:

```bash
cd workflow_torch && python train.py --config config.yaml
```

For `causal_fno4d_tau_eta` the script automatically reads `tau_min`, `dtau`,
`eta_min`, `deta` from the data file and constructs the coordinate tensors,
so no extra work is needed at the call site.

Or instantiate directly in Python:

```python
from neuralop.models import CausalFNO4D, CausalFNO4DTauEta

# Base causal model
model = CausalFNO4D(
    in_channels=4, out_channels=4, hidden_channels=32,
    n_modes_spatial=(8, 8, 8),
    n_layers=7, t_kernel_size=2,
    factorization="tucker", rank=0.05,
).cuda()

# With τ/η embedding (recommended when using NormFn3d normalisation)
model = CausalFNO4DTauEta(
    in_channels=4, out_channels=4, hidden_channels=32,
    n_modes_spatial=(8, 8, 8),
    n_layers=7, t_kernel_size=2,
    factorization="tucker", rank=0.05,
    tau_max=12.4, eta_max=4.0,
).cuda()
```

### PyTorch — inference

```python
from neuralop.models import CausalFNO4DTauEta
from neuralop.models.causal_fno_4d import make_tau_tensor, make_eta_tensor

# Rebuild the model (same constructor kwargs as training)
model = CausalFNO4DTauEta(
    in_channels=4, out_channels=4, hidden_channels=32,
    n_modes_spatial=(8, 8, 8),
    n_layers=7, t_kernel_size=2,
    factorization="tucker", rank=0.05,
    tau_max=12.4, eta_max=4.0,
)
model.load_state_dict(torch.load("best_model.pt", weights_only=False)["state_dict"])
model.eval()

# Coordinate tensors from your data / config
tau = make_tau_tensor(tau_min=0.4,  dtau=0.094, n_tau=128, device=device)
eta = make_eta_tensor(eta_min=-3.9, deta=0.2,   n_eta=40,  device=device)

with torch.no_grad():
    pred = model(x, tau=tau, eta=eta)   # (B, 4, X, Y, Z, T)
```

`CausalFNO4D` (without embedding) has the same forward signature but takes
only `x`; `tau` and `eta` are not used.

To verify causality structurally after any model change:

```python
from neuralop.models.causal_fno_4d import verify_causality
ok = verify_causality(model, shape=(1, 4, 8, 8, 8, 32))
assert ok
```

---

## LOGLO trunk — `LogLoTauEta`

### Physical motivation

`CausalFNO4D` fixes the τ axis; `LogLoTauEta` addresses what is still wrong on
the *spatial* axes. A global spectral convolution truncates to the lowest
$(m_x, m_y, m_\eta)$ modes, so everything above the cutoff is discarded outright
— and a jet wake is exactly a localized, high-$k$ transverse structure. At the
production setting `n_modes: [32,32,16,16]` there is no mechanism by which such
a structure can propagate.

LOGLO (arXiv:2504.04260) adds two parallel branches to each layer:

- **local** — a spectral convolution on non-overlapping spatial patches, keeping
  **every** mode inside each patch. A 16×16×8 patch resolves wavelengths the
  global branch never sees, at a fraction of a full-resolution convolution's
  cost.
- **high-frequency propagation** — the residual $x - \mathrm{smooth}(x)$,
  extracted once before lifting and re-injected at every depth, so successive
  low-mode convolutions do not gradually smooth away the texture.

### Markovian in τ by default

The model's I/O is `(B, C, X, Y, Z, T)`, but **T is a pure batch axis**: folded
in at lifting, never mixed, unfolded at projection. Each τ slice is computed
independently, which means

- it is **leak-proof under any windowing mode** — output position $k$ cannot see
  input position $k+1$, because it cannot see any other position;
- **one-step rollout is exactly the training computation**, which is what the
  jet programme needs;
- there is no temporal receptive field, so the RF-vs-rollout-window constraint
  that binds `CausalFNO4D` (RF $= 2^7 = 128 > T$) does not apply.

`causal=True` restores the dilated left-padded temporal convolution of
`CausalFNO4D`. It costs ~3.7k parameters across 7 layers at `hidden_channels=16`
— cheap enough that the question *"does τ mixing help, and does it interact with
the LOGLO branches?"* stays measurable rather than assumed. A *non-causal*
temporal convolution is never offered: it is the one configuration that leaks
under teacher-forced autoregression.

### One trap, and one thing that looks like a trap but isn't

**The trap: "all modes in the patch" means `patch_size`.** `SpectralConv.n_modes` is the
*total* count centred on DC, and the setter halves the last axis itself. Passing
`(Px//2, Py//2, Pz//2+1)` halves twice and keeps 6.7× fewer modes than intended,
leaving the local branch band-limited to roughly what the global branch already
covers. `n_modes_local` defaults to `patch_size`; an explicit value is an
ablation escape hatch, not a fallback.

`patch_size` must divide the grid exactly, **after** any
`downsample.spatial_factor` — checked at every forward with an error naming the
axis.

**The non-trap: the rfft halving costs no η resolution.** `rfftn` stores
$N/2+1$ coefficients on its last axis rather than $N$, and that axis is τ in a
joint-4D FNO but η here. It is tempting to read that as lost η resolution — it
isn't. The halving removes the *redundant* half of a real field's spectrum
($F(-k) = \overline{F(k)}$), and `SpectralConv`'s setter applies it precisely so
that `n_modes = n` means the same retained band, $|k| \le n/2$, on **every**
axis. Measured by feeding pure η-waves and finding where the response dies:

| config | stored η coefficients | retained band |
|---|---|---|
| 4D `(32,32,16,16)` | 16 | $\lvert k_\eta\rvert \le 8$ |
| 3D `(32,32,16)` | 9 | $\lvert k_\eta\rvert \le 8$ |
| 3D `(32,32,31)` | 16 | $\lvert k_\eta\rvert \le 15$ |

So pass the 4D config's first three entries straight through — which is what
`workflow_torch/_model.py` does — and use `eta_band_limit` to check an
equivalence rather than comparing stored counts. `PLAN_LogLo_CNO.md` §3.5 says
otherwise and prescribes `(32,32,31)`; that prescription nearly doubles the η
band instead of matching it. See `PLAN_LogLo_CNO_deviations.md`.

### PyTorch — training

```yaml
model_type: loglo_tau_eta
hidden_channels: 16
n_modes: [32, 32, 16, 16]     # one key shared with model_type: fno.  LOGLO reads
                              # only the first 3 -- tau is not in its spectral
                              # domain, so the 4th is inert -- and those 3 already
                              # resolve the same eta band as the 4D fno.  Keeping
                              # the 4th lets you flip model_type without editing
                              # this, which is what keeps the A/B controlled.
loglo_tau_eta:
  patch_size: [16, 16, 8]
  n_layers: 7
  causal: false               # true restores the temporal conv
  tau_max: 12.4
  eta_max: 4.0
```

### PyTorch — inference

```python
from neuralop.models import LogLoTauEta
from neuralop.models.causal_fno_4d import make_tau_tensor, make_eta_tensor

model = LogLoTauEta(
    in_channels=4, out_channels=4, hidden_channels=16,
    n_modes_spatial=(32, 32, 16),    # same |k_eta| band as a 4D (32,32,16,16)
    patch_size=(16, 16, 8),
    n_layers=7, factorization="tucker", rank=0.05,
    tau_max=12.4, eta_max=4.0,
)
model.eval()

tau = make_tau_tensor(tau_min=0.58, dtau=0.1,    n_tau=38, device=device)
eta = make_eta_tensor(eta_min=-5.0, deta=0.3125, n_eta=32, device=device)

with torch.no_grad():
    pred = model(x, tau=tau, eta=eta)   # (B, 4, X, Y, Z, T)
```

Because τ never enters the spectral domain, one weight set runs at any `T`
— `T = 1` for a single rollout step, `T = 38` for a whole trajectory.

---

## Trajectory vs. autoregressive — two operators, two inference paths

> For the LOGLO trunk specifically — every setting, all four training
> setups, the Tier 1 / Tier 2 sampling tiers and the rollout paths in one
> place — see [`README_Iter_LogLo.md`](docs/README_Iter_LogLo.md).

**Read this before configuring `windowing:` or interpreting an eval number.** The
`windowing:` mode is a *data* decision — the model architecture, parameter count
and tensor shapes are identical either way — but it changes **what operator the
model learns**, and therefore how you can run it afterwards.

### What the collate feeds

With `τ_min = 0.58`, `dτ = 0.1`, writing each pair as `(x → y)`:

| mode | `x` shape | pairs |
|---|---|---|
| `trajectory` (default) | `(B,C,X,Y,Z,T−1)` | `(0.58→0.68), (0.58→0.78), (0.58→0.88), …` |
| `autoregressive` | `(B,C,X,Y,Z,T−1)` | `(0.58→0.68), (0.68→0.78), (0.78→0.88), …` |
| `window(W)` | `(B,C,X,Y,Z,W)` | `W` adjacent pairs from a common start `s` |
| `pair` | `(B,C,X,Y,Z,1)` | one adjacent pair `(τ_k → τ_k+dτ)` |

`trajectory` and `autoregressive` have **identical shapes** and identical `y`.
Only the *content* of `x` differs: the initial condition repeated, versus the
true prefix. `window` and `pair` are the same adjacent pairing, shorter.

### The two operators

- **`trajectory` learns `f(u₀, τ_k)`** — a direct jump from the initial
  condition to time `τ_k`. Every input position is `τ₀`; the τ embedding is what
  tells the model which output time is being asked for.
- **`autoregressive` / `window` / `pair` learn `u_k → u_{k+1}`** — a one-step
  operator. `autoregressive` is simply `T−1` such problems supervised in one
  pass (for the Markovian `LogLoTauEta` they are *exactly* independent; for the
  causal trunk the prefix-truncation identity makes position `k` the same
  computation a rollout performs at step `k`).

**They do not cross.** A `trajectory`-trained model cannot be rolled out: it only
ever saw a *constant* input field, so handing it a predicted `u_k` is out of
distribution. An `autoregressive`-trained model cannot do the one-shot jump, for
the mirror-image reason.

### The model cannot tell you which mode it is in

This is a warning, not a reassurance. There is **no branch on the windowing mode
anywhere in the model code** — no layer added or removed, no parameter changed,
identical shapes and identical state-dict keys. The mode reaches the model
through two *inputs* only: the values sitting in `x`, and the τ numbers handed to
the embedding. (For `fno` and `causal_fno4d`, which carry no coordinate
embedding, literally nothing differs. For `FNOTauEta`, `CausalFNO4DTauEta` and
`LogLoTauEta` one scalar of grid metadata — `tau_min`, output-labelled vs
input-labelled — is chosen by the mode at construction and rides into the
checkpoint. That is metadata, not architecture.)

The consequence: **feed a trajectory-trained model an autoregressive batch and
nothing complains.** The shapes fit, the forward runs, plausible numbers come
out — for a task the model never learned. There is no shape error to catch it and
no runtime check inside the model that could.

So every guard is external, and there are three:

| guard | catches | fires at |
|---|---|---|
| `data.validate_windowing(windowing, model_type)` | a τ-mixing model under an AR window — the leakage trap | config load, before any data is read |
| `training_utils.verify_embedding_grid(...)` | a rebuilt τ grid that disagrees with the checkpoint's | model build, on resume and eval |
| `evaluate.py`'s training-mode → eval-mode mapping | one-pass metrics scored on the wrong task | eval |

If you add a new entry point that builds a model or runs inference, it needs the
same three. The model will not tell you.

### Which inference path can actually run in a simulation

In a real run you have `u₀` and, after that, only the model's own output. That
makes the distinction load-bearing:

| path | calls | `x` per call | needs | role |
|---|---|---|---|---|
| `run_inference(windowing={'mode':'trajectory'})` | 1 | `(N,C,X,Y,Z,T−1)`, `u₀` repeated | **`u₀` only** | deployment, for a trajectory-trained model |
| `rollout.rollout_from_ic` | `n_steps` | `(N,C,X,Y,Z,k+1)` — **grows** | **`u₀` only** | deployment, for a one-step operator |
| `rollout.growing_prefix_rollout` | `T−1` | same, seeded from `events[..., :1]` | **`u₀` only** | the same rollout, eval-shaped |
| `rollout.teacher_forced` = `run_inference(…'autoregressive')` | 1 | `(N,C,X,Y,Z,T−1)`, the **true** prefix | the whole true trajectory | **diagnostic only** |

Feed the last row an initial condition and nothing else and its output is all
`NaN` — it is structurally incapable of being a prediction path. It exists
because it is the *training* regime (during training you do have the truth) and
because at evaluation it is the **ceiling**: how well the one-step map does when
handed perfect history. A rollout alone cannot separate one-step error from
accumulated drift; subtracting the two on the same events does, which is
`rollout_gap`. That difference **is** the exposure bias.

The rollout's τ dimension is not fixed — it runs `1, 2, … n_steps`, feeding back
`output[..., -1:]` each time. That is fine because these models are
T-independent, and it is why the rollout passes each prefix's own τ vector rather
than a grid pinned to one window width.

### In a simulation

```python
from glacierfno.rollout import rollout_from_ic

pred = rollout_from_ic(model, ic, n_steps=37, normalizer=nz, device=dev,
                       tau_min=0.58, dtau=0.1)      # ic: (N, 4, X, Y, Z, 1)
# -> (N, 4, X, Y, Z, 37), physical units, covering tau_min + dtau … + 37*dtau
```

Growing prefix rather than a sliding window because the causal trunk's temporal
receptive field at `n_layers=7` is `1 + Σ2^k = 128 > T = 38`: a shorter window
would put the causal conv's left zero-padding where it never sat during
training. For the Markovian `LogLoTauEta` the question is moot — each slice is
independent, so a length-1 call per step is equivalent and cheaper.

Cost is `~T²/2` slice-passes, since each of the `n_steps` calls processes a
longer prefix. That is why `rollout:` is opt-in in `config_eval.yaml`.

### Starting anywhere, and modifying the state mid-rollout

`rollout_from_ic` seeds from *any* state, not just the true initial condition —
including a previous prediction you have edited. Two arguments make that correct
rather than approximately correct:

* **`tau_index0`** — the seed's index in the normalizer's τ grid. Every
  normalizer here indexes its per-τ factors **positionally**, so a seed at τ_k
  handed over without this is treated as τ₀. Measured error: 12–18% at τ indices
  5–15, growing with the index, and silent. `tau_index0` routes every transform
  and the final inverse through `norm_utils.shifted_normalizer`, which shifts
  `tau_min` and slices a data-driven `ref` — verified exact against the
  full-trajectory result for `etau75_3d`, `cosh_etau75_3d` and `etau75_eta_3d`.
  Running a data-driven `ref` past its last column raises rather than clamping.
* **`perturb(u_phys, step, tau) -> u_phys`** — called on each newly predicted
  slice, **in physical units at that slice's own τ**, before it is fed back. This
  is the seam for injecting a source mid-rollout. It costs one correctly-shifted
  single-slice inverse + transform per step, so it is opt-in; without it the
  rollout stays in normalised space and inverts once at the end.

```python
def inject(u_phys, step, tau):
    if step == 3:
        u_phys[:, 0] += deposit          # energy density at this tau
    return u_phys

pred = rollout_from_ic(model, state_k, n_steps=25, normalizer=nz, device=dev,
                       tau_min=1.78, dtau=0.1,       # physical tau of the seed
                       tau_index0=12,                # its index in the norm grid
                       perturb=inject)
```

`tau_min` and `tau_index0` are independent: the first labels the model's τ
embedding, the second the normalizer's per-τ factors. Set both when restarting
mid-trajectory.

`perturb` fires once per **batch chunk** per step, so with `batch_size=1` it is
called once per event per step; pass `batch_size=N` if a source must see all
events together.

This is the rollout *mechanics* for the jet programme
(`PLAN_jet_source.md` Step 4's `inject_source` seam). The *physics* of that step
— Milne source components, injection in conservative variables, momentum
projection, Landau matching, the wake head — is a separate body of work and none
of it exists yet.
