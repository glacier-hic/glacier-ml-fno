# glacier-ml-fno: notes for AI coding assistants

This repository trains Fourier neural operators (FNOs) as surrogates of the 3+1D viscous
hydrodynamics of heavy-ion collisions, on the hydro-evolution HDF5 files that
[GLACIER](https://github.com/glacier-hic/glacier)'s productions write. Given the initial state at
τ<sub>0</sub>, a model predicts the energy density and the flow velocity on the whole
(x, y, η<sub>s</sub>, τ) grid. The training runs in PyTorch (`workflow_torch/`); an MLX port
(`python/neuralop_mlx`, `workflow_mlx/`) and a C++/Metal inference library (`cpp/`) target
Apple Silicon. Trained models run back inside X-SCAPE through glacier-contrib.

**The 3+1D work is in progress:** no 3+1D model here is validated or published. The published
work is the 2+1D surrogate of Stewart and Putschke, Phys. Rev. C 113, 014904 (2026),
arXiv:2507.23598. Do not present a 3+1D number as a physics result.

The documentation website is <https://glacier-hic.github.io/glacier-ml-fno/>; its index for
language models is <https://glacier-hic.github.io/glacier-ml-fno/llms.txt> (every page as
Markdown, one line each). In the repository, `README.md`, `workflow_torch/README.md` and the
guides `docs/README_*.md` say the same. Every `config*.yaml` documents its keys in comments:
read the page or the config for a topic before you guess a key, a model argument or a file layout.

## 1. Find out which environment this is

| machine | environment | how a script runs |
|---|---|---|
| **Linux with an NVIDIA GPU** (e.g. the GB10) | the conda env `js_fno` (GLACIER's, with CUDA torch and `pyglacier`), and `venv/` in this clone on top of it (`--system-site-packages`) | `conda activate js_fno; source venv/bin/activate`, then `python ...` |
| **Mac, Apple Silicon** | a conda env such as `fno_env_mlx`, and `venv/` on top of it; `mlx` is installed there | the same, with that env; PyTorch runs on the CPU there, MLX on the GPU |
| **your own conda env** | `tools/install/install.sh --conda` installed into it | `conda activate ENV` |
| **the image** (a cluster, a cloud GPU) | `ghcr.io/glacier-hic/glacier-ml-fno:cu126` or `:cu130`: GLACIER's production image (`/opt/glacier`, pyglacier's compiled core) plus PyTorch and glacierfno; the code in `/opt/glacier-ml-fno`, your runs in `/work` (`packaging/container/README.md`) | `docker run --gpus all --ipc=host --user "$(id -u):$(id -g)" -v "$PWD:/work" IMAGE CMD`, or `apptainer exec --nv --bind "$PWD:/work" --pwd /work IMAGE.sif CMD`; `glacier-fno-check`, `fno-train`, `glacier-fno-live`, `glacier-osdf` |

Ask the user if it is not clear. A new clone is set up with `bash tools/install/install.sh`
from the activated conda env (`--gcs` adds Google Cloud Storage). Check it:

```bash
python -c "import glacierfno.data, glacierfno.remote, neuralop, torch; print(torch.__version__, torch.cuda.is_available())"
```

`neuralop` must come from this clone's `external/neuraloperator-4d-2.0.0` (`python -c "import
neuralop; print(neuralop.__file__)"`), not from an older FNO4d checkout. `pip list` shows torch
as `2.11.0` even for the CUDA build (PyPI wheels carry no `+cu130`); `torch.version.cuda` tells.
`pyglacier` must have `pyglacier.evolution_layout` (glacier `main` since PR #13).

## 2. First check

```bash
python -m pytest -q                                   # from the repository root; minutes
cd workflow_torch && python train.py --config config.yaml   # 1 epoch on the test production
```

The default `config.yaml` trains a plain 4D FNO for one epoch on the GLACIER Au+Au 0–10 % hydro
test production (2 files, 10 events of 64 × 64 × 32 × 112, a public OSDF namespace: no login),
downloaded once into `data/cache`. On the GB10 that is about a minute. The log must say
`Using device: cuda:0`; `cpu` on a Linux GPU machine means the wrong torch or env. On a Mac the
MLX test is `cd workflow_mlx && python train.py --config config.yaml`.

## 3. What is here

| path | what |
|---|---|
| `python/glacierfno/` | the package: `inference.py` (`FnoPredictor`: a run, physical in and out), `model_builder.py`, `data/` (`build_source`, `EvolutionArray`, datasets, loaders, split, fingerprints), `remote.py` (OSDF, GCS), normalization (`norm_utils.py`, `NormFn3d.py`), losses, `training_utils.py`, `rollout.py`, `eval.py`, `model_eval.py`, `downsample.py`, `fast_data/` |
| `python/neuralop_mlx/` | the MLX port: models, `training/` (`Trainer`, `cosine_annealing`), `weight_transfer.py` (`load_from_torch`) |
| `external/neuraloperator-4d-2.0.0/` | the vendored PyTorch fork of neuraloperator (4D FNO, `FNOTauEta`, `CausalFNO4D`, `LogLoTauEta`); MIT license |
| `workflow_torch/` | `train.py`, `resume.py`, `evaluate.py`, `predict.py` (prediction files) and their configs; `_model.py` re-exports the model builder `glacierfno.model_builder` |
| `workflow_mlx/` | the MLX training test (`fno` and `trajectory` only) |
| `workflow_wake/` | the causal jet source → wake FNO (FastHydro pair files): bank generation, window caches, `train.py`, onset / velocity / performance evaluation; the package is `glacierfno.wake`, the guide `docs/README_wake.md` (work in progress) |
| `cpp/neuralop_mlx_cpp/` | C++/Metal inference; `tools/export_weights.py` |
| `notebooks/` | `eval_viewer.ipynb` (Jupyter) and `eval_viewer.py` (marimo), viewers over `evaluate.py`'s `predictions.h5`; `hadronic_comparison.ipynb`, the hadronic validation (MUSIC and FNO through the same freeze-out) |
| `tools/` | `install/`, `bench_reader.py` (memory and speed of the data path) |
| `tests/` | `python -m pytest -q`; MLX tests skip without `mlx` |
| `docs/` | the guides `README_*.md`; `notes/` plans and results |
| `data/` | local data and `data/cache/` of remote files (gitignored) |

## 4. Data, models, configs

- **The files** are GLACIER's: `(events, 4, nx, ny, neta, ntau)`, channels
  (e, vx, vy, vz), **Cartesian lab-frame velocities** (not v<sub>η</sub>). The format belongs to
  `pyglacier.evolution_layout`. Pair files hold `arr` (jet leg) and `arr_bg` (background);
  `h5_key` picks one or `both`. Making new files is GLACIER's job: for running productions,
  read GLACIER's `examples/AGENTS.md`.
- **Read with a reader,** `glacierfno.data.build_source(paths)` (an `EvolutionArray`), or
  `import hdf5plugin` before plain `h5py`: the files are Blosc-compressed.
- **Where:** `data_source: local | osdf | gcs`; `remote_mode: download` (into `cache_dir`) or
  `stream`. Uploads with `output_prefix` need GLACIER's `js_osdf.py login` first.
- **Models** (`model_type`): `fno`, `causal_fno4d`, `causal_fno4d_tau_eta`, `loglo_tau_eta`.
  **Windowing** (`windowing.mode`): `trajectory` (default, one shot from u(τ<sub>0</sub>)) or the
  one-step modes `autoregressive`, `window`, `pair` (a rollout model). `fno` with a one-step
  mode, and a causal model with `pair`, are refused: they would leak the target.
- **Normalization** (`normalization.name`): `none`, `etau75_3d` (e → e<sup>3/4</sup>τ), the
  `etau75_eta*` variants, `cosh_etau75_3d`. The fitted normalizer is saved as `normalizer.npz`
  with the checkpoints; resume and evaluation reuse it, never refit.
- **Grid:** `xyslice`, `etaslice`, `tauslice` crop, `downsample:` coarsens. A model is tied to
  its grid; `embedding_grid.json` records it for the τ/η models, and `eta_max` defaults to the
  η grid's edge.
- **Memory:** the dense 4D FNO at the default modes has 151 M parameters in PyTorch (complex
  weights) and 302 M in MLX (real and imaginary parts apart). On the GB10 GPU and CPU share
  the memory: run one training at a time.

## 5. Rules

1. **Test small first.** The default one-epoch config, or a crop and a few events, before a
   long run. Do not start a training of more than a few minutes, a sweep or a large download
   (productions on the OSDF are many GB) without the user's explicit go.
2. **Never overwrite or delete a run's output.** `model_dir` (`checkpoints/`) and `odir`
   (`out/`) may hold the user's runs: give a test run its own `model_dir` and `odir`. Do not
   delete `data/` or `data/cache/`.
3. **Do not write into production files or the installation**: GLACIER's files and checkout,
   the conda env's `site-packages`.
4. **The vendored fork** `external/neuraloperator-4d-2.0.0` is changed only on purpose; a
   change there is listed under "Fork modifications" in `README.md` and tested.
5. **Look options up instead of guessing:** the config comments, `--help`, the website. Model
   constructor arguments are in the fork's source.
6. **Report what ran:** the command, the device line, the epochs and the loss, and the config
   that differed from the default. A comparison of models states the metric, the mask
   threshold and the events it was computed on; events that were trained on are not test
   events (`data_manifest.json`, `evaluate.py` checks).
7. **Run `python -m pytest -q`** after a code change, and add a test for a fixed bug.
8. **Git:** no force pushes; commit the files you changed by name, not `git add -A`. Pull
   requests are merged by the user.
