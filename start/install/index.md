# Install

Linux with an NVIDIA GPU: the image needs no install

To train and evaluate on Linux with an NVIDIA GPU (a workstation, a cluster, a cloud instance, the GB10), pull `ghcr.io/glacier-hic/glacier-ml-fno:cu126` or `:cu130`; PyTorch with CUDA, `glacierfno`, the neuraloperator fork, the OSDF tools and GLACIER (to run a model in a job) are in it: [Container](https://glacier-hic.github.io/glacier-ml-fno/start/container/index.md). Install from a clone, as on this page, to change the code, to work next to a GLACIER checkout in `js_fno`, or on a Mac.

```bash
docker run --rm -it --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$PWD:/work" ghcr.io/glacier-hic/glacier-ml-fno:cu130    # :cu126 before Blackwell
glacier-fno-init && glacier-fno-check && fno-train                # inside
```

glacier-ml-fno installs on top of a conda environment that already has Python and, on Linux, PyTorch for the GPU. `tools/install/install.sh` makes a virtual environment `venv/` on the active conda environment's Python with `--system-site-packages`, so it sees everything the conda environment has, and adds only what is missing: PyTorch if it is not there, `pyglacier` if it lacks `pyglacier.evolution_layout`, and the repository's own packages, editable. On the GB10 and other Linux machines with an NVIDIA GPU, build on GLACIER's `js_fno` environment; on a Mac, on an environment with MLX.

macOS: inference works from the wheel; full training parity in the works

To run a trained model on a Mac (Apple silicon), no clone is needed. GLACIER's [Mac wheel](https://glacier-hic.github.io/glacier/install/mac/) (1.3.0 on) installs `glacierfno` with MLX and no PyTorch (0.6.0 with GLACIER 1.4.0, 0.5.0 with 1.3.0); `FnoPredictor` then runs on Metal, checked against CUDA, and `glacier-fetch-data fno U800_s2` (the default run; `--list` shows the others) fetches a model's weights ([Inference on Apple silicon](https://glacier-hic.github.io/glacier-ml-fno/mlx/inference/index.md)). Standalone, `pip install` the pure-Python `glacierfno-0.6.0-py3-none-any.whl` from the [release](https://github.com/glacier-hic/glacier-ml-fno/releases/tag/glacier-v0.6.0) together with `mlx`. Only training on the Mac (full MLX training parity, PyTorch on MPS) is still in the works; to train or change the code there, install from a clone with `tools/install/install.sh` into a conda environment, as described here.

## 1. Install

**GB10 / Linux:**

GLACIER's `js_fno` conda environment has PyTorch for the GPU and `pyglacier` from a glacier checkout. If you do not have it yet, make it from a glacier checkout as described on GLACIER's [Source build](https://glacier-hic.github.io/glacier/install/source/) page (`bash tools/conda_install/install_js_fno_build_minimal.sh`, then `conda activate js_fno`).

```bash
conda activate js_fno
git clone https://github.com/glacier-hic/glacier-ml-fno.git
cd glacier-ml-fno
bash tools/install/check_install.sh      # dry run: what install.sh would do, nothing installed
bash tools/install/install.sh            # venv/ on top of js_fno; --gcs adds Google Cloud Storage
source venv/bin/activate
```

`check_install.sh` ends with `ALL CHECKS PASSED` and `Safe to run: bash tools/install/install.sh`. In every new shell, activate both: `conda activate js_fno`, then `source venv/bin/activate`.

Only running a trained model? No clone needed

`js_fno` from GLACIER's install script (after GLACIER 1.3.0) already has `glacierfno` at the release that goes with that GLACIER (`glacier-v0.6.0` with 1.4.0, `glacier-v0.5.0` with 1.3.0), with its `osdf` extra (pelicanfs) and this repository's 4D `neuraloperator`, which PyPI's `neuraloperator` does not replace: its 4D models don't build. That is enough for `FnoPredictor` and GLACIER's live FNO ([3+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno3d/)). The clone above is for training and for changing the code: its `venv/` puts the clone's packages in front of the environment's. `JS_FNO_GLACIER_ML_FNO=<this clone>` makes GLACIER's script install them editable into `js_fno` itself instead.

**Mac:**

On Apple Silicon, the MLX port needs an environment with MLX; the MLX guide uses one called `fno_env_mlx`:

```bash
conda create -n fno_env_mlx python=3.13
conda activate fno_env_mlx
git clone https://github.com/glacier-hic/glacier-ml-fno.git
cd glacier-ml-fno
bash tools/install/install.sh --conda    # into fno_env_mlx itself, no venv
```

On macOS the script installs `torch` and `torchvision` from PyPI and the `osdf` and `mlx` extras. Without `--conda` it makes `venv/` on the environment's Python instead, as on Linux. `pyglacier` comes from the pinned glacier commit unless the environment already has one with `evolution_layout` (below). Without CUDA, `workflow_torch/train.py` runs on the CPU; the MLX stack uses the Mac's GPU ([MLX and C++](https://glacier-hic.github.io/glacier-ml-fno/mlx/index.md)).

## 2. What `install.sh` does

1. **Chooses the interpreter**: the active conda environment's own `python` (`$CONDA_PREFIX/bin/python`), else `python3` from the `PATH`.
1. **Makes or reuses `venv/`** in the repository with `--system-site-packages`, and activates it; with `--conda` it installs into the active conda environment instead (refused for `base`).
1. **Keeps an fsspec it finds.** If the environment has `fsspec`, every install below is constrained to that version, so packages that cap it are not broken.
1. **PyTorch.** On Linux, if `import torch` works, torch is left alone. Otherwise it reads the CUDA version from `nvidia-smi` and installs `torch` and `torchvision` from the matching `download.pytorch.org` index (`cu118`, `cu121`, `cu124`, `cu128`, or `cu<major><minor>` for CUDA 13 and later if that index exists); with no GPU, the CPU build. On macOS, `torch` and `torchvision` from PyPI.
1. **pyglacier.** If `import pyglacier.evolution_layout` works, that pyglacier is used. Otherwise it installs glacier's `python/` from GitHub at the pinned commit `fdc8570` ([How it fits with GLACIER](https://glacier-hic.github.io/glacier-ml-fno/about/glacier/#the-pinned-pyglacier)).
1. **The repository's packages, editable**: `python/` (the `glacierfno` package and `neuralop_mlx`, with the dependencies and extras of [`python/pyproject.toml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/pyproject.toml)), then the vendored PyTorch fork `external/neuraloperator-4d-2.0.0`.
1. **nbstripout** as a git filter, so notebook outputs are not committed.
1. **Checks that `neuralop` and `glacierfno` resolve to this checkout.** It prints `[OK] neuralop -> .../external/neuraloperator-4d-2.0.0/neuralop/__init__.py`, or a `[WARN]` if an installed copy shadows the fork. This matters with `js_fno`, which also has the upstream `neuraloperator` from pip.

| Option         | Effect                                                                                |
| -------------- | ------------------------------------------------------------------------------------- |
| (none)         | `venv/` with `--system-site-packages`; the `osdf` extra (and `mlx` on macOS)          |
| `--gcs`        | adds the `gcs` extra (gcsfs, google-cloud-storage, tqdm) for `gs://` data and uploads |
| `--conda`      | installs into the active named conda environment instead of a venv                    |
| `-h`, `--help` | the usage                                                                             |

The extras of `python/pyproject.toml`:

| Extra  | Packages                                                                    | For                                       |
| ------ | --------------------------------------------------------------------------- | ----------------------------------------- |
| `osdf` | `pelicanfs>=1.4`, `aiowebdav2<1`                                            | `osdf://` data, the default remote source |
| `gcs`  | `gcsfs`, `google-cloud-storage`, `tqdm`                                     | Google Cloud Storage                      |
| `mlx`  | `mlx>=0.16` (macOS only)                                                    | the MLX port                              |
| `test` | `pytest>=7`                                                                 | the test suite                            |
| `docs` | mkdocs, mkdocs-material, pymdown-extensions, mkdocs-glightbox, mkdocstrings | this site                                 |

By hand, in an environment that already has torch and a pyglacier with `evolution_layout`:

```bash
pip install -e "python[osdf,train]"                # glacierfno + neuralop_mlx
pip install -e external/neuraloperator-4d-2.0.0    # the PyTorch FNO fork
```

## 3. Verify

**GB10 / Linux:**

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -c "import glacierfno.data, glacierfno.remote, neuralop, torch; print(torch.cuda.is_available())"
```

On the GB10 the first prints `2.11.0+cu130 13.0 True`; the last word must be `True` for training on the GPU. The second checks that the reader, the remote access and the fork import.

**Mac:**

```bash
python -c "import neuralop_mlx; import neuralop; import mlx.core; import torch; print('OK')"
python -c "import glacierfno.data, glacierfno.remote; print('glacierfno OK')"
```

Which `pyglacier` you got, and that it has the format module:

```bash
python -c "import pyglacier, pyglacier.evolution_layout; print(pyglacier.__file__)"
```

The test suite runs from the repository root (`pip install -e "python[test]"` adds pytest if the environment has none):

```bash
python -m pytest -q
```

On the GB10: 451 passed, 45 skipped (the MLX tests, without mlx), 1 expected failure (the four-momentum conservation of the `fast_data` deposit in the Bjorken-flow frame, an open problem). Some tests use the GLACIER test production downloaded to `~/prod/glacierfno_test/AuAu_0_10_hydro` and skip without it. On a Mac, the MLX tests are listed file by file in [`docs/README_mlx.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_mlx.md).

## Other install scripts

| Script                                                                                              | What it does                                                                                                                                                                                                                                                 |
| --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `tools/install/install_full.sh --venv` or `--conda`, with `[--name NAME] [--torch VERSION] [--gcs]` | a fully isolated environment, a venv (default name `venv_fno4d`) or a new conda environment (default `fno4d`), with nothing inherited; `--torch` pins the torch version                                                                                      |
| `tools/install/check_install.sh [--gcs] [--conda]`                                                  | dry run of `install.sh`: probes every step, installs nothing                                                                                                                                                                                                 |
| `tools/install/check_install_full.sh` (the flags of `install_full.sh`)                              | dry run of `install_full.sh`; the exit code is the number of failures                                                                                                                                                                                        |
| `tools/install_kernel.sh`                                                                           | registers the active environment as a Jupyter kernel (`KERNEL_NAME=...` to name it)                                                                                                                                                                          |
| `tools/install_marimo.sh`                                                                           | installs marimo into the active environment, for the viewer `notebooks/eval_viewer.py` ([Looking at predictions](https://glacier-hic.github.io/glacier-ml-fno/train/viewer/index.md)); not part of the base install (also `pip install -e "python[viewer]"`) |
| `tools/setup_nbstripout.sh`                                                                         | the nbstripout git filter on its own                                                                                                                                                                                                                         |

## This site

```bash
pip install -e "python[docs]"          # once, in the venv
mkdocs serve -a 0.0.0.0:8010           # from the repository root
mkdocs build --strict                  # into _site/
```

## Next steps

- [Quick start](https://glacier-hic.github.io/glacier-ml-fno/start/quickstart/index.md): train and evaluate on the test production.
- [The data](https://glacier-hic.github.io/glacier-ml-fno/start/data/index.md): what the training files hold.
