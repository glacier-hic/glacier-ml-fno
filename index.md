# GLACIER FNO

**Fourier neural operators that learn the 3+1D hydrodynamic evolution of heavy-ion collisions, trained on GLACIER's productions.**

3+1D is work in progress

The 3+1D models on this site are in development: none is validated or published, and the results here are tests, not physics. The published work is the 2+1D, boost-invariant FNO surrogate of MUSIC hydro by [D. Stewart and J. Putschke, Phys. Rev. C 113, 014904 (2026)](https://doi.org/10.1103/jsh8-6tm7) ([arXiv:2507.23598](https://arxiv.org/abs/2507.23598)); its trained models are on [Zenodo](https://doi.org/10.5281/zenodo.16647726) and run in GLACIER through `PyFNOHydro`.

glacier-ml-fno trains surrogates of the viscous hydrodynamics in a heavy-ion event: given the initial state at `$\tau_0$`, a 4D Fourier neural operator (FNO) predicts the energy density and the flow velocity on the whole `$(x, y, \eta_s, \tau)$` grid of the evolution, in one forward pass. The training data are the hydro evolutions that [GLACIER](https://glacier-hic.github.io/glacier/)'s productions write (MUSIC 3+1D, Au+Au and Pb+Pb, with and without jets); trained models run back inside X-SCAPE through glacier-contrib.

The repository extends the 4D FNO of a minimal fork of [neuraloperator](https://github.com/neuraloperator/neuraloperator) with the structure of the problem: τ and η coordinates as input channels, causality in τ, a trunk that knows the Bjorken-like expansion, and normalizations that take out the orders of magnitude the energy density falls over. It reads the production files lazily, from disk or from the OSDF, so a unified-memory GPU holds the model and not copies of the data.

*One Au+Au 0–10 % event at 200 GeV from the GLACIER test production: the energy density at `$\eta_s = 0$` at four times, and at `$x = y = 0$` along `$\eta_s$` and `$\tau$` (log scale). The fluctuating initial state smooths and expands while `$e$` falls from about 55 to 0.3 GeV/fm³: the range the [normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/index.md) has to tame. Read with `glacierfno.data.evolution_array.EvolutionArray` from `AuAu_0_10_glacierfno_test_0001.h5`.*

- **Models**

  ______________________________________________________________________

  The 4D FNO and what the fork changes, the τ/η embedding, the causal FNO and the LOGLO trunk: why each was added, how it is built and when to use it.

  [Models](https://glacier-hic.github.io/glacier-ml-fno/models/index.md)

- **Normalization**

  ______________________________________________________________________

  The energy density spans orders of magnitude and falls roughly like `$\tau^{-4/3}$`. The etau75 family divides that out, analytically or from the training data.

  [Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/index.md)

- **Data from the productions**

  ______________________________________________________________________

  GLACIER's HDF5 evolutions, read slice by slice into one shared-memory buffer per batch; local, streamed or cached from the OSDF.

  [Data pipeline](https://glacier-hic.github.io/glacier-ml-fno/data/index.md)

- **Train and evaluate**

  ______________________________________________________________________

  `workflow_torch`: train, resume and evaluate from one YAML config, with fingerprints that keep trained events out of the test.

  [Train and evaluate](https://glacier-hic.github.io/glacier-ml-fno/train/index.md)

- **MLX and C++**

  ______________________________________________________________________

  An MLX port of the models for Apple silicon, a training test on Metal, and an experimental C++ inference library.

  [MLX and C++](https://glacier-hic.github.io/glacier-ml-fno/mlx/index.md)

- **Part of GLACIER**

  ______________________________________________________________________

  GLACIER writes the files, `pyglacier.evolution_layout` describes them, glacier-ml-fno trains on them, glacier-contrib runs the models in X-SCAPE.

  [How it fits](https://glacier-hic.github.io/glacier-ml-fno/about/glacier/index.md)

## Quick start

**Linux + NVIDIA GPU: the container:**

The image has PyTorch with CUDA, `glacierfno`, the OSDF tools and GLACIER itself (a trained model runs as a job's hydro); nothing to install. `:cu126` for V100 … H100 and GH200, `:cu130` also for Blackwell and the GB10 (amd64 and arm64):

```bash
mkdir -p ~/fno-runs/test01 && cd ~/fno-runs/test01
docker run --rm -it --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$PWD:/work" ghcr.io/glacier-hic/glacier-ml-fno:cu130
# inside the container, in /work:
glacier-fno-init       # config.yaml, config_resume.yaml, config_eval.yaml
glacier-fno-check      # build, GPU, shared memory, the OSDF
fno-train              # 10 test events from the OSDF, one epoch on the GPU
fno-evaluate           # metrics and figures on held-out events
```

Apptainer on a cluster, SLURM and the OSDF from inside: [Container](https://glacier-hic.github.io/glacier-ml-fno/start/container/index.md).

**From a clone (conda):**

To change the code, or on a Mac. On Linux, in GLACIER's `js_fno` conda environment:

```bash
git clone https://github.com/glacier-hic/glacier-ml-fno.git
cd glacier-ml-fno
conda activate js_fno
bash tools/install/install.sh            # venv/ on top of the env
source venv/bin/activate

cd workflow_torch
python train.py    --config config.yaml       # 10 test events from the OSDF, one epoch on the GPU
python evaluate.py --config config_eval.yaml  # metrics and figures on held-out events
```

The Mac and the install options: [Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md). A macOS wheel, as GLACIER has one, is being prepared.

The default configuration downloads two files of the test production (10 events of 64×64×32×112) from the OSDF into `data/cache/` and trains a plain FNO for one epoch, about a minute on an NVIDIA GB10. [Get started](https://glacier-hic.github.io/glacier-ml-fno/start/index.md) compares the two routes and says what the outputs are.

## The repository

| Directory                          | What is in it                                                              |
| ---------------------------------- | -------------------------------------------------------------------------- |
| `python/glacierfno`                | the package: data pipeline, normalization, losses, evaluation, remote data |
| `python/neuralop_mlx`              | the MLX port of the models                                                 |
| `external/neuraloperator-4d-2.0.0` | the PyTorch FNO: a minimal fork of neuraloperator (MIT)                    |
| `cpp/neuralop_mlx_cpp`             | C++/Metal inference (experimental)                                         |
| `workflow_torch`, `workflow_mlx`   | the training, resume and evaluation scripts and their configs              |
| `tools/`                           | install scripts, `bench_reader.py`                                         |

glacier-ml-fno is the former FNO4d; its last state is the tag `fno4d-final` ([history](https://glacier-hic.github.io/glacier-ml-fno/reference/history/index.md)). It is distributed under the GPL-3.0-or-later; the vendored neuraloperator fork keeps its MIT license ([credits](https://glacier-hic.github.io/glacier-ml-fno/about/credits/index.md)).
