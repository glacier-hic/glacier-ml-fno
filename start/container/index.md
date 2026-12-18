# Container: clusters and cloud GPUs

`ghcr.io/glacier-hic/glacier-ml-fno` is one image to train glacier-ml-fno's models and to run them in GLACIER, on a cluster or a cloud GPU instance, with no setup beyond pulling it. From 0.4.0 on it is GLACIER's production image ([`glacier-prod`](https://glacier-hic.github.io/glacier/install/container/)) with three additions: PyTorch with CUDA, and `glacierfno` and the neuraloperator fork at a fixed commit.

GLACIER's production image provides:

- X-SCAPE with MUSIC4GPU, iSS, 3dMCGlauber, MATTER + LBT and the LBT tables;
- pyglacier with its compiled core;
- glacier-contrib with PyFnoHydro3d, the FNO as a job's hydro;
- the analysis packages and Jupyter;
- the OSDF tools: pelicanfs, the `pelican` CLI and `glacier-osdf`.

The same container trains a model, runs it as the hydro of a GLACIER job (jets included) and runs GLACIER's own productions. It is built by the manual workflow [`docker-train.yml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/.github/workflows/docker-train.yml) from [`Dockerfile.train`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/packaging/container/Dockerfile.train), on a fixed `glacier-prod` tag that `BUILD_INFO.txt` names.

| tag     | GPUs                                                    | host driver   |
| ------- | ------------------------------------------------------- | ------------- |
| `cu126` | V100, A100, A10, L40S, H100, GH200 (sm_70–sm_90)        | R560 or later |
| `cu130` | the same and Blackwell: B200, GB200, RTX 50xx, the GB10 | R580 or later |

Both are multi-arch (amd64 and arm64: x86 nodes, GH200, the GB10). The image is about 10 GB, 4–5 GB more than `glacier-prod`, for PyTorch and its CUDA libraries. PyTorch's arm64 wheels are built for fewer GPUs: `cu126` for sm_80 and sm_90 (A100, GH200), `cu130` for sm_80 to sm_120. `cu126` and `cu130` move to the latest build; `cu126-<YYYYMMDD>-<commit>` stays, and `cu126-v<X.Y.Z>` is a release (the git tag `glacier-v<X.Y.Z>` without its prefix; up to 0.4.0 the image tag kept it: `cu126-glacier-v0.4.0`). Up to 0.2.0 the image was for training only, and the 0.2.0 tags still are; there is no 0.3.0 (no X-SCAPE, pyglacier without its compiled core). Pin a dated or release tag for a campaign, so every job runs the same code. `glacier-fno-check` says if the GPU needs the other variant.

The 3+1D models are work in progress, not validated or published. On your own machine, the conda install ([Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md)) is the alternative; data in and out of the OSDF from Python and the configs: [Remote data](https://glacier-hic.github.io/glacier-ml-fno/data/remote/index.md).

## In the image

| path or command                                                 | what                                                                                                                                                                                  |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/opt/glacier-ml-fno`                                           | the repository at the build's commit, installed editable; `BUILD_INFO.txt` names the commits, the `glacier-prod` base and its GLACIER and glacier-contrib commits                     |
| `/opt/glacier`, `/opt/X-SCAPE`                                  | GLACIER at the base's commit and its X-SCAPE build (`BUILD_INFO.txt` there lists every component)                                                                                     |
| `/opt/miniforge3/envs/xscape`                                   | Python 3.12 with pyglacier (compiled core), PyTorch and glacierfno, on the `PATH`                                                                                                     |
| `/work`                                                         | the working directory: mount yours here                                                                                                                                               |
| `glacier-fno-init [DIR]`                                        | copy `config.yaml`, `config_resume.yaml`, `config_eval.yaml` into DIR (the data cache set to `./data/cache`)                                                                          |
| `glacier-fno-check`                                             | the build, GLACIER (the compiled core, PyFnoHydro3d), the GPU, `/dev/shm`, a read from the public OSDF namespace                                                                      |
| `glacier-fno-live`                                              | a GLACIER job with a trained run as the hydro (glacier-contrib's `run_fno_live.py`); `--jets` adds MATTER + LBT ([below](#running-a-model-in-glacier))                                |
| `glacier-hadronize`, `glacier-examples`, `glacier-jupyter`, ... | GLACIER's commands, as in `glacier-prod`                                                                                                                                              |
| `fno-train`, `fno-resume`, `fno-evaluate`                       | `workflow_torch/train.py`, `resume.py`, `evaluate.py`, run in the current directory                                                                                                   |
| `glacier-osdf`                                                  | glacier's `js_osdf.py`: `login`, `ls`, `download`, `upload`, `du`, `rm` on the OSDF; also as `js_osdf` and `js_osdf.py`, so GLACIER's instructions work as written (without the `./`) |
| `pelican`                                                       | the Pelican CLI: `pelican object get/put`, the last resort                                                                                                                            |

## How it works

The image holds everything a run needs except your data and your results: the code at one commit, Python with PyTorch for one CUDA version, and the tools to move data. You start it with your run directory mounted at `/work`; every command works there, so the configs, the data cache, the checkpoints and the logs stay in your directory after the container exits. Nothing is installed on the host besides Docker (with the NVIDIA container toolkit) or Apptainer.

## Step by step: a first run

The same steps on a Lambda instance, a cluster node (with Apptainer, below) or the GB10.

**1. Choose the image.** `cu126` for V100 … H100 and GH200; `cu130` for Blackwell (B200, GB200, RTX 50xx) and the GB10. On the host:

```bash
IMAGE=ghcr.io/glacier-hic/glacier-ml-fno:cu130     # or :cu126
docker pull "$IMAGE"
```

Before the images are published, or to test a branch, build one instead (about 10 minutes; from a clone of the repository, in `packaging/container`):

```bash
docker build -t glacier-ml-fno:cu130-local -f Dockerfile.train \
    --build-arg GLACIER_IMAGE=ghcr.io/glacier-hic/glacier-prod:cu130-20261217-dd5887c \
    --build-arg TORCH_CUDA=cu130 --build-arg FNO_REF=main .
IMAGE=glacier-ml-fno:cu130-local
```

**2. Make a run directory** and, to reuse an OSDF login the host already has, the folder for it:

```bash
mkdir -p ~/fno-runs/test01/.config && cd ~/fno-runs/test01
mkdir -p ~/.config/js_osdf
```

**3. Start the container** with a shell in it:

```bash
docker run --rm -it --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$PWD:/work" -v "$HOME/.config/js_osdf:/work/.config/js_osdf" "$IMAGE"
```

`--gpus all` gives it the GPUs, `--ipc=host` the shared memory the DataLoader workers need, `--user` keeps the files yours, `-v "$PWD:/work"` mounts the run directory, and the second `-v` shares the OSDF login with the host (leave it out to log in inside the container; the login then stays in this run directory's `.config/`). The prompt is now inside, in `/work`.

**4. Copy the configs** into the run directory:

```bash
glacier-fno-init
```

`config.yaml` (training), `config_resume.yaml` and `config_eval.yaml` appear; their data cache is `./data/cache`. They train on GLACIER's public Au+Au test production, as they are.

**5. Check the machine:**

```bash
glacier-fno-check
```

It prints the build (commits, torch, CUDA), the GPU, `/dev/shm`, and the size of a test file on the OSDF, and ends with `All checks passed.` A `PROBLEM:` line says what to change (the other image, `--ipc=host`, `--gpus all`).

**6. Train one epoch:**

```bash
fno-train
```

The first run downloads the two test files (1.2 GB) into `data/cache/`. Look for `Using device: cuda:0` and a line `[0] time=…, avg_loss=…, lr=…` (about 36 s on the GB10). The checkpoints are in `checkpoints/` (about 7 GB for the default 4D FNO), the log and curves in `out/`.

**7. Evaluate** on the held-out events:

```bash
fno-evaluate
```

It prints the metric tables and writes `out_eval/` (`metrics_eval.json`, figures).

**8. The OSDF by hand.** Reading `/fno4hic` needs no login:

```bash
glacier-osdf ls test/glacierfno/AuAu_0_10_hydro
glacier-osdf download 'test/glacierfno/AuAu_0_10_hydro/*_0001.json' --to osdf-test   # a small file; *.h5 for the data
```

Writing needs a login with write access to `/fno4hic` (with the mount of step 3, the host's login is used if there is one):

```bash
glacier-osdf status                  # logged in? which scopes, until when
glacier-osdf login                   # if not: open the link it prints, in any browser
T=test/container-check/$(date +%Y%m%d-%H%M)
glacier-osdf upload out --prefix "$T" --as logs --dry-run    # what it would do
glacier-osdf upload out --prefix "$T" --as logs              # -> osdf:///fno4hic/$T/logs/
glacier-osdf ls "$T/logs"
glacier-osdf download "$T/logs" --to roundtrip && diff -r out roundtrip/logs && echo "same files"
glacier-osdf rm -r "$T" --dry-run && glacier-osdf rm -r "$T"  # clean up; asks first
```

The Pelican CLI is the fallback if `glacier-osdf` fails:

```bash
pelican object get osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro/AuAu_0_10_glacierfno_test_0001.json osdf-test/
```

**9. Upload from the workflow.** Set `output_prefix` in `config.yaml`, e.g. `output_prefix: osdf:///fno4hic/test/container-check/run01`, and train again: at the end `fno-train` uploads `out/` to `…/run01/logs/` and `checkpoints/` to `…/run01/checkpoints/` (about 7 GB with the default model). Remove the test with `glacier-osdf rm -r test/container-check/run01`.

**10. Leave** with `exit`. Everything is in `~/fno-runs/test01`. For a real run, edit `config.yaml` (your `data_source`, `input_dir`, `input_files`, the model, `n_epochs`), and start it detached so it outlives the shell:

```bash
docker run -d --name test01 --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$PWD:/work" -v "$HOME/.config/js_osdf:/work/.config/js_osdf" "$IMAGE" fno-train
docker logs -f test01
```

## Running a model in GLACIER

`glacier-fno-live` runs a GLACIER job with a trained run as the hydro, glacier-contrib's PyFnoHydro3d:

- 3D MC-Glauber strings, deposited by MUSIC to τ = 0.5 fm/c;
- the FNO's evolution, predicted on the GPU;
- SurfaceFinder and iSS, which give the bulk hadrons;
- with `--jets`, also PythiaGun with MATTER + LBT in the FNO's medium, and Colorless on the final partons, which give the jet hadrons.

What it does, its options and its limits are on GLACIER's [3+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno3d/) page. A run needs three files of its `checkpoints/`; the trained runs are public on the OSDF ([Trained runs on the OSDF](https://glacier-hic.github.io/glacier-ml-fno/data/remote/#trained-runs-on-the-osdf)):

```bash
RUN=MV_s2                                  # the best run of the Au+Au larger check
mkdir -p models/$RUN/checkpoints
for f in config.yaml normalizer.npz best_model_state_dict.pt; do
    pelican object get osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check/$RUN/checkpoints/$f \
        models/$RUN/checkpoints/
done
export OMP_NUM_THREADS=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
glacier-fno-live --run models/$RUN --events 5 --string-gpu --out-dir fno_live
glacier-fno-live --run models/$RUN --jets --pthat 30 40 --events 5 --string-gpu --out-dir fno_jet
```

The first writes `fno_live/…_hadrons.h5` (bulk). The second writes that and `fno_jet/…_hadrons_jet_frag.h5` (jets). An event takes about 6 s on the GB10, and the FNO's GPU peak is about 10 GB.

Work in progress

The models cover Au+Au 0–10 % at 200 GeV only. The freeze-out is ideal, and the medium does not respond to the jet.

## Docker: a cloud instance (Lambda, ...)

The NVIDIA container toolkit must be on the host (Lambda's images have it).

```bash
docker pull ghcr.io/glacier-hic/glacier-ml-fno:cu126      # cu130 on B200 / GB200 / GB10
mkdir -p ~/runs/run01 && cd ~/runs/run01
docker run --rm -it --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$PWD:/work" ghcr.io/glacier-hic/glacier-ml-fno:cu126
# inside:
glacier-fno-init            # the configs, here
glacier-fno-check           # GPU, versions, shared memory, the OSDF
fno-train                   # one epoch on GLACIER's public Au+Au test production
```

- **`--ipc=host`** (or `--shm-size=16g`): DataLoader workers hand batches over through `/dev/shm`, and Docker's default of 64 MB stops a run. `glacier-fno-check` warns.
- **`--user`** keeps the files in `/work` yours. HOME then is `/work`, so the OSDF login, pip's and torch's caches land there (`.config/`, `.cache/`); keep them out of anything you upload.
- **Long runs:** in `tmux`, or detached: `docker run -d --name run01 ... ghcr.io/glacier-hic/glacier-ml-fno:cu126 fno-train`, then `docker logs -f run01`.
- **Several GPUs:** `train.py` trains on one GPU. Run one container per GPU, each in its own directory: `--gpus device=0`, `--gpus device=1`, ...

## Apptainer: a cluster

```bash
apptainer pull glacier_ml_fno_cu126.sif docker://ghcr.io/glacier-hic/glacier-ml-fno:cu126
cd /scratch/$USER/run01
apptainer exec --nv --bind "$PWD:/work" --pwd /work glacier_ml_fno_cu126.sif glacier-fno-init
apptainer exec --nv --bind "$PWD:/work" --pwd /work glacier_ml_fno_cu126.sif glacier-fno-check
apptainer exec --nv --bind "$PWD:/work" --pwd /work glacier_ml_fno_cu126.sif fno-train
```

Apptainer keeps your home directory (the OSDF login stays in `~/.config/js_osdf`) and has no `/dev/shm` limit. A SLURM job:

```bash
#!/bin/bash
#SBATCH --job-name=fno-run01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
cd /scratch/$USER/run01
apptainer exec --nv --bind "$PWD:/work" --pwd /work \
    $HOME/containers/glacier_ml_fno_cu126.sif fno-train --config config.yaml
```

`loader.num_workers` in `config.yaml` should not exceed `--cpus-per-task`.

## Data in and out: the OSDF

**The workflow does it.** With `data_source: osdf` the configs download their files into `cache_dir` (`./data/cache`) once; `output_prefix: osdf:///<namespace>/<folder>` uploads `odir` and `model_dir` at the end of a run, through `glacier-osdf` (a login is needed to write).

**By hand,** as a backup or for files the workflow does not handle:

```bash
glacier-osdf ls test/glacierfno/AuAu_0_10_hydro                       # /fno4hic is public
glacier-osdf download test/glacierfno/AuAu_0_10_hydro --to data       # -> data/AuAu_0_10_hydro/
glacier-osdf login                     # once, to write: open the link it prints, in any browser
# the layout output_prefix uses: odir -> logs/, model_dir -> checkpoints/
glacier-osdf upload out --prefix runs/run01 --as logs --dry-run       # what it would do
glacier-osdf upload out --prefix runs/run01 --as logs                 # -> osdf:///fno4hic/runs/run01/logs/
glacier-osdf upload checkpoints --prefix runs/run01                   # -> .../runs/run01/checkpoints/
glacier-osdf download runs/run01/checkpoints --to restore             # a run back, e.g. to resume
glacier-osdf status                                                   # who is logged in, for how long
```

`glacier-osdf` checks every file it moves (CRC32C manifest), skips files already there, and retries; `glacier-osdf --help` and `/opt/glacier/tools/remote_transfer/README.md` have all options. On a cluster where the browser login is awkward, a bearer token works instead: `--token-file FILE` or `JS_OSDF_TOKEN_FILE=FILE`.

**The Pelican CLI,** if `glacier-osdf` fails:

```bash
pelican object get osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro/AuAu_0_10_glacierfno_test_0001.h5 data/
pelican object put out/metrics.json osdf:///fno4hic/runs/run01/out/metrics.json    # needs a token
```

**Google Cloud Storage:** `data_source: gcs` and `output_prefix: gs://...` with `gcs_key_file` pointing to a service-account key in the mounted directory.

## Developing with the image

The image can run code you are changing, not only the code it was built with. The repository in it is installed editable, so a clone mounted over `/opt/glacier-ml-fno` runs instead, with the image's environment: every command (`fno-train`, `pytest`, your own scripts) uses your working copy, and an edit on the host counts at the next run, without a rebuild.

For real development, use a conda environment

The image is made for running. For day-to-day development, install from a clone into a conda environment ([Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md)): the same code and the same PyTorch, plus compilers, MLX on a Mac, Jupyter and an environment you can change. Use the mount below to try a branch or a fix on a machine that has only Docker or Apptainer (a cloud instance, a cluster), and a published image tag for the long runs, so their code is fixed and named in `BUILD_INFO.txt`.

```bash
cd ~/fno-runs/dev01                       # the run directory, mounted at /work as before
docker run --rm -it --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v ~/glacier-ml-fno:/opt/glacier-ml-fno -v "$PWD:/work" ghcr.io/glacier-hic/glacier-ml-fno:cu126
# inside:
cd /opt/glacier-ml-fno && python -m pytest -q     # the tests, against your clone
cd /work && fno-train                             # a run with your code
```

With Apptainer: `apptainer exec --nv --bind ~/glacier-ml-fno:/opt/glacier-ml-fno,"$PWD:/work" --pwd /work IMAGE.sif fno-train`.

| Works inside                                            | Needs the conda environment or a new image                                                                                       |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| edited Python code, configs, new scripts                | a new dependency or a changed `pyproject.toml` (the image's Python is read-only for your user; what you install is gone at exit) |
| `pytest`, `git status` / `git diff`, `nano`, `less`     | compiling (the C++ library, packages with C extensions): no compilers in the image                                               |
| the GPU, the OSDF tools, Jupyter (`glacier-jupyter`)    | MLX                                                                                                                              |
| VS Code's Dev Containers, "Attach to Running Container" | `git commit`: HOME is `/work` inside, so your git identity and credentials are on the host; commit there                         |

The mounted clone must keep the repository's layout (`python/`, `external/`, `workflow_torch/`), and needs no install of its own.

## Build

```bash
gh workflow run docker-train.yml                                   # cu126 + cu130, amd64 + arm64
gh workflow run docker-train.yml -f fno_ref=glacier-v0.5.0         # a release: + cu126-v0.5.0
gh workflow run docker-train.yml -f glacier_tag=v1.3.0             # on another glacier-prod build
gh workflow run docker-train.yml -f variants=cu130 -f platforms=arm64 -f push=false   # a test
```

Locally, from this folder (the code is cloned at `FNO_REF`):

```bash
docker build -t glacier-ml-fno:cu126 -f Dockerfile.train .
docker build -t glacier-ml-fno:cu130 -f Dockerfile.train \
    --build-arg GLACIER_IMAGE=ghcr.io/glacier-hic/glacier-prod:cu130-20261217-dd5887c \
    --build-arg TORCH_CUDA=cu130 --build-arg FNO_REF=my-branch .
```

Build arguments:

- `GLACIER_IMAGE`: the `glacier-prod` base, a fixed tag of the same CUDA variant; default `cu126-20261217-dd5887c`, GLACIER `main` with glacier-contrib's PyFnoHydro3d;
- `TORCH_VERSION` (2.11.0) and `TORCH_CUDA` (cu126);
- `FNO_REPO` and `FNO_REF` (main).

pyglacier, the X-SCAPE build, glacier-contrib, `glacier-osdf` and the Pelican CLI come from the base. The base's numpy, h5py, hdf5plugin, PyYAML and pelicanfs are kept: pyglacier's core is compiled against that numpy.
