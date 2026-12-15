# Container: clusters and cloud GPUs

`ghcr.io/glacier-hic/glacier-ml-fno` trains glacier-ml-fno's models on a cluster or a cloud GPU
instance with no setup beyond pulling the image: PyTorch with CUDA, `glacierfno` and the
neuraloperator fork at a fixed commit, pyglacier's Python parts, the OSDF tools (pelicanfs,
the `pelican` CLI and `glacier-osdf`) and Google Cloud Storage for Python. It is built by the
manual workflow [`docker-train.yml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/.github/workflows/docker-train.yml) from
[`Dockerfile.train`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/packaging/container/Dockerfile.train).

| tag | GPUs | host driver |
|---|---|---|
| `cu126` | V100, A100, A10, L40S, H100, GH200 (sm_70–sm_90) | R560 or later |
| `cu130` | the same and Blackwell: B200, GB200, RTX 50xx, the GB10 | R580 or later |

Both are multi-arch (amd64 and arm64: x86 nodes, GH200, the GB10). PyTorch's arm64 wheels
are built for fewer GPUs: `cu126` for sm_80 and sm_90 (A100, GH200), `cu130` for sm_80 to sm_120. `cu126` and `cu130` move to
the latest build; `cu126-<YYYYMMDD>-<commit>` stays, and `cu126-glacier-v0.1.0` is a release.
Pin a dated or release tag for a campaign, so every job runs the same code.
`glacier-fno-check` says if the GPU needs the other variant.

The 3+1D models are work in progress, not validated or published. On your own machine, the
conda install ([Install](install.md)) is the alternative; data in and out of the OSDF from
Python and the configs: [Remote data](../data/remote.md).

## In the image

| path or command | what |
|---|---|
| `/opt/glacier-ml-fno` | the repository at the build's commit, installed editable; `BUILD_INFO.txt` names the commits |
| `/opt/venv` | Python 3.12 with torch, on the `PATH` |
| `/work` | the working directory: mount yours here |
| `glacier-fno-init [DIR]` | copy `config.yaml`, `config_resume.yaml`, `config_eval.yaml` into DIR (the data cache set to `./data/cache`) |
| `glacier-fno-check` | the build, the GPU, `/dev/shm`, a read from the public OSDF namespace |
| `fno-train`, `fno-resume`, `fno-evaluate` | `workflow_torch/train.py`, `resume.py`, `evaluate.py`, run in the current directory |
| `glacier-osdf` | glacier's `js_osdf.py`: `login`, `ls`, `download`, `upload`, `du`, `rm` on the OSDF |
| `pelican` | the Pelican CLI: `pelican object get/put`, the last resort |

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

- **`--ipc=host`** (or `--shm-size=16g`): DataLoader workers hand batches over through
  `/dev/shm`, and Docker's default of 64 MB stops a run. `glacier-fno-check` warns.
- **`--user`** keeps the files in `/work` yours. HOME then is `/work`, so the OSDF login, pip's
  and torch's caches land there (`.config/`, `.cache/`); keep them out of anything you upload.
- **Long runs:** in `tmux`, or detached:
  `docker run -d --name run01 ... ghcr.io/glacier-hic/glacier-ml-fno:cu126 fno-train`, then
  `docker logs -f run01`.
- **Several GPUs:** `train.py` trains on one GPU. Run one container per GPU, each in its own
  directory: `--gpus device=0`, `--gpus device=1`, ...

## Apptainer: a cluster

```bash
apptainer pull glacier_ml_fno_cu126.sif docker://ghcr.io/glacier-hic/glacier-ml-fno:cu126
cd /scratch/$USER/run01
apptainer exec --nv --bind "$PWD:/work" --pwd /work glacier_ml_fno_cu126.sif glacier-fno-init
apptainer exec --nv --bind "$PWD:/work" --pwd /work glacier_ml_fno_cu126.sif glacier-fno-check
apptainer exec --nv --bind "$PWD:/work" --pwd /work glacier_ml_fno_cu126.sif fno-train
```

Apptainer keeps your home directory (the OSDF login stays in `~/.config/js_osdf`) and has no
`/dev/shm` limit. A SLURM job:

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

**The workflow does it.** With `data_source: osdf` the configs download their files into
`cache_dir` (`./data/cache`) once; `output_prefix: osdf:///<namespace>/<folder>` uploads
`odir` and `model_dir` at the end of a run, through `glacier-osdf` (a login is needed to write).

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

`glacier-osdf` checks every file it moves (CRC32C manifest), skips files already there, and
retries; `glacier-osdf --help` and `/opt/glacier-osdf/README.md` have all options. On a cluster
where the browser login is awkward, a bearer token works instead: `--token-file FILE` or
`JS_OSDF_TOKEN_FILE=FILE`.

**The Pelican CLI,** if `glacier-osdf` fails:

```bash
pelican object get osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro/AuAu_0_10_glacierfno_test_0001.h5 data/
pelican object put out/metrics.json osdf:///fno4hic/runs/run01/out/metrics.json    # needs a token
```

**Google Cloud Storage:** `data_source: gcs` and `output_prefix: gs://...` with `gcs_key_file`
pointing to a service-account key in the mounted directory.

## Your own code

The repository in the image is installed editable, so a clone mounted over it runs instead,
with the image's environment:

```bash
docker run --rm -it --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v ~/glacier-ml-fno:/opt/glacier-ml-fno -v "$PWD:/work" ghcr.io/glacier-hic/glacier-ml-fno:cu126
apptainer exec --nv --bind ~/glacier-ml-fno:/opt/glacier-ml-fno,"$PWD:/work" --pwd /work IMAGE.sif fno-train
```

A clone needs no install; it must keep the repository's layout (`python/`, `external/`,
`workflow_torch/`). If its dependencies changed, build a new image.

## Build

```bash
gh workflow run docker-train.yml                                   # cu126 + cu130, amd64 + arm64
gh workflow run docker-train.yml -f fno_ref=glacier-v0.1.0         # a release: + cu126-glacier-v0.1.0
gh workflow run docker-train.yml -f variants=cu130 -f platforms=arm64 -f push=false   # a test
```

Locally, from this folder (the code is cloned at `FNO_REF`):

```bash
docker build -t glacier-ml-fno:cu126 -f Dockerfile.train .
docker build -t glacier-ml-fno:cu130 -f Dockerfile.train \
    --build-arg CUDA_VERSION=13.0.2 --build-arg TORCH_CUDA=cu130 --build-arg FNO_REF=my-branch .
```

Build arguments: `TORCH_VERSION` (2.11.0), `TORCH_CUDA` (cu126), `CUDA_VERSION` (of the
`nvidia/cuda` base: 12.6.3), `FNO_REPO`, `FNO_REF` (main), `PELICAN_VERSION`. pyglacier and
`glacier-osdf` come from the glacier commit `tools/install/install.sh` pins (`PYGLACIER_PIN`).
