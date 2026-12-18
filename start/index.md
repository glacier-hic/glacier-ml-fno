# Get started

There are two ways to run glacier-ml-fno. On **Linux with an NVIDIA GPU** (a workstation, a cluster, a cloud instance, the GB10) the glacier-ml-fno image has everything installed, GLACIER included: pull it, copy the configs, train, and run a model in a GLACIER job. **From a clone**, `tools/install/install.sh` installs the packages into a conda environment: the way to change the code, and the way on a Mac. Either way the default config trains on GLACIER's public test production, which it downloads from the OSDF by itself, with no login, and `evaluate.py` scores the checkpoint on the held-out events.

```mermaid
flowchart LR
  A1["Linux + NVIDIA GPU<br/>docker pull / apptainer pull<br/>ghcr.io/glacier-hic/glacier-ml-fno"] --> I["glacier-fno-init<br/>(the configs)"]
  I --> C1["fno-train<br/>(fetches the test production)"]
  C1 --> D1["fno-evaluate<br/>metrics_eval.json, figures"]
  A2["any machine: clone<br/>glacier-ml-fno"] --> B2["tools/install/install.sh<br/>venv/ on a conda env"]
  B2 --> C2["train.py --config config.yaml"]
  C2 --> D2["evaluate.py --config config_eval.yaml"]
```

| Your machine and aim                                                                    | Route                                                                                                                                                                                                                                                                                     |
| --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Linux with an NVIDIA GPU, to train, evaluate and run a model in GLACIER                 | the image, `:cu126` (V100 … H100, GH200) or `:cu130` (also Blackwell and the GB10), with Docker or Apptainer: [Container](https://glacier-hic.github.io/glacier-ml-fno/start/container/index.md)                                                                                          |
| Linux with an NVIDIA GPU, to change the code                                            | a clone with `install.sh` on GLACIER's `js_fno`, or a clone mounted into the image ([Developing with the image](https://glacier-hic.github.io/glacier-ml-fno/start/container/#developing-with-the-image)): [Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md) |
| Mac (Apple Silicon), PyTorch on the CPU and MLX on the GPU                              | a clone with `install.sh` on an MLX conda environment: [Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md)                                                                                                                                                     |
| Mac (Apple Silicon), to run a trained model (the 3+1D FNO hydro in GLACIER), no PyTorch | GLACIER's Mac wheel (1.3.0 on) installs glacierfno with MLX: `glacier-fetch-data fno MV_s2`, then glacier-contrib's `run_fno_live.py` ([Inference on Apple silicon](https://glacier-hic.github.io/glacier-ml-fno/mlx/inference/index.md))                                                 |

| You need                                                                                                                             | For                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- |
| the image: Docker with the NVIDIA container toolkit, or Apptainer; an NVIDIA driver R560 or later (`cu126`), R580 or later (`cu130`) | the container route                                             |
| from a clone: a conda environment with Python and PyTorch, GLACIER's `js_fno` on Linux or an MLX environment on a Mac                | what `install.sh` builds on                                     |
| an NVIDIA GPU with CUDA                                                                                                              | training at full size; without CUDA, `train.py` runs on the CPU |
| about 1.2 GB of disk for the test production and about 7 GB for one run's checkpoints                                                | the default run                                                 |
| network access to the OSDF                                                                                                           | the default data source; a local directory works too            |

- **Container**

  ______________________________________________________________________

  Linux with an NVIDIA GPU: the image (training and GLACIER) with Docker or Apptainer, a first run step by step, a model in a GLACIER job, SLURM, the OSDF from inside.

  [Container](https://glacier-hic.github.io/glacier-ml-fno/start/container/index.md)

- **Install**

  ______________________________________________________________________

  `tools/install/install.sh` on GLACIER's `js_fno` environment (Linux, GB10) or an MLX environment (Mac), its options, the dry-run checks, and how to verify CUDA.

  [Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md)

- **Quick start**

  ______________________________________________________________________

  Train the default model on the test production, evaluate it, and read what the run wrote.

  [Quick start](https://glacier-hic.github.io/glacier-ml-fno/start/quickstart/index.md)

- **The data**

  ______________________________________________________________________

  What a training file holds: the evolution array, its grid and freeze-out vectors, hydro-only and pair files.

  [The data](https://glacier-hic.github.io/glacier-ml-fno/start/data/index.md)
