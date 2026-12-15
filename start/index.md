# Get started

Three steps take you from a clone to a trained model and its evaluation: install the packages into a Python environment that has PyTorch, train with the default config on GLACIER's public test production, and score the checkpoint on the held-out events. The default config downloads its data from the OSDF by itself, with no login, so the only thing to prepare is the environment.

```mermaid
flowchart LR
  A["clone<br/>glacier-ml-fno"] --> B["tools/install/install.sh<br/>venv/ on a conda env"]
  B --> C["train.py --config config.yaml<br/>(fetches the test production)"]
  C --> D["evaluate.py --config config_eval.yaml<br/>metrics_eval.json, figures"]
```

| You need                                                                                              | For                                                             |
| ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| a conda environment with Python and PyTorch: GLACIER's `js_fno` on Linux, an MLX environment on a Mac | the base `install.sh` builds on                                 |
| an NVIDIA GPU with CUDA                                                                               | training at full size; without CUDA, `train.py` runs on the CPU |
| about 1.2 GB of disk for the test production and about 7 GB for one run's checkpoints                 | the default run                                                 |
| network access to the OSDF                                                                            | the default data source; a local directory works too            |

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
