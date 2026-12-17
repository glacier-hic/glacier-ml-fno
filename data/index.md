# Data pipeline

One path reads the training data for every model, both backends (PyTorch and MLX) and every place the files can be: local disk, the OSDF or Google Cloud Storage. It finds or fetches the files, opens them as one lazy array, reads each batch with one HDF5 selection per sample into one buffer, and normalizes and windows the whole batch at once inside the DataLoader workers. This section describes the pieces; the implementation is [`python/glacierfno/data/`](https://github.com/glacier-hic/glacier-ml-fno/tree/main/python/glacierfno/data) and [`python/glacierfno/remote.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/remote.py).

It runs in two halves. First the files become one lazy array, opened once per run:

```mermaid
flowchart LR
  F[("HDF5 files<br/>local · osdf:// · gs://")] --> R["resolve_inputs<br/>download or stream"]
  R --> S["build_source<br/>EvolutionArray"]
  S -.->|"downsample:"| V["DownsampledArrayView"]
```

Then the array is sliced and split, and every batch is read, normalized and windowed in the workers:

```mermaid
flowchart LR
  A["EvolutionArray<br/>(or its downsampled view)"] --> D["FluidDataset<br/>slices, split"]
  D --> C["collate<br/>normalize · window · tensor"]
  C --> L["DataLoader<br/>workers · prefetch"]
  L --> T["train.py · evaluate.py"]
```

| Step               | Code                                              | What it does                                                                                                              |
| ------------------ | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| find the files     | `glacierfno.remote.resolve_inputs`                | local paths as they are; remote files copied once into `cache_dir` (`remote_mode: download`) or opened as URIs (`stream`) |
| open them          | `glacierfno.data.build_source` → `EvolutionArray` | one lazy array over all files, `(rows, 4, nx, ny, neta, ntau)`; picks `arr`, `arr_bg` or both legs                        |
| coarsen (optional) | `DownsampledArrayView`                            | the `downsample:` block, applied on read; the grid for the normalizer follows                                             |
| slice and split    | `FluidDataset`                                    | the `xyslice`, `etaslice`, `tauslice` crops; train and validation as index ranges, no copies                              |
| prepare a batch    | `make_collate`                                    | one vectorized normalization per batch, the window (x, y), conversion to tensors                                          |
| load               | `build_dataloaders`                               | the torch DataLoaders for both backends: workers, prefetch, `pin_memory`, the locality sampler                            |

## In Python

The training scripts build all of this from their YAML config. The same in Python, on the test production (run from the repository root, so the files are found in `data/cache/`):

```python
from glacierfno.remote import resolve_inputs
from glacierfno.data import build_source, build_dataloaders

paths = resolve_inputs(
    ["AuAu_0_10_glacierfno_test_0001.h5", "AuAu_0_10_glacierfno_test_0002.h5"],
    data_source="osdf", input_dir="osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro",
    cache_dir="data/cache")                       # downloads once, then 'cached'
source, grid = build_source(paths)               # EvolutionArray, lazy
print(source)   # EvolutionArray(files=2, shape=(10, 4, 64, 64, 32, 112), dtype=float32)

train_loader, test_loaders, normalizer = build_dataloaders(
    source, n_total=len(source), train_ratio=0.8,
    xyslice=slice(None), etaslice=slice(None), tauslice=slice(None),
    norm_cfg={"name": "etau75_3d"}, grid_params=grid,
    backend="torch", batch_size=2, test_batch_sizes=[2], num_workers=2)

batch = next(iter(train_loader))
print(batch["x"].shape, batch["y"].shape)   # torch.Size([2, 4, 64, 64, 32, 111]) twice
```

`build_dataloaders` prints what a batch costs before it starts: `[loader] one batch of 2: 0.44 GiB; up to ~2.6 GiB of batches in host memory (2 workers x prefetch 2 + 2); pin_memory=False`. With `backend="mlx"` the collate returns float32 numpy arrays, which the MLX `Trainer` converts; the workers and the prefetch are the same.

## What it costs

Measured on the GB10 with `tools/bench_reader.py`: 40 events of GLACIER's Au+Au 0–10 % hydro test production (64 × 64 × 32 × 112), batch 8 (1.73 GiB), 2 workers, prefetch 1, `etau75_eta_3d` fitted on 32 events:

|                              | Peak per worker | Main process | Batches/s |
| ---------------------------- | --------------- | ------------ | --------- |
| FNO4d (`fno4d-final`)        | 7.36 GiB        | 14.5 GiB     | 0.02      |
| glacierfno, `EvolutionArray` | 2.37 GiB        | 4.2 GiB      | 0.39      |

The device held 3.47 GiB in both. `python tools/bench_reader.py FILES` measures your own setup (`--old-tree` runs the same measurement against an FNO4d checkout). How the reader gets there: [The reader](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md). Memory on the GB10's unified memory in general: [Memory on unified-memory GPUs](https://glacier-hic.github.io/glacier-ml-fno/train/memory/index.md).

- **The reader: EvolutionArray**

  ______________________________________________________________________

  One hyperslab per sample, a batch in one shared buffer, frames after freeze-out not read, files of different τ length, pair files and reused backgrounds.

  [The reader](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md)

- **Remote data: OSDF and GCS**

  ______________________________________________________________________

  `data_source`, download or stream, the cache, uploading a run's outputs.

  [Remote data](https://glacier-hic.github.io/glacier-ml-fno/data/remote/index.md)

- **Downsampling, repadding, rechunking**

  ______________________________________________________________________

  Coarser grids, one τ length on disk, frame-wise chunks for old files, and looking inside a file.

  [Tools](https://glacier-hic.github.io/glacier-ml-fno/data/tools/index.md)
