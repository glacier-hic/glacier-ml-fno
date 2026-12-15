# glacierfno.data

The data path of training and evaluation: the lazy reader of GLACIER's evolution files, the
dataset and the batched collate that normalizes and windows, the DataLoader builder shared by
PyTorch and MLX, the train/validation cut and the event fingerprints. The guides are
[The reader: EvolutionArray](../data/reader.md), [Windowing](../train/windowing.md),
[Train, test and overlap](../train/overlap.md) and
[Memory on unified-memory GPUs](../train/memory.md).

The pipeline has four stages, one module each:

```text
build_source  ->  FluidDataset  ->  make_collate  ->  build_dataloaders
(sources)         (dataset)         (collate)         (loader)
```

`import glacierfno.data` re-exports the names most scripts use: `build_source`,
`ArraySource`, `DownsampledArrayView`, `FluidDataset`, `WindowIndexDataset`, `make_collate`,
`resolve_windowing`, `validate_windowing`, `build_dataloaders`, `BlockBatchSampler`,
`worker_init_fn` and `train_split`.

## Examples

### Open files and build the loaders

This is what `workflow_torch/train.py` does, without the logging. `build_source` returns the
lazy source and the grid; `build_dataloaders` fits the normalizer on the training split and
returns the loaders:

```python
from glacierfno.data import build_source, build_dataloaders, train_split

paths = ["AuAu_0_10_glacierfno_test_0001.h5", "AuAu_0_10_glacierfno_test_0002.h5"]
source, grid = build_source(paths, h5_key="arr")   # EvolutionArray, grid parameters
print(source.shape)                                 # (events, 4, nx, ny, neta, ntau)

n_total = len(source)
n_train = train_split(source, n_total, 0.8)         # moved so no background is on both sides
train_loader, test_loaders, normalizer = build_dataloaders(
    source, n_total=n_total, train_ratio=0.8, n_train=n_train,
    xyslice=slice(None), etaslice=slice(None), tauslice=slice(None),
    norm_cfg={"name": "etau75_3d"}, grid_params=grid,
    backend="torch", batch_size=2, test_batch_sizes=[2], num_workers=2)

batch = next(iter(train_loader))
batch["x"].shape, batch["y"].shape                  # (B, 4, nx, ny, neta, T-1) each
```

`backend="mlx"` builds the same torch DataLoader for the MLX trainer
([MLX training](../mlx/training.md)).

### Read a slice without a DataLoader

```python
from glacierfno.data.evolution_array import EvolutionArray

ea = EvolutionArray(paths, key="arr_bg")
ea[0]                                                  # a whole row, (4, nx, ny, neta, ntau)
ea.read(0, tau=slice(0, 60), xy=slice(8, 56), channels=0)   # one HDF5 selection
ea.live_lengths()                                      # frames that hold fluid, per row
```

### Check a windowing setting before reading data

```python
from glacierfno.data import validate_windowing

validate_windowing({"mode": "autoregressive"}, "loglo_tau_eta")   # fine
validate_windowing({"mode": "autoregressive"}, "fno")             # ValueError: leaks
```

## Sources and the reader

::: glacierfno.data.sources
    options:
      members: [build_source, ArraySource]

::: glacierfno.data.evolution_array
    options:
      members: [EvolutionArray]

## Dataset

::: glacierfno.data.dataset
    options:
      members: [FluidDataset, WindowIndexDataset, BatchRows, live_tau_lengths]

## Collate and windowing

::: glacierfno.data.collate
    options:
      members: [validate_windowing, resolve_windowing, make_collate]

## DataLoaders

::: glacierfno.data.loader
    options:
      members: [build_dataloaders, safe_num_workers, auto_pin_memory, worker_init_fn, BlockBatchSampler]

## The train/validation cut

::: glacierfno.data.split
    options:
      members: [train_split, snap_cut, clean_cuts, row_groups]

## Event fingerprints

::: glacierfno.data.fingerprint
    options:
      members: [record_training_data, check_eval_overlap, write_manifest, h5_view, h5_rows, file_event_keys, row_keys, duplicates, overlap, format_rows]

## Downsampling

`downsample:` in a training config becomes a `DownsampledArrayView` over the source, applied
before the slices ([Downsampling, repadding, rechunking](../data/tools.md)).

::: glacierfno.downsample
    options:
      members: [parse_downsample_cfg, DownsampledArrayView, downsampled_grid_params, downsample, downsample_spatial, resample_spatial, skip_tau, interp_tau, write_downsampled_h5]

## Repadding and inspecting files

::: glacierfno.repad_h5
    options:
      members: false
