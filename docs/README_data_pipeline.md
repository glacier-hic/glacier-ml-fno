# Unified data pipeline (`glacierfno.data`)

One reading-and-preparation path for FNO 3+1D fluid data, shared by the **torch**
and **MLX** backends and by every storage location (glacier's HDF5 files, local or
`osdf://` / `gs://`). It replaced the old forked stack — ROOT-eager vs HDF5-lazy,
four near-duplicate `Dataset` classes, per-backend loaders, per-event
normalisation — with a single chain:

```
ArraySource  →  FluidDataset  →  collate_fn  →  DataLoader
 (HDF5, local or    (raw event       (normalize +     (workers, prefetch,
  osdf:// / gs://,    reads only)      window +         pin, locality sampler;
  lazy)                                to-tensor)        shared by torch & MLX)
```

Implementation: [`python/glacierfno/data/`](../python/glacierfno/data). This is the realisation of
[`DATA_PIPELINE_PLAN.md`](notes/DATA_PIPELINE_PLAN.md).

---

## Why

The previous code had two readers (ROOT, HDF5), four `Dataset` classes
(`FluidDataset`, `FluidDatasetMLX`, `FluidDatasetH5`, `FluidDatasetH5MLX`),
per-backend loader blocks, normalisation applied **per event** inside
`__getitem__`, and a manual "recompute the coarse grid after downsampling" step
that was easy to forget. The unified pipeline collapses all of that:

- **One `FluidDataset`** that returns raw numpy events.
- **Normalisation + windowing move into a batched `collate_fn`** — one
  vectorised call per batch instead of one per event.
- **Multi-worker reads are fork-safe** (lazy HDF5 handle caches are keyed
  by pid; see [Fork-safety](#fork-safety-multi-worker-reads)).
- **MLX gets real DataLoader workers** for the first time (it used to be hard-
  capped at `num_workers=0`).
- **Downsampling auto-binds the coarse grid** — pass one `downsample:` block and
  the normalizer is built on the coarsened grid automatically.

---

## Quick start

The single entry point is `build_dataloaders()`. Give it a *source* and the
training settings; it returns `(train_loader, test_loaders, normalizer)`.

```python
from glacierfno.data import build_source, build_dataloaders

source, grid = build_source(['a.h5', 'b.h5'], lazy=True)   # reader='pyglacier' (default)

train_loader, test_loaders, normalizer = build_dataloaders(
    source,
    n_total=len(source), train_ratio=0.8,
    xyslice=slice(None, -1), etaslice=slice(None), tauslice=slice(None, -1),
    norm_cfg={'name': 'etau75_eta_3d'}, grid_params=grid,
    backend='torch', batch_size=8, test_batch_sizes=[8],
    num_workers=4,
)

for batch in train_loader:
    x, y = batch['x'], batch['y']          # torch tensors (backend='torch')
```

For MLX, pass `backend='mlx'` — the collate then returns float32 numpy arrays and
the MLX `Trainer` converts them to `mx.array`. **Everything else is identical**,
including the worker prefetch.

In the training scripts this is already wired: see
[`workflow_torch/train.py`](../workflow_torch/train.py). You configure it
entirely from YAML — see [Configuration](#configuration).

---

## The pieces

### Sources — [`data/sources.py`](../python/glacierfno/data/sources.py)

A *source* is anything exposing `.shape`, `.dtype`, `__len__`, and
`__getitem__` (int → 5-D event `(F, nx, ny, neta, ntau)`; slice → 6-D batch).
This is the `ArraySource` protocol — structural, no inheritance needed. A plain
`np.ndarray` already satisfies it. `build_source(paths)` builds the lazy source for a
list of HDF5 files:

| Source | `reader` | Notes |
|---|---|---|
| `np.ndarray` | — | eager; just pass it (`build_source(..., lazy=False)` loads one) |
| `EvolutionArray` ([`evolution_array.py`](../python/glacierfno/data/evolution_array.py)) | `pyglacier` (default) | on `pyglacier.evolution_layout`: reads only the slices as one HDF5 hyperslab, fills each batch in place, takes files of different τ length (zero frames up to `ntau`), knows each row's live frames without reading data |
| `DownsampledArrayView` | any | wraps any source; coarsens on read |

The legacy reader (`reader: legacy`, `MultiH5Array`) was retired; it is in the tag
`fno4d-final`, and kept in `tests/_reference_reader.py` as the test oracle.

Remote files (`data_source: osdf | gcs`) are fetched into `cache_dir` first
(`remote_mode: download`) or opened as URIs and read by byte range
(`remote_mode: stream`); see [README_train_gcs.md](README_train_gcs.md). Old files with
a whole event per HDF5 chunk can be rewritten once with
`python -m pyglacier.rechunk_h5 FILES -o DIR`.

The ROOT and Zarr sources (`RootSource`, `ZarrSource`) were removed in the
glacier-ml-fno cleanup; they are in the tag `fno4d-final`.

### `FluidDataset` — [`data/dataset.py`](../python/glacierfno/data/dataset.py)

Index/slice view over a source. Returns a **raw, unnormalised, un-windowed**
event with the spatial/eta/tau slices applied. Train/val splits are expressed as
index ranges (`np.arange(n_train)` / `np.arange(n_train, n_total)`) — no array
copies.

### `make_collate` — [`data/collate.py`](../python/glacierfno/data/collate.py)

Runs **once per batch, inside the worker**: stack → normalise (one vectorised
`Normalizer.transform`) → first-tau-repeat window → to-tensor. Because
`Normalizer.transform` is elementwise per `(eta, tau)`, the batched result is
identical (within fp tolerance) to the old per-event path. The window is:

```
x = repeat(batch[..., :1], T-1)     # initial τ slice, repeated
y = batch[..., 1:T]                 # τ steps 1 … T-1
```

where `T` is the number of τ steps after `tauslice`.

### `build_dataloaders` — [`data/loader.py`](../python/glacierfno/data/loader.py)

Ties it together (see [signature](#build_dataloaders-arguments)): optional
downsample wrap + coarse-grid bind → train/val split → normalizer (chunked
`fit_lazy` on the train split for data-driven variants) → datasets + collate →
torch `DataLoader`s for both backends.

---

## Configuration

YAML keys consumed by `workflow_torch/train.py` (its `config.yaml` documents them all):

```yaml
# --- source ---
reader: pyglacier            # pyglacier (EvolutionArray), the only reader
# ntau: null                 # tau length; null = the longest file's
lazy: true

# --- normalisation ---
normalization:
  name: etau75_eta_3d        # none | etau75_3d | etau75_eta_3d |
                             # etau75_eta_shape_3d | cosh_etau75_3d
  # alpha: 1.0               # only for cosh_etau75_3d
norm_chunk_size: 64          # events per chunk when fitting data-driven refs

# --- data preparation ---
train_ratio: 0.8
xyslice:  [null, null]       # crop nx and ny (default: full); [null, -1] for odd grids
etaslice: [null, null]       # crop neta
tauslice: [null, null]       # crop ntau

# --- loaders (new) ---
loader:
  num_workers:     4         # DataLoader workers (0 = synchronous)
  prefetch_factor: 2         # batches prefetched per worker (ignored if workers=0)
  locality_block:  256       # null -> plain shuffle; int -> BlockBatchSampler

# --- downsampling (now auto-applied here; coarse grid bound automatically) ---
downsample:
  spatial_factor: 2          # or spatial_factors: [2,2,1] / spatial_target: [32,32,16]
  tau_stride:     2          # keep every 2nd τ step
  # reduce: mean             # mean | subsample
  # boundary: crop           # crop | pad   (see README_downsample.md)
```

Notes:
- `num_workers` may also be set at the top level (back-compat); the `loader:`
  block takes precedence.
- `downsample:` is the same block documented in
  [`README_downsample.md`](README_downsample.md). It used to require a separate
  manual call to recompute the normalizer grid — now `build_dataloaders` applies
  it to the source **and** the grid params in one place.
- Setting `normalization.name: none` makes the collate a pure window + to-tensor
  (no transform).

---

## Locality sampler

HDF5 chunks decompress as a unit, so scattered single-event
reads are wasteful. `BlockBatchSampler` (`locality_block: <int>`) shuffles
**blocks** of contiguous indices, then yields contiguous batch-sized ranges — so
each batch maps to one contiguous slice read instead of N random reads. It
trades looser shuffling for sequential I/O. `locality_block: null` falls back to
ordinary shuffled batching. Every index is still visited exactly once per epoch.

A good default for `block` is roughly the HDF5 chunk size.

---

## Fork-safety (multi-worker reads)

h5py file handles must **not** be shared across `fork()`. The pipeline
handles this two ways (`DATA_PIPELINE_PLAN.md` §9):

1. **pid-keyed handle cache** — `EvolutionArray` keys its open handles by
   `os.getpid()`, so a forked worker transparently reopens its own.
2. **`worker_init_fn`** (passed automatically) drops any cache a worker
   inherited before its first read, unwrapping `DownsampledArrayView` to reach
   the underlying source.

The training scripts call `multiprocessing.set_start_method('fork')` at startup,
which is the mode this design targets — `fork` also avoids re-importing
(re-running) the training script in each worker, which `spawn` does. The lazy
sources are additionally pickle-safe (handles excluded from `__getstate__`), so
they survive `spawn` too if you change the start method yourself.

Verified: `num_workers=4` over a multi-file `EvolutionArray` yields batches
identical to `num_workers=0`.

---

## `build_dataloaders` arguments

```python
build_dataloaders(
    source, *,
    n_total, train_ratio,          # split: first int(n_total*train_ratio) = train
    xyslice, etaslice, tauslice,   # per-event slices (slice objects)
    norm_cfg, grid_params,         # normalizer name/cfg + {tau_min,dtau,eta_min,deta}
    backend,                       # 'torch' | 'mlx'
    batch_size, test_batch_sizes,  # train batch size; list of eval batch sizes
    num_workers=0, prefetch_factor=2,
    downsample_cfg=None,           # the YAML 'downsample' mapping (or None)
    locality_block=None,           # int -> BlockBatchSampler; None -> plain shuffle
    norm_chunk_size=64,
) -> (train_loader, test_loaders, normalizer)
```

`test_loaders` is a dict keyed by spatial resolution (`nx` after slicing /
downsampling), one `DataLoader` per entry in `test_batch_sizes`.

---

## Backward compatibility

The legacy dataset modules (`fluid_datasets.py` with `FluidDatasetH5` and friends,
`read_3d_root.py`) and the scripts still built on them (`train_torch/`, `train_gcs/`,
`train_generic/`) were removed in the glacier-ml-fno cleanup; they are in the tag
`fno4d-final`. So is `glacierfno.read_3d_hdf5`, the retired legacy reader (see
[Sources](#sources--datasourcespy) above).

---

## Tests

[`tests/test_data_pipeline.py`](../tests/test_data_pipeline.py) (`DATA_PIPELINE_PLAN.md`
§15). Data-backed tests auto-skip when the sample `.h5` files are absent.
[`tests/test_evolution_array.py`](../tests/test_evolution_array.py) and
[`tests/test_reader_equivalence.py`](../tests/test_reader_equivalence.py) cover
`EvolutionArray` and its agreement with the retired legacy reader (the oracle in
`tests/_reference_reader.py`).

```bash
cd tests && python -m pytest test_data_pipeline.py -q
```

Covers: `BlockBatchSampler` coverage/length, `build_dataloaders` parity vs the legacy per-event path for
every normalizer, multi-worker fork-safety (`workers=4 == workers=0`), and
downsample coarse-grid auto-bind.
