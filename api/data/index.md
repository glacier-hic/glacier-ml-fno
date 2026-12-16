# glacierfno.data

The data path of training and evaluation: the lazy reader of GLACIER's evolution files, the dataset and the batched collate that normalizes and windows, the DataLoader builder shared by PyTorch and MLX, the train/validation cut and the event fingerprints. The guides are [The reader: EvolutionArray](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md), [Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md), [Train, test and overlap](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md) and [Memory on unified-memory GPUs](https://glacier-hic.github.io/glacier-ml-fno/train/memory/index.md).

The pipeline has four stages, one module each:

```text
build_source  ->  FluidDataset  ->  make_collate  ->  build_dataloaders
(sources)         (dataset)         (collate)         (loader)
```

`import glacierfno.data` re-exports the names most scripts use: `build_source`, `ArraySource`, `DownsampledArrayView`, `FluidDataset`, `WindowIndexDataset`, `make_collate`, `resolve_windowing`, `validate_windowing`, `build_dataloaders`, `BlockBatchSampler`, `worker_init_fn` and `train_split`.

## Examples

### Open files and build the loaders

This is what `workflow_torch/train.py` does, without the logging. `build_source` returns the lazy source and the grid; `build_dataloaders` fits the normalizer on the training split and returns the loaders:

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

`backend="mlx"` builds the same torch DataLoader for the MLX trainer ([MLX training](https://glacier-hic.github.io/glacier-ml-fno/mlx/training/index.md)).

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

### `glacierfno.data.sources`

ArraySource protocol and the source factory of the unified data pipeline.

This module formalises the contract that `EvolutionArray`, `DownsampledArrayView` and a plain `np.ndarray` already satisfy, and builds the source for a list of HDF5 files (`build_source`). See `docs/notes/DATA_PIPELINE_PLAN.md` §4. The ROOT and Zarr readers were removed (they are in the `fno4d-final` tag).

An *ArraySource* is any object exposing::

```text
.shape : tuple[int, ...]   # (nevents, nFeatures, nx, ny, neta, ntau)
.dtype : np.dtype
__len__()                  # nevents
__getitem__(idx)           # int -> 5-D event; slice -> 6-D batch
```

Optionally it may expose `reset_handles()` for multi-worker fork-safety (see `DATA_PIPELINE_PLAN.md` §9).

#### `ArraySource`

Bases: `Protocol`

Structural protocol for a lazy event array.

Used for typing/documentation only — no inheritance is required. `int` indexing returns a single 5-D event `(nFeatures, nx, ny, neta, ntau)`; slice indexing returns a 6-D batch `(N, nFeatures, nx, ny, neta, ntau)`.

#### `build_source(paths, *, lazy=True, start_event=0, nevents=-1, verbose=False, h5_key='arr', unique_bg=None, reader='pyglacier', ntau=None)`

Build the `ArraySource` for one or more HDF5 files.

The source is an `EvolutionArray` (on `pyglacier.evolution_layout`): it reads selections as one HDF5 hyperslab, fills batches in place, takes files of different tau length (padded with zero frames up to `ntau`, default the longest) and knows each row's live frames without reading data. `reader` stays for configs that name it; `'pyglacier'` is the only reader (the legacy `MultiH5Array` reader was retired: it is in the `fno4d-final` tag).

Parameters:

- **`paths`** – Local .h5 / .hdf5 path(s) or remote URIs, read as one logical dataset.
- **`lazy`** – On-demand per-event reads (the EvolutionArray, True) or load all into a dense np.ndarray (False).
- **`start_event`** (`int`, default: `0` ) – First global row index across the concatenated files.
- **`nevents`** – Cap on rows read (-1 = all).
- **`verbose`** – Print the source and the files' tau lengths.
- **`h5_key`** – Evolution dataset to read: 'arr', 'arr_bg' for the background leg of a pair file, or 'both' (the two legs, interleaved event by event).
- **`unique_bg`** – Drop reused backgrounds; None = on for 'arr_bg'.
- **`ntau`** – The tau length of the source (default: the longest file's).

Returns:

- `(source, grid_params) : tuple[ArraySource, dict]` – grid_params holds tau_min, dtau, eta_min, deta, x_min, dx, y_min, dy as consumed by the normalizer / downsample / coordinate helpers.

### `glacierfno.data.evolution_array`

glacierfno/data/evolution_array.py -- EvolutionArray: the lazy reader of glacier's hydro evolution files for training.

One view over the evolutions of one or more HDF5 files (pair files, hydro-only files, the FNO4d data files, local or `osdf://` / `gs://`), with the rows of the retired legacy reader (`MultiH5Array`, kept as the test oracle in tests/\_reference_reader.py) -- files in the given order; for `key="both"` the legs of each event together (bg, jet, bg, jet, ...); events left out by `unique_bg` -- so splits and the event fingerprints are unchanged. What a file looks like comes from `pyglacier.evolution_layout`, which glacier keeps next to its writers. What is new is how it reads:

```text
ea = EvolutionArray(paths, key="arr_bg")
ea[i]                                    # a whole row, (F, nx, ny, neta, ntau)
ea.read(i, tau=slice(0, 60), xy=slice(8, 56), channels=0)   # one HDF5 selection
ea.read_batch(rows, out=buf, tau=...)    # straight into a caller's (B, ...) array
ea.live_lengths()                        # frames that hold fluid, per row, no data read
```

Files may differ in their tau length (each glacier job writes its own): the array is as long as the longest file (or `ntau=`), and frames past a file's end read as 0 -- what the writers put after freeze-out anyway -- so a campaign needs no repadding first.

A selection becomes one HDF5 hyperslab, so only the chunks it touches are decompressed (glacier's files: one tau frame per chunk; a file whose chunks span the whole tau axis is reported once, with the rechunk command). Open files are kept per process in a small LRU, reopened after fork and dropped by pickling; the chunk cache holds a few frames.

#### `EvolutionArray(paths, global_start=0, global_stop=None, *, key='arr', unique_bg=False, ntau=None, max_open=8, cache_frames=4)`

Lazy view over the evolutions of HDF5 files (see the module docstring).

Parameters:

- **`paths`** –
- **`global_start`** (`the window of rows exposed, [start, stop)`, default: `0` ) –
- **`global_stop`** (`the window of rows exposed, [start, stop)`, default: `0` ) –
- **`key`** –
- **`unique_bg`** – arr_bg) or {key: bool}
- **`ntau`** – a file's end read as 0, frames past `ntau` are not read
- **`max_open`** –
- **`cache_frames`** (`chunk-cache size in frames per open file`, default: `4` ) –

##### `file_ntau`

The tau length of each file (the array pads the shorter ones with zeros).

##### `grid`

The grid attributes of the first file (`pyglacier.evolution_layout.grid`).

##### `attrs`

The root attributes of the first file.

##### `n_dropped_bg`

Events left out by unique_bg: an int, or {key: int} for several keys.

##### `load()`

Every exposed row as one array.

##### `selection(tau=None, xy=None, eta=None, channels=None, x=None, y=None)`

The per-row index tuple (channels, x, y, eta, tau) for these selections. `xy` applies to both x and y unless `x` / `y` are given.

##### `read(i, tau=None, xy=None, eta=None, channels=None, *, x=None, y=None, out=None, live_only=False)`

Row `i` restricted to the selections, read as one HDF5 hyperslab; into `out` (an array of the selection's shape) if given. Selections: None (all), an int (that index, axis kept), a slice (steps allowed), or a list for channels. `live_only`: frames after the row's live frames (`live_lengths`) are not read but set to 0 -- what the writers store there. Only in files that state their freeze-out convention (`freezeout_convention_id`); others are read in full.

##### `read_batch(rows, out=None, **sel)`

Rows `rows` with the same selections, stacked into `out` (allocated if None): each row is read straight into its slot.

##### `live_lengths()`

(rows,) int64: the frames of each exposed row that hold fluid, from the file's freeze-out vectors and convention (the full tau length where a file has none).

##### `row(i)`

(path, file-local event, key) of exposed row `i`.

##### `source_rows()`

[(path, file-local event, key)] of every exposed row.

##### `source_events()`

[(path, file-local event)] of every exposed row.

##### `freezeout()`

(ntau_freezeout, tau_freezeout) of every exposed row, from its own key's vectors.

##### `row_groups()`

(rows,) int64: rows with the same value share a background: (file, diag/bg_id) where the file records sharing, else (file, event).

##### `reset_handles()`

Forget the handles of every process (a worker inherits the parent's; they are dropped, not closed, so the parent's stay usable).

## Dataset

### `glacierfno.data.dataset`

Unified `FluidDataset` — one class for every backend and source.

Replaced the four near-duplicate `Dataset` classes of the former `fluid_datasets.py`. **Returns raw, unnormalised numpy events** — normalisation, the first-tau-repeat windowing and tensor conversion all move into the batched `collate_fn` (see `collate.make_collate` and `DATA_PIPELINE_PLAN.md` §7).

Keeps the proven index-remap + per-event slicing of the old `_FluidDatasetH5Base` so train/val splits and axis trimming need no extra array copies.

#### `FluidDataset(source, indices=None, xyslice=None, etaslice=None, tauslice=None)`

Bases: `Dataset`

Index/slice view over an ArraySource that returns raw numpy events.

Layout of each event: `(nFeatures, nx, ny, neta, ntau)`.

Parameters:

- **`source`** – Any object satisfying the ArraySource protocol (ndarray, EvolutionArray, DownsampledArrayView, ...).
- **`indices`** – Global event indices to expose. None = all events. Pass np.arange(n_train) / np.arange(n_train, n_total) to express train/val splits without copying the source.
- **`xyslice`** – Applied to both the nx and ny axes of each event. None = no trim.
- **`etaslice`** (`slice | None`, default: `None` ) – Applied to the neta axis. None = no trim.
- **`tauslice`** (`slice | None`, default: `None` ) – Applied to the ntau axis. None = no trim.

##### `shape_out`

The shape of one event as returned: `(F, nx, ny, neta, ntau)` after the slices.

#### `WindowIndexDataset(base, n_starts, starts_per_event=None, cache=True)`

Bases: `Dataset`

Per-sample window starts — Tier 2 of `PLAN_iterative_rollout.md` §8 B'.

Tier 1 draws **one** window start per *batch*, in the collate. That is enough for a first experiment but samples the `(event, tau)` space `n_starts` times more slowly than the data allows — with `pair` at `T = 38` an epoch covers `n_events` pairs out of `n_events x 37` — and every sample in a batch shares a tau, which is the `a2` correlation hazard of §5a/§5b.

This dataset makes `(event, start)` the index space instead: `__len__ = n_events * n_starts`, so one epoch visits every pair exactly once and a batch mixes tau values. `__getitem__` returns the tuple `(event, s)`; the collate unzips it, stacks and normalises the **whole** trajectories as before, and only then gathers each sample's own window. The per-batch cost is unchanged: B whole events read, B whole trajectories normalised.

Layout and caching

The index space is **event-major** (`i = event * n_starts + s`), so consecutive indices share an event and a size-1 cache of the last event read serves them all. Without it each epoch would decompress every event up to `n_starts` times. Combine with `BlockBatchSampler(block=n_starts)` — which `build_dataloaders` sets up by default for this tier — so a batch is drawn from within one event's block and the cache hits.

The trade that follows, recorded rather than hidden: an event-blocked batch varies tau (what Tier 2 is for) but holds the event fixed, so samples within a batch are correlated through their shared initial condition. A full shuffle would fix that but needs a cache holding ~B normalised events (~82 MB each at the production grid, times B, times `num_workers`). Start event-blocked; revisit only if the event correlation shows up as a problem.

Parameters:

- **`base`** (`FluidDataset`) – The underlying raw-event dataset; its slicing is applied as usual.
- **`n_starts`** (`int`) – Legal window starts per event, T - W. A start s yields input slices s .. s+W-1 and target s+W, so s runs 0 .. n_starts-1.
- **`starts_per_event`** (`array - like | None`, default: `None` ) – Per-event override, for freeze-out trimming. Events do not share a lifetime — the HDF5 carries a per-event ntau_freezeout and every event is zero-padded out to a common tau axis — so a uniform n_starts offers windows whose target is structural zero. Measured on the smoke grid: 22% of (event, start) pairs, which a relative loss divides by, and which Tier 1 mostly missed only by drawing few starts. Pass live_tau_lengths minus W to exclude them. None uses a uniform n_starts for every event.
- **`cache`** (`bool`, default: `True` ) – Keep the last event read (default True). Set False only to measure the cache's effect; it makes an event-major epoch re-read every event.

##### `trimmed`

Fraction of a uniform index space dropped as freeze-out padding.

#### `BatchRows(whole)`

Bases: `list`

What `FluidDataset.__getitems__` returns: a list of the batch's rows -- so any collate (torch's default one too) can stack them -- that are views into one array, `self.whole` `(B, ...)`, which glacierfno's collate takes as it is.

#### `live_tau_lengths(dataset, channel=0, chunk=None)`

Number of leading tau bins each event actually populates.

Events are zero-padded past their own freeze-out (`ntau_freezeout` in the HDF5 ranges 15-39 for a nominal 39), so the tail of every trajectory is structural zero. Feeding a window whose target lands there trains against a zero with a relative loss — a large, meaningless contribution.

Derived from the data rather than from `ntau_freezeout` so it also holds for ROOT sources and survives `downsample.tau_stride`. Costs one pass over the split, which is the same order as a data-driven normalizer's `fit_lazy`.

Returns:

- ``` (n_events,) int array: ``1 + last tau index with any nonzero value``. ``` –

## Collate and windowing

### `glacierfno.data.collate`

Batched `collate_fn` — normalise + window + to-tensor, once per batch.

Replaces the per-event `transform` + first-tau-repeat that the old `_FluidDatasetH5Base.__getitem__` ran on every single event (the removed `fluid_datasets.py`). Because `Normalizer.transform` is elementwise per `(eta, tau)`, the batched result is bit-for-bit identical to the per-event path (within fp tolerance). See `DATA_PIPELINE_PLAN.md` §8.

The collate is a small *callable class* (not a closure) so it pickles cleanly — required when the DataLoader uses the `spawn` / `forkserver` start method (the macOS default), which pickles `collate_fn` to each worker.

Windowing (PLAN_iterative_rollout.md §8 B', Tier 1)

There are only **two genuinely distinct modes**, not four. `trajectory` is the odd one out — its input carries no time information at all. Everything autoregressive is one parameterized window `(W, start, loss_positions)`:

```text
mode              x                          y                        history
```

```text
trajectory (def)  repeat(batch[...,:1],T-1)  batch[..., 1:T]          none
autoregressive    batch[..., :T-1]           batch[..., 1:T]          up to k
window(W)         batch[..., s:s+W]          batch[..., s+1:s+W+1]    up to W-1
pair              batch[..., k:k+1]          batch[..., k+1:k+2]      none
```

so `pair` is `window(1)`, `autoregressive` is `window(T-1)` with `start='zero'`, and random sub-windows are `window(W)` with a sampled start. Only the parameterized form is implemented; the names are presets.

**Loss positions are a separate, real choice.** Supervising all `W` positions gives `W` training signals per forward pass instead of one — strictly more signal for the same compute, and it matches growing-prefix rollout, where training position `n` sees exactly what rollout step `n` sees. Supervising only the last gives fewer signals but each is produced under the condition inference will meet, which is what sliding-window rollout needs. Default `'all'`, because the receptive field at `n_layers=7` (128 > T=38) makes growing-prefix the only in-distribution rollout anyway (§8 D).

**Tier 1 draws one start per batch**, not per sample -- `per_sample_start: false`, the default. That is enough for a first experiment and is why `tau` is emitted as a key: the model's stored grid cannot follow a moving start, so the collate hands it the right one.

**Tier 2** (`per_sample_start: true`) **enumerates** the starts rather than sampling them: `WindowIndexDataset` makes `(event, start)` the index space, so every legal start is visited exactly once per epoch and `start` -- a Tier 1 key naming the one start a batch shares -- is rejected as having no effect. What is still shuffled is the *order*: `BlockBatchSampler` permutes the event blocks, while tau runs in ascending order within an event. The dataset becomes `WindowIndexDataset` and hands the collate `(event, s)` tuples; the collate stacks and normalises the whole trajectories exactly as before, then gathers each sample's window with `np.take_along_axis`. `tau` is then emitted per sample, shape `(B, W)` rather than `(W,)`, and the tau/eta embeddings accept both. This is what makes an epoch cover every `(event, tau)` pair instead of one per event, and what lets a batch mix tau values -- the `a2` correlation hazard of §5a/§5b. It is a no-op at the `autoregressive` end, where `n_starts == 1`.

#### `validate_windowing(windowing, model_type, model_cfg=None)`

Reject a windowing/model combination that would leak **or be inert**, before any data is read. Returns the windowing mapping unchanged.

An autoregressive window under a non-tau-safe model type lets the network be scored on information it should not have, and the loss curve looks *better* rather than broken — so it is a hard error rather than a warning (§7c). Loss-on-last is exempt whatever the architecture: the supervised target `u_{s+W}` is simply not in the input, so there is nothing to copy.

#### `resolve_windowing(windowing, time_steps)`

Normalise a YAML `windowing:` mapping into an explicit parameter set.

Presets resolve to the single parameterized form; every default is made explicit so the collate never has to re-infer anything, and so the resolved dict can be logged and stored verbatim.

Parameters:

- **`windowing`** (`dict | None`) – {mode, window, start, loss_positions}; None means the default trajectory, which reproduces the pre-windowing behaviour exactly.
- **`time_steps`** (`int`) – Full tau length T of an event, as read from the dataset.

Returns:

- ``` dict with keys ``mode``, ``window`` (W), ``start``, ``loss_positions``, ``` –
- ``` ``n_starts``. ``` –

#### `make_collate(normalizer, time_steps, backend, windowing=None, grid_params=None, seed=0)`

Build a picklable `collate_fn`.

Parameters:

- **`normalizer`** (`Normalizer | None`) – Applied (vectorised) to the whole stacked batch. None, or a name == 'none' normalizer with the raw vz target, is a no-op.
- **`time_steps`** (`int`) – Full tau length T of an event. Under the trajectory default the input is the first tau step repeated T-1 times and the target is tau steps 1..T-1; under a window it bounds the legal starts.
- **`backend`** – "torch" -> torch tensors; otherwise float32 numpy arrays (the MLX trainer converts to mx.array).
- **`windowing`** – {mode, window, start, loss_positions}; None is the trajectory default, which reproduces the previous behaviour exactly. See the module docstring.
- **`grid_params`** (`dict | None`, default: `None` ) – tau_min/dtau of the effective (post-downsample) grid. Required for a sampled start, which needs the batch's tau labels emitted with it.
- **`seed`** (`int`, default: `0` ) – Base seed for the start sampler; each DataLoader worker offsets it.

## DataLoaders

### `glacierfno.data.loader`

DataLoader construction shared by the torch and MLX backends.

A single `build_dataloaders` replaces the per-backend, eager-vs-lazy loader block in `train_generic/train_h5.py` (and the ROOT / GCS variants). Also provides the locality `BlockBatchSampler` (§10) and the fork-safe `worker_init_fn` (§9). See `DATA_PIPELINE_PLAN.md` §10–§11.

#### `BlockBatchSampler(n, batch_size, block=None, shuffle=True, drop_last=False, generator=None)`

Bases: `Sampler`

Shuffle contiguous blocks, then emit contiguous batch-size ranges.

Each yielded batch maps to a contiguous run of rows (one `EvolutionArray` slice) instead of scattered single-event reads, trading looser shuffling for sequential I/O.

Partitions `[0, n)` into contiguous blocks of `block` events, shuffles the block order (when `shuffle`), and within each block yields contiguous slices of `batch_size`. Every index is yielded exactly once per epoch (unless `drop_last` drops a block's final partial batch).

`block=None` falls back to standard (shuffled) single-index batching.

#### `build_dataloaders(source, *, n_total, train_ratio, xyslice, etaslice, tauslice, norm_cfg, grid_params, backend, batch_size, test_batch_sizes, num_workers=0, prefetch_factor=2, downsample_cfg=None, locality_block=None, norm_chunk_size=64, normalizer=None, windowing=None, collate_seed=0, n_train=None, pin_memory=None)`

Build (train_loader, test_loaders, normalizer) for any backend/source.

Used by both torch and MLX: workers do the I/O and the collate returns numpy for MLX (the MLX trainer converts to `mx.array`), so MLX gets the same parallel prefetch as torch.

Parameters mirror the YAML training config; see `DATA_PIPELINE_PLAN.md` §11–§12. `downsample_cfg` (a YAML `downsample` mapping) is auto-applied here and the coarse grid is auto-derived — removing the manual "recompute coarse grid params" trap.

`normalizer` — pass an already-built (and, for data-driven variants, already-fitted) Normalizer to use it verbatim instead of building one from `norm_cfg`. Used by the resume path to reuse the checkpoint's `normalizer.npz` rather than refitting on the train split. `None` (default) builds + fits from `norm_cfg` as before.

`windowing` — a `{mode, window, start, loss_positions, per_sample_start}` mapping (PLAN_iterative_rollout.md §8 B', Tier 1). `None` (default) is `mode: trajectory`, which reproduces the previous behaviour exactly. The resolved parameters are available afterwards as `train_loader.collate_fn.win` — the return signature is unchanged. The grid handed to the collate is the *effective* (post-downsample) one, so a sampled start is labelled on the grid the model actually sees.

`per_sample_start: true` (Tier 2) wraps the **train** dataset in a `WindowIndexDataset`, making `(event, start)` the index space so an epoch covers every pair rather than one start per batch, and defaults `locality_block` to `n_starts` so the dataset's event cache hits. The val loaders are left on whole events.

**Call `data.collate.validate_windowing(windowing, model_type)` first.** This function does not know the model type, and an autoregressive window under a tau-mixing model leaks silently (§7c).

`pin_memory` — `None` (default): on only for a discrete CUDA GPU. On an integrated one (the GB10's unified memory) and on MPS a pinned batch is a second copy in the same memory the GPU uses.

`n_train` — the train/val cut; `None` (default) is `int(n_total * train_ratio)`. The workflow scripts pass `data.split.train_split(...)`, which keeps a shared background on one side.

#### `safe_num_workers(num_workers, *, remote_stream, platform=None)`

`(num_workers, note)`: the workers this machine can run for the source.

On macOS a forked DataLoader worker crashes (SIGSEGV in Network.framework) once it uses the network after the main process has (the fingerprint reads over HTTP do), so a streamed remote source (`remote_mode: stream`) runs without workers there. 'spawn'/'forkserver' are no way out: their children re-run the training script, which has no `__main__` guard. `remote_mode: download` reads local copies and keeps the workers. `note` is None when nothing changes.

#### `auto_pin_memory(backend)`

pin_memory for this machine: only with a discrete CUDA GPU.

#### `worker_init_fn(_worker_id)`

Drop any lazy file handles a forked DataLoader worker inherited.

h5py handles must not be shared across `fork()`. The lazy sources already key their handle cache by pid (so a worker reopens its own handles transparently); this hook is the belt-and-suspenders measure that clears any inherited cache before the first read. Safe with eager ndarray sources (no `reset_handles`) and never called when `num_workers == 0`.

## The train/validation cut

### `glacierfno.data.split`

The train/val cut, kept off backgrounds shared by several rows.

Training uses rows `[0, n_train)` and validates on `[n_train, n_total)`, with `n_train = int(n_total * train_ratio)`. In pair files several rows can share one background:

- under hydro reuse (`diag/bg_id`) every jet leg on a background -- 15 per file in `prod_AuAu_0_10_jet --reuse 15`;
- with `h5_key: both` the `arr_bg` row of an event and its `arr` row(s).

Such rows are identical until the first droplet deposits. If the cut falls inside a group, the val loss is partly measured on a background the model was trained on. `train_split` moves the cut to the nearest position no group spans (`group_split: true`, the default), using `EvolutionArray.row_groups()`. For HDF5 read with `lazy: false` the source is a plain ndarray without it; pass the `h5=` arguments the source was built with and the groups are read from the files (metadata only), so the cut is the same as with `lazy: true`. ROOT input, and files that share nothing, are cut as before.

#### `train_split(source, n_total, train_ratio, *, group_split=True, log=print, h5=None)`

`n_train` for rows `[0, n_total)` of `source`: `int(n_total * train_ratio)`, moved to the nearest cut that keeps every shared background on one side when `group_split` is on. `h5`: see `row_groups` (needed for an eager source). Logs a move, and a group that cannot be kept whole.

#### `snap_cut(groups, n_train)`

The cut nearest `n_train` that splits no group, strictly inside (0, n); ties go to the smaller train split. `n_train` itself if it is clean, or if no clean cut exists inside.

#### `clean_cuts(groups)`

Boolean (n + 1,): `out[c]` is True when no group has rows on both sides of c.

#### `row_groups(source, h5=None)`

`source.row_groups()`, looking through wrappers (DownsampledArrayView); else, with `h5 = dict(paths=, start_event=, nevents=, h5_key=, unique_bg=)` (the `build_source` arguments) and HDF5 paths, the groups of the files' rows; else None.

## Event fingerprints

### `glacierfno.data.fingerprint`

glacierfno/data/fingerprint.py -- recognise the same collision in two data sets.

A generator seed fixes the collision, so data sets made with the same seeds repeat each other: two X-SCAPE campaigns started at the same FIRST_SEED, two FastHydro runs with the same master seed (the default is shared by every config), or a bigger run that repeats a smaller one (FastHydro's per-event seeds are a prefix-stable stream). Training on one and testing on the other scores memorised events. Real case: data/dAu_25ev_mb.h5 is, bit for bit, events 0-24 of FNO_Hydro_Data/flat/dAu_250ev_mb.h5.

Each event gets two keys:

`ic_key` blake2b-128 of the event's first stored frame, `arr[e, ..., 0]` (all channels, as float32): its initial condition. Exact -- a match is the same collision on the same grid -- and robust to everything after tau0: the jet leg of a pair and its background share it (they start from the same fluid), so do jet campaigns that differ only in the jet settings. Not found across output grids, dtypes or --keep-bits roundings. `seed_key` The generator's own identity of the collision, where the file records one; it does not depend on the grid. FastHydro: `diag/seed` (the event's initial-condition seed). X-SCAPE PyJetscape: the production (`prod`), `prod_seed`, `prod_reuse` and the event's index in its file. None for files without them (e.g. converted ROOT files).

Keys are cached per file under `$FNO4D_KEY_CACHE` (default `~/.cache/fno4d/event_keys`; `off` disables it), invalidated by the file's size and mtime.

Used by workflow_torch/train.py (`data_manifest.json` next to the checkpoints: every train and val row with its file, event and keys), workflow_torch/evaluate.py (test events that were trained on are excluded or reported) and workflow_torch/check_overlap.py (any files, or files against a run's manifest). HDF5 only.

#### `record_training_data(model_dir, source_paths, *, n_total, n_train, start_event=0, nevents=-1, h5_key='arr', unique_bg=None, mode='warn', log=print, resume_from=(), extra_settings=None)`

Fingerprint the rows a training run uses, report collisions repeated inside them (above all across the train / val cut), and write `model_dir/data_manifest.json`.

`mode`: 'warn' (default), 'error' (raise on a train/val leak) or 'off' (nothing). `resume_from`: directories to look for the manifest of the run being resumed (the checkpoint directory, model_dir); its train rows are kept, since the model has seen them. Returns the manifest dict, or None (off, or not HDF5).

#### `check_eval_overlap(model_dir, source_paths, lo, hi, *, nevents=-1, h5_key='arr', unique_bg=None, mode='exclude', log=print)`

Compare the events an evaluation scores (rows \[lo, hi) of `build_source(paths, nevents=...)`) with the training run's `data_manifest.json`.

`mode`: 'exclude' (default: score only events the model was not trained on), 'report' (score all, say which were trained on), 'error' (refuse) or 'off'. Events that were in the run's val split, or appear twice in the evaluation, are reported only. -> `(keep, info)`: `keep` a boolean mask over the hi - lo rows (None = all), `info` a dict for metrics_eval.json.

#### `write_manifest(path, *, train, val, settings, previous=None)`

Write `data_manifest.json`: the files and every train / val row with its keys. `previous` (a manifest this run resumes) contributes its train rows: a resumed model has seen both.

#### `h5_view(paths, *, start_event=0, nevents=-1, h5_key='arr', unique_bg=None)`

The EvolutionArray that `build_source` exposes for these arguments (its rows, groups and provenance; no evolution data is read).

#### `h5_rows(paths, *, start_event=0, nevents=-1, h5_key='arr', unique_bg=None)`

`[(path, file-local event)]`, one per row that `build_source` exposes for these arguments (same `start_event` / `nevents` / `unique_bg` rules), in row order; `(path, event, key)` when `h5_key` names several evolutions ('both'). Reads metadata only.

#### `file_event_keys(path, h5_key='arr', events=None, *, progress=None)`

`{event: (ic_key, seed_key)}` for the given file-local events (default all) of one HDF5 file, from the cache where it is current.

#### `row_keys(rows, h5_key='arr', *, progress=None)`

Keys of `rows` (as `h5_rows` returns): list of dicts with file, event, ic_key, seed_key, in row order -- and key, for rows that name their evolution.

#### `duplicates(entries)`

Groups of rows (lists of indices into `entries`) that are the same collision: the same ic_key or the same seed_key, joined transitively.

#### `overlap(entries, reference)`

`[(i, j)]`: row i of `entries` is the same collision as row j of `reference` (same ic_key or seed_key); one pair per row i, j the first match.

#### `format_rows(pairs, entries, reference, limit=5)`

Readable lines for the first `limit` pairs of `overlap`.

## Downsampling

`downsample:` in a training config becomes a `DownsampledArrayView` over the source, applied before the slices ([Downsampling, repadding, rechunking](https://glacier-hic.github.io/glacier-ml-fno/data/tools/index.md)).

### `glacierfno.downsample`

Spatial (and temporal) downsampling for FNO4d fluid-simulation data.

Data layout — as the training reader (data.evolution_array.EvolutionArray) returns it:

```text
arr.shape = (nevents, nFeatures, nx, ny, neta, ntau)
                |         |       \__\____\__ spatial axes  (block-reduced here)
                |         \__ feature / channel axis        (never touched)
                \__ event axis                              (never touched)
ntau  (last axis) is the time / tau axis                    (optionally strided)
```

The three spatial axes (nx, ny, neta) sit at positions (-4, -3, -2) and tau at (-1) for BOTH the full 6-D batch and a single 5-D event (nFeatures, nx, ny, neta, ntau), so the *same* downsample() call works in the offline file-writer and inside the DataLoader's per-event path.

Two things this module does

1. Spatial coarsening (nx, ny, neta) by an integer factor, with block-mean ('mean') or strided pick ('subsample'). Production grids have ODD spatial extents (nx=ny=65, neta=33) that a factor of 2/3/... does not divide evenly, so each axis is first made divisible by either boundary='crop' crop down to a multiple (default; no fake data, drops a few boundary cells, e.g. 65 -> 64 -> 32) boundary='crop' pad up to the next multiple (keeps the full extent by adding boundary cells -> "padded downsampled")
1. Temporal skipping (tau): keep every `tau_stride`-th step with NO averaging and NO interpolation, which simply increases the effective dtau by the stride (dtau -> tau_stride * dtau).

X-SCAPE-style interpolation (optional)

For *resampling* (as opposed to anti-aliased coarsening) the module also offers the exact scheme X-SCAPE's EvolutionHistory uses to read the hydro grid (src/framework/{LinearInterpolation.h, FluidEvolutionHistory.cc}):

- tau_interp='linear' — linear interpolation between bracketing tau steps (Jetscape::LinearInt); allows a fractional tau_stride.
- spatial_target=(NX,NY,NETA) — trilinear resample of nx/ny/neta to an arbitrary shape over the same extent (TrilinearInt).

Both clamp at the edges (no extrapolation) and act per field/channel, matching X-SCAPE. Prefer block-mean for plain down-resolution; use these to re-grid to a non-integer-factor resolution or a different dtau consistently with X-SCAPE.

Two entry points

A. Make a new (padded/cropped) downsampled HDF5 file — offline, once:

```text
   from glacierfno.downsample import write_downsampled_h5
   write_downsampled_h5('data/dAu_25ev_mb.h5',  'data/dAu_25ev_mb_ds2.h5',
                        spatial_factors=2, tau_stride=2, boundary='crop')
```

or from the command line:

```text
   python downsample.py data/dAu_25ev_mb.h5 -o data/dAu_25ev_mb_ds2.h5               --spatial-factor 2 --tau-stride 2 --boundary crop
```

B. Downsample on the fly in the DataLoader — no new file written:

```text
   from glacierfno.data import FluidDataset, build_source
   from glacierfno.downsample import DownsampledArrayView, downsampled_grid_params

   src, grid = build_source('data/dAu_25ev_mb.h5')      # lazy EvolutionArray
   view = DownsampledArrayView(src, spatial_factors=2, tau_stride=2)
   # rebuild the Normalizer at the new resolution (deta/eta_min/dtau change):
   new_grid = downsampled_grid_params(grid, spatial_factors=2, tau_stride=2)
   ds = FluidDataset(view, indices=train_idx)   # normalised per batch by make_collate
```

#### `DownsampledArrayView(base, spatial_factors=2, tau_stride=1, reduce='mean', boundary='crop', pad_mode='edge', side='end', tau_interp='skip', spatial_target=None)`

Lazy, drop-in array view that downsamples on read.

Wraps any base object exposing len(), .shape, .dtype and **getitem** returning numpy arrays (an ndarray, an EvolutionArray, ...). Each int / slice access reads exactly the requested events from the base and returns them downsampled, so it plugs straight into data.FluidDataset without materialising a second copy of the dataset:

```text
view = DownsampledArrayView(src, spatial_factors=2, tau_stride=2)
ds   = FluidDataset(view, indices=idx, xyslice=...)
```

base[int] -> a single downsampled 5-D event (nFeatures, nx', ny', neta', ntau') base[a:b] -> a downsampled 6-D batch

The downsampling parameters mirror downsample(). If a Normalizer depends on deta / eta_min / dtau, build it from downsampled_grid_params(grid, ...).

##### `reset_handles()`

Forward fork-safety handle reset to the wrapped base source.

#### `parse_downsample_cfg(cfg)`

Normalise a YAML 'downsample' mapping into downsample() kwargs, or None.

Mirrors the `_slice(cfg.get('xyslice', ...))` pattern in the training scripts: turns a small config block into ready-to-forward kwargs that both DownsampledArrayView and downsampled_grid_params accept verbatim.

Recognised keys (all optional)::

```text
downsample:
  spatial_factor:  2          # int  -> nx, ny, neta share one factor
  spatial_factors: [2, 2, 1]  # list -> per axis (overrides spatial_factor)
  spatial_target:  [32,32,16] # trilinear-resample to this shape instead
                              #   (use 0/null to keep an axis); overrides
                              #   spatial_factor(s)/reduce/boundary
  tau_stride:      1          # tau stride (K=1 = off; may be fractional
                              #   when tau_interp: linear)
  tau_interp:      skip       # skip (decimate) | linear (X-SCAPE LinearInt)
  reduce:          mean       # mean | subsample
  boundary:        crop       # crop | pad
  pad_mode:        edge       # [boundary: pad] edge | reflect | zero | ...
  side:            end        # end  | both
```

Returns None when `cfg` is falsy or a no-op (no spatial change and tau_stride 1), so callers can write::

```text
downsample_kw = parse_downsample_cfg(cfg.get('downsample'))
if downsample_kw:
    arr         = DownsampledArrayView(arr, **downsample_kw)
    grid_params = downsampled_grid_params(grid_params, **downsample_kw)
```

#### `downsampled_grid_params(grid, spatial_factors=1, tau_stride=1, reduce='mean', boundary='crop', side='end', pad_mode='edge', tau_interp='skip', spatial_target=None)`

Return a copy of `grid` describing the coarsened grid.

Updates nx/ny/neta, dx/dy/deta, x_min/y_min/eta_min for the spatial coarsening and dtau / choose_ntau for tau skipping. tau_min is unchanged (the first tau step is always kept). Each value is updated only if its key is present, so this works both on a full grid (h5 .attrs) and on the reduced Normalizer grid dict {tau_min, dtau, eta_min, deta} — exactly what you pass to build_normalizer() at the downsampled resolution.

`pad_mode` is accepted (and ignored — grid coordinates do not depend on the fill values) so the same kwargs can be forwarded here and to DownsampledArrayView / write_downsampled_h5.

Note: when a spacing/origin is present but its count key is NOT (the reduced Normalizer dict), the origin shift is exact for side='end' (the default); for side='both' it falls back to the 'end' offset.

#### `downsample(arr, spatial_factors=1, tau_stride=1, reduce='mean', boundary='crop', pad_mode='edge', side='end', tau_interp='skip', spatial_target=None, spatial_axes=SPATIAL_AXES, tau_axis=TAU_AXIS)`

Combined spatial + temporal downsampling in one call.

Spatial — pick one: spatial_factors : scalar or (fx, fy, feta) — block coarsen (1 = off), with `reduce`/`boundary`/`pad_mode`/`side` (the default). spatial_target : (NX, NY, NETA) — trilinear-resample to this shape instead (X-SCAPE TrilinearInt); overrides spatial_factors/reduce/boundary when given.

Temporal: tau_stride : keep/resample tau by this stride (1 = off). tau_interp : 'skip' strided pick, no interpolation (integer stride only). 'linear' X-SCAPE LinearInt between steps (fractional stride OK).

#### `downsample_spatial(arr, factors=2, spatial_axes=SPATIAL_AXES, reduce='mean', boundary='crop', pad_mode='edge', side='end')`

Coarsen the three spatial axes (nx, ny, neta) of `arr`.

Works on the full 6-D batch (nevents, nFeatures, nx, ny, neta, ntau) and on a single 5-D event (nFeatures, nx, ny, neta, ntau): the default spatial_axes=(-4, -3, -2) selects nx/ny/neta in both cases.

`factors` is a scalar (same factor for all three) or (fx, fy, feta); use 1 to skip an axis. Remaining args are forwarded to coarsen_axis().

#### `resample_spatial(arr, target_shape, spatial_axes=SPATIAL_AXES)`

Trilinear-resample the spatial axes (nx, ny, neta) to `target_shape`.

This is X-SCAPE's `TrilinearInt` (done as separable linear interpolation per axis, which is identical): the target grid spans the SAME physical extent as the source, with endpoints inclusive — i.e. it maps the first/last cells onto themselves and linearly interpolates in between. Each field/channel is interpolated independently. Use it to resample to an arbitrary resolution (e.g. a power-of-two grid that is not an integer divisor of nx).

Unlike downsample_spatial(reduce='mean'), this does NOT area-average, so it is a *resampler*, not an anti-aliasing coarsener — prefer block-mean when simply reducing resolution.

target_shape : (NX, NY, NETA); use None for an axis to leave it unchanged.

#### `skip_tau(arr, stride, axis=TAU_AXIS)`

Keep every `stride`-th tau step — no averaging, no interpolation.

Equivalent to arr[..., ::stride] on the tau axis; effectively multiplies dtau by `stride`. `stride == 1` returns `arr` unchanged.

#### `interp_tau(arr, stride, axis=TAU_AXIS)`

Linearly re-grid the tau axis to spacing `stride`\*dtau (X-SCAPE LinearInt).

Unlike skip_tau() this *interpolates* between bracketing stored steps, so `stride` may be fractional (e.g. 1.5). tau_min is preserved; the new step count is `floor((L-1)/stride) + 1` (all new steps stay within the original tau span, so no extrapolation). `stride == 1` returns `arr` unchanged.

#### `write_downsampled_h5(src, dst, spatial_factors=2, tau_stride=1, reduce='mean', boundary='crop', pad_mode='edge', side='end', tau_interp='skip', spatial_target=None, nevents=-1, chunk_events=8, compression='blosc-zstd', keep_bits=None, force=False, verbose=False)`

Read h5 source(s), spatially/temporally downsample, write a new h5.

The output has the evolution-file layout: a chunked, compressed `arr` dataset plus ntau_freezeout / tau_freezeout and grid parameters as attributes — so the result is a drop-in for build_source, EvolutionArray, FluidDataset, etc., just at the coarser resolution.

Parameters:

- **`src`** –
- **`dst`** –
- **`spatial_factors`** (`scalar or (fx, fy, feta) spatial coarsening factor(s).`, default: `2` ) –
- **`spatial_target`** – instead of block-coarsening (overrides spatial_factors).
- **`tau_stride`** – tau_interp='linear').
- **`tau_interp`** –
- **`reduce`** (`see downsample() / coarsen_axis().`, default: `'mean'` ) –
- **`boundary`** (`see downsample() / coarsen_axis().`, default: `'mean'` ) –
- **`pad_mode`** (`see downsample() / coarsen_axis().`, default: `'mean'` ) –
- **`side`** (`see downsample() / coarsen_axis().`, default: `'mean'` ) –
- **`nevents`** –
- **`chunk_events`** –
- **`compression`** – 'blosc-lz4', 'lzf', 'gzip', None, ...; README_h5_optim.md).
- **`keep_bits`** – relative error \<= 2\*\*-(keep_bits+1)); None = bit-exact.
- **`force`** –
- **`Extra`** –
- **`Returns`** –

## Repadding and inspecting files

### `glacierfno.repad_h5`

glacierfno/repad_h5.py -- give evolution files a common tau length: glacier's implementation.

This was a vendored copy of the repad logic of glacier's `pyglacier.fno_h5_writer`; it now forwards there, so the files' format logic lives in one place.

```text
python -m glacierfno.repad_h5 run*/*.h5                    # to the largest
python -m glacierfno.repad_h5 run*/*.h5 --choose-ntau 200  # to a pinned extent
python -m glacierfno.repad_h5 run*/*.h5 --dry-run
python -m pyglacier.repad_h5 ...                           # the same
```

The training reader (EvolutionArray) reads files of different tau length without repadding; repadding is for tools that need one length (and rebuilds stale shared-background views).
