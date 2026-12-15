# The reader: EvolutionArray

`EvolutionArray` is the one reader of the training data: a lazy view over the evolutions of one or more HDF5 files that behaves like a numpy array of shape `(rows, 4, nx, ny, neta, ntau)`. It reads only what a sample needs, as one HDF5 selection, writes a whole batch into one buffer, skips the frames after an event's freeze-out, and takes files of different τ length without repadding. Everything it knows about a file's layout comes from GLACIER's `pyglacier.evolution_layout` ([How it fits with GLACIER](https://glacier-hic.github.io/glacier-ml-fno/about/glacier/#the-format-contract-pyglacierevolution_layout)). The code is [`python/glacierfno/data/evolution_array.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/data/evolution_array.py).

## Opening files

The training scripts open their inputs with `build_source`, which returns an `EvolutionArray` and the grid:

```python
from glacierfno.data import build_source

src, grid = build_source(paths)              # lazy by default; reader='pyglacier'
src            # EvolutionArray(files=2, shape=(10, 4, 64, 64, 32, 112), dtype=float32)
grid           # {'tau_min': 0.5, 'dtau': 0.1, 'eta_min': -4.84375, 'deta': 0.3125,
               #  'x_min': -12.20625, 'dx': 0.3875, 'y_min': -12.20625, 'dy': 0.3875}
src.file_ntau  # [112, 112]: the tau length of each file
```

`build_source(paths, *, lazy=True, start_event=0, nevents=-1, h5_key='arr', unique_bg=None, reader='pyglacier', ntau=None)`; the config keys of the same names set them. The list of files is one logical dataset, concatenated in order. All files must agree on `nFeatures, nx, ny, neta`; the τ length may differ. `lazy: false` loads everything at once into a numpy array. `reader` stays for configs that name it: `pyglacier` is the only value, and `reader: legacy` (the retired `MultiH5Array`) raises with a pointer to the tag `fno4d-final`.

The array directly:

```python
from glacierfno.data.evolution_array import EvolutionArray

ea = EvolutionArray(paths, key="arr", unique_bg=False, ntau=None, max_open=8, cache_frames=4)
ea[i]                                       # a whole row, (4, nx, ny, neta, ntau)
ea[0:8]                                     # rows 0..7, one array
ea.read(i, tau=slice(0, 60), xy=slice(8, 56), channels=0)    # one HDF5 selection
ea.read_batch(rows, out=buf, tau=slice(0, 60))               # straight into buf (B, ...)
ea.live_lengths()                           # frames that hold fluid, per row; no data read
```

## How it reads

**One hyperslab per sample.** `read(i, tau=, xy=, eta=, channels=)` turns the crops and the τ window of a sample into a single HDF5 selection. GLACIER's writers store one τ frame per chunk, so only the chunks the selection touches are decompressed. A file whose chunks span the whole τ axis (the FNO4d data files, `fast_data` output) still reads, but any crop or τ window decompresses whole events; `EvolutionArray` warns once and names the fix, `python -m pyglacier.rechunk_h5 FILES -o DIR` ([Tools](https://glacier-hic.github.io/glacier-ml-fno/data/tools/#rechunking-old-files)).

**A batch in one buffer.** `FluidDataset` hands the whole batch to `read_batch`, which reads each row straight into its slot of one array. In a DataLoader worker that array is a float32 torch tensor in shared memory: a worker passes tensors to the main process through shared memory and copies any that are not there yet, which used to hold every batch twice; read into one that is, the hand-over copies nothing. The collate takes the batch as it is.

**Frames after freeze-out are not read.** Every frame after an event's last live frame is exactly zero in the file (the writers never allocate those chunks). With `live_only=True`, which the dataset uses, those frames are set to zero in the buffer instead of being read. This happens only in files that state their freeze-out convention (the root attribute `freezeout_convention_id`): in a file without it, `ntau_freezeout` may count one frame fewer than it holds, so such files are read in full. `live_lengths()` gives the live frames per row from the freeze-out vectors and the convention, without reading data.

**Files of different τ length.** Each production job pads to its own longest event, so the files of a campaign differ in τ length. The array is as long as the longest file, or as `ntau` when set; frames past a file's end read as 0, which is what the writers store after freeze-out anyway. A campaign therefore needs no repadding first. An explicit `ntau` shorter than the fluid of some event warns (`ntau=N cuts events that hold fluid for up to M frames`).

**Open files.** Each process keeps its open files in a small LRU (`max_open`, default 8) keyed by its process id, so a forked DataLoader worker opens its own handles and never reuses the parent's; pickling drops them. Each open file gets a chunk cache of `cache_frames` frames (default 4). The training scripts start workers with `fork`; `worker_init_fn` also clears any cache a worker inherited.

## Pair files: `h5_key` and `unique_bg`

A pair file has two evolutions per event on the same initial condition: `arr`, the jet leg, and `arr_bg`, the background leg ([The data](https://glacier-hic.github.io/glacier-ml-fno/start/data/#hydro-only-and-pair-files)). The config keys choose what a run reads; they are the same in `train.py`, `resume.py`, `evaluate.py` and `eta_profile_precheck.py`:

```yaml
h5_key: arr_bg      # arr (default) | arr_bg | both | [arr_bg, arr]
unique_bg: null     # drop reused backgrounds; null = on for arr_bg, off for arr
                    #   (per key under both); or {arr_bg: true, arr: true}
group_split: true   # keep every shared background on one side of the train/val cut
```

| Goal                                    | Files                                    | Settings                                             |
| --------------------------------------- | ---------------------------------------- | ---------------------------------------------------- |
| bulk hydro (the medium only)            | hydro-only files                         | the defaults                                         |
| bulk hydro from pair files              | pair files                               | `h5_key: arr_bg` (`unique_bg` defaults to on)        |
| medium + jet deposition                 | pair files, or `fast_data` `*_jet` files | the defaults (`h5_key: arr`)                         |
| one jet per background                  | pair files                               | `h5_key: arr`, `unique_bg: true`                     |
| both: the medium alone and medium + jet | pair files                               | `h5_key: both` (each background once, every jet leg) |
| both, one jet per background            | pair files                               | `h5_key: both`, `unique_bg: true`                    |

- **Rows.** Whatever the key, the data come back as one array with the freeze-out vectors of each row's own leg. With `h5_key: both` each leg is a row of its own, the legs of an event together: `bg_0, jet_0, bg_1, jet_1, ...` without reuse; with reused backgrounds a background appears once, followed by every jet on it.
- **Reused backgrounds.** With X-SCAPE's `setReuseHydro` (`run_prod_jet.py --reuse N`), N jet events share one background, and `diag/bg_id` names the first event that used it. `unique_bg` keeps only the events that own their background, so a background is trained on once. With `unique_bg`, `start_event` and `nevents_in` count kept events. Files without `diag/bg_id` are kept whole.
- **Shared-background layout.** Files written with `bg_layout = "shared"` store each background once in `arr_bg_store`, and `arr_bg` is a virtual dataset over it that reads like the full layout. The reader checks that `h5_key` is not the store and that the view still matches it. Copy such files whole: a copy of `arr_bg` alone loses the store and reads zeros.
- **`group_split`** (default on). The two legs of an event, and the jets on one reused background, are identical until the first deposit. The train/validation cut at `int(n_total * train_ratio)` is therefore moved to the nearest row where no background has rows on both sides; the log says `group_split: train/val cut moved A -> B`.
- `evaluate.py` takes `h5_key` and `unique_bg` from the training config unless its own config overrides them, so the held-out split is made of the same kind of events.
- Asking for a key a file does not have (`arr_bg` in a hydro-only file) raises a `KeyError` that lists the evolutions present.

What a row is, for looking up the droplets, the shower or the diagnostics of a training event:

```python
b = EvolutionArray(files, key="both", unique_bg=None)   # arr_bg unique, every arr
b.source_rows()     # [(file, file-local event, 'arr_bg' | 'arr'), ...] per row
b.freezeout()       # (ntau_freezeout, tau_freezeout) per row, from the row's own leg
b.row_groups()      # (rows,) background label per row -> data.split.train_split
b.n_dropped_bg      # {'arr_bg': 4, 'arr': 0}: events left out by unique_bg
```

## Zero frames and training

Every event comes into memory at the full τ length, with exact zeros after its freeze-out. Not reading those frames saves I/O; the zeros still cost memory, host-to-device transfer and model compute. How training treats them depends on the windowing:

| Setting                                                            | What the zeros do                                                                                                                                |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mode: trajectory` (default)                                       | x is u0 repeated, y the frames 1 … T−1, padding included: the model learns to output zero after freeze-out, i.e. it learns the lifetime          |
| `per_sample_start: true` with `skip_freezeout: true` (its default) | every (event, start) window whose target lies past the event's lifetime is dropped; padding costs I/O and memory but no loss                     |
| data-driven normalizers (`etau75_eta_3d`, `etau75_eta_shape_3d`)   | `fit_lazy` averages over events at each τ bin, zeros included; a bin where every event is padding gets a reference of about `eps`, and 0/eps = 0 |

To limit the cost when a few long events set the length, crop the tail with `tauslice: [null, N]`. A trajectory-mode FNO takes a spectral transform over τ, and padding extends that domain: train and evaluate one checkpoint at the same τ length (`ntau: N`, or files repadded to one `choose_ntau`; [Tools](https://glacier-hic.github.io/glacier-ml-fno/data/tools/#repadding)). The windowing modes themselves: [Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md).

## Memory

The reader and the shared batch buffer are what brought the data path's memory down. Measured on the GB10 with `tools/bench_reader.py` (40 events of 64 × 64 × 32 × 112, batch 8 = 1.73 GiB, 2 workers, prefetch 1):

|                              | Peak per worker | Main process | Batches/s |
| ---------------------------- | --------------- | ------------ | --------- |
| FNO4d (`fno4d-final`)        | 7.36 GiB        | 14.5 GiB     | 0.02      |
| glacierfno, `EvolutionArray` | 2.37 GiB        | 4.2 GiB      | 0.39      |

Two loader settings matter as well:

- **`pin_memory`** is on only for a discrete CUDA GPU (`loader.pin_memory: null`, the default). On the GB10's unified memory and on Apple's MPS a pinned batch is a second copy in the memory the GPU uses.
- **`locality_block`** (`loader.locality_block: N`) switches to `BlockBatchSampler`: it shuffles blocks of N contiguous rows and yields contiguous batches within them, so a batch is one sequential read instead of scattered ones. Every row is still visited once per epoch.

`build_dataloaders` prints the batch size and the most host memory the queued batches can take before the first epoch. More on the GB10's memory: [Memory on unified-memory GPUs](https://glacier-hic.github.io/glacier-ml-fno/train/memory/index.md).

## The retired legacy reader

The FNO4d reader, `MultiH5Array` (`reader: legacy`), read whole events and was retired. It is in the tag `fno4d-final` and kept in [`tests/_reference_reader.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/tests/_reference_reader.py) as the oracle: `tests/test_evolution_array.py` and `tests/test_reader_equivalence.py` check that `EvolutionArray` gives the same rows, arrays, freeze-out vectors, groups and event fingerprints.
