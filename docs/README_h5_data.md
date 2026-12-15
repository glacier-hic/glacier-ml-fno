# HDF5 training data: single and pair files

This covers the kinds of HDF5 file the FNO4d loaders read, how to pick what a training
run reads from them, and how the tau axis is padded, both on disk and once the data is
in memory.

- Loaders: [`glacierfno/data/evolution_array.py`](../python/glacierfno/data/evolution_array.py)
  (`EvolutionArray`, `reader: pyglacier`, the default) and
  [`glacierfno/read_3d_hdf5.py`](../python/glacierfno/read_3d_hdf5.py) (`read_3d_data_hdf5`,
  `MultiH5Array`, `reader: legacy`).
- Pipeline built on top of it: [README_data_pipeline.md](README_data_pipeline.md).
- Tools, all in `glacierfno` and needing only h5py + numpy (and pyglacier):
  - [`repad_h5.py`](../python/glacierfno/repad_h5.py) gives files a common tau length (§6).
  - [`h5_inspect.py`](../python/glacierfno/h5_inspect.py) looks inside a file. It detects the
    format and prints the grid, what each axis means, per-event freeze-out, the ragged
    groups and `diag/`:

    ```bash
    python -m glacierfno.h5_inspect FILE.h5                 # summary + tree
    python -m glacierfno.h5_inspect FILE.h5 --no-tree       # summary only
    python -m glacierfno.h5_inspect FILE.h5 --stats --event 0
    ```
- **FNO4d does not depend on js-contrib.** js-contrib only *produces* some of these
  files. `h5_inspect.py` is vendored from js-contrib (`utils/h5_inspect.py`) and should be
  refreshed from there if the file formats change. `repad_h5.py` (`repad_to`,
  `write_row_view`, `refresh_row_views`, first vendored from PyJetscape `fno_h5_writer.py`)
  now forwards to glacier's `pyglacier.fno_h5_writer`. Last checked against
  js-contrib `22c865f` (2026-10-07): the shared-background layout (§2) is supported,
  `h5_inspect.py` and `fast_data/h5_compression.py` match js-contrib.

---

## 1. The common contract

Every file here has one **evolution** dataset in the FNO4d layout:

```
arr             (nevents, nFeatures=4, nx, ny, neta, ntau)  float32
ntau_freezeout  (nevents,)  int32
tau_freezeout   (nevents,)  float32
root attrs      nFeatures nx ny neta x_min y_min eta_min dx dy deta
                tau_min tau_min_MUSIC dtau  choose_ntau  nevents
```

- Channels are `(energy_density, vx, vy, vz)`. The velocities are **Cartesian lab-frame**
  three-velocities.
- `arr` is rectangular: every event has the same tau length, `choose_ntau`. An event
  that freezes out earlier is **exactly zero** from its last frame onward.
- `attrs['nevents']` must equal `arr.shape[0]`. The loader raises an error if they
  differ.
- `arr` may be compressed with lzf (older files) or Blosc (the default since
  `h5_optim`), and may be mantissa-rounded (`arr.attrs['keep_mantissa_bits']`). Reading
  Blosc needs `hdf5plugin`, which `read_3d_hdf5` imports. See
  [README_h5_optim.md](README_h5_optim.md).

## 2. Data types

### Single files: one evolution per event

| Producer | `format` attr | Contents |
|---|---|---|
| `root2hdf5/root_to_hdf5.py`, `convert_root_to_hdf5` (MUSIC via ROOT; both removed, tag `fno4d-final`) | none (legacy) | `arr` + freeze-out |
| js-contrib PyJetscape `H5BulkWriter` (`jetscape.fast_h5_bulk`) | `xscape/hydro_evolution` | `arr` + freeze-out, MUSIC bulk written directly |
| `glacierfno.fast_data` (formerly `workflow_fastdata/generate.py`) | `fast_data/hydro_evolution` | `arr` + freeze-out. `*_jet` configs add `source/S`, `source/droplets`; in those files `arr` already contains the injected source |

### Pair files: two evolutions per event, same initial condition

| Producer | `format` attr | Contents |
|---|---|---|
| js-contrib FastHydro `PairedH5Writer` | `fast_data/hydro_evolution` | `arr`, `arr_bg`, `source/`, `shower/` |
| js-contrib PyJetscape `PairH5Writer` (`prod_AuAu_0_10_jet`) | `xscape/hydro_evolution` | `arr`, `arr_bg`, `source/droplets` (no `source/S`), `shower/`, `diag/` |

| Dataset | Is | Freeze-out |
|---|---|---|
| `arr` | **jet leg**: the background's IC + the jet's energy deposition (CausalLiquefier) | `ntau_freezeout`, `tau_freezeout` |
| `arr_bg` | **background leg**: identical IC, no jet (pure bulk hydro) | `ntau_freezeout_bg`, `tau_freezeout_bg` |

`arr - arr_bg` is the jet's effect. The two legs are identical frame for frame until the
first droplet deposits. `arr_bg.shape == arr.shape` always holds: the tau axis follows
the longer leg, which is usually the jet leg, so `arr_bg` has a few extra zero frames.

The root attributes `pairing = "bg_jet"`, `arr_is` and `arr_bg_is` describe the legs.
`deposition = "off"` marks a null test, where `arr` is just a second background
evolution.

**Reused backgrounds.** With X-SCAPE `setReuseHydro` (`run_prod_jet.py --reuse N`), N
jet events share one background. PyJetscape writes `diag/bg_id`, the file-local index of
the **first** event that used each background. FastHydro pair files and runs with
`--reuse 1` have one background per event.

**Shared-background layout** (js-contrib `66bc85e`, the default for `--reuse N > 1`;
root attribute `bg_layout = "shared"`). Each background is stored once:

| Dataset | Is |
|---|---|
| `arr_bg_store` | the backgrounds, each in the row of its first event; the other rows are never written |
| `arr_bg_rows` | `(nevents,)` int32: the store row of every event (equal to `diag/bg_id`) |
| `arr_bg` | an HDF5 **virtual dataset** over the store (a "row view"): row i = `arr_bg_store[arr_bg_rows[i]]` |

`arr_bg` reads exactly like the full layout, so the loader needs nothing special. It
checks two things: that `h5_key` is not `arr_bg_store` (whose unwritten rows read as
zeros), and that the view still matches its store (a stale view means an unfinished file
or a store resized by a tool that does not rebuild views; `repad_h5.py` fixes it). If a
file has `arr_bg_rows` but no `diag/bg_id`, `unique_bg` uses `arr_bg_rows`. A copy that
takes `arr_bg` alone (e.g. `h5copy` of the dataset) loses the store and reads zeros:
copy whole files.

**Edge flags** (js-contrib `bb19958`, newer files only):
`diag/{bg,jet}_edge_e_max[_eta]` are the largest energy densities on the output grid's
x/y (eta) faces over all frames, and `diag/{bg,jet}_hit_edge` flags fluid above
freeze-out that reached the edge of the stored box. The loader does not filter on them;
look at them with `h5_inspect.py` before training on a new grid.

**No gridded source.** PyJetscape pair files have `source/droplets` but no `source/S`.
MUSIC evaluates the liquefier per cell and step and never stores a grid of it. A model
trained on `arr` therefore sees energy injected with nothing in its input to explain it.

**Freeze-out convention.** `freezeout_convention_id = "frames_written"` (PyJetscape)
means `ntau_freezeout` is the number of frames written. fast_data and FastHydro files
use the legacy convention, where it is that number + 1. The loader passes
`ntau_freezeout` through unchanged. Training never relies on it: see §5.

## 3. Choosing what to read: YAML settings

Two keys are available in every training, resume, evaluate and precheck script:
`workflow_torch/{train,resume,evaluate,eta_profile_precheck}.py`.

```yaml
h5_key: arr_bg      # evolution to read: arr (default) | arr_bg | both | [arr_bg, arr]
unique_bg: null     # drop reused backgrounds; null = on for arr_bg, off for arr
                    #   (per key under both); or {arr_bg: true, arr: true}
group_split: true   # keep every shared background on one side of the train/val cut
```

| Goal | Files | Settings |
|---|---|---|
| Bulk hydro (medium only) | single files | defaults |
| Bulk hydro from pair files | pair files | `h5_key: arr_bg` (`unique_bg` defaults on) |
| Medium + jet deposition | pair files, or fast_data `*_jet` files | defaults (`h5_key: arr`) |
| One jet per background | pair files | `h5_key: arr`, `unique_bg: true` |
| Both: medium alone and medium + jet | pair files | `h5_key: both` (each background once, every jet leg) |
| Both, one jet per background | pair files | `h5_key: both`, `unique_bg: true` |

- Whatever the key, the data is returned under `dat['arr']`, together with the
  freeze-out vectors that belong to it. Nothing downstream changes.
- **`h5_key: both`** (= `[arr_bg, arr]`) reads each leg as its own row, interleaved
  event by event within each file: `bg_0, jet_0, jet_1, …, jet_14, (next file)` under
  `--reuse 15`, `bg_0, jet_0, bg_1, jet_1, …` without reuse. Every row gets its own
  leg's freeze-out vectors. `dat['row_keys']` says which leg each row is; the manifest
  records it per row as `key`. A plain file has no `arr_bg` and raises.
- **`group_split`** (default on; `train.py`, `resume.py`, `evaluate.py`,
  `eta_profile_precheck.py`). The two legs of an event, and the jet legs on one reused
  background, are identical until the first droplet deposits. The cut at
  `int(n_total * train_ratio)` is therefore moved to the nearest row where no background
  has rows on both sides (`data/split.py`, `MultiH5Array.row_groups()`), and the log says
  `group_split: train/val cut moved A -> B`. The move is less than one group (16 rows
  with `both` and `--reuse 15`). `lazy: true` and `lazy: false` give the same cut (for
  an eager ndarray the groups are read from the files' metadata). Files that share
  nothing are cut as before. `evaluate.py` takes the setting from
  the training config. With `group_split: false`, a background on both sides of the cut
  is a `[WARN]` in the data manifest, and stops the run under `duplicate_check: error`.
  A run resumed with a cut different from its manifest's is warned about.
- `unique_bg` keeps only the events where `diag/bg_id == event index`. That way a
  background is trained on once and cannot appear on both sides of the train/val split.
  Files without `diag/bg_id` are kept whole. An event whose `bg_id` is NaN is kept.
- With `unique_bg`, `start_event` and `nevents_in` count **kept** events.
- `evaluate.py` reads `h5_key` and `unique_bg` from the **training** config unless
  its own config overrides them. That way the held-out split is made of the same events
  the model was trained against.
- Asking for a key a file does not have (e.g. `arr_bg` on a single file) raises a
  `KeyError` that lists the evolutions present.

## 4. How the data is read

```python
from read_3d_hdf5 import read_3d_data_hdf5, MultiH5Array

dat = read_3d_data_hdf5(files, key="arr_bg")          # lazy by default
dat["arr"]              # MultiH5Array, shape (n, 4, nx, ny, neta, choose_ntau)
dat["ntau_freezeout"]   # from ntau_freezeout_bg, for the kept events
dat["h5_key"], dat["unique_bg"], dat["n_dropped_bg"]

m = MultiH5Array(files, key="arr_bg", unique_bg=True)
m[0:8]                  # reads 8 events; dropped events are skipped
m.source_events()       # [(file, file-local index), ...] per row
                        #   -> look up droplets / showers / diag of a training event

b = MultiH5Array(files, key="both", unique_bg=None)   # arr_bg unique, every arr
b.source_rows()         # [(file, file-local index, 'arr_bg' | 'arr'), ...]
b.freezeout()           # (ntau, tau) per row, from the row's own leg
b.row_groups()          # (n,) background label per row -> data.split.train_split
```

- A list of files is treated as **one** logical dataset, concatenated in order.
- `lazy=True` (the default) reads only the events a batch indexes. `lazy=False` loads
  everything at once.
- All files must agree on `nFeatures, nx, ny, neta, choose_ntau`, and on the shape of
  the selected dataset. If only the tau length differs, the error tells you to repad
  (§6).
- In the pipeline: `build_source(paths, h5_key=..., unique_bg=...)` → `FluidDataset` →
  collate. See [README_data_pipeline.md](README_data_pipeline.md).

## 5. Zero padding: on disk and in memory

**Within one file**, the writer grows the tau axis to the longest-lived event, or leg in
a pair file. Every shorter event is zero past its own freeze-out.

**On disk**, those frames are chunks that were never written. They take no space.

**When read**, HDF5 returns the fill value for them, which is exactly `0.0`. So every
event comes into memory at the full length `(4, nx, ny, neta, choose_ntau)`, with
real zeros in the tail. Those zeros cost RAM, host-to-device transfer and model compute
like any other frame. They cost no decompression.

**Each event keeps its own lifetime.** `data.dataset.live_tau_lengths` derives it from
the data itself: `1 + last frame with any non-zero energy density`. It does not use
`ntau_freezeout`. It therefore needs the padding to be exactly zero, which it is. It is
correct for either key (it sees the background's own, shorter lifetime under
`arr_bg`), for either freeze-out convention, and after downsampling.

How training uses the padded frames depends on `windowing`:

| Setting | What the zeros do |
|---|---|
| `mode: trajectory` (default) | x = u₀ repeated, y = steps 1..T-1, **padding included**. The model learns to output zero after freeze-out, i.e. it learns the lifetime. More padding means more zero frames to fit. |
| `per_sample_start: true`, `skip_freezeout: true` (its default) | Read into memory, then every `(event, start)` window whose target lies past the event's lifetime is dropped. The loader prints the dropped fraction. Padding costs I/O and RAM but contributes no loss. |
| data-driven normalizers (`etau75_eta_3d`, `etau75_eta_shape_3d`) | `fit_lazy` averages over events at each tau bin, zeros included. A bin where every event is padding gets a reference of ≈ `eps`, and 0/eps = 0, so it is harmless. |

To limit the cost, crop the tail with `tauslice: [null, N]` when a few long events set
the length.

## 6. Repadding across files

Files from different jobs pad to **their own** longest event, so their `choose_ntau`
differs. `reader: pyglacier` (the default) reads them as they are: the array is as long
as the longest file (or `ntau:`), and frames past a file's end read as 0. `reader: legacy`
(`MultiH5Array`) refuses to concatenate them:

```
ValueError: Dimension mismatch for 'choose_ntau': a.h5 has 95, b.h5 has 106.
  The files have different tau extents; grow them to one with
  `python -m glacierfno.repad_h5 FILES...` ...
```

Fix it once per campaign with [`glacierfno/repad_h5.py`](../python/glacierfno/repad_h5.py):

```bash
python -m glacierfno.repad_h5 run*/*.h5                   # to the largest extent
python -m glacierfno.repad_h5 run*/*.h5 --choose-ntau 120 # to a pinned extent
python -m glacierfno.repad_h5 run*/*.h5 --dry-run
```

```python
from glacierfno.repad_h5 import repad_to
target, changed = repad_to(paths, choose_ntau=None, dry_run=False)
```

It exits with `error: ...` and changes nothing if the files cannot be reconciled
(e.g. their grids differ).

- **Metadata only.** It resizes the tau axis and sets `attrs['choose_ntau']`. No data
  moves and the file does not grow. The new frames are unwritten chunks that read as
  0.0, exactly as in §5. Per-event lifetimes are unchanged.
- **Every tau-carrying dataset grows together**: `arr`, `arr_bg`, `source/S`,
  `source/P_cart`. It finds them by their `tau_axis` attribute, or by name in older
  files. A pair file therefore stays consistent, and either key works afterwards.
- **Shared-background files**: the store `arr_bg_store` is grown and the virtual
  `arr_bg` is rebuilt over it (virtual datasets cannot be resized). Before this was
  vendored, `repad_h5.py` refused these files as "not growable".
- **Mixed campaigns work.** Pair files and single `H5BulkWriter` files can be repadded
  together and trained on together, if their grids match.
- **Only grows.** Shrinking would discard data, so a target shorter than any file is
  refused.
- **Growable vs pinned.** Growable, so a resize works: PyJetscape `H5BulkWriter` /
  `PairH5Writer`, FastHydro `PairedH5Writer`, `glacierfno.fast_data`. Pinned, so the
  file must be rewritten: files from the removed `convert_root_to_hdf5` and
  `root2hdf5/root_to_hdf5.py`, which create `arr` without a `maxshape`, and
  `H5BulkWriter(choose_ntau=N>0)`. `repad_to` says so. (Such files need no repad with
  `reader: pyglacier`.)

**Pick one `choose_ntau` per model.** A trajectory-mode FNO takes a spectral transform
over tau, and padding extends that domain rather than refining it. Train and evaluate a
checkpoint at the same `choose_ntau`. The simplest way is to repad the whole campaign to
one pinned number with `--choose-ntau`. Pinning larger than needed costs no disk space,
only memory and compute, as described in §5.

## 7. Checklist

1. `python -m glacierfno.h5_inspect FILE.h5`: is it a single or a pair file, what is the grid, and does
   it have `diag/bg_id`?
2. Choose `h5_key` (`arr_bg`, `arr` or `both`). For `arr_bg` and `both`, check the
   log line that shows how many reused backgrounds were removed, and the
   `group_split` line that shows where the train/val cut went.
3. `python -m glacierfno.repad_h5 FILES --choose-ntau N`: bring every file of the run
   to one `choose_ntau` (and keep that number for evaluation). With `reader: pyglacier`
   setting `ntau: N` in the config does the same without touching the files.
4. For windowed training, keep `skip_freezeout: true`, so windows targeting padding
   are dropped.
5. `python workflow_torch/check_overlap.py TEST_FILES --against TRAIN_FILES`: data made with
   the same seeds repeat each other's collisions (`data/dAu_25ev_mb.h5` is the first 25 events
   of `dAu_250ev_mb.h5`). Training writes `data_manifest.json` and `evaluate.py` leaves out test
   events that were trained on; see [README_data_overlap.md](README_data_overlap.md).
