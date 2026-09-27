# HDF5 training data: single and pair files

This covers the kinds of HDF5 file the FNO4d loaders read, how to pick what a training
run reads from them, and how the tau axis is padded, both on disk and once the data is
in memory.

- Loader: [`loc_libs/read_3d_hdf5.py`](loc_libs/read_3d_hdf5.py) (`read_3d_data_hdf5`,
  `MultiH5Array`).
- Pipeline built on top of it: [README_data_pipeline.md](README_data_pipeline.md).
- Tools, all in `loc_libs/` and needing only h5py + numpy:
  - [`repad_h5.py`](loc_libs/repad_h5.py) gives files a common tau length (§6).
  - [`h5_inspect.py`](loc_libs/h5_inspect.py) looks inside a file. It detects the
    format and prints the grid, what each axis means, per-event freeze-out, the ragged
    groups and `diag/`:

    ```bash
    python loc_libs/h5_inspect.py FILE.h5                 # summary + tree
    python loc_libs/h5_inspect.py FILE.h5 --no-tree       # summary only
    python loc_libs/h5_inspect.py FILE.h5 --stats --event 0
    ```
- **FNO4d does not depend on js-contrib.** js-contrib only *produces* some of these
  files. Both tools are vendored from js-contrib (`repad_to` from PyJetscape
  `fno_h5_writer.py`, `utils/h5_inspect.py`) and should be refreshed from there if the
  file formats change.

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
| `root2hdf5/root_to_hdf5.py`, `convert_root_to_hdf5` (MUSIC via ROOT) | none (legacy) | `arr` + freeze-out |
| js-contrib PyJetscape `H5BulkWriter` (`jetscape.fast_h5_bulk`) | `xscape/hydro_evolution` | `arr` + freeze-out, MUSIC bulk written directly |
| `workflow_fastdata/generate.py` (fast_data) | `fast_data/hydro_evolution` | `arr` + freeze-out. `*_jet` configs add `source/S`, `source/droplets`; in those files `arr` already contains the injected source |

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
jet events share one background, so `arr_bg` stores each background N times.
PyJetscape writes `diag/bg_id`, the file-local index of the **first** event that used
each background. FastHydro pair files and runs with `--reuse 1` have one background per
event.

**No gridded source.** PyJetscape pair files have `source/droplets` but no `source/S`.
MUSIC evaluates the liquefier per cell and step and never stores a grid of it. A model
trained on `arr` therefore sees energy injected with nothing in its input to explain it.

**Freeze-out convention.** `freezeout_convention_id = "frames_written"` (PyJetscape)
means `ntau_freezeout` is the number of frames written. fast_data and FastHydro files
use the legacy convention, where it is that number + 1. The loader passes
`ntau_freezeout` through unchanged. Training never relies on it: see §5.

## 3. Choosing what to read: YAML settings

Two keys are available in every HDF5 training, resume, evaluate and precheck script:
`train_torch/*_h5_*.py` and `workflow_torch/{train,resume,evaluate,eta_profile_precheck}.py`.

```yaml
h5_key: arr_bg      # evolution to read: arr (default) | arr_bg
unique_bg: null     # drop reused backgrounds; null = on for arr_bg, off for arr
```

| Goal | Files | Settings |
|---|---|---|
| Bulk hydro (medium only) | single files | defaults |
| Bulk hydro from pair files | pair files | `h5_key: arr_bg` (`unique_bg` defaults on) |
| Medium + jet deposition | pair files, or fast_data `*_jet` files | defaults (`h5_key: arr`) |
| One jet per background | pair files | `h5_key: arr`, `unique_bg: true` |

- Whatever the key, the data is returned under `dat['arr']`, together with the
  freeze-out vectors that belong to it. Nothing downstream changes.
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
differs, and `MultiH5Array` refuses to concatenate them:

```
ValueError: Dimension mismatch for 'choose_ntau': a.h5 has 95, b.h5 has 106.
  The files have different tau extents; grow them to one with
  `python loc_libs/repad_h5.py FILES...` ...
```

Fix it once per campaign with [`loc_libs/repad_h5.py`](loc_libs/repad_h5.py):

```bash
python loc_libs/repad_h5.py run*/*.h5                   # to the largest extent
python loc_libs/repad_h5.py run*/*.h5 --choose-ntau 120 # to a pinned extent
python loc_libs/repad_h5.py run*/*.h5 --dry-run
```

```python
from repad_h5 import repad_to            # loc_libs on sys.path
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
- **Mixed campaigns work.** Pair files and single `H5BulkWriter` files can be repadded
  together and trained on together, if their grids match.
- **Only grows.** Shrinking would discard data, so a target shorter than any file is
  refused.
- **Growable vs pinned.** Growable, so a resize works: PyJetscape `H5BulkWriter` /
  `PairH5Writer`, FastHydro `PairedH5Writer`, fast_data `generate.py`. Pinned, so the
  file must be rewritten: files from `convert_root_to_hdf5` and
  `root2hdf5/root_to_hdf5.py`, which create `arr` without a `maxshape`, and
  `H5BulkWriter(choose_ntau=N>0)`. `repad_to` says so. For ROOT input, convert again with a
  common `--choose-ntau N` or `--global-ntau`.

**Pick one `choose_ntau` per model.** A trajectory-mode FNO takes a spectral transform
over tau, and padding extends that domain rather than refining it. Train and evaluate a
checkpoint at the same `choose_ntau`. The simplest way is to repad the whole campaign to
one pinned number with `--choose-ntau`. Pinning larger than needed costs no disk space,
only memory and compute, as described in §5.

## 7. Checklist

1. `python loc_libs/h5_inspect.py FILE.h5`: is it a single or a pair file, what is the grid, and does
   it have `diag/bg_id`?
2. Choose `h5_key`. For `arr_bg`, check the `n_dropped_bg` line in the log, which shows
   how many reused backgrounds were removed.
3. `python loc_libs/repad_h5.py FILES --choose-ntau N`: bring every file of the run
   to one `choose_ntau` (and keep that number for evaluation).
4. For windowed training, keep `skip_freezeout: true`, so windows targeting padding
   are dropped.
5. `python workflow_torch/check_overlap.py TEST_FILES --against TRAIN_FILES`: data made with
   the same seeds repeat each other's collisions (`data/dAu_25ev_mb.h5` is the first 25 events
   of `dAu_250ev_mb.h5`). Training writes `data_manifest.json` and `evaluate.py` leaves out test
   events that were trained on; see [README_data_overlap.md](README_data_overlap.md).
