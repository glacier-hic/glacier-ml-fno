# The data

The training data are GLACIER's hydro-evolution HDF5 files: MUSIC's 3+1D evolution of each event, resampled onto a fixed grid and written as one array per file, `arr`, of shape `(events, 4, nx, ny, neta, ntau)`. The four channels are the energy density and the three velocity components (e, vx, vy, vz); the axes are x, y, the space-time rapidity ηs and the proper time τ, from the initial condition to freeze-out. The energy density is in GeV/fm³, and the velocities are Cartesian lab-frame three-velocities (the file's `velocity_convention` attribute gives the conversion from MUSIC's Milne flow). The format belongs to GLACIER and is described for readers by `pyglacier.evolution_layout`. This page shows what one file holds; how the files are read is in the [Data pipeline](https://glacier-hic.github.io/glacier-ml-fno/data/index.md) section.

## One file of the test production

`python -m glacierfno.h5_inspect FILE.h5 --no-tree` summarizes a file. For the first file of the test production the quick start trains on:

```text
format   xscape/hydro_evolution v1  (pyglacier.fast_h5_bulk.H5BulkWriter)
events   5 in the file; attrs nevents = 5, nevents_written = 5, complete = True
physics
  system               'Au+Au 200 GeV, b in [0.0, 4.7] fm'
  initial_state_kind   '3dMCGlauber_strings'
  hydro                'MUSIC (music4gpu)'
  T_fo                 0.15
grid (output)
  x    n = 64      -12.206 .. 12.206    step 0.3875
  y    n = 64      -12.206 .. 12.206    step 0.3875
  eta  n = 32      -4.8438 .. 4.8438    step 0.3125
  tau  n = 112         0.5 .. 11.6      step 0.1
grid (MUSIC native)
  x    n = 100         -15 .. 14.7      step 0.3
  ...
arrays
  arr       (event=5, feature=4, x=64, y=64, eta=32, tau=112)
            features: energy_density, vx, vy, vz
freeze-out: ntau_freezeout 93 .. 106, tau_freezeout 9.8 .. 11.1 fm/c
  convention: frames_written
```

| In the file                       | What it is                                                                                                                                                                  |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `arr`                             | the evolutions, `(events, 4, nx, ny, neta, ntau)`, float32; one τ frame per HDF5 chunk, Blosc-compressed                                                                    |
| `ntau_freezeout`, `tau_freezeout` | per event: the frames that hold fluid, and the time the hydro ended; every frame after them is exactly zero (the chunks are never written, and HDF5 returns its fill value) |
| root attributes                   | the grid (`nx ny neta x_min y_min eta_min dx dy deta tau_min dtau`), the freeze-out convention, the production's provenance                                                 |
| `diag/`                           | per-event diagnostics of the production                                                                                                                                     |

An event is 4 × 64 × 64 × 32 × 112 float32 values, 224 MiB uncompressed. The events of a file freeze out at different times; the array runs to the longest, and the shorter events are zero after their last frame. The production's two files hold 10 events, about 590 MB each on disk.

## Hydro-only and pair files

| File       | From                                                  | Evolutions                                                                                                                                                       |
| ---------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| hydro-only | GLACIER's `production/prod_hydro` (`H5BulkWriter`)    | `arr`: one MUSIC evolution per event                                                                                                                             |
| pair       | GLACIER's jet productions (`PairH5Writer`), FastHydro | `arr`: the jet leg, the initial condition plus the jet's deposited energy and momentum; `arr_bg`: the background leg, the same initial condition without the jet |

In a pair file the two legs are identical until the first deposit, and `arr - arr_bg` is the jet's effect on the medium. A run picks the evolution with `h5_key: arr | arr_bg | both` ([The reader](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md)).

## Where to get files

| Where                                                                                       | How                                                                                                                                                                                                                                         |
| ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| the test production, `osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro` (2 files, 10 events) | the default of `workflow_torch/config.yaml`: fetched into `data/cache/` on the first run                                                                                                                                                    |
| other GLACIER productions on the OSDF                                                       | `data_source: osdf`, `input_dir: osdf:///fno4hic/...` ([Remote data](https://glacier-hic.github.io/glacier-ml-fno/data/remote/index.md)); GLACIER's [Data on the OSDF](https://glacier-hic.github.io/glacier/run/osdf/) lists what is there |
| your own production                                                                         | GLACIER's productions write these files directly; `data_source: local`                                                                                                                                                                      |
| Google Cloud Storage                                                                        | `data_source: gcs`, `input_dir: gs://bucket/path`                                                                                                                                                                                           |
| older files (the FNO4d data files, `fast_data` output)                                      | read as they are; rewrite them once with `python -m pyglacier.rechunk_h5` for fast windowed reads ([Tools](https://glacier-hic.github.io/glacier-ml-fno/data/tools/index.md))                                                               |

## Next steps

- [The reader: EvolutionArray](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md): how a batch is read, padding, pair files.
- [Remote data](https://glacier-hic.github.io/glacier-ml-fno/data/remote/index.md): the OSDF, GCS, download and stream.
- [Quick start](https://glacier-hic.github.io/glacier-ml-fno/start/quickstart/index.md): train on the test production.
