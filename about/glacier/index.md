# How it fits with GLACIER

Three repositories share the work between a MUSIC evolution and a trained model running in X-SCAPE: GLACIER produces the evolutions and owns their file format, glacier-ml-fno reads them and trains the models, and glacier-contrib runs the models inside the framework. This page shows how data and models move between them, what the file-format contract is, and which version of GLACIER's Python package the training code is pinned to.

## The three repositories

| Repository                                                        | Package                                  | Role                                                                                                                                                                                                                 |
| ----------------------------------------------------------------- | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [glacier](https://github.com/glacier-hic/glacier)                 | `pyglacier`                              | produces the training data (MUSIC hydro on the GPU, hydro-only files and background/jet pair files) and owns their format: `pyglacier.evolution_layout` describes the files for readers                              |
| **glacier-ml-fno**                                                | `glacierfno`, `neuralop`, `neuralop_mlx` | reads the files lazily, trains and evaluates the models                                                                                                                                                              |
| [glacier-contrib](https://github.com/glacier-hic/glacier-contrib) | `pyfnohydro3d`, `pyfnohydro`, FnoHydro   | runs trained models inside X-SCAPE: the 3+1D models of this repository with `PyFnoHydro3d` (it imports `glacierfno.inference`); the 2+1D models with `PyFNOHydro` from Python and `FnoHydro` in C++ through LibTorch |

## The data flow

```mermaid
flowchart LR
  subgraph G["GLACIER"]
    P["productions<br/>prod_hydro · prod_jet<br/>(MUSIC4GPU)"]
  end
  P -->|"HDF5 evolutions<br/>arr, arr_bg"| O[("OSDF<br/>osdf:///fno4hic")]
  P -->|"local files"| L[("disk")]
  subgraph M["glacier-ml-fno"]
    R["EvolutionArray<br/>(pyglacier.evolution_layout)"] --> T["train.py<br/>evaluate.py"]
  end
  O -->|"download or stream"| R
  L --> R
  T --> C[("checkpoint<br/>+ normalizer.npz")]
  C -->|"output_prefix:<br/>upload"| O
  subgraph X["glacier-contrib, in X-SCAPE"]
    F["PyFnoHydro3d<br/>(FnoPredictor)"]
  end
  C --> F
  F --> J["SurfaceFinder, iSS<br/>(bulk hadrons)"]
  F -- "medium" --> E["MATTER + LBT<br/>(jets)"]
```

1. **GLACIER's productions write the evolutions.** `prod_hydro` writes one MUSIC evolution per event (`H5BulkWriter`); `prod_jet` writes background/jet pairs (`PairH5Writer`): `arr` with the jet's deposited energy, `arr_bg` without it, on the same initial condition. Both resample MUSIC's evolution onto a fixed output grid; the format is described on GLACIER's [2+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno/#training-data-from-the-productions) page, section *Training data from the productions*.

1. **The files go to the OSDF or stay on disk.** GLACIER shares productions in the public namespace `osdf:///fno4hic`, which reads without a login ([Data on the OSDF](https://glacier-hic.github.io/glacier/run/osdf/)). The test production this repository trains on by default is `osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro`.

1. **glacier-ml-fno reads them** with `EvolutionArray`, downloaded once into a cache or streamed by byte range ([Data pipeline](https://glacier-hic.github.io/glacier-ml-fno/data/index.md)), and trains and evaluates a model ([Train and evaluate](https://glacier-hic.github.io/glacier-ml-fno/train/index.md)).

1. **The run's outputs** (the checkpoints, `normalizer.npz`, the logs) stay in `model_dir` and `odir`, or are uploaded with `output_prefix` to the OSDF (through GLACIER's `js_osdf.py`) or to Google Cloud Storage ([Remote data](https://glacier-hic.github.io/glacier-ml-fno/data/remote/index.md)).

1. **glacier-contrib runs a model in X-SCAPE.** PyFnoHydro3d loads a run's best or last checkpoint through [`FnoPredictor`](https://glacier-hic.github.io/glacier-ml-fno/api/eval/index.md) (the normalization and the vz target undone, the training's crops and grid from `training_view`) and checks that the grid matches the training's. It runs a model three ways:

   - **as the hydro of a GLACIER job** (`<Hydro><CustomModuleFnoHydro3d>`, `run_fno_live.py`): 3D MC-Glauber strings, deposited by the module's own MUSIC to τ = 0.5 fm/c, then the FNO; its evolution is the medium for iSS and for MATTER and LBT (jets, with the jet user XML; the medium does not respond to the jet). With the training production's seeds it draws the same events, and the FNO's input equals the training file's first frame bit for bit;
   - **live from stored events** (`LiveFnoEvolution`): each event's first frame read from a MUSIC file and predicted on the GPU;
   - **from prediction files** of [`predict.py`](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/#prediction-files).

   All three go through the same SurfaceFinder and iSS, which is how the models are validated against MUSIC ([Hadronic validation](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/#hadronic-validation)). How to run it, with timing and GPU memory: GLACIER's [3+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno3d/). The 2+1D models of the FNO4d paper run in `PyFNOHydro` and the C++ `FnoHydro` ([2+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno/)). The overview on GLACIER's side: [Contribs](https://glacier-hic.github.io/glacier/contribs/) and [Python and machine learning](https://glacier-hic.github.io/glacier/about/python-ml/).

## The format contract: `pyglacier.evolution_layout`

What a file looks like is defined once, next to the writers, in GLACIER's [`pyglacier.evolution_layout`](https://glacier-hic.github.io/glacier/python/api/bulk/). It holds facts about the files and no reading policy:

| It says                             | Details                                                                                                                                                                                                        |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| which datasets hold which evolution | `arr` (a hydro file's evolution, or the jet leg of a pair file), `arr_bg` (the background leg); both `(nevents, 4, nx, ny, neta, ntau)`, channels (e, vx, vy, vz); `key="both"` stands for `("arr_bg", "arr")` |
| the freeze-out vectors of each      | `ntau_freezeout`, `tau_freezeout` and their `_bg` counterparts                                                                                                                                                 |
| the freeze-out convention           | root attribute `freezeout_convention_id`: `frames_written` (GLACIER's writers) or `legacy_plus_one` (one more; the FNO4d data files, and any file without the attribute)                                       |
| the grid                            | the root attributes `nx ny neta x_min y_min eta_min dx dy deta tau_min dtau ...`                                                                                                                               |
| shared backgrounds                  | with X-SCAPE's `setReuseHydro`, `arr_bg_store` holds each background once and `arr_bg` is a virtual row view over it; `diag/bg_id` names the event that owns each background                                   |

GLACIER's tests write a small file with each of its writers and read it back through this module, so a change of format shows up there first. The reader of this repository, [`EvolutionArray`](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md), takes everything it needs to know about a file from the same module, and so does GLACIER's own reader, `pyglacier.pair_h5.PairFile`. Two of the file tools here forward to GLACIER as well: `python -m glacierfno.repad_h5` runs `pyglacier.repad_h5`, and old files are rewritten with `python -m pyglacier.rechunk_h5` ([Downsampling, repadding, rechunking](https://glacier-hic.github.io/glacier-ml-fno/data/tools/index.md)).

## The pinned pyglacier

`pyglacier` is a dependency of `glacierfno` (it is listed in `python/pyproject.toml`) but is not on PyPI. [`tools/install/install.sh`](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md) therefore decides where it comes from:

1. If the environment's `pyglacier` has `pyglacier.evolution_layout` (a glacier checkout of `main` since glacier PR #13, for example the one GLACIER's `js_fno` environment installs editable), it is used as it is.
1. Otherwise the script installs glacier's `python/` at the commit it pins, `PYGLACIER_PIN="fdc8570f487976c65582ac453db4c8731b928ddf"` (the merge of glacier PR #13, *evolution-layout*), until a glacier release carries the module.

```bash
python -c "import pyglacier, pyglacier.evolution_layout; print(pyglacier.__file__)"
```

shows which one you have.

## From FNO4d to glacier-ml-fno

This repository was FNO4d. Its last state is the tag `fno4d-final`, which still has what the cleanup removed: ROOT input, the legacy reader (`MultiH5Array`, kept in `tests/_reference_reader.py` as the test oracle), the older training scripts (`train_torch/`, `train_gcs/`, `train_generic/`) and the MLX training scripts. The productions that write the training data used to be in js-contrib, X-SCAPE's contrib package up to GLACIER v1.9; they are in GLACIER now. The full story: [From FNO4d to glacier-ml-fno](https://glacier-hic.github.io/glacier-ml-fno/reference/history/index.md).

## Next steps

- [Get started](https://glacier-hic.github.io/glacier-ml-fno/start/index.md): install, and train on the test production.
- [The reader](https://glacier-hic.github.io/glacier-ml-fno/data/reader/index.md): how `EvolutionArray` reads the files.
- GLACIER's [3+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno3d/): running a model in a GLACIER job.
