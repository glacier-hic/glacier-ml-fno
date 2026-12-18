# From FNO4d to glacier-ml-fno

glacier-ml-fno was **FNO4d**. On 2026-12-14 the repository moved to the glacier-hic organization as [glacier-hic/glacier-ml-fno](https://github.com/glacier-hic/glacier-ml-fno), was restructured to read GLACIER's files through GLACIER's own layout module, and was made public. FNO4d's last state is the git tag **`fno4d-final`** (`d426c17`, 2026-11-07); everything removed in the move is there.

## Timeline

| date            | where                                                 | what                                                                                                                                                                                                                                                                                                                                                                                               |
| --------------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-05-10      | Codeberg, `jhputschke/FNO4d`                          | first commit: the 4D fork of neuraloperator, the MLX port, training scripts                                                                                                                                                                                                                                                                                                                        |
| 2026-05 – 06    | Codeberg                                              | tags `0.1` to `0.7.6`: install scripts, training refactored into `loc_libs` with YAML configs and normalization, GCS data, evaluation metrics, the C++/MLX inference library (#12), τ/η embedding (#15, `0.7`), `CausalFNO4D` (#16), the embedding grid stored with the model (#17, `0.7.5`), downsampling (#18, `0.7.6`)                                                                          |
| 2026-06 – 07    | Codeberg                                              | DataLoader fork safety (#19), the unified data pipeline (#20)                                                                                                                                                                                                                                                                                                                                      |
| 2026-09         | Codeberg                                              | iterative rollout and the `LogLoTauEta` trunk, ported to MLX (#21); `fast_data`, a standalone 3+1D hydro generator, and its comparison with MUSIC (#22, #23, #24); the HDF5 pair files of js-contrib (#25), Blosc-zstd compression (#26), repeated-collision checks (#27)                                                                                                                          |
| 2026-10 – 11    | Codeberg                                              | shared-background pair files, training on `arr`, `arr_bg` or both legs (#28); the `fast_data` liquefier in the Bjorken frame (#29, #30)                                                                                                                                                                                                                                                            |
| 2026-11-07      | Codeberg and the private GitHub repository `FNO4dDev` | the last FNO4d commit, tagged `fno4d-final`                                                                                                                                                                                                                                                                                                                                                        |
| 2026-12-14      | GitHub, `glacier-hic/glacier-ml-fno`                  | the private repository transferred to glacier-hic; cleanup, the `glacierfno` package, the reader on `pyglacier.evolution_layout`; public                                                                                                                                                                                                                                                           |
| 2026-12-15      |                                                       | training on the full grid by default; fixes found while writing this site (below); the first release, `glacier-v0.1.0` ([CHANGELOG](https://github.com/glacier-hic/glacier-ml-fno/blob/main/CHANGELOG.md))                                                                                                                                                                                         |
| 2026-12-15 – 16 |                                                       | the training image (#8); the vz target, the one-sided H1 loss and other training options, field diagnostics and the evaluation viewers (#9); release `glacier-v0.2.0`                                                                                                                                                                                                                              |
| 2026-12-16 – 17 |                                                       | the larger check on Au+Au (#11); `FnoPredictor`, `predict.py` and the hadronic validation (#12); `training_view`, for glacier-contrib's PyFnoHydro3d, which runs a model as the hydro of a GLACIER job (#13); one image to train and to run in GLACIER, on GLACIER's production image (#14); the four-velocity target, the output gate and factorized weights; release `glacier-v0.4.0` (no 0.3.0) |

## What changed in the move

In the order of the commits on `main` after `fno4d-final`:

1. **Housekeeping.** All guides into `docs/`, plans and results into `docs/notes/`, drafts into `docs/addition_drafts/`; the GPL-3.0-or-later license (the vendored fork keeps MIT); the Codeberg Pages workflow removed.
1. **Removed** (all in `fno4d-final`): the older training trees (`train/`, `train_gcs/`, `train_generic/`, `train_torch/`), the older evaluation scripts and web app (`eval_model/`, `eval_model_web/`), the ROOT tools (`root2hdf5/`, `flatSplitTime/`), `cloud_util/`, S3 support, the old MkDocs site, `workflow_fastdata/`, and the experiment configs of `workflow_torch/` (baselines, LOGLO cells). `workflow_torch/` is the trainer and evaluator.
1. **HDF5 only.** The ROOT reader, the Zarr source and the per-event dataset classes left `loc_libs`; `build_source` takes HDF5 files only.
1. **Remote data.** `data_source: local | osdf | gcs` with `remote_mode: download | stream` (`loc_libs/remote.py`, now `glacierfno/remote.py`); the OSDF is the default remote; `output_prefix` uploads a run.
1. **The package `glacierfno`.** `loc_libs/` became `python/glacierfno/` with package imports (168 imports rewritten); `neuralop_mlx/` moved next to it; one `python/pyproject.toml` replaced the root `pyproject.toml`, `loc_libs/pyproject.toml` and the requirements files; the install scripts moved to `tools/install/`. Existing checkpoints reference no `loc_libs` module and still load.
1. **The vendored fork** moved to `external/neuraloperator-4d-2.0.0/`, unchanged inside.
1. **`EvolutionArray`**, the lazy reader on GLACIER's `pyglacier.evolution_layout` (glacier PR #13): one HDF5 selection per slice, batches read straight into one buffer, frames after freeze-out not read, files of different τ length padded with zero frames. It became the default reader, then the only one.
1. **Batches in shared memory.** A DataLoader worker reads each batch into shared memory once; the trajectory input is a stride-0 view, not a repeated copy. The same for MLX.
1. **`repad_h5`** forwards to pyglacier instead of keeping a copy of its logic.
1. **`neuralop_mlx_cpp`** moved to `cpp/`, next to `python/` and `external/`.
1. **`workflow_mlx/train.py`**, a plain MLX training test that brings back the MLX path of the removed `train_generic/train_h5.py` on the new data path, with a `seed` key.
1. **The legacy reader retired.** `MultiH5Array` and `read_3d_hdf5.py` left the package; `reader: legacy` raises. The former reader is kept as `tests/_reference_reader.py`, the independent oracle the reader tests compare `EvolutionArray` against.
1. **The full grid by default.** FNO4d's dAu files are 65 × 65 × 33 (a MUSIC grid with a cell at 0), so the configs and the scripts' defaults dropped the last x, y and η bin. GLACIER's files are 64 × 64 × 32, and the same crop cut them to 63 × 63 × 31. Now `xyslice`, `etaslice` and `tauslice` default to the full axis; `[null, -1]` is for odd grids.
1. **Fixes found while writing this site.**
   - `export_weights.py` passed `load_from_torch`'s arguments in the wrong order; `load_from_torch` now also takes a loaded state dict or checkpoint dict.
   - The MLX `Trainer` never stepped its scheduler, so MLX training ran at a constant rate; it now steps a per-epoch schedule (`cosine_annealing`, as PyTorch's `CosineAnnealingLR`).
   - The fourth channel is labelled `vz`, not `vη`, in `ModelEval` and `evaluate.py`.
   - `eta_max` defaults to the η grid's outer edge (the constructor's 4.0 wrapped the embedding on GLACIER's and FNO4d's grids), and both scales warn when the grid outgrows them.
   - A cropped grid (`xyslice`, `etaslice`, `tauslice`) carries its own origins and counts into the normalizer, the embedding and the collate.
   - A periodic checkpoint resumes with its optimizer and scheduler, at its own epoch (one epoch was skipped before).

The data path before and after, on the GB10 (40 events of GLACIER's Au+Au 0–10 % hydro test production, 64 × 64 × 32 × 112, batch 8 = 1.7 GiB, 2 workers; `tools/bench_reader.py`):

|                                 | peak per worker | main process | batches/s |
| ------------------------------- | --------------- | ------------ | --------- |
| FNO4d (`fno4d-final`)           | 7.36 GiB        | 14.5 GiB     | 0.02      |
| glacierfno, `reader: pyglacier` | 2.37 GiB        | 4.2 GiB      | 0.39      |

## What moved where

| FNO4d (`fno4d-final`)                                                                                                                                         | glacier-ml-fno                                                                                   |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `loc_libs/`                                                                                                                                                   | `python/glacierfno/`                                                                             |
| `loc_libs/data/`                                                                                                                                              | `python/glacierfno/data/`, plus `evolution_array.py`                                             |
| `loc_libs/read_3d_hdf5.py` (`MultiH5Array`)                                                                                                                   | `glacierfno.data.evolution_array.EvolutionArray`; the old reader as `tests/_reference_reader.py` |
| `loc_libs/repad_h5.py` (a copy)                                                                                                                               | `python/glacierfno/repad_h5.py`, forwarding to `pyglacier.fno_h5_writer`                         |
| `loc_libs/read_3d_root.py`, `root_pytorch_loader.py`, `fluid_datasets.py`; `data.RootSource`, `data.ZarrSource`                                               | removed                                                                                          |
| `loc_libs/README_NormFn3d.md`                                                                                                                                 | `docs/README_NormFn3d.md`                                                                        |
| `neuralop_mlx/`                                                                                                                                               | `python/neuralop_mlx/`                                                                           |
| `neuraloperator-4d-2.0.0/`                                                                                                                                    | `external/neuraloperator-4d-2.0.0/`                                                              |
| `neuralop_mlx_cpp/`                                                                                                                                           | `cpp/neuralop_mlx_cpp/`                                                                          |
| `pyproject.toml`, `loc_libs/pyproject.toml`, `requirements-{base,linux,mac,gcs}.txt`                                                                          | `python/pyproject.toml`                                                                          |
| `requirements-s3.txt`, `--s3`                                                                                                                                 | removed                                                                                          |
| `install.sh`, `install_full.sh`, `check_install.sh`, `check_install_full.sh`                                                                                  | `tools/install/`                                                                                 |
| `install_kernel.sh`, `install_marimo.sh`, `setup_nbstripout.sh`                                                                                               | `tools/`                                                                                         |
| `README_*.md`, `PORTING_NOTES.md` (repository root)                                                                                                           | `docs/`                                                                                          |
| `PLAN_*.md`, `DATA_PIPELINE_PLAN.md`, `REORGANIZATION.md`, `RESULTS_fv_vs_music.md`, `README_fv_vs_music.md`, `README_eval_gcs.md`, `README_train_generic.md` | `docs/notes/`                                                                                    |
| `addition_drafts/`                                                                                                                                            | `docs/addition_drafts/`                                                                          |
| `train/`, `train_gcs/`, `train_generic/`, `train_torch/`                                                                                                      | removed; `workflow_torch/`, and `workflow_mlx/train.py` for MLX                                  |
| `eval_model/`, `eval_model_web/`                                                                                                                              | removed; `workflow_torch/evaluate.py`                                                            |
| `root2hdf5/`, `flatSplitTime/`, `cloud_util/`                                                                                                                 | removed                                                                                          |
| `workflow_fastdata/`                                                                                                                                          | removed; the generator itself stays in `python/glacierfno/fast_data/`                            |
| `workflow_torch/config_baseline_*.yaml`, `config_loglo_cell*.yaml`, `config_root.yaml`                                                                        | removed                                                                                          |
| `mkdocs.yml`, `docs/*.md` (snippet pages)                                                                                                                     | removed; this site (`mkdocs.yml`, `docs/site/`)                                                  |
| `.forgejo/`                                                                                                                                                   | removed                                                                                          |

## Config keys that changed

| FNO4d                                                                                                                                           | glacier-ml-fno                                                            |
| ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `data_source: gcs_download`                                                                                                                     | `data_source: gcs`, `remote_mode: download` (the old value is still read) |
| `data_source: gcs_stream` (ROOT only)                                                                                                           | removed; `gcs` with `remote_mode: stream`                                 |
| `gcs_output_prefix`                                                                                                                             | `output_prefix` (the old key is still read)                               |
| `resume_model_source: gcs_download`                                                                                                             | `resume_model_source: remote` (the old value is still read)               |
| `reader: legacy`                                                                                                                                | raises; `reader: pyglacier` is the only reader                            |
| `xyslice` missing: the last x and y bin dropped; `tauslice` missing: the last frame dropped; the configs: `xyslice` and `etaslice` `[null, -1]` | missing means the full axis; the configs: `[null, null]`                  |

Every key now: [Config keys](https://glacier-hic.github.io/glacier-ml-fno/reference/config/index.md).

## Getting old code back

Everything removed is in the tag:

```bash
git show fno4d-final:loc_libs/read_3d_root.py > read_3d_root.py   # one file
git checkout fno4d-final -- eval_model_web                       # a folder, into the work tree
git log --oneline fno4d-final                                    # FNO4d's history
```
