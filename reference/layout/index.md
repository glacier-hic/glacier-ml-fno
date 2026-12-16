# Repository layout

What is where in [glacier-hic/glacier-ml-fno](https://github.com/glacier-hic/glacier-ml-fno), one line per directory or group of files. The layout follows GLACIER's: the Python packages in `python/`, vendored code in `external/`, compiled code in `cpp/`, tools in `tools/`, documentation in `docs/`. Where files came from in FNO4d is on [From FNO4d to glacier-ml-fno](https://glacier-hic.github.io/glacier-ml-fno/reference/history/#what-moved-where).

## The tree

```text
python/
  pyproject.toml              the distribution glacierfno: glacierfno + neuralop_mlx, the
                              dependencies and the extras osdf, gcs, mlx (macOS), test, docs
  glacierfno/                 the package
    data/                     the data path: sources.py (build_source), evolution_array.py
                              (EvolutionArray), dataset.py (FluidDataset), collate.py (windowing),
                              loader.py (build_dataloaders), split.py, fingerprint.py
    remote.py                 OSDF and GCS: download, stream, upload
    norm_utils.py, NormFn3d.py, NormFn.py, envelope_basis.py      normalization
    LossFn.py                 CombinedTemporalLoss
    eval.py, model_eval.py, rollout.py                           inference, metrics, rollout
    eval_store.py, eval_plots.py                                 stored predictions, their plots
    training_utils.py, memory_utils.py, parse_training_log.py    run log, checkpoints, memory
    downsample.py, repad_h5.py, h5_inspect.py                    file tools (python -m ...)
    gcs_utils.py              GCS uploads and downloads
    contour_v_plot.py, skinnycontour.py                          FNO4d's plotting (unused)
    fast_data/                MC-Glauber initial state, Milne finite-volume hydro and the
                              CausalLiquefier port; vendored verbatim by glacier-contrib's FastHydro
  neuralop_mlx/               the MLX port: models/, layers/, training/ (Trainer, AdamW, losses),
                              weight_transfer.py, utils.py, its own pyproject.toml
external/
  neuraloperator-4d-2.0.0/    the vendored PyTorch fork of neuraloperator (MIT license, its own
                              pyproject.toml); the 4D changes in doc4dImp/, the models in
                              neuralop/models/ (fno.py, fno_tau_eta.py, causal_fno_4d.py,
                              loglo_tau_eta.py, ...)
cpp/
  neuralop_mlx_cpp/           the C++/Metal inference library: CMakeLists.txt, include/, src/,
                              kernels/spectral_contract.metal, examples/infer.cpp (fno_infer),
                              tools/export_weights.py, third_party/json.hpp, README.md, PLAN.md
workflow_torch/
  train.py, resume.py, evaluate.py                train, continue, score a checkpoint
  config.yaml, config_resume.yaml, config_eval.yaml   their configs
  _model.py                   the model factory (build_model, tau_grid_origin)
  check_overlap.py            are two data sets the same collisions?
  eta_profile_precheck.py     offline projection of the η-profile reference onto the envelope basis
  README.md
workflow_mlx/
  train.py, config.yaml       the plain MLX training test
  _model.py                   the MLX model factory, all five model types
  README.md, PLAN_train_mlx.md                    what exists, the plan for the full workflow
notebooks/
  eval_viewer.ipynb, eval_viewer.py   the evaluation viewer, Jupyter and marimo: slices,
                              contours, error maps and diagnostics of runs' predictions.h5
tools/
  install/                    install.sh, install_full.sh, check_install.sh, check_install_full.sh
  bench_reader.py             memory and speed of the data path
  install_kernel.sh, install_marimo.sh, setup_nbstripout.sh       a Jupyter kernel, marimo, nbstripout
tests/                        the pytest suite (test_*.py; *_test.py are scripts run by hand);
                              _reference_reader.py, the retired legacy reader kept as the
                              oracle the reader tests compare against
docs/
  README_*.md                 the guides: training, data pipeline, HDF5 files, memory, evaluation,
                              metrics, losses, normalization, downsampling, overlap, MLX, ...
  PORTING_NOTES.md            the MLX port, for developers
  notes/                      plans, results and the reorganization roadmap
  addition_drafts/            draft code for models and losses not yet in the package
  site/                       this website's pages (Markdown), assets/ and _tools/
  overrides/                  the site's theme overrides (the GLACIER logo)
mkdocs.yml                    the site's configuration
data/                         local data and the download cache (ignored by git)
README.md, LICENSE            the overview; GPL-3.0-or-later
AGENTS.md, CLAUDE.md          notes for AI coding assistants; CLAUDE.md imports AGENTS.md
pytest.ini                    collect tests/test_*.py only
.gitattributes, .gitignore, .vscode/extensions.json
```

## Notes

- **One distribution.** `pip install -e "python[...]"` installs both `glacierfno` and `neuralop_mlx` (`packages.find` includes `glacierfno*` and `neuralop_mlx*`); the vendored fork is a second editable install, `pip install -e external/neuraloperator-4d-2.0.0`. `tools/install/install.sh` does both ([Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md)).
- **Two `_model.py`.** `workflow_torch/` and `workflow_mlx/` each have one, and the scripts import it after putting their own folder on `sys.path`; a process that has both folders on the path gets whichever comes first. `tests/test_workflow_model_mlx.py` loads the MLX one by explicit path ([Porting status](https://glacier-hic.github.io/glacier-ml-fno/mlx/porting/#the-mlx-workflow-to-come)).
- **Run from the workflow folder.** The configs use paths relative to it (`./out`, `./checkpoints`, `../data/cache`).
- **The tests.** `python -m pytest -q` from the repository root. On the GB10: 451 passed, 45 skipped (the MLX tests, without MLX), 1 expected failure (the four-momentum conservation of the `fast_data` deposit in the Bjorken-flow frame, an open problem). Some tests use the FNO4d sample files in `data/` or the GLACIER test production and skip without them.
- **Ignored by git.** `venv/` (made by the install script), the contents of `data/`, the folders your runs make inside `workflow_torch/` and `workflow_mlx/` (`out/`, `checkpoints/`, ...), logs, `.safetensors` files, and `_site/`, the built site.
