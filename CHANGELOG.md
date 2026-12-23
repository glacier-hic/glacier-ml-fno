# Changelog

glacier-ml-fno's releases. They are tagged `glacier-vX.Y.Z`, as in glacier-analysis; the tags of
FNO4d (`0.1` to `0.7.6`, `v0.6.1`) and `fno4d-final`, its last state, stay for its history
([From FNO4d to glacier-ml-fno](https://glacier-hic.github.io/glacier-ml-fno/reference/history/)).

**The 3+1D work is in progress:** no 3+1D model of this repository is validated or published.
The published work is the 2+1D surrogate of D. Stewart and J. Putschke, Phys. Rev. C 113,
014904 (2026), arXiv:2507.23598.

## Unreleased

## 0.6.0 (2026-12-22), tag `glacier-v0.6.0`

**U800_s2 as the default run, one model for several centralities, and prediction on a finer
grid.** For GLACIER 1.4.0, whose Mac wheel installs this glacierfno. An existing run gives the
same result: the new normalization and the refinement are opt-in, and none of the fixes changes
a result.
- **The offered runs** (`glacierfno-fetch`, GLACIER's `glacier-fetch-data fno`): U800_s2 is the
  default (800 training events, the best fields on the 0–10 % test set); U400_s2 and MX400_s1
  (0–10 % and 30–40 %, for 0–40 % by interpolation) are new; U_s2 and MV_s2 stay.
- **A per-event energy scale** (`normalization.event_scale`, opt-in), so that one model serves
  several centralities (the arms MX400 and MX400E).
- **`FnoPredictor(refine=…)`**, opt-in: a prediction on an integer refinement of the training
  grid, without retraining.
- **Fixed:** `glacierfno-selftest` in the Linux image, `glacier-fno-live` on GLACIER 1.3's
  glacier-contrib path, and the version string of a checkout at a release tag.
- **The image builds on `glacier-prod` 1.4.0** (`cu126-v1.4.0`, `cu130-v1.4.0`); its tags are
  `cu126-v0.6.0` and `cu130-v0.6.0`.

### Added

- **U800_s2 is the default run; U400_s2 and MX400_s1 are offered** (`glacierfno.models`,
  `glacierfno-fetch --list`; #25). U800_s2: the four-velocity target on 800 training events of
  Au+Au 0–10 %, the best fields on the 0–10 % test set; `glacierfno-selftest` and the docs name
  it. U400_s2: the same on 400 events. MX400_s1: 400 + 400 events of 0–10 % and 30–40 %, for
  0–40 % by interpolation and not beyond 50 %; its v₂ at 0–10 % is 6 % low, so U800_s2 stays
  the run for 0–10 %. U_s2 and MV_s2 (the earlier default) stay offered. All have MLX weights
  on the OSDF.
- **`FnoPredictor(refine=(kx, ky, keta[, ktau]))`**, opt-in zero-shot super-resolution: a plain
  FNO (`model_type: fno`, torch backend) predicts on an integer refinement of its training
  grid over the same box (cell-centred in x, y, η<sub>s</sub>; τ from the same τ<sub>min</sub>
  in steps dτ/k). The normalizer works on the fine η<sub>s</sub> and τ grid, and the positional
  embedding is shifted so each fine cell gets the coordinate of its centre on the training
  grid. Any other grid is still refused. `tests/test_inference_refine.py`.
- **`normalization.event_scale: input_mean`**: each event's energy channel divided by its mean
  over the τ<sub>0</sub> frame relative to the training set's (geometric mean, fitted from the
  training events' τ<sub>0</sub> frames and saved in `normalizer.npz`), the log of that ratio a
  fifth model input, 0 for an event of typical scale. `event_scale_channel: matter` sets that
  channel only where e > `event_scale_e_min` (0.05 GeV/fm³) at τ<sub>0</sub>, so the vacuum
  enters as without the option; the inverse and the vacuum mask take one scale per event. A model trained on
  one centrality put out the energy of its training set on another (FNO note, 2026-12-19);
  with the scale, the energy channel no longer depends on an event's overall energy, and the
  network reads that energy from the extra channel. Off by default; existing runs and their
  `normalizer.npz` are unchanged. Trajectory training, `model_type: fno`, PyTorch training
  only; inference, evaluation, the vacuum mask, `FnoPredictor` (the live route) and the MLX
  export handle the fifth channel.
- **Arms MX400 and MX400E** (`experiments/larger_check/`): one model on 400 + 400 events of
  Au+Au 0–10 % and 30–40 %, without and with the per-event scale.

### Fixed (from the GB10's check of the 0.5.0 image)

- **`glacierfno-selftest` failed in the Linux image** ("mlx does not import"): it checked MLX
  only. It now checks every backend the environment has: MLX on Metal and the CPU (required on
  a Mac, a note elsewhere), and PyTorch on CUDA and the CPU from `best_model_state_dict.pt`, in
  full fp32. `backend='auto'` must pick MLX on a Mac and PyTorch elsewhere.
- **`glacier-fno-live` in the image** runs PyFnoHydro3d from GLACIER 1.3's
  `/opt/glacier/external/glacier-contrib`, falling back to X-SCAPE's `external_packages/js-contrib`
  on older bases; the image build checks either path, and its `BUILD_INFO.txt` copies the base's
  glacier-contrib line.
- **"glacierfno: 0.5.0 (glacier-v0.4.0-17-g0c10876)"** in a live job's log from a checkout at
  `glacier-v0.5.0`: the release tags are lightweight, which plain `git describe` skips. The
  version string now uses `git describe --tags`, as the image's `BUILD_INFO.txt` already did.
- **"glacierfno: 0.5.0 (None)"** in a live job's log in the image: without a `.git`,
  `FnoPredictor.info['glacierfno_git']` now comes from the image's `BUILD_INFO.txt`
  (its release tag); still None in an installed wheel.

## 0.5.0 (2026-12-18), tag `glacier-v0.5.0`

**The FNO runs on a Mac without PyTorch, and PyTorch inference is fp32 on every GPU.** For
GLACIER 1.3.0, whose Mac wheel installs the FNO by default.
- **`FnoPredictor` on MLX** (`backend='auto'` picks it on a Mac): the network in neuralop_mlx
  on Metal from `best_model.safetensors`, no PyTorch imported; the live FNO route of
  PyFnoHydro3d runs unchanged with it. Checked against CUDA fp32: 3–4e-7 on MV_s2 and U_s2.
- **fp32 PyTorch inference:** cuDNN's default TF32 moved GB10 predictions by ~4e-4; now off
  around the forward pass, so the GB10, the GH200, the CPU and MLX agree to below 1e-6.
- **For GLACIER's Mac wheel:** `glacierfno-export-mlx` (the MLX weights of a PyTorch run, once,
  parity-checked), `glacierfno-fetch` (the offered runs MV_s2 and U_s2 from the OSDF) and
  `glacierfno-selftest`; the training packages in a `train` extra, so the base is inference only.
- **The image builds on `glacier-prod` 1.3.0** (`cu126-v1.3.0`, `cu130-v1.3.0`), whose
  glacier-contrib is pip-installed; its tags are `cu126-v0.5.0` and `cu130-v0.5.0`.

### New

- **`glacierfno-fetch` (`glacierfno.models`)**: the runs offered for inference, MV_s2 and U_s2,
  fetched from the OSDF into a cache (`~/Library/Caches/glacierfno` on a Mac): config,
  normalizer and MLX weights (1.2 GB a run, not the PyTorch checkpoints), the weights checked
  against their export record. GLACIER's Mac wheel calls it as `glacier-fetch-data fno RUN`.
- **`glacierfno-selftest` (`glacierfno.selftest`)**: the FNO inference of an environment in
  seconds, without data: a tiny run through `FnoPredictor`'s MLX backend on Metal and on the
  CPU, the backend choice, PyFnoHydro3d, the cached runs. GLACIER's `glacier-selftest` runs it.
- **`FnoPredictor` on MLX, with no PyTorch** (`backend='auto' | 'torch' | 'mlx'`). On Apple
  silicon the network runs in neuralop_mlx on Metal, from `best_model.safetensors` next to the
  run's `.pt`; the normalization and the physical output are the shared numpy code. `auto`
  (default) takes MLX on a Mac with mlx installed when no `device` is named, so glacier-contrib's
  PyFnoHydro3d runs the live FNO on a Mac unchanged. `glacierfno.data` and the inference path
  import without PyTorch. Checked on MV_s2 and U_s2: MLX against PyTorch fp32 (CPU and CUDA)
  to 3–4e-7 rel. L2; the live route on an M3 Max (5 Au+Au events through PyFnoHydro3d) gives
  the GB10's surfaces exactly from the same evolutions.
- **`glacierfno-export-mlx RUN`** (`python -m glacierfno.export_mlx`): a PyTorch-trained run's
  weights for MLX, once per run. Refuses to write if one forward pass of the two differs by more
  than 1e-5; writes `best_model.safetensors` (or `last_model.safetensors`) and a JSON file with
  the source checkpoint's sha256, the parity and the versions.
- **`glacierfno.model_builder_mlx`**: the MLX model builder, moved from `workflow_mlx/_model.py`
  (which re-exports it), as `glacierfno.model_builder` is for PyTorch.

### Fixed

- **PyTorch inference in full fp32** (`glacierfno.eval.fp32_math`, in `FnoPredictor` and
  `evaluate.py`): PyTorch enables TF32 for cuDNN convolutions by default, and on the GB10
  (cuDNN 9.19, cu130) cuDNN then ran the FNO's channel MLPs and skip convolutions in TF32,
  about 4e-4 rel. L2 in e from fp32 and up to 0.45 % in cells near the switching temperature
  (the "batch size 1 moves single cells by up to 0.6 %" of the live-FNO notes). The GH200
  (cu126) and the CPU were already fp32. Now every device agrees to below 1e-6; no speed cost.
- **The MLX builder's tau/eta embedding scales** (`causal_fno4d_tau_eta`, `loglo_tau_eta`): it
  left `eta_max` at the constructors' 4.0, so the embedding wrapped on glacier's |eta_s| <= 4.84
  grid, unlike the PyTorch builder. Both now call `embedding_scales` (moved to the PyTorch-free
  `glacierfno.embedding`; `glacierfno.model_builder` re-exports it): the recorded value, else the
  eta grid's edge.

### Changed

- **The image's base is `glacier-prod` 1.3.0** (`Dockerfile.train`'s default `cu126-v1.3.0`,
  `docker-train.yml`'s `glacier_tag` `v1.3.0`): GLACIER 1.3 pip-installs glacier-contrib, so the
  image no longer puts PyFnoHydro3d's `python/` on `PYTHONPATH`. An older base (up to
  `20261217-dd5887c`) needs that entry back.
- **The training packages are an extra, `train`** (tensorly, tensorly-torch, opt-einsum,
  scikit-image, matplotlib, psutil, wandb, ruamel-yaml, zencfg, configmypy): the base is what
  inference needs, for GLACIER's Mac wheel. `tools/install/` installs `python[osdf,train]` (and
  `mlx` on a Mac) and the image `train` too, so a training environment is unchanged; by hand,
  `pip install -e "python[osdf,train]"`.
- **Release image tags without `glacier-`:** the next release's images are `cu126-v0.5.0` and
  `cu130-v0.5.0` (the git tag stays `glacier-v0.5.0`; the image name already says glacier-ml-fno).
  The tags up to 0.4.0 (`cu126-glacier-v0.4.0`, ...) stay as they are.

## 0.4.0 (2026-12-17), tag `glacier-v0.4.0`

**Trained models run in GLACIER, one image does it all, and three model options target the
weak points of the 3+1D FNO.**
- **The image:** GLACIER's production image plus PyTorch and glacierfno. It trains, and it
  runs a model as the hydro of a GLACIER job, jets included (`glacier-fno-live`).
- **`FnoPredictor`** runs a trained run from physical input to physical output;
  `training_view` gives it the training's crops and grid. glacier-contrib's PyFnoHydro3d uses
  both, in GLACIER since commit `dd5887c`.
- **Validation tools:** `predict.py` writes prediction files, and the hadronic validation runs
  MUSIC and the FNO through the same freeze-out.
- **New model options**, all off by default:
  - the four-velocity target (`vz_target: four_velocity`, so |v| < 1 by construction);
  - the output gate (`output_gate`);
  - factorized spectral weights (`factorization`, `rank`).
- **Evaluation:** `evaluate.py` scores event by event (about 5 GB per event). There is a
  causality check, a velocity cut in the viewers, and the site covers the Au+Au larger check.

The training defaults are those of 0.2.0, and runs of 0.2.0 load unchanged. `neuralop_mlx` and
the C++ library are unchanged; MLX refuses to train with `output_gate` or `factorization`.

**Requires** pyglacier with `pyglacier.evolution_layout` (GLACIER `main` from `fdc8570`).
Running a model in GLACIER also needs glacier-contrib with PyFnoHydro3d (GLACIER `main` from
`dd5887c`).

**Tests:** on the GB10, 601 passed, 49 skipped and 1 expected failure, without MLX. A one-epoch
smoke test with the three new options ran in 37.8 s. The combined image (cu130) passed
`glacier-fno-check`, one training epoch, and `glacier-fno-live` with and without jets on
the GB10.

**Images:** `ghcr.io/glacier-hic/glacier-ml-fno:cu126-glacier-v0.4.0` and
`:cu130-glacier-v0.4.0`, for amd64 and arm64, built from this tag.
- Each one is `ghcr.io/glacier-hic/glacier-prod:<variant>-20261217-dd5887c` (GLACIER `main` at
  `dd5887c`, not a GLACIER release) plus PyTorch 2.11.0.
- The moving tags `cu126` and `cu130` now point here. 0.2.0's images, which are training-only,
  keep their own tags.

### Changed

- **The image: GLACIER's production image plus PyTorch and glacierfno.** `Dockerfile.train`
  builds on a fixed `glacier-prod` tag (`GLACIER_IMAGE`; the workflow's `glacier_tag`) instead
  of `nvidia/cuda`.
  - It installs PyTorch, glacierfno and the fork into the base's Python. glacierfno goes in
    without its `pyglacier` requirement, since the base's pyglacier, with its compiled core, is
    on `PYTHONPATH`.
  - The base's numpy, h5py, hdf5plugin, PyYAML and pelicanfs stay as they are.
  - New: `glacier-fno-live`, glacier-contrib's `run_fno_live.py`, where `--jets` selects the
    jet user XML.
  - `glacier-fno-check` also checks pyglacier's core and PyFnoHydro3d.
  - The image is about 10 GB, up from 6.3. `/opt/venv` is gone: Python is the base's conda env,
    on the `PATH`.

- **`evaluate.py` scores event by event.** The events are read lazily and scored batch by batch
  (`eval_batch_size`), and each batch is dropped once reduced. Peak memory is now one batch, about
  5 GB per event on the 64 × 64 × 32 × 112 grid, whatever the number of events. Before, every
  event's fields were held in float32 and float64 at once, with their FFTs, and 40 test events ran
  out of memory on the GB10 (121 GB) with either metric backend. The numbers are unchanged:
  with `metric_backend: numpy`, those of `ModelEval`'s `numpy` backend, and with `torch`,
  float32 on the GPU as before, now reduced per batch.
- New batch-by-batch counterparts, each giving its whole-array function's numbers:
  - `glacierfno.eval.iter_inference`, for `run_inference`, which now uses it;
  - `glacierfno.model_eval.StreamingModelEval`, for `ModelEval`;
  - `glacierfno.eval_store.ErrorSummaryAccumulator` and `PredictionsWriter`, for
    `compute_error_summary` and `save_predictions`, which now wrap them;
  - `glacierfno.field_diagnostics.FieldDiagnosticsAccumulator`, for `field_diagnostics`, which now
    wraps it.

  Tests in `tests/test_streaming_eval.py`.

### Fixed

- **vRMSE with `metric_backend: torch`** (and `ModelEval(backend="torch")`): the variance of
  each (x, y) slice is now computed in two passes, mean((t − μ)²). In float32, mean(t²) − μ²
  cancels to noise where a slice barely varies (velocities at the first τ steps), and vRMSE
  came out 80% above the numpy value on 10 Au+Au test events. It now agrees to 2e-6.

### New

- **The four-velocity target** (`normalization.vz_target: four_velocity`): the three velocity
  channels become (u<sup>x</sup>, u<sup>y</sup>, τu<sup>η</sup>) = γ (v<sub>x</sub>,
  v<sub>y</sub>, v<sub>z</sub> cosh η<sub>s</sub> − sinh η<sub>s</sub>).
  - Bjorken flow is 0, and the inverse gives |v| < 1 for any network output.
  - Vacuum cells (e = 0, which the files store at rest) get Bjorken flow; |u| is clipped at 10.
- **The output gate** (`output_gate: all | velocity`, `model_type: fno`,
  `glacierfno.gated_fno.GatedFNO`).
  - One more output channel, through a sigmoid, multiplies the fields, so the network can switch
    the vacuum off, against the Fourier modes' ringing at the fireball's edge.
  - After TC-QGP's gated mask (S. Lee et al., AI4Physics workshop at ICML 2026).
- **Factorized spectral weights** (`factorization: tucker | cp | tt`, `rank`, `model_type: fno`).
  - Rank 0.15 gives 51 M parameters instead of 151 M and a 1.2 GB checkpoint instead of 6.8 GB,
    but the same GPU peak (31.2 GB on the GB10), because the activations dominate.
  - Trains in PyTorch only. MLX runs such a model (densified on loading) and refuses to train
    it, as it refuses `output_gate`.

  A one-epoch smoke test with all three, the vacuum mask and one-sided H1: 37.8 s on the GB10
  (36.4 s plain). The model loads through `FnoPredictor`, and its predictions have no speed at
  or past c.

- **The site on the Au+Au larger check and GLACIER's 3+1D FNO hydro.**
  - *Choosing a model* recommends `fno` with the vz − tanh η target, one-sided H1 and the vacuum
    velocity mask (arm MV), with the larger check's results.
  - *How it fits with GLACIER* covers glacier-contrib's PyFnoHydro3d: a job's hydro, with
    MATTER + LBT in its medium; the live route; the file route.
  - *Remote data* has the trained runs on the OSDF.
  - *Evaluation* has the hadronic validation's results.
  - The links to GLACIER's site go to its new Contribs pages.
  - The data-pipeline diagram is split in two.
- **`FnoPredictor.training_view(grid, shape)`** and `glacierfno.inference.training_slices`:
  the training's crops, the cropped grid and the number of frames for a source, for a caller that
  reads the initial frame itself. glacier-contrib's PyFnoHydro3d uses it to run the FNO live in a
  GLACIER job (`LiveFnoEvolution`, hadronic validation phase B1), bit for bit equal to
  `predict.py`'s file at the same batch size. `predict_source` and `write_prediction` use it too.
- **`glacierfno.inference.FnoPredictor`: a trained run as a predictor.** `from_run(run_dir,
  checkpoint=...)` loads it as `evaluate.py` does; `predict(ic)` takes the physical τ<sub>0</sub>
  frame alone (no truth) and returns the physical evolution, frame 0 the input: the
  normalization, the `minus_tanh_eta` vz target, the domain padding and the trajectory input stay
  inside. The grid's τ and η axes are checked against the training's, `limit_speed` and
  `fill_vacuum` are off unless asked for, and `info` records the run, the checkpoint, what was
  applied and the versions. For the hadronic validation (prediction files, and the live source of
  glacier-contrib's PyFnoHydro3d), so that evaluation, exported files and the contrib share one
  code path. Every model type (`fno` with and without domain padding, `causal_fno4d`,
  `causal_fno4d_tau_eta`, `loglo_tau_eta`) and every normalization, with the training's
  xy/η/τ slices; the config is read from `checkpoints/config.yaml` or the run's `train.yaml`.
  Trajectory-trained runs only (a one-step model needs a rollout); downsampled runs are refused
  for now. On the trained runs (smoke B0, C0, C1, P1h; larger check B0_s2, MP_s1, MV_s2) it gives
  `evaluate.py`'s stored predictions bit for bit for the same batches. Tests in
  `tests/test_inference.py`.
- **Hadronic validation: `glacierfno.hadronic` and `notebooks/hadronic_comparison.ipynb`.** The
  per-event observables of the hadron and smooth Cooper–Frye files that glacier-contrib's
  PyFnoHydro3d writes from MUSIC's and the predictions' evolutions of the same events (charged
  dN/dη, identified spectra, dN/dy, ⟨pT⟩, v2 and v3 from the event plane and noise free, Ψ_n,
  dN/d(φ − Ψ2), the surface checks), each event's sampling errors from its iSS samples, cached
  per folder (recomputed when the observables change) and paired by event; the notebook compares
  MUSIC with the baseline and the best model of the larger check, with the events as the
  independent units of every average and paired errors for the ratios. Tests in `tests/test_hadronic.py`.
- **`workflow_torch/predict.py`: prediction files.** For each production file, the run
  predicts every event (or `--events`) from its own τ<sub>0</sub> frame and writes one file in the
  same layout (`glacierfno.inference.write_prediction`, with `pyglacier`'s `FnoH5Writer`):
  physical units, frame 0 the source's, the source's production attributes kept, the run and
  checkpoint in `fno_info`, per-event diagnostics in `diag/`. MV_s2 on test file 0001: the same
  numbers as `evaluate.py`'s stored predictions, bit for bit. Tests in
  `tests/test_predict_files.py`.
- **`build_model` moved into the package** as `glacierfno.model_builder`; `workflow_torch/_model.py`
  re-exports it, so train.py and resume.py are unchanged. `evaluate.py` loads the normalizer and
  the model through `glacierfno.inference` (`load_normalizer`, `load_run_model`), and
  `iter_inference` and the predictor share the physical reconstruction (`physical_prediction`).
- **Velocity cut in the viewers** (`EvalPredictions.v_cut`): a run trained with
  `vacuum_velocity_mask` opens with a cut at its e_min, read from the training config in
  `predictions.h5`. Its velocities below the cut were never trained (MV_s2's vx error 0.11
  there against 0.005 above). Slices and contours blank them, η profiles leave them out,
  error maps and tables count them as 0, and every such figure says "velocities only where
  true e ≥ e_min". A comparison uses the largest cut of its runs for all. `evaluate.py`:
  `error_summary_v_cut` (default `auto`, the training's e_min) and `vacuum_fill` (Bjorken
  velocities where the predicted e is below it; `glacierfno.eval.fill_vacuum`).
- **Causality check in `evaluate.py`:** `metrics_eval.json` reports the fraction of predicted
  |v| > 1 in matter (true e above `active_threshold`), in vacuum and overall, and the largest
  |v| in matter (`causality`). A baseline `fno` predicts |v| > 1 in 10% of the matter cells of
  the Au+Au test set. `velocity_limit: v_max` (off by default) scales such velocities down to
  v_max, keeping their direction, before scoring and storing. `glacierfno.eval.limit_speed`
  does the same for any prediction, as needed before building u^μ.
- `experiments/larger_check/`: 4 arms × 2 seeds on the AuAu_0_10_v1 production (160 training,
  40 validation and 40 independent test events), with `run_all.sh` (upload to the OSDF) and
  `lambda_run.sh` (training image on a cloud GPU, two jobs per GPU, OSDF login and upload
  check, Lambda's guest agent).

## 0.2.0 (2026-12-16), tag `glacier-v0.2.0`

Fixes for the open residuals of the 3+1D FNO (the vz bias odd in η<sub>s</sub>, the early-τ excess)
found in a 2×2 smoke test: the vz − tanh(η<sub>s</sub>) target and the one-sided H1 loss. Options for
the next tests (domain padding, a vacuum-velocity mask, the checkpoint metric), field diagnostics,
stored predictions and two evaluation viewers, the training image, and the learning-rate schedule.
The new options are off by default. One default changed: the learning-rate schedule now follows
`n_epochs` (Changed, below), so a run longer than 30 epochs is not identical to one with 0.1.0.
`neuralop_mlx` and the C++ library are unchanged (still 0.1.0).

**Requires** `pyglacier` with `pyglacier.evolution_layout`, as 0.1.0: GLACIER `main` from commit
`fdc8570`.

**Tests:** on the GB10, 537 passed, 49 skipped, 1 expected failure (without MLX; the expected failure is the `fast_data` deposit, as in 0.1.0). The MLX suite with the `mlx[cpu]` wheel and a
Mac (Metal) run were not repeated for this release; the MLX side of `h1_periodic`, `lr_schedule`
and `best_metric` is covered by the tests that run without MLX and by syntax checks.

**Images:** `ghcr.io/glacier-hic/glacier-ml-fno:cu126-glacier-v0.2.0` and
`:cu130-glacier-v0.2.0` (amd64 and arm64), built from this tag.

### New

- **The training image** `ghcr.io/glacier-hic/glacier-ml-fno:cu126` and `:cu130`, amd64 and
  arm64 (`packaging/container/Dockerfile.train`, built and pushed by the manual workflow
  `docker-train.yml`): PyTorch 2.11.0 with its CUDA wheels, glacierfno and the fork at a fixed
  commit, pyglacier's Python parts, Google Cloud Storage, and the OSDF by hand as well as in the
  workflow (`glacier-osdf`, glacier's `js_osdf.py`; the `pelican` CLI). Commands
  `glacier-fno-init`, `glacier-fno-check`, `fno-train`, `fno-resume`, `fno-evaluate`.
- **`lr_schedule`** (PyTorch and MLX): `cosine` (one decay over `n_epochs`), `cosine_restarts`
  (warm restarts with `period` and `period_mult`) or `cosine_fixed` (the old fixed period of
  30); `glacierfno.lr_schedule`.
- **`normalization.vz_target: minus_tanh_eta`**: train on vz − tanh(η<sub>s</sub>), which removes the
  jump of the Cartesian vz at the periodic η<sub>s</sub> wrap; saved in `normalizer.npz`.
- **`h1_periodic`** (PyTorch and MLX): per-axis choice of periodic or one-sided finite
  differences in the H1 training loss; neuralop's periodic default differences the two ends of
  the η<sub>s</sub> and τ axes (`glacierfno.h1_periodic`). The default is unchanged.
- **`seed`** in `train.py`: seeds Python, NumPy, torch and the window sampler.
- **`best_metric`** (PyTorch and MLX): the validation loss that picks the best checkpoint,
  `l2` (default, as before) or `h1`.
- **`vacuum_velocity_mask`** (PyTorch, trajectory windowing): leave vx, vy, vz out of the
  training and validation losses where the true e < `e_min` (`glacierfno.vacuum_mask`).
- **`domain_padding`** for `model_type: fno` (`_model.py`): neuraloperator's padding inside
  the network, per axis `[x, y, eta, tau]`, so the periodic wrap of the Fourier layers falls
  in unscored cells.
- **Looking at predictions:** `save_predictions` in `evaluate.py` writes `predictions.h5`
  (prediction and truth in physical units, with the grid, of the first 10 scored events;
  N or `all` for more; `glacierfno.eval_store`); `error_summary.{npz,json}`, always written,
  holds error maps, per-event errors and the worst cells of all scored events;
  `glacierfno.eval_plots` draws slices, CDF contour overlays, error maps and the diagnostics
  curves of one or several runs; `notebooks/eval_viewer.ipynb` (Jupyter) and `notebooks/eval_viewer.py`
  (marimo, the `viewer` extra) are viewers over them. `save_figures` adds `contours.png` and `error_map.png`. Replaces FNO4d's
  `eval_model/` and `eval_model_web/` viewers.
- **Field diagnostics** in `evaluate.py` (`field_diagnostics:`, `glacierfno.field_diagnostics`):
  the vz bias split into its odd and even parts in η<sub>s</sub>, entropy and energy per τ slice,
  transverse power, freeze-out cells.
- **Flow, peak and edge diagnostics** in `field_diagnostics`: the mid-rapidity radial flow
  (`vr_rel_mid_*`), the net transverse drift, the energy-weighted velocity error per
  component, the peak e and the e at the η edges (`midrap_eta`, `edge_eta`); in the
  viewers' diagnostics and the smoke-test table (`summarize.py --eval-dir`).

### Changed

- **The default learning-rate schedule follows `n_epochs`.** It was `CosineAnnealingLR(T_max=30)`
  whatever the run length, so a run longer than 30 epochs saw the rate rise again (a 60-epoch
  run ended at the full rate). A 30-epoch run is unchanged; `lr_schedule: {name: cosine_fixed}`
  restores the old curve for any length.

### Fixed

- The evaluation page listed the fourth `per_field` channel as vη; it is vz.

## 0.1.0 (2026-12-15), tag `glacier-v0.1.0`

The first release as glacier-ml-fno: FNO4d (`fno4d-final`) moved to glacier-hic, restructured as
the package `glacierfno` on GLACIER's file format, with a website. Models, losses and
normalizations are FNO4d's; the training defaults changed (the full grid, `eta_max` from the
grid), so a run is not bit-identical to one with `fno4d-final`.

**Requires** `pyglacier` with `pyglacier.evolution_layout`: GLACIER `main` from commit `fdc8570`
(glacier PR #13, after GLACIER 1.2.0). `tools/install/install.sh` installs that commit when the
environment's pyglacier lacks the module. A later release pins a GLACIER release instead.

**Tests:** on the GB10, 463 passed, 48 skipped, 1 expected failure (without MLX); 690 passed,
2 skipped with the `mlx[cpu]` wheel and a built `fno_infer`. On a Mac (Metal), at PR #6
(before the two version tests): 669 passed, 17 skipped. The expected failure is the four-momentum conservation of the `fast_data` deposit in
the Bjorken-flow frame, an open problem.

### New

- **The package `glacierfno`** (`python/glacierfno/`, from `loc_libs/`), with `neuralop_mlx` next
  to it in one `python/pyproject.toml` (extras `osdf`, `gcs`, `mlx`, `test`, `docs`).
  `tools/install/install.sh` makes a venv on top of the active conda environment, on that
  environment's Python, and installs the vendored neuraloperator fork.
- **`EvolutionArray`, a lazy reader on `pyglacier.evolution_layout`**: one HDF5 selection per
  sample, batches read straight into one buffer (in shared memory from a DataLoader worker),
  frames after freeze-out not read, files of different τ length padded. On the GB10 (40 events,
  batch 8 = 1.7 GiB): 2.4 GiB per worker instead of 7.4, 0.39 batches/s instead of 0.02.
- **Remote data:** `data_source: local | osdf | gcs` with `remote_mode: download | stream`,
  uploads with `output_prefix`. The configs train on GLACIER's public Au+Au 0–10 % hydro test
  production on the OSDF, without a login.
- **`workflow_mlx/train.py`,** an MLX training test on the same data path (`fno`, trajectory),
  with a seed and the per-epoch learning rate of `workflow_torch`
  (`neuralop_mlx.training.cosine_annealing`).
- **Cropped and downsampled grids** carry their own origins, spacings and counts into the
  normalizer, the τ/η embedding and the collate (`glacierfno.downsample.effective_grid_params`).
- **`fno_infer`** takes `--seed`, `--input` and `--output`; `tests/test_export_cpp.py` checks the
  export and the C++ library against PyTorch (1e-7).
- **The website** <https://glacier-hic.github.io/glacier-ml-fno/>, in GLACIER's design, with
  `llms.txt`; **`AGENTS.md`** (and `CLAUDE.md`) for AI coding assistants.
- **Release metadata:** this changelog, `CITATION.cff` and `.zenodo.json`; `glacierfno.__version__`.

### Changed

- **Layout:** `python/` (the packages), `external/neuraloperator-4d-2.0.0/` (the fork,
  unchanged inside), `cpp/neuralop_mlx_cpp/`, `tools/`, `docs/` (guides; plans and results in
  `docs/notes/`). Existing checkpoints load: they reference no `loc_libs` module.
- **Config keys:** `data_source: gcs_download` → `gcs` with `remote_mode: download`,
  `gcs_output_prefix` → `output_prefix`, `resume_model_source: gcs_download` → `remote` (the old
  values are still read).
- **The full grid by default:** `xyslice`, `etaslice` and `tauslice` default to the whole axis
  (FNO4d dropped the last bin, meant for its 65 × 65 × 33 files).
- **`eta_max`** of the τ/η models defaults to the value recorded with the model, else the η
  grid's outer edge (the constructor's 4.0 wrapped the embedding on 4.84 and 5.0 grids); a
  warning when a grid outgrows `eta_max` or `tau_max`.
- **`repad_h5`** forwards to `pyglacier.fno_h5_writer`.

### Fixed

- **MLX:** the `Trainer` never stepped its scheduler (a constant learning rate); it now sets the
  rate per epoch and resumes the schedule with `start_epoch`.
- **C++:** the library did not build (the FNOTauEta weight loader); its grid embedding was
  spaced by (hi − lo)/(n − 1) instead of neuraloperator's (hi − lo)/n, 1e-3 off; `--cpu` is the
  matmul contraction, still on the GPU, and now says so.
- **Export:** `export_weights.py` passed `load_from_torch`'s arguments in the wrong order, and
  built its MLX model with arguments neuralop_mlx does not take.
- **Evaluation:** the fourth channel is labelled `vz` (the files hold Cartesian velocities),
  not `vη`.
- **Resume** from a periodic checkpoint restores the optimizer and the scheduler and continues
  at the checkpoint's epoch (one epoch was skipped).
- **macOS:** streamed remote sources run without DataLoader workers (forked workers crash in
  Network.framework).

### Removed

All in the tag `fno4d-final`: the older training and evaluation trees (`train/`, `train_gcs/`,
`train_generic/`, `train_torch/`, `eval_model/`, `eval_model_web/`), the ROOT tools and reader,
the Zarr source, S3 support, `cloud_util/`, `workflow_fastdata/`, FNO4d's MkDocs site, and the
legacy reader (`reader: legacy` raises; it is kept as `tests/_reference_reader.py`, the oracle the
reader tests compare against).
