# Larger check: the smoke-test fixes on 200 events, scored on an independent test set

The 2×2 smoke test (`experiments/smoke_2x2/`, 32 training events) pointed at a main
setup: the plain `fno` with vz − tanh(η_s) as the target and one-sided H1-loss differences
at all four edges (its run P1hxy). It also had too few events to separate a few-percent
effect from seed noise (the v_r spread between two seeds was 3.5 points). This check
repeats the comparison on five times as many training events, with two seeds per arm,
and scores on events that played no part in training or in picking the checkpoint.
Background and the reasoning are in the running note "Glacier FNO improvements".

## Arms

| arm | model | vz target | H1 differences | extra | question |
|---|---|---|---|---|---|
| B0 | `fno` | raw | periodic (default) | | the baseline |
| M | `fno` | vz − tanh(η_s) | one-sided, all axes (`h1_periodic: false`) | | the main setup |
| MP | as M | | | `domain_padding: {eta: 0.125, tau: 0.0625}` | does padding the hidden channels against the η/τ wrap help further? |
| MV | as M | | | `vacuum_velocity_mask: {e_min: 0.05}` | does leaving near-vacuum velocities out of the loss help vx, vy? |

Each arm runs with seeds 1234 (`_s1`) and 5678 (`_s2`): eight runs. The arm files differ
only in the block at their end (`diff B0.yaml M.yaml`). Everything else is the smoke
test's: trajectory mode, `etau75_3d`, hidden 16, n_modes [32, 32, 16, 16], batch 1,
lr 8e-3. Two things changed. There are 60 epochs with one cosine decay over them. The
best checkpoint is still picked by validation L2 (`best_metric: l2`): in the smoke test,
L2 and H1 picked checkpoints that differed by 0–3.5 %.

## Data

GLACIER Au+Au 0–10 % hydro, production `AuAu_0_10_v1` (glacier v1.2.0-13), 64 × 64 × 32 × 112,
on the OSDF at `osdf:///fno4hic/RHIC/hydro/AuAu_0_10_v1/`. On the GB10 there is a local copy
in `~/prod/hydro/AuAu_0_10_v1/`. `PRODUCTION.md` there has the commands, seeds and checks.

| set | files | events | used for |
|---|---|---|---|
| `train/` 1–32 | 32 | 160 | training |
| `train/` 33–40 | 8 | 40 | validation: picks the best checkpoint (`train_ratio: 0.8`, file order) |
| `test/` | 8 | 40 | the score (`eval_input_files`), its own seeds |

No collision appears twice: the seeds are all different, and `check_overlap.py` found no
repeated event. `evaluate.py` checks again (`eval_overlap: exclude`) and records the
result in `metrics_eval.json`.

## Running

From the repository root, in the activated environment (AGENTS.md section 1):

```bash
# probe first: 1 epoch on 2 train files and 1 test file, its own run names (_probe)
N_EPOCHS=1 N_FILES=2 TAG=probe DATA=~/prod/hydro/AuAu_0_10_v1 experiments/larger_check/run_all.sh M_s1
# the eight runs one after another (GB10), or a selection
DATA=~/prod/hydro/AuAu_0_10_v1 experiments/larger_check/run_all.sh
DATA=~/prod/hydro/AuAu_0_10_v1 experiments/larger_check/run_all.sh M_s1 B0_s1
python experiments/larger_check/summarize.py        # the tables again
```

Without `DATA`, the files come from the OSDF, downloaded once into `data/cache`. On a
cloud instance with docker and NVIDIA GPUs, `lambda_run.sh` does everything in the training
image, `cu130-glacier-v0.2.0`. It takes one group of runs per GPU, and each group runs one
after another on its GPU:

```bash
git clone -b larger-check https://github.com/glacier-hic/glacier-ml-fno.git
bash glacier-ml-fno/experiments/larger_check/lambda_run.sh "B0_s1 B0_s2" "M_s1 M_s2" "MP_s1 MP_s2" "MV_s1 MV_s2"
```

### Expected cost

Measured with the 1-epoch probe on the GB10 (8 training events, 4 loader workers): 4.6 s per
training event for M and MV (31.9 GB peak), 5.9 s for MP (40.8 GB). Scaled to 160 events plus
40 validation events every second epoch; the A6000 at the smoke test's 2.2x the GB10:

| | per epoch | M, MV, B0 run (60 epochs) | MP run | all eight |
|---|---|---|---|---|
| GB10 | ~13 min | ~13 h | ~16.5 h | ~4.5 days, one after another |
| 1x A6000 (48 GB) | ~6 min | ~6 h | ~7.5 h | 4x A6000, two runs per GPU: ~15 h |

The A6000 has 44 GiB usable, enough for MP's 40.8 GB.

## Output

Each run writes `<RUNS_ROOT>/<run>/`, by default `workflow_torch/runs/larger_check/<run>/`
(git-ignored):

| path | content |
|---|---|
| `train.yaml`, `eval_test.yaml`, `eval_val.yaml` | the configs as run |
| `provenance.txt` | git commit and status, torch, CUDA, GPU, image build |
| `train.stdout`, `train.time` | training output; wall time and max RSS |
| `out/` | `training.log`, `metrics.json`, `training_curves.svg` |
| `checkpoints/` | `best_model_state_dict.pt`, `last_model.pt`, `checkpoint_20/`, `checkpoint_40/` (for `resume.py`), `normalizer.npz`, `config.yaml`, `data_manifest.json` |
| `eval_test/` | the test-set score: `metrics_eval.json`, `diag/field_diagnostics.*`, `error_summary.*`, `predictions.h5` (10 events, ~3.8 GB) for `notebooks/eval_viewer.*`, plots |
| `eval_val/` | the same on the 40 validation events, without `predictions.h5` |
| `TRAINED`, `DONE` | the training finished; the run finished |

`run_all.sh` skips a run with `DONE` and evaluates again one with only `TRAINED`. A run
that started but has no `TRAINED` is left alone (resume it with `resume.py` from
`checkpoint_40/`, or use a new `RUNS_ROOT`). Expect about 15 GB per run.

`results/summary.{json,md}` collects the numbers. There is one row per run, and one per
arm with the mean over seeds and, after ±, half the spread between the seeds. An arm
difference smaller than that spread is not a result. The score is the test set
(`eval_test`): nRMSE per field above e = 0.3 GeV/fm³, MaxError, and the field
diagnostics: vz bias, S and E ratios, mid-rapidity v_r, peak e, e at the η edges, and
the e-weighted velocity errors.
