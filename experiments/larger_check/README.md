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
| U | as MV | four-velocity (u^x, u^y, τu^η) | | | the velocity target with \|v\| < 1 by construction: does τu^η improve, are the superluminal cells gone? |
| UG | as U | | | `output_gate: all` | does a learned gate on the fireball support clean the vacuum and the edge? |
| UGT | as UG | | | `factorization: tucker`, `rank: 0.15` | do 3× fewer parameters cost accuracy, or help generalization? |
| UGN | as UG, without `vacuum_velocity_mask` | | | `output_gate: all` | does the gate replace the vacuum mask? |
| U400 | U on 400 training events (v1 + `train2/`) | | | | learning curve: does more data help? |
| U800 | U on 800 training events (v1 + `train2/`) | | | | learning curve; the late-τ flow anisotropy, v2 |
| U800_30_40 | U800's setup on 800 events of Au+Au 30–40 % (`AuAu_30_40_v1`) | | | | another centrality, trained on its own: larger v2, earlier freeze-out |
| MX400 | U on 400 + 400 events of 0–10 % and 30–40 % | | | | one model on two centralities; then tested on 10–20 % and 20–30 % |
| MX400E | as MX400 | | | `normalization.event_scale: input_mean` | does a per-event energy scale stop the output energy from following the training set's? |
| MX400EF | MX400E rerun with the collate fix | | | as MX400E | MX400E_s1 trained on an energy target without the per-event division (in DataLoader workers the target came from the buffer before it): MX400EF is the intended setup |
| MX400EM | as MX400EF | | | `event_scale_channel: matter` | the scale channel only in the input frame's matter cells, 0 in vacuum |
| U400M48T | U400 | | | `n_modes: [48, 48, 24, 16]`, `factorization: tucker`, `rank: 0.15` | more Fourier modes (\|n\| <= 24 of 64 in x, y; <= 12 of 32 in eta_s): does the fine structure the super-resolution ceiling misses come back? |
| U400M64T | U400 | | | `n_modes: [64, 64, 32, 16]`, tucker, rank 0.15 | all the grid's modes in x, y, eta_s |

The second group, U, UG, UGT and UGN, needs glacier-ml-fno 0.4.0 or later (the options
`vz_target: four_velocity`, `output_gate`, `factorization`). It comes from the MV result and
from a fireball-weighted mean relative error (e > 10⁻³ GeV/fm³) on the 40 test events. That
metric put MV's τu^η at about 250 % and found 4–5 % of the cells predicted at or past c. ε and
T were already good: about 6 % and 3 %.

Each arm runs with seeds 1234 (`_s1`) and 5678 (`_s2`): eight runs. The arm files differ
only in the block at their end (`diff B0.yaml M.yaml`). Everything else is the smoke
test's: trajectory mode, `etau75_3d`, hidden 16, n_modes [32, 32, 16, 16], batch 1,
lr 8e-3. Three things changed:

- There are 60 epochs with one cosine decay over them.
- Validation runs every epoch (`eval_interval: 1`, about 1 min per epoch on the GB10). With
  2, the last epoch (59, at the lowest learning rate) would never be a candidate.
- Checkpoints are written for resuming (`checkpoint_freq: 20`, `save_last: true`).

The third group, U400 and U800, is a learning curve of U: 160 (U itself), 400 and 800
training events. U is the best arm of the second group (test nRMSE 0.033); its remaining
error is a 2–6 % shrinkage of the flow anisotropy after τ ≈ 6 fm/c, which shows as a low v2.
The two files differ from `U.yaml` only in their data: `input_dir` is the production's root,
`input_files` lists v1 files 1–32, then `train2/` files 1–48 (U400) or 1–128 (U800), then v1
files 33–40 last, and `train_ratio` (0.90910, 0.95239) puts exactly those last 40 events in
validation. Every size is therefore validated on the same 40 events as U and scored on the
same 40 test events. Epochs stay at 60, so U800 takes 5× U's optimizer steps.

U800_30_40 is U800 on another centrality, Au+Au 30–40 % (`AuAu_30_40_v1`: 840 train + validation
and 40 test events, the grid and tune of `AuAu_0_10_v1`, b in [8.14, 9.40] fm), trained on its
own: files 1–160 train, 161–168 validate, and `U800_30_40.eval_test.yaml` scores its own test
set (`run_all.sh` takes `<arm>.eval_test.yaml` when it exists). Its `DATA` must be that
production's folder; the OSDF default of `run_all.sh` is 0–10 %.

MX400 and MX400E train one model on two centralities (item 1 of the plan in the FNO note):
U400's 400 events of 0–10 % (v1 files 1–32, `train2/` 1–48) and the first 400 of 30–40 %
(files 1–80); they validate on U400's 40 and U800_30_40's 40 validation events (v1 files 33–40,
30–40 % files 161–168), and `MX400*.eval_test.yaml` score the 0–10 % test set; 30–40 %,
10–20 % and 20–30 % are scored afterwards. Their `DATA` is the folder holding both productions,
`AuAu_0_10_v1/` and `AuAu_30_40_v1/`. The two differ only in `normalization.event_scale`:
applied to the other centrality, U800 and U800_30_40 put out the energy of their training
set (+18 % and about −22 % in dN<sub>ch</sub>), and MX400E divides each event's energy by its
own scale and gives the model that scale as a fifth input.

**MX400E_s1 has a known issue.** It was trained before the collate fix (daeab77). In
DataLoader workers the training target kept the energy before the per-event division by
s/s_ref, so the model puts out the energy at the event's own scale. This code's inverse
multiplies that by s/s_ref again: about 2× too high for 0–10 % events, 0.5× for 30–40 %. Use
it only re-inverted (its energy output divided by s/s_ref before the inverse); its
`eval_test/` and `eval_val/` have the error. Re-inverted, it agrees with the truth to about
1 % in energy, as MX400 does. `KNOWN_ISSUE.md` in its OSDF folder says the same. MX400EF and
MX400EM, trained with the fix, replace it; no other arm is affected.

**Outcome (2026-12-20, one seed each, 40 test events per set, hadrons against MUSIC).** All
mixed models interpolate: 10–30 % dN<sub>ch</sub> within about 1 %. MX400EF brings the
0–10 % v<sub>2</sub> from 0.935 (MX400) to 0.993. The scale channel does not extrapolate: at
60–70 % (s/s_ref 0.03–0.31, below the trained 0.40–2.11) MX400EF gives 0.66 of MUSIC's
dN<sub>ch</sub> and MX400EM 0.77, against 1.09 for MX400. Without the channel, one 10 %
class beyond the trained edge costs 1–4 % in dN<sub>ch</sub>, two or more 9–18 %. So the
centrality range comes from the training data; `event_scale` stays opt-in (default off).
Details in the FNO note.

The best checkpoint is still the lowest validation L2 from epoch 0 on (`best_metric: l2`,
no `min_save_epoch`): in the smoke test, L2 and H1 picked checkpoints that differed by
0–3.5 %.

## Data

GLACIER Au+Au 0–10 % hydro, production `AuAu_0_10_v1` (glacier v1.2.0-13), 64 × 64 × 32 × 112,
on the OSDF at `osdf:///fno4hic/RHIC/hydro/AuAu_0_10_v1/`. On the GB10 there is a local copy
in `~/prod/hydro/AuAu_0_10_v1/`. `PRODUCTION.md` there has the commands, seeds and checks.

| set | files | events | used for |
|---|---|---|---|
| `train/` 1–32 | 32 | 160 | training |
| `train/` 33–40 | 8 | 40 | validation: picks the best checkpoint (`train_ratio: 0.8`, file order) |
| `test/` | 8 | 40 | the score (`eval_input_files`), its own seeds |

`train2/` (`AuAu_0_10_v1_train2_0001.h5` … `_0128.h5`, 640 events, 77 GB; same XML, grid
and seed registry as v1, made 2026-12-18) adds the events of U400 and U800.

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
# with an upload of each finished run (glacier-osdf login first; see Upload below)
UPLOAD=osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check DATA=... experiments/larger_check/run_all.sh
```

Without `DATA`, the files come from the OSDF, downloaded once into `data/cache`. On a
cloud instance with docker and NVIDIA GPUs, `lambda_run.sh` does everything in the training
image, `cu130-glacier-v0.4.0` (the first group ran with `cu130-glacier-v0.2.0`). It takes one
group of runs per GPU, and each group runs one after another on its GPU:

```bash
git clone https://github.com/glacier-hic/glacier-ml-fno.git    # main (the code of glacier-v0.4.0 and these arm files)
bash glacier-ml-fno/experiments/larger_check/lambda_run.sh "B0_s1 B0_s2" "M_s1 M_s2" "MP_s1 MP_s2" "MV_s1 MV_s2"
# the second group, e.g. two GPUs with two jobs each:
JOBS_PER_GPU=2 bash glacier-ml-fno/experiments/larger_check/lambda_run.sh "U_s1" "UG_s1 UG_s2" "UGT_s1 UGT_s2" "UGN_s1"
# the learning curve, two queues of two on one GH200, with train2/ downloaded too:
EXTRA_DATA=train2 JOBS_PER_GPU=2 IMAGE=ghcr.io/glacier-hic/glacier-ml-fno:cu126-glacier-v0.4.0 \
  bash glacier-ml-fno/experiments/larger_check/lambda_run.sh "U400_s1 U800_s1" "U400_s2 U800_s2"
# 30-40 %: its data downloaded first into work/data/AuAu_30_40_v1 (train/, test/), mounted:
LOCAL_DATA=work/data/AuAu_30_40_v1 UPLOAD=osdf:///fno4hic/RHIC/models/AuAu_30_40_v1/larger_check \
  JOBS_PER_GPU=2 IMAGE=ghcr.io/glacier-hic/glacier-ml-fno:cu126-glacier-v0.4.0 \
  bash glacier-ml-fno/experiments/larger_check/lambda_run.sh "U800_30_40_s1" "U800_30_40_s2"
```

Each run gets a fresh container, with the GPU's device files passed explicitly. On the
GH200 run of 2026-12-16/17, the two long-lived containers (one per queue) lost the GPU
after about 5 h. That is a known weakness of Docker with the NVIDIA toolkit when the
host's systemd reloads. `train.py` then fell back to the CPU without a word, and about
1.7 h of GPU time was lost. `run_all.sh` now refuses to train without a GPU
(`ALLOW_CPU=1` overrides). `LOCAL_DATA=<dir with train/ and test/>` mounts a local copy
read-only instead of downloading. `N_EPOCHS`, `N_FILES` and `TAG` reach `run_all.sh`, for
a probe.

Before anything else, `lambda_run.sh` installs Lambda's
[guest agent](https://docs.lambda.com/public-cloud/guest-agent/), which sends system
metrics (GPU and VRAM use among them) to the Lambda console, where they stay readable after
the instance is gone. `GUEST_AGENT=0` skips it, and a failed install does not stop the run.

### Expected cost

Measured with the 1-epoch probe on the GB10 (8 training events, 4 loader workers): 4.6 s per
training event for M and MV (31.9 GB peak), 5.9 s for MP (40.8 GB). Scaled to 160 events plus
40 validation events every epoch; the A6000 at the smoke test's 2.2x the GB10:

| | per epoch | M, MV, B0 run (60 epochs) | MP run | all eight |
|---|---|---|---|---|
| GB10 | ~13 min | ~13 h | ~17 h | ~4.8 days, one after another |
| 1x A6000 (48 GB) | ~6 min | ~6 h | ~7.7 h | 4x A6000, two runs per GPU: ~16 h |

The A6000 has 44 GiB usable, enough for MP's 40.8 GB.

Probes on Lambda (3 epochs on 32 events; per-epoch training time of the last epoch):

| GPU | one job | two jobs on the GPU | memory of the pair |
|---|---|---|---|
| H100 SXM5 80 GB, cu126 | M 19.0 s | M + MV 29–30 s each; MP + B0 28.1 / 25.8 s | MP + B0: 80.5 of 81.5 GB (too tight) |
| GH200 96 GB, cu130 | M 11.5 s | MP + B0 19.8 / 17.8 s | MP + B0: 81.5 of 97.9 GB |

On a GH200, two jobs at a time (`JOBS_PER_GPU=2 lambda_run.sh "MP_s1 MP_s2 M_s1 M_s2"
"B0_s1 B0_s2 MV_s1 MV_s2"`, the two MP runs in one group so that they never run side by
side) should take ~8 h for all eight. On top of that come the data download on
a cloud instance (30 GB) and the uploads (about 9 GB per run).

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
| `TRAINED`, `DONE`, `UPLOADED` | the training finished; the run finished; its upload finished (`upload.log`) |

`run_all.sh` skips a run with `DONE` and evaluates again one with only `TRAINED`. A run
that started but has no `TRAINED` is left alone (resume it with `resume.py` from
`checkpoint_40/`, or use a new `RUNS_ROOT`). Expect about 19 GB per run locally.

## Upload

Trained models go under `models/`, next to the data they were trained on, one folder per
training set, then per experiment:

```
osdf:///fno4hic/RHIC/
  hydro/AuAu_0_10_v1/{train,test}/          the data (PRODUCTION.md)
  models/AuAu_0_10_v1/larger_check/         this experiment
    README.md, summary.md, summary.json     this file and the tables, updated after each run
    B0_s1/ ... MV_s2/                       one folder per run (below)
    instances/<host>_<time>/instance.txt    lambda_run.sh's upload check: GPU, image, commit
```

With `UPLOAD=osdf:///<namespace>/<folder>` (`lambda_run.sh`: by default
`osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check`) each run goes to `UPLOAD/<run>/`
as soon as it is DONE, about 9 GB:

| uploaded | left out (stay in the run folder) |
|---|---|
| the configs, `provenance.txt`, the stdout and time files | `checkpoints/optimizer.pt`, `scheduler.pt` (the best save's; `last_model.pt` has the final state) |
| `out/`, `eval_test/` (with `predictions.h5`; `UPLOAD_PREDICTIONS=0` leaves it out), `eval_val/` | `checkpoints/checkpoint_20/`, `checkpoint_40/` (only to resume a crashed run) |
| `checkpoints/`: `best_model_state_dict.pt` (+ metadata), `last_model.pt`, `normalizer.npz`, `config.yaml`, `data_manifest.json` | |

Writing needs a login with write access: `glacier-osdf login` (glacier's `js_osdf.py
login`) prints a link to open in any browser. The login renews itself with each use.
Pelican's refresh token lasts 7 days after the last renewal, and an upload every ~13 h keeps
it alive. `glacier-osdf status` shows how long it has left. A failed upload leaves the run
DONE. Calling `run_all.sh` again with the same runs retries it, and `UPLOADED` marks a
finished upload. `lambda_run.sh` checks the login (or logs in) and uploads a small
`instances/<host>_<time>/instance.txt` before it downloads anything or starts a training.
GCS works the same way, with `UPLOAD=gs://bucket/...` and `GCS_KEY_FILE`.

## Summary

`results/summary.{json,md}` collects the numbers. There is one row per run, and one per
arm with the mean over seeds and, after ±, half the spread between the seeds. An arm
difference smaller than that spread is not a result. The score is the test set
(`eval_test`): nRMSE per field above e = 0.3 GeV/fm³, MaxError, and the field
diagnostics: vz bias, S and E ratios, mid-rapidity v_r, peak e, e at the η edges, and
the e-weighted velocity errors.
