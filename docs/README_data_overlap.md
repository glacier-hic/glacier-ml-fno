# Repeated collisions: training, validation and test data

A generator seed fixes the collision. Data sets made with the same seeds repeat each other:
- two X-SCAPE campaigns started at the same `FIRST_SEED`;
- two FastHydro runs with the same master seed. The default, `20260919`, was in every shipped
  `workflow_fastdata` config (that directory was removed; tag `fno4d-final`);
- a bigger run that repeats a smaller one. FastHydro's per-event seeds are one prefix-stable
  stream, so a 250-event run starts with the 25-event run of the same seed.

A model trained on one of them and scored on the other is scored on events it has memorised.
This happened in this repository: `data/dAu_25ev_mb.h5`, FNO4d's default training file, is **bit for bit
events 0–24 of `FNO_Hydro_Data/flat/dAu_250ev_mb.h5`**. Training on one and testing on the other
gives a test score measured on training events. Nothing in the file names or attributes shows it;
the old dAu files record no seed at all.

FNO4d now fingerprints every event, and checks the fingerprints in three places:

| where | what it does |
|---|---|
| `workflow_torch/train.py`, `resume.py` | write `model_dir/data_manifest.json` (every train and val event with its file, event and fingerprint); warn about collisions repeated inside the inputs, above all across the train/val cut |
| `workflow_torch/evaluate.py` | compare the events it scores with the run's manifest; by default events the model was **trained on** are left out, and the result goes into `metrics_eval.json` |
| `workflow_torch/check_overlap.py` | any files against each other, or against a run's manifest; exit status 1 on overlap |

All of it is HDF5 only (the training input is HDF5; ROOT input was removed).

## 1. The fingerprints

Every event gets two keys (`glacierfno/data/fingerprint.py`):

- **`ic_key`: the initial condition.** A hash (blake2b-128) of the event's first stored frame,
  `arr[e, ..., 0]`, all channels. A match is the same collision on the same grid, however the
  files were named, cut or combined.
  - The jet leg of a pair file (`arr`) and its background (`arr_bg`) share it, since both start
    from the same fluid.
  - So do jet campaigns that differ only in the jet settings over the same seeds.
  - It is not found across output grids, dtypes or `--keep-bits` roundings.
- **`seed_key`: the generator's identity, where the file records one.** It doesn't depend on the
  grid.
  - FastHydro: the event's initial-condition seed `diag/seed`.
  - X-SCAPE PyJetscape: the production (`prod`), `prod_seed`, `prod_reuse` and the event's index
    in its file. It is absent for `prod_seed` 0.
  - Files without them (e.g. converted ROOT files) have only `ic_key`.

Two events are the same collision when either key matches. Computing the keys reads one frame per
event: about 14 s for the 250 events of `dAu_250ev_mb.h5` (10 GB). They are cached per file under
`$FNO4D_KEY_CACHE` (default `~/.cache/fno4d/event_keys`; `off` disables it), and the cache is
refreshed when a file's size or mtime changes, so every later check is instant.

## 2. Training: `data_manifest.json`

`train.py` (and `resume.py`) fingerprints the rows it trains and validates on, right after the
split is known, and writes `model_dir/data_manifest.json` next to `normalizer.npz`:
- `settings`: `h5_key`, `unique_bg`, `start_event`, `nevents`, `n_total`, `n_train`, the config and
  the input files;
- `files`: path, size, mtime and the seed attributes (`prod_seed`, `master_seed`, …);
- `splits.train` / `splits.val`: one entry per row, `{file, event, ic_key, seed_key}`, plus `key`
  (`arr_bg` / `arr`) when the run reads several evolutions (`h5_key: both`);
- `history`: one line per run, and `resume.py` keeps the resumed run's train rows (the model has
  seen them too).

It also reports collisions that occur more than once in the inputs. For example, training on
`[dAu_250ev_mb.h5, dAu_25ev_mb.h5]` (repadded to one `choose_ntau`) with `train_ratio: 0.8` puts
the 250 events in rows 0–249 and the 25 in rows 250–274, behind the cut at row 220. The 25 repeated
collisions are then trained on and validated on:

```
data manifest: 275 events fingerprinted in … s; 25 collision(s) appear more than once, 25 of them on both sides of the train/val cut
  [WARN] same collision: train row 0 (dAu_250ev_mb.h5 event 0), val row 250 (dAu_25ev_mb.h5 event 0)
```

A collision on both sides of the cut means the val loss, and with it the best-model selection, is
partly measured on training events.

**Backgrounds shared by design** are counted apart. Rows that start from one background on
purpose -- the jet legs on a reused background (`diag/bg_id`, `--reuse N`), and both legs of an
event under `h5_key: both` -- have the same `ic_key`. They are reported as

```
  2 background(s) shared by several rows by design (hydro reuse or both legs of an event), each on one side of the cut
```

and not as repeated collisions. `group_split: true` (the default) keeps each of them on one side of
the cut, moving the cut by less than one group (`README_h5_data.md` §3). With `group_split: false`
the cut can split one; that is reported as a leak:

```
  2 background(s) shared by several rows by design (hydro reuse or both legs of an event), 1 of them on both sides of the cut
  [WARN] 1 shared background(s) are in both the train and the val split: the val loss is partly measured on backgrounds the model was trained on. Set group_split: true (the default) or move the cut.
```

and `duplicate_check: error` stops on it, as on a repeated collision.

| `duplicate_check` (training config) | |
|---|---|
| `warn` (default) | report, and write the manifest |
| `error` | stop on a train/val leak |
| `off` | no fingerprints and no manifest (evaluation then cannot check) |

## 3. Evaluation: `eval_overlap`

`evaluate.py` fingerprints the events it is about to score and compares them with the run's
`data_manifest.json`:

```
eval overlap: 10 events fingerprinted in 0.6 s against …/checkpoints/data_manifest.json (4 train, 2 val rows)
  [WARN] 4 of 10 events were TRAINED on (the same collision as a training event):
    dAu_250ev_mb.h5 event 0  =  dAu_25ev_mb.h5 event 0  (identical first frame)
    …
  note: 2 of 10 events were in the run's val split (used for model selection, not for training)
  → excluded: scoring the other 6 events (eval_overlap: report keeps them)
```

| `eval_overlap` (eval config) | |
|---|---|
| `exclude` (default) | score only the events the model was not trained on |
| `report` | score all of them, and say which were trained on |
| `error` | refuse to score |
| `off` | no check |

- `metrics_eval.json` gets a `data_overlap` block: `n_events`, `n_in_train`, `n_in_val`,
  `n_excluded`, `excluded_rows`, and the manifest used.
- Events from the run's val split are only noted: they chose the best model but were not trained
  on.
- **The check covers `use_train_split: true` too.** `evaluate.py` does not apply the training
  config's `start_event`, so with `start_event > 0` its "held-out val split" is not the one
  training used. It can contain training events, which are then excluded.
- **Runs from before the manifest** give a warning and are not checked. Compare the files with
  `check_overlap.py` instead.

## 4. `check_overlap.py`

```bash
cd workflow_torch
python check_overlap.py ../data/dAu_50ev_mb_test.h5 --against ../data/dAu_25ev_mb.h5 ../data/dAu_25ev_mb_2.h5
python check_overlap.py TEST.h5 --manifest RUN/checkpoints/data_manifest.json
python check_overlap.py A.h5 B.h5 C.h5                     # repeats inside a data set
python check_overlap.py PAIRS.h5 --h5-key arr_bg --unique-bg
python check_overlap.py PAIRS.h5 --h5-key both
```

Backgrounds shared by design within a file (see §2) are listed on their own line and do not count
as repeats.

It lists, per file, how many events are the same collision as one in `--against` or in the
manifest's train / val rows, with examples, and repeats inside the given files. The exit status is
0 without overlap and 1 with, so it can guard a script before training or evaluation. On this
machine:

| files | `--against` | result |
|---|---|---|
| `dAu_25ev_mb.h5`, `dAu_25ev_mb_2.h5` | `FNO_Hydro_Data/flat/dAu_250ev_mb.h5` | **25 of 50 the same** (all of `dAu_25ev_mb.h5`) |
| `dAu_50ev_mb_test.h5` | the three above | no overlap |

## 5. Making data that does not repeat

- **X-SCAPE (js-contrib):** `run_jobs.sh NJOBS EVENTS 0 [--campaign NAME]` gives every job a unique
  seed from OS entropy, checked against a seed registry and recorded in the file (`prod_seed`).
  Explicit seeds (`FIRST_SEED > 0`) are for reproducing files and for deliberately paired
  campaigns.
- **FastHydro:** give every data set its own `run.seed` (`--seed` or `--set run.seed=…`). The
  default is the same in every config, and a larger `nevents` with the same seed repeats the
  smaller run's events.
- Before training or testing on data from different sources, run `check_overlap.py`.
