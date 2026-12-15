# Train, test and overlap

A generator seed fixes the collision, so two data sets made with the same seeds contain the same events, whatever their file names. A model scored on such a "test" set is scored on events it has memorised. glacier-ml-fno therefore fingerprints every event and checks the fingerprints when it trains, when it evaluates, and on demand. The code is [`glacierfno/data/fingerprint.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/data/fingerprint.py); the full account is [README_data_overlap.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_data_overlap.md).

It has happened in this repository: FNO4d's default training file `dAu_25ev_mb.h5` is, bit for bit, events 0–24 of `dAu_250ev_mb.h5`. Nothing in the file names or attributes showed it; the old d+Au files record no seed.

## Where events repeat

- two X-SCAPE campaigns started at the same `FIRST_SEED`;
- two FastHydro runs with the same master seed (the shipped default, 20260919, was in every FastHydro config);
- a larger FastHydro run and a smaller one with the same seed: the per-event seeds are one prefix-stable stream, so a 250-event run begins with the 25-event run.

GLACIER's production runner avoids this: `run_jobs.sh NJOBS EVENTS 0` gives every job a seed from OS entropy, checked against a seed registry and recorded in the file as `prod_seed` (the test production's files record `prod_seed_source: os_entropy`).

## The fingerprints

Every event gets two keys; two events are the same collision when either matches.

| key        | computed from                                                                                                                                       | survives                                                                                         |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `ic_key`   | blake2b-128 of the event's first stored frame, `arr[e, ..., 0]`, all channels                                                                       | renaming, cutting, combining files; not a different output grid, dtype or `--keep-bits` rounding |
| `seed_key` | the generator identity the file records: for X-SCAPE productions `prod`, `prod_seed`, `prod_reuse` and the event's index; for FastHydro `diag/seed` | a different output grid; absent for `prod_seed` 0 and files without seeds                        |

The jet leg (`arr`) and the background leg (`arr_bg`) of a pair file share the `ic_key`, since both start from the same fluid. Computing the keys reads one frame per event (about 14 s for the 250 events, 10 GB, of `dAu_250ev_mb.h5`); they are cached per file under `$FNO4D_KEY_CACHE` (default `~/.cache/fno4d/event_keys`, `off` disables it) and refreshed when the file's size or modification time changes.

## At training: data_manifest.json

Right after the train/validation cut, `train.py` and `resume.py` fingerprint every row and write `model_dir/data_manifest.json`:

| part                         | content                                                                                           |
| ---------------------------- | ------------------------------------------------------------------------------------------------- |
| `settings`                   | `h5_key`, `unique_bg`, `start_event`, `nevents`, `n_total`, `n_train`, the config and input files |
| `files`                      | path, size, modification time and seed attributes of each file                                    |
| `splits.train`, `splits.val` | one entry per row: `file`, `event`, `ic_key`, `seed_key` (and `key` with `h5_key: both`)          |
| `history`                    | one line per run; `resume.py` keeps the earlier train rows                                        |

A train entry of the default run:

```json
{"file": ".../AuAu_0_10_glacierfno_test_0001.h5", "event": 0,
 "ic_key": "5d2373384c6374e77fd4178528dec3b1",
 "seed_key": "xscape:production/prod_hydro/run_prod.py:seed705095772:reuse1:event0"}
```

The same step reports collisions that occur more than once among the inputs, above all across the cut, where the validation loss, and with it the choice of the best model, would be measured partly on training events. `duplicate_check` in the training config decides what happens:

| `duplicate_check` |                                                            |
| ----------------- | ---------------------------------------------------------- |
| `warn` (default)  | report, and write the manifest                             |
| `error`           | stop on a train/validation leak                            |
| `off`             | no fingerprints, no manifest; evaluation then cannot check |

### Shared backgrounds and the cut

Some rows share a background on purpose: the jet legs on one reused background (`diag/bg_id`, `--reuse N`), and the two legs of an event under `h5_key: both`. They are identical until the first deposit, have the same `ic_key`, and are counted apart from repeated collisions. `group_split: true` (the default) moves the cut `n_train = int(n_total * train_ratio)` to the nearest position that no such group spans, so each group is on one side. With `group_split: false` a split group is reported as a leak, and `duplicate_check: error` stops on it.

## At evaluation: eval_overlap

`evaluate.py` fingerprints the events it is about to score and compares them with the run's manifest. By default, events the model was trained on are left out:

| `eval_overlap`      |                                                    |
| ------------------- | -------------------------------------------------- |
| `exclude` (default) | score only the events the model was not trained on |
| `report`            | score all, and say which were trained on           |
| `error`             | refuse to score                                    |
| `off`               | no check                                           |

Events from the run's validation split are only noted: they chose the best model but were not trained on. The result goes into `metrics_eval.json` as `data_overlap` (`mode`, `n_events`, `n_in_train`, `n_in_val`, `excluded_rows`, the manifest). Runs from before the manifest existed give a warning and are not checked.

## On demand: check_overlap.py

`workflow_torch/check_overlap.py` compares any files with each other, with a training set, or with a run's manifest. Its exit status is 0 without overlap and 1 with, so it can guard a script before training or testing.

```bash
cd workflow_torch
python check_overlap.py TEST.h5 --manifest RUN/checkpoints/data_manifest.json
python check_overlap.py TEST.h5 --against TRAIN_1.h5 TRAIN_2.h5
python check_overlap.py A.h5 B.h5 C.h5                 # repeats inside a data set
python check_overlap.py PAIRS.h5 --h5-key arr_bg --unique-bg
```

Against the default run's manifest, a file of the test production that was not used is clean, and one of the training files is found:

```text
$ python check_overlap.py AuAu_0_10_glacierfno_test_0003.h5 --manifest checkpoints/data_manifest.json
vs checkpoints/data_manifest.json [train] (8 events): no overlap
vs checkpoints/data_manifest.json [val] (2 events): no overlap
exit 0

$ python check_overlap.py AuAu_0_10_glacierfno_test_0001.h5 AuAu_0_10_glacierfno_test_0003.h5 --manifest checkpoints/data_manifest.json
vs checkpoints/data_manifest.json [train] (8 events): 5 of 10 events are the SAME collision
    AuAu_0_10_glacierfno_test_0001.h5: 5 event(s)
    AuAu_0_10_glacierfno_test_0001.h5 event 0  =  AuAu_0_10_glacierfno_test_0001.h5 event 0  (identical first frame)
    ...
exit 1
```

Everything here is for HDF5 input, the only input the training reads.
