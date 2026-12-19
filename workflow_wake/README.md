# workflow_wake — the causal source → wake FNO

Train and evaluate an FNO that predicts the jet-induced wake (`arr − arr_bg` of a
FastHydro pair file) from the jet's source term `source/S` and, optionally, the
background evolution, causally. What the model is and why the recipe looks the way it
does: [`docs/README_wake.md`](../docs/README_wake.md).

PyTorch only. The shared code is the package [`glacierfno.wake`](../python/glacierfno/wake)
(window placement, normalization and the float16 path, causal batches, the model);
the scripts here are its command-line drivers. Run them from this directory: paths in
the configs (`odir`, `model_dir`, caches) resolve against the working directory, and
every evaluation writes to its own `<kind>_<run>/` directory next to the run's
`out_<run>/`.

## Files

```
workflow_wake/
  generate_bank.py      make a FastHydro wake bank (GLACIER's X-SCAPE): random jet direction and start point
  patches/              GLACIER patches the random-position bank needs (PGun <vertex>sampled</vertex>)
  merge_shards.py       merge bank shards into one file (e.g. the val events into their own file)
  build_cache.py        cut every event to its droplet window, once: the training cache (float32, uncompressed)
  train.py              train (config keys documented in the configs)
  eval_onset.py         causal onset check on the full grid -> onset_<run>/onset_curves.npz
  eval_velocity.py      velocity wake in the jet frame -> velocity_<run>/
  plot_performance.py   summary figures -> performance_<run>/ (run eval_onset.py first)
  compare_runs.py       onset metrics of several runs side by side
  config_smoke.yaml     one-minute check of every code path (needs the random-position val cache)
  config_bank_h32_taupad25_norm_bg_ep60.yaml        best model on the original bank
  config_randpos_w48_h32_taupad25_norm_bg_fp16_ep30.yaml   the random-position bank
```

## From a bank to a trained, evaluated model

```bash
cd workflow_wake

# 0) a bank (or use an existing one); val events in their own file
python generate_bank.py --xscape GLACIER/external/xscape --out-dir BANK/val_shards \
    --n-shards 10 --seed-base 105000000 --gpus 0 0 1 1
python merge_shards.py --out BANK/wake_bank_pt20_randpos_val.h5 BANK/val_shards/*_shard*.h5
python generate_bank.py --xscape GLACIER/external/xscape --out-dir BANK/train \
    --n-shards 100 --seed-base 100000000 --gpus 0 0 1 1

# 1) window caches (with the background for bg_input runs)
python build_cache.py --hdf5-dir BANK/train --window 48 48 16 --with-bg --workers 12 \
    --out CACHES/train_win48x48x16_tau60_bg.h5
python build_cache.py --hdf5-dir BANK --files wake_bank_pt20_randpos_val.h5 \
    --window 48 48 16 --with-bg --workers 1 --out CACHES/val_win48x48x16_tau60_bg.h5

# 2) test small, then train
python train.py --config config_smoke.yaml
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --config config_<name>.yaml

# 3) evaluate
python eval_onset.py --config config_<name>.yaml
python eval_velocity.py --config config_<name>.yaml --label "this run" \
    --config config_<older>.yaml --label "older run"
python plot_performance.py --config config_<name>.yaml --label "this run" \
    --older onset_<older run> --older-label "older run"
python compare_runs.py onset_<run a> onset_<run b>
```

## Notes

- **GLACIER for generation.** GLACIER main (1.3 or later): `glacier-contrib` in
  `external/glacier-contrib`, X-SCAPE in `external/xscape`. PGun's `<vertex>sampled</vertex>`
  (jets from a binary collision) is not in GLACIER yet: before building, apply
  `patches/xscape_pgun_vertex.patch` in `external/xscape` and
  `patches/glacier-contrib_fasthydro_pgun_vertex.patch` in `external/glacier-contrib`
  (`git apply <patch>`). Checked on fad9744 (X-SCAPE d9b7df1, glacier-contrib 18e22a9).
- **Generation environment.** `generate_bank.py` runs X-SCAPE in the conda env it was
  built against (`--conda-env`, default: the active one). Do not export another env's
  `HDF5_PLUGIN_PATH` into it: X-SCAPE inherits it and cannot create its output. With a
  Python venv active (`VIRTUAL_ENV`), unset it before building GLACIER: CMake's
  FindPython3 prefers the venv's Python over the conda env's.
- **Memory.** `train.py` holds the whole cache in RAM. With `ram_dtype: float16` the
  random-position bank (~1150 events × 12 channels × 48×48×16×60) is ~60 GB: one such
  run per machine. The model peaks at ~18 GiB on the GPU at 48×48; launch with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on 24 GiB cards.
- **eval_onset.py** reads the val events on the full grid (S, wake and background):
  ~0.4 GB per event, all at once.
- **Comparisons.** Only runs evaluated on the same val events compare;
  `compare_runs.py` says when they differ.
