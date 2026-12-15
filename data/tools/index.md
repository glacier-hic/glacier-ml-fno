# Downsampling, repadding, rechunking

Four command-line tools prepare and check training files: `glacierfno.downsample` makes a coarser grid, `glacierfno.repad_h5` gives files one τ length on disk, `pyglacier.rechunk_h5` rewrites old files with one τ frame per HDF5 chunk, and `glacierfno.h5_inspect` shows what a file holds. None of them is needed to train on GLACIER's current files: the reader takes them as they are. Each is for one situation, listed below. All need only h5py, numpy and pyglacier.

| Tool                                                  | When you need it                                                                                                   |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `python -m glacierfno.h5_inspect FILE.h5`             | before training on a new production: the format, the grid, the freeze-out, the pair layout                         |
| `python -m glacierfno.downsample IN.h5 -o OUT.h5 ...` | a coarser grid written once to a new file; the same can be done on the fly with a `downsample:` block              |
| `python -m glacierfno.repad_h5 FILES`                 | a tool that needs one τ length on disk, or a shared-background view to rebuild                                     |
| `python -m pyglacier.rechunk_h5 FILES -o DIR`         | older files with a whole event per chunk: the FNO4d data files, `fast_data` output, `glacierfno.downsample` output |

## Looking inside a file: `h5_inspect`

```bash
python -m glacierfno.h5_inspect FILE.h5                 # summary + tree of every dataset
python -m glacierfno.h5_inspect FILE.h5 --no-tree       # summary only
python -m glacierfno.h5_inspect FILE.h5 --stats --event 0   # per-channel min/max/mean, zeros, NaN/inf
python -m glacierfno.h5_inspect FILE.h5 --attr prod_user_xml   # one attribute in full
```

The summary names the format and the writer, the output grid and MUSIC's native grid, the channels, the freeze-out range and convention, the pair legs and `diag/` ([an example](https://glacier-hic.github.io/glacier-ml-fno/start/data/#one-file-of-the-test-production)). Nothing is read from the large datasets unless `--stats` is given, and then block by block (`--block-mb`). `--json` dumps the structure and attributes, `--strict` exits with 2 if the summary has warnings. The newer pair files carry edge flags (`diag/{bg,jet}_hit_edge`: fluid above freeze-out reached the edge of the stored box); the reader does not filter on them, so look at them here before training on a new grid. The tool is vendored from js-contrib's `utils/h5_inspect.py`.

## Downsampling: `glacierfno.downsample`

Coarsening cuts the size of an event, and the cost of a training step, by the product of the factors: a factor 2 in x, y and ηs makes an event about 8 times smaller. There are two ways, built on the same `downsample()` function, so a coarse file and an on-the-fly view give the same arrays.

**Once, into a new file:**

```bash
# halve x, y and eta and keep every second tau step
python -m glacierfno.downsample data/dAu_25ev_mb.h5 -o data/dAu_ds2.h5 \
       --spatial-factor 2 --tau-stride 2

# coarsen only x and y; pad instead of crop
python -m glacierfno.downsample data/dAu_25ev_mb.h5 -o data/dAu_xy.h5 \
       --spatial-factors 2 2 1 --boundary pad --pad-mode reflect

# resample like X-SCAPE: trilinear to 32 x 32 x 16, tau linearly to 1.5 dtau
python -m glacierfno.downsample data/dAu_25ev_mb.h5 -o data/dAu_tri.h5 \
       --spatial-target 32 32 16 --tau-stride 1.5 --tau-interp linear
```

The first one on four events of FNO4d's 65 × 65 × 33 dAu file prints `spatial grid: (65,65,33) -> (32,32,16)` and `ntau: 39 -> 20`. The output is in the standard format, with the grid attributes recomputed (`nx ny neta dx dy deta x_min y_min eta_min dtau choose_ntau`), `ntau_freezeout` recomputed, `tau_freezeout` unchanged, and the provenance stored (`downsample_*` attributes, `orig_nx`, `source_files`). It is written `--chunk-events` events at a time (default 8), so its memory is one chunk of events, and those are also its HDF5 chunks: a whole event per chunk, with a fixed τ length. For windowed training or repadding, rechunk it ([below](#rechunking-old-files)).

| Option                                               | Default       | Meaning                                                                                          |
| ---------------------------------------------------- | ------------- | ------------------------------------------------------------------------------------------------ |
| `--spatial-factor F`, `--spatial-factors FX FY FETA` |               | block factors for x, y, ηs (1 leaves an axis alone)                                              |
| `--spatial-target NX NY NETA`                        |               | trilinear resampling to this shape over the same extent (0 keeps an axis); overrides the factors |
| `--tau-stride K`                                     | `1`           | keep every K-th τ step (`dtau → K·dtau`); fractional with `--tau-interp linear`                  |
| `--tau-interp`                                       | `skip`        | `skip` (decimate) or `linear` (X-SCAPE's `LinearInt`)                                            |
| `--reduce`                                           | `mean`        | block mean or strided pick (`subsample`)                                                         |
| `--boundary`                                         | `crop`        | make an axis divisible by cropping (65 → 64 → 32) or padding (65 → 66 → 33)                      |
| `--pad-mode`, `--side`                               | `edge`, `end` | the fill of padded cells; the cropped or padded cells at the end or on both sides                |
| `--nevents`, `--chunk-events`                        | `-1`, `8`     | events to write; events per step                                                                 |
| `--compression`, `--keep-bits N`                     | `blosc-zstd`  | the HDF5 filter of `arr`; optional rounding to N mantissa bits                                   |
| `--force`                                            |               | overwrite the output                                                                             |

τ is never averaged: it is decimated (or interpolated with `--tau-interp linear`). The spatial axes are block-averaged by default, which anti-aliases; trilinear resampling mirrors how X-SCAPE's `EvolutionHistory` reads a hydro grid (clamped at the edges, each channel on its own) and is meant for re-gridding to a non-integer factor, not for plain coarsening.

**On the fly, in the DataLoader:** a `downsample:` block in the training config wraps the source in a `DownsampledArrayView`, which coarsens each event on read, before the `xyslice`, `etaslice` and `tauslice` crops. The grid the normalizer, the τ/η embedding and the collate see follows automatically: coarsened first, then cropped, with each origin moved to the first cell kept (`glacierfno.downsample.effective_grid_params`).

```yaml
downsample:
  spatial_factor: 2       # or spatial_factors: [2, 2, 1], or spatial_target: [32, 32, 16]
  tau_stride:     2
  reduce:         mean    # mean | subsample
  boundary:       crop    # crop | pad
```

The grid arithmetic and the Python API (`downsample`, `DownsampledArrayView`, `write_downsampled_h5`, `downsampled_grid_params`) are in [`docs/README_downsample.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_downsample.md).

## Repadding

Each production job pads the τ axis to its own longest event, so the files of a campaign have different `choose_ntau`. The reader pads them in memory (and `ntau: N` in the config sets one length), so training needs no repad. A repad gives the files one length on disk, for tools that need it, and rebuilds stale shared-background views:

```bash
python -m glacierfno.repad_h5 run*/*.h5                    # to the largest extent
python -m glacierfno.repad_h5 run*/*.h5 --choose-ntau 120  # to a pinned extent
python -m glacierfno.repad_h5 run*/*.h5 --dry-run          # what would change
```

`glacierfno.repad_h5` forwards to GLACIER's `pyglacier.repad_h5` (`python -m pyglacier.repad_h5` is the same); in Python, `from glacierfno.repad_h5 import repad_to`.

- **Metadata only, in place.** It resizes the τ axis and sets `choose_ntau`; no data move and the file does not grow. The new frames are unwritten chunks that read as 0.0.
- **Every τ-carrying dataset grows together** (`arr`, `arr_bg`, `source/S`, `source/P_cart`), so a pair file stays consistent. In a shared-background file the store is grown and the virtual `arr_bg` rebuilt over it.
- **Only grows.** A target shorter than any file is refused, and so are files whose grids differ: it exits with `error: ...` and changes nothing.
- **Growable files only.** GLACIER's writers, FastHydro and `fast_data` write a growable τ axis. Files written with a fixed τ extent (`H5BulkWriter(choose_ntau=N>0)`, the removed ROOT converters, `glacierfno.downsample` output) are refused: `error: repad_to: the tau axis is not growable (no maxshape) ...`. `pyglacier.rechunk_h5` writes them anew with a growable axis, after which a repad works.

Train and evaluate one checkpoint at the same τ length: a trajectory-mode FNO takes a spectral transform over τ, and padding extends that domain rather than refining it.

## Rechunking old files

HDF5 decompresses whole chunks. GLACIER's writers store one τ frame per chunk, so a crop or a τ window reads only what it needs. Older files store a whole event per chunk: the FNO4d data files, `fast_data` output and `glacierfno.downsample` output. Any crop, τ window or channel selection then decompresses whole events, and `EvolutionArray` warns once: `... store more than one tau frame per chunk ... Rewrite them once with python -m pyglacier.rechunk_h5 FILES -o DIR`.

```bash
python -m pyglacier.rechunk_h5 FILES -o DIR          # rewritten copies, same names, in DIR
python -m pyglacier.rechunk_h5 FILES --in-place      # replace each file
python -m pyglacier.rechunk_h5 FILES -o DIR --dry-run
```

`--compression` sets the filter of the evolutions (default `blosc-zstd`; `lzf`, `gzip:4`, `none`), `--force` also rewrites files that are already frame-chunked. The rewritten file has chunks of one frame, `(1, 4, nx, ny, neta, 1)`, and a growable τ axis.

## Compression

The productions and these tools write the evolutions with Blosc + zstd (level 3) and byte shuffle, lossless; reading them needs `hdf5plugin`, which `glacierfno.remote.open_h5` imports. Older files with lzf read as before. An optional lossy mode, `--keep-bits N`, rounds each value to N mantissa bits before compressing; exact zeros stay zero. Measurements and the effect on the jet wake (`arr - arr_bg`) are in [`docs/README_h5_optim.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_h5_optim.md).

## Measuring the data path: `bench_reader.py`

```bash
python tools/bench_reader.py "/data/AuAu_0_10_hydro/*.h5"
python tools/bench_reader.py FILES --workers 2 --prefetch 1 --batch 8
python tools/bench_reader.py FILES --backend mlx --device mps        # on a Mac
```

It builds the source and the loaders as `train.py` does, iterates a few training batches to the device, and prints one JSON line: the peak memory of each worker and of the main process, the device's peak, the batch size in GiB, the build time and the batches per second ([the measurement on the GB10](https://glacier-hic.github.io/glacier-ml-fno/data/#what-it-costs)).
