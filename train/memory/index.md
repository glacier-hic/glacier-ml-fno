# Memory on unified-memory GPUs

On the NVIDIA GB10 (DGX Spark) the CPU and the GPU share one pool of 121 GiB, and so do Apple Silicon Macs. CUDA tensors, DataLoader workers, queued batches, pinned buffers and the kernel's file cache all come out of the same memory. A discrete GPU separates the first from the rest; here every copy of a batch on the host side is memory the model cannot use. This page lists what takes memory in a training run, the loader settings that control it, measured footprints, and how to use less. Background: [README_unified_memory.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_unified_memory.md).

## Where it goes

For the default configuration (plain FNO, 151 M parameters, 302 M real numbers, the full 64×64×32×112 grid, batch

1. on the GB10:

| what                                       | size                                                                 | set by                                                                       |
| ------------------------------------------ | -------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| model, gradients, AdamW state, activations | peak 31.4 GB of CUDA memory                                          | the model and the grid; reported as `peak CUDA memory` at the end of the log |
| one event (4 channels, float32)            | 0.22 GiB                                                             | the grid after slicing and downsampling                                      |
| batches in flight, per loader              | up to `(num_workers × prefetch_factor + 2) × batch_size` events      | `loader:` keys                                                               |
| DataLoader worker processes                | `num_workers × (1 + len(test_batch_sizes))`, alive for the whole run | `loader.num_workers`, `test_batch_sizes`                                     |
| main process                               | peak RSS 2.0 GB                                                      | `peak CPU memory (RSS)` in the log                                           |
| file cache                                 | whatever was read or written last: input files, checkpoints          | the kernel; not counted by CUDA                                              |

`build_dataloaders` prints the batch arithmetic when it builds the loaders:

```text
[loader] one batch of 1: 0.22 GiB; up to ~2.2 GiB of batches in host memory (4 workers x prefetch 2 + 2); pin_memory=False
```

## The loader settings

Set under `loader:` in the training config and turned into DataLoaders by [`glacierfno/data/loader.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/data/loader.py):

- **`num_workers`** (0 when absent, 4 in the shipped config). With 0 the data loads in the main process and nothing is queued; `prefetch_factor` is then ignored. Workers are persistent, and the validation loaders have their own, so 4 workers and one validation batch size are 8 processes, each with its own Python, torch and h5py.
- **`prefetch_factor`** (2). Batches queued per worker; PyTorch does not accept 0 with workers, so the smallest setting with workers is `num_workers: 1`, `prefetch_factor: 1`.
- **`pin_memory`** (`null`). `null` turns it on only for a discrete CUDA GPU (`auto_pin_memory`: off when the CUDA device reports `is_integrated`, as the GB10 does, and off on MPS and CPU). On unified memory a pinned batch is a second copy in the same memory the GPU uses, and it does not make the transfer faster. Set it to `true` or `false` to override.
- **No copies in the batch path.** A worker reads a batch straight into one float32 buffer in shared memory (`FluidDataset.__getitems__`), the collate normalizes it in place ([float32, in place](https://glacier-hic.github.io/glacier-ml-fno/norm/etau75/#float32-in-place)), and under `trajectory` the input is frame 0 expanded along τ as a stride-0 view, not `$T-1$` copies of it. With `pin_memory` on, that input has to be made dense.

Older notes

README_unified_memory.md §6 says `pin_memory` is always on for torch. That described the code of September 2026; the current loader uses the policy above.

## Measured footprints of the data path

[`tools/bench_reader.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/tools/bench_reader.py) builds the source and the loaders as `train.py` does (normalizer fitted), iterates a few training batches, moves each to the device, and reports the peak resident memory of every worker and of the main process, the device's peak allocation and the batches per second. Its `--old-tree` option runs the same measurement on an FNO4d checkout.

**GB10**, 40 events of 64×64×32×112, `etau75_eta_3d`, `trajectory`, 2 workers, prefetch 1, batch 8 (1.73 GiB):

| code                            | peak per worker | main process | batches/s |
| ------------------------------- | --------------- | ------------ | --------- |
| FNO4d (`fno4d-final`)           | 7.36 GiB        | 14.5 GiB     | 0.02      |
| glacierfno, legacy reader       | 3.89 GiB        | 14.5 GiB     | 0.39      |
| glacierfno, `reader: pyglacier` | 2.37 GiB        | 4.2 GiB      | 0.39      |

The device peak was 3.47 GiB in all three. **Mac**, 10 events, batch 4 (0.87 GiB):

| backend                                               | peak per worker | main process | batches/s |
| ----------------------------------------------------- | --------------- | ------------ | --------- |
| PyTorch on MPS, `reader: pyglacier`                   | 2.57 GiB        | 2.75 GiB     | 0.60      |
| MLX, before batches were handed over in shared memory | 4.32 GiB        | 6.22 GiB     | 0.44      |
| MLX, after                                            | 2.40 GiB        | 2.77 GiB     | 0.61      |

```bash
python tools/bench_reader.py "AuAu_0_10_hydro/*.h5" --workers 2 --prefetch 1 --batch 8
python tools/bench_reader.py FILES --backend mlx --device mps        # on a Mac
```

## The file cache, and the number to watch

After a file is read or written, Linux keeps its contents in otherwise unused RAM. On the GB10 this cache filled up mostly with checkpoints: about 41 of 58 GiB of cache in one measurement, because training writes them and evaluation reads them back. The kernel drops cache pages when a program needs the memory, and counts them as available; CUDA does not:

```text
kernel  MemFree        61.0 GiB   actually unused
kernel  MemAvailable  117.8 GiB   unused + cache the kernel can drop
CUDA    torch.cuda.mem_get_info() free = 60.5 GiB
```

NVIDIA lists this as a known DGX Spark issue (`cudaMemGetInfo` reports less than can be allocated). PyTorch's allocator does not size itself from that figure, so it misleads only tools that do. The real headroom is `MemAvailable` ("available" in `free`). To drop the cache, with no data lost:

```bash
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches
```

It barely affects training speed: reading is limited by decompression, not by the disk (10 d+Au events read at 0.35 GB/s with the cache already warm).

## How to use less memory

In order of how much they save for the least change:

1. **Fewer batches in flight.** `num_workers: 1` or `2`, `prefetch_factor: 1`; with heavy models, where a training step takes seconds, `num_workers: 0` costs little.

1. **Leave `pin_memory: null`** on the GB10 and the Mac.

1. **One validation batch size.** Every entry of `test_batch_sizes` adds a loader and its workers.

1. **A smaller grid.** `xyslice`, `etaslice`, `tauslice` crop it; `downsample:` coarsens it ([Downsampling](https://glacier-hic.github.io/glacier-ml-fno/data/tools/index.md)); `tauslice` can also cut the zero-padded frames after the last event's freeze-out. Activations scale with the number of cells.

1. **A smaller model.** `hidden_channels` and `n_modes` set the size of the spectral weights (the default has 151 M parameters, 302 M real numbers, 1.2 GB per weight file).

1. **Gradient checkpointing** for the LOGLO trunk, `loglo_tau_eta: use_checkpoint: true`. It changes compute, not results. Measured on the large LOGLO cells:

   | cell | without      | with    | time per sample      |
   | ---- | ------------ | ------- | -------------------- |
   | C    | 39.9 GB peak | 11.5 GB | 4.87 → 6.42 s (+32%) |
   | D    | 44.9 GB peak | 13.9 GB | 6.41 → 8.40 s (+31%) |

1. **Keep `lazy: true`.** `lazy: false` loads all events once (about 4.35 GB for 50 d+Au events) and saves the per-epoch decompression, but only while the data set fits comfortably.

Runs stopped by a tool, not by memory

Two LOGLO training runs on 2026-09-15 were stopped with "the system is running low on memory". Neither was an out-of-memory kill: the kernel journal has no OOM entries. They were stopped by the background-command memory guard of the Claude Code version then in use, which reacted to a short burst of memory pressure (0.3 s of stall in a week) without checking free memory. Run long trainings in your own `tmux` or `nohup` shell, or start Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` ([README_unified_memory.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_unified_memory.md) §3).
