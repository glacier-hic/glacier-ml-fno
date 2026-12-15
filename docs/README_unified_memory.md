# README_unified_memory.md — memory on the GB10, and what stopped the 2×2 runs

This file covers two things. First, what actually stopped the LOGLO 2×2 training
runs twice on 2026-09-15. Second, what uses memory on this machine, where the
CPU and the GPU share the same 121 GiB of RAM.

**Short version.** Neither stop was an out-of-memory crash. The Linux kernel did
not kill anything, and PyTorch did not run out of CUDA memory. Both times,
**Claude Code's background-command memory guard** stopped the runs. The session
was running Claude Code 2.1.270, and that version stopped every background
command whenever the runtime reported *any* memory pressure. It never checked
how much memory was actually free. The explanation recorded at the time, "OOM
kill, page cache competing with the GPU", is wrong. See
[§4](#4-corrections-to-earlier-notes).

Companion documents: [`README_Iter_LogLo.md`](README_Iter_LogLo.md) (the 2×2 and
LOGLO settings), [`README_data_pipeline.md`](README_data_pipeline.md) (the
DataLoader).

---

## 1. The machine

| | |
|---|---|
| GPU / SoC | NVIDIA GB10 (DGX Spark), unified memory |
| RAM | `MemTotal` 127 535 220 kB (121.6 GiB), shared by the CPU and the GPU |
| Swap | 16 GiB |
| Driver / kernel | 580.173.02 / 6.17.0-1032-nvidia |
| PyTorch | 2.11.0+cu130 |
| Claude Code | 2.1.270 on 2026-09-15; 2.1.274 installed 2026-09-16 |

On a GPU with its own memory, the file cache and CPU-side buffers never compete
with GPU allocations. Here they all come from the same pool: CUDA tensors,
DataLoader workers, pinned buffers and the kernel's file cache.

---

## 2. Timeline, 2026-09-15 (EDT)

The four cells ran one after another from a single runner script. The runner
was launched as a **Claude Code background command** (`run_in_background`).

| time | event |
|---|---|
| ≈09:28–10:30 | cell A complete (3729 s) |
| 10:30–11:56 | cell B complete (5172 s) |
| 11:56:54–14:13:42 | cell C complete (8203 s). Branches **summed** (before D5), no checkpointing, 39.9 GB of activations, `num_workers 4`, `prefetch_factor 2` |
| 14:13:42 | cell D starts. No checkpointing, 44.9 GB of activations, `num_workers 4`, `prefetch_factor 2` |
| **14:18:32** | **Stop 1.** Claude Code stops **six** background commands at once: the 2×2 runner (cell D, just after its first logged epoch) and five other commands from the same session (a threshold-sensitivity evaluation scan and the loops waiting on it). `free -g` 30 s later: used 3, free 62, buff/cache 56, available 117 GiB |
| 14:21–14:23 | cell D relaunched with checkpointing, then stopped **by hand**: the branch-scale confound had just been found (D5). Not a memory event |
| 15:02:29 | C/D rerun after D5 (`872c1b3`, branches averaged). Cell C: no checkpointing, `num_workers 4`, `prefetch_factor 2` |
| **15:26:52** | **Stop 2.** Runner stopped. Cell C had 4 of 20 logged epochs (logged every 2 epochs, so about 8 epochs done). `free -g` 15 s later: used 4, free 61, buff/cache 56, available 117 GiB |
| 15:28:44 | Relaunched with `use_checkpoint: true` for C and D, `num_workers 2`, `prefetch_factor 1` (`4e86ec6`) |
| 18:28:37 | cell C complete |
| 22:23:49 | cell D complete. Result recorded in `23a4b63` |

Both notifications had the same wording:

```
Background command "Launch the 2x2" was stopped because the system is running low on memory
```

---

## 3. What stopped the runs

### 3a. It was not the kernel OOM killer

`dmesg` is blocked for normal users here (`kernel.dmesg_restrict = 1`), so the
check made on 2026-09-15 came back empty without having read anything. The
system journal *is* readable, because the user is in the `adm` group:

```bash
journalctl -k -b 0 --no-pager | grep -iE "out of memory|oom-kill|invoked oom|killed process"
# (no output: nothing for the whole boot, which started 2026-09-09 10:26)
```

Kernel logging was working during both windows. The journal has kernel lines
from the same minutes, for example an AppArmor audit line at 15:26:51, one
second before stop 2. There are also no `systemd-oomd` lines and no `NVRM` or
`Xid` GPU driver errors from 2026-09-14 18:00 to 2026-09-16.

### 3b. It was Claude Code's background-command memory guard

The notification text belongs to Claude Code, not the kernel. The string
`stopped because the system is running low on memory` is in the Claude Code
binary, with stop cause `memory_pressure`. The Sep 15 session transcript shows
it ran **2.1.270**. In that version the guard does this:

> On a `memoryPressure` event from the runtime, stop the background command if
> it is still running, the session is idle by Claude Code's own idle clock
> (constant 1 800 000 ms), no turn is running and no subagents are running.

**It never checks how much memory is free.** The event comes from a Linux PSI
trigger: the Bun runtime inside Claude Code refers to `/proc/pressure/memory`
and to the cgroup `memory.pressure` file. The exact trigger thresholds were not
traced.

PSI records how long processes were stalled waiting for memory. System-wide
totals since boot (7 days, read 2026-09-16, so they include both stops):

```
/proc/pressure/memory
some avg10=0.00 avg60=0.00 avg300=0.00 total=305380    # 0.31 s
full avg10=0.00 avg60=0.00 avg300=0.00 total=301187    # 0.30 s
```

A third of a second of stall in a whole week means the pressure behind the stops
was a **short burst, not memory running out**. A likely cause is the kernel
freeing file-cache pages while CUDA allocated tens of GB for activations from
the shared pool. That is plausible but not verified.

### 3c. Newer versions guard more narrowly

In **2.1.274** the guard stops a command only if all of these hold:

- the pressure level is `critical`;
- the session is idle, and no turn or subagent is running;
- the command didn't start shortly after a previous stop with no user input
  since;
- `MemAvailable` from `/proc/meminfo` is **under 10 % of `MemTotal` and under
  4 GiB**.

During these runs `MemAvailable` was an estimated 70 GiB or more, because the ~56 GiB
of file cache counts as available. So 2.1.274 would very likely not have
stopped them.

**How to turn it off:** start Claude Code with
`CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` in its environment. Setting it
from a shell command inside a session has no effect. Alternatively, run long
training in your own `tmux`/`nohup` shell instead of as a Claude Code background
command.

These details come from reading the compiled Claude Code binary and may change
between versions.

---

## 4. Corrections to earlier notes

Three places say the runs were **OOM-killed**, and that the file cache competing
with the GPU was the cause. §3 shows both claims are wrong:

- commit message of `4e86ec6` ("The C/D rerun was OOM-killed 8 epochs into cell C…");
- `workflow_torch/config_loglo_cellC.yaml`, the `use_checkpoint` comment ("enough to
  trigger an OOM kill mid run");
- `workflow_torch/config_loglo_cellD.yaml`, the `use_checkpoint` comment ("which
  killed the first attempt on a 121 GB unified-memory machine").

(Both configs were removed in the glacier-ml-fno cleanup; they are in the tag
`fno4d-final`.)

What still holds:

- **Gradient checkpointing is still a sound setting.** It changes compute, not
  results: weights and architecture are the same, and it is off at eval. The
  reruns with it finished without being stopped. It is not established that it
  was *needed*: nothing ever ran out of memory, so there is no evidence the runs
  would have failed without it.

  | cell | without checkpointing | with checkpointing | time cost |
  |---|---|---|---|
  | C | 39.9 GB peak | 11.5 GB | 4.87 → 6.42 s/sample (+32 %) |
  | D | 44.9 GB peak | 13.9 GB | 6.41 → 8.40 s/sample (+31 %) |

- The 2×2 result in `23a4b63` is unaffected. Every cell that went into it ran to
  completion.

---

## 5. The file cache on unified memory

### What it is, and what is in it

After a file is read or written, the Linux kernel keeps a copy of its contents
in RAM that nothing else is using, so the next read skips the disk. The kernel
drops these copies whenever a program needs the memory.

Measured 2026-09-16 with `mincore` over files larger than 100 MB under `/home`:

| cached | size |
|---|---|
| checkpoints: `last_model.pt` (3.4 GiB ×3), `optimizer.pt` (2.3 GiB ×9), `best_model_state_dict.pt` (1.1 GiB ×9 + 1 eval copy), from `checkpoints_baseline_none/`, `checkpoints_baseline_etau75/` (including their `checkpoint_25/50/75`) and `checkpoints/` | ≈ 41 GiB |
| HDF5 inputs: `dAu_50ev_mb_test.h5`, `dAu_25ev_mb.h5`, `dAu_25ev_mb_2.h5` | ≈ 4 GiB |
| all files > 100 MB | 47.4 GiB |
| `free -g` buff/cache (everything) | 58 GiB |

Most of it is checkpoints. Training writes them, and the writes stay in the
cache after reaching disk. Re-scoring the baselines read them back in. Nothing
clears them until something needs the memory.

### The kernel counts it as available; CUDA doesn't

Measured at the same moment:

```
kernel  MemFree        61.0 GiB   actually unused
kernel  MemAvailable  117.8 GiB   unused + cache the kernel can drop
CUDA    torch.cuda.mem_get_info() free = 60.5 GiB   ← follows MemFree
```

The kernel can drop the cache when memory is needed, but CUDA's free-memory
figure leaves it out. NVIDIA lists this as a known DGX Spark issue:
`cudaMemGetInfo` reports less than can actually be allocated. Their workaround
is to clear the cache. The PyTorch allocator in this project does not use that
figure to decide how much to allocate, so it only misleads programs and tools
that size themselves from it. Unsloth measured the same effect on a GB10:
writing a 60 GiB file dropped CUDA's free figure from 103 to 41 GiB, while
`MemAvailable` stayed at 115.6 GiB.

### Clearing it

```bash
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches
```

`sync` first writes any pending changes to disk, and the second command only
throws away copies of files that are already on disk. No data is lost. The next
read of each file is just slower once.

### It barely helps training here

Measured 2026-09-15: reading and decompressing 10 events with the cache already
warm took 2.32 s (0.35 GB/s). That is far below disk speed, so **decompression**
is the cost, not disk I/O. The files are about 2.15× compressed. The cache only
saves re-reading the compressed bytes: about 0.2–0.5 s of an 89–196 s epoch
(0.1–0.6 %). `lazy: false` would do better: it loads the data once (~4.35 GB for
50 events), keeps it in memory, and skips the ~9.3 s/epoch of decompression.
That works only while the dataset fits in RAM.

---

## 6. DataLoader settings

These are set under `loader:` in the YAML, and `glacierfno/data/loader.py`
(`build_dataloaders`) turns them into DataLoaders.

- **`num_workers: 0` is allowed.** Data then loads in the main process, with no
  worker processes and nothing queued. `prefetch_factor` can stay in the file:
  it is passed as `None` when there are no workers (`loader.py:225`).
- **With workers, the smallest setting is `num_workers: 1`,
  `prefetch_factor: 1`.** PyTorch rejects `prefetch_factor: 0` when workers are
  used. Each loader keeps `num_workers × prefetch_factor` batches queued.
- **Workers stay alive for the whole run, and that includes the validation
  loaders** (`persistent_workers = num_workers > 0`, `loader.py:224`). There are
  `num_workers × (1 + len(test_batch_sizes))` worker processes, each with its
  own Python, torch and h5py. The current C/D configs therefore have 2 × 2 = 4.
- **`pin_memory` is always on for torch** (`loader.py:223`) and can't be set
  from YAML. On unified memory it doesn't make copying to the GPU faster, but it
  adds a pinned copy of each batch. Pinned memory can't be swapped out, and
  PyTorch keeps pinned blocks reserved instead of releasing them.
- **Loading speed for the heavy cells:** loading takes well under a second per
  sample, against 4.87–8.40 s per training step for C and D, so
  `num_workers: 0` costs little there. For A and B, reading is about 7–10 % of
  an epoch, so a worker or two is worth keeping.

Not measured: how much memory each worker process uses. With `batch_size: 1`
and ~82 MB per event, the queued batches are only a few hundred MB.

---

## 7. Is this GB10- or ARM-specific?

It isn't ARM-specific. It comes from **unified memory**, plus how NVIDIA's
driver handles it. The Linux file cache behaves the same on x86 and ARM.

| platform | affected? |
|---|---|
| GB10 / DGX Spark (ARM, unified) | yes: `cudaMemGetInfo` leaves out memory that could be freed (NVIDIA known issue) |
| Jetson (ARM, unified) | yes, the same class of CUDA reporting and allocation problems |
| AMD Strix Halo (x86, unified) | its own version: the GPU can only use RAM up to a kernel limit (GTT/TTM), whose default causes out-of-memory errors while RAM is still free |
| any separate GPU (x86 or ARM) | no: the file cache is in CPU RAM and never competes with GPU memory |

A vLLM report on the same driver (580.173.02) says that on the GB10, CUDA
allocations keep succeeding until the driver has nothing left. The failure then
shows up as a driver error (`NV_ERR_NO_MEMORY`) or a collapse of system memory,
not as a Python out-of-memory error. That report ruled out the file cache as the
cause in its case. A separate driver bug (590.48.01: GPU memory not released
after a CUDA process exits) is reported on NVIDIA's forum; it doesn't apply to
580.173.02.

The stops in §3 are unrelated to all of this: they came from Claude Code's
guard, not from the kernel or the driver.

---

## 8. Checklist before a long run

1. **Don't run long jobs under a guard that can stop them.** Start Claude Code
   with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`, use ≥ 2.1.274, or run
   training in your own `tmux` shell.
2. **Clear the file cache** (`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`),
   especially after evaluation runs that read many checkpoints.
3. **For the large LOGLO cells, keep `use_checkpoint: true`.** It costs about
   +31 % time and doesn't change results.
4. **Heavy cells:** `num_workers: 0` or `1`, `prefetch_factor: 1`.
5. **Watch the right number.** `MemAvailable` (in `free`, "available") is the real
   headroom. `torch.cuda.mem_get_info()` and `MemFree` understate it by the
   size of the file cache.

---

## Sources

- [DGX Spark known issues (NVIDIA)](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html): `cudaMemGetInfo` leaves out reclaimable memory; cache-clearing workaround
- [NVIDIA KB 5776: memory issues while within DGX Spark capacity](https://nvidia.custhelp.com/app/answers/detail/a_id/5776/~/application-is-experiencing-memory-issues-even-though-i-am-within-the-memory) (page returned 403, so only the title was read)
- [NVIDIA KB 5728: unexpected available-memory reporting on DGX Spark](https://nvidia.custhelp.com/app/answers/detail/a_id/5728/~/unexpected-available-memory-reporting-on-dgx-spark) (page returned 403, so only the title was read)
- [unsloth PR #10704](https://github.com/unslothai/unsloth/pull/10704): GB10 file-cache measurement
- [unsloth issue #6757](https://github.com/unslothai/unsloth/issues/6757): `mem_get_info` follows `MemFree` on GB10
- [vLLM issue #56824](https://github.com/vllm-project/vllm/issues/56824): `NV_ERR_NO_MEMORY` on GB10 with high `MemAvailable`
- [NVIDIA forum: freeing shared system memory on DGX Spark](https://forums.developer.nvidia.com/t/how-to-automatically-free-shared-system-memory/363178): 590.48.01 driver bug
- [Jetson Orin Nano cudaMalloc failures](https://dev.to/hemkesh2021dotcom/why-cudamalloc-fails-on-nvidia-jetson-orin-nano-super-and-the-one-flag-that-fixes-it-1b0n)
- [AMD Strix Halo system optimization (ROCm docs)](https://rocm.docs.amd.com/en/docs-7.2.0/how-to/system-optimization/strixhalo.html)
