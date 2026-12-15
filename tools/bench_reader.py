#!/usr/bin/env python
"""tools/bench_reader.py -- memory and speed of the training data path, as train.py builds it.

Builds the source and the DataLoaders (normaliser fitted on the train split), iterates a
few training batches, moves each to the device, and reports as one JSON line: the peak
resident memory of each DataLoader worker and of the main process, the device's peak
allocation, the batch size in GiB, the time to build (fit included) and the batches per
second.

    python tools/bench_reader.py "/data/AuAu_0_10_hydro/*.h5" --reader pyglacier
    python tools/bench_reader.py FILES --reader legacy --workers 2 --prefetch 1 --batch 8
    python tools/bench_reader.py FILES --backend mlx --device mps        # on a Mac
    python tools/bench_reader.py FILES --old-tree ~/FNO4d               # the FNO4d code

``--old-tree`` runs the same measurement against an FNO4d checkout (its loc_libs, its
defaults, e.g. pin_memory on), for a before/after comparison.
"""

import argparse
import glob
import json
import os
import sys
import threading
import time

import numpy as np


def _peak_rss(pid):
    """Peak resident set of a process [bytes]: VmHWM on Linux, else the current RSS."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    import psutil
    return psutil.Process(pid).memory_info().rss


class _Sampler(threading.Thread):
    """Polls the RSS of this process and its children (the workers); keeps the maxima."""

    def __init__(self, every=0.05):
        super().__init__(daemon=True)
        import psutil
        self.me, self.every, self.peaks, self.stop = psutil.Process(), every, {}, False

    def run(self):
        while not self.stop:
            for p in [self.me] + self.me.children(recursive=True):
                try:
                    rss = p.memory_info().rss
                    self.peaks[p.pid] = max(self.peaks.get(p.pid, 0), rss)
                except Exception:
                    pass
            time.sleep(self.every)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", help="glob or comma list of HDF5 files")
    ap.add_argument("--reader", default="pyglacier", choices=("legacy", "pyglacier"))
    ap.add_argument("--old-tree", help="an FNO4d checkout to measure instead (its loc_libs)")
    ap.add_argument("--key", default="arr")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--prefetch", type=int, default=1)
    ap.add_argument("--batches", type=int, default=4, help="training batches to iterate")
    ap.add_argument("--norm", default="etau75_eta_3d")
    ap.add_argument("--backend", default="torch", choices=("torch", "mlx"))
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: what exists)")
    ap.add_argument("--train-ratio", type=float, default=0.8)
    a = ap.parse_args()

    files = sorted(sum((glob.glob(os.path.expanduser(p)) for p in a.files.split(",")), []))
    if not files:
        sys.exit(f"no files match {a.files}")
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    mx = to_mx = None
    if a.backend == "mlx":
        try:                                       # batches into MLX, as the trainer does
            import mlx.core as mx
            from neuralop_mlx.training.trainer import Trainer as _MlxTrainer
            to_mx, dev = _MlxTrainer._as_array, "mlx"
            getattr(mx, "reset_peak_memory", lambda: None)()
        except ImportError:
            dev = "host (no mlx: batches not moved)"
    if a.old_tree:
        sys.path.insert(0, os.path.join(os.path.expanduser(a.old_tree), "loc_libs"))
        from data import build_dataloaders, build_source
        label = f"FNO4d {os.path.expanduser(a.old_tree)}"
        src_kw = {}
        dl_kw = {}
    else:
        from glacierfno.data import build_dataloaders, build_source
        label = f"glacierfno reader={a.reader}"
        src_kw = {"reader": a.reader}
        dl_kw = {}

    smp = _Sampler()
    smp.start()
    t0 = time.perf_counter()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        src, grid = build_source(files, lazy=True, h5_key=a.key, **src_kw)
    tr, _te, norm = build_dataloaders(
        src, n_total=len(src), train_ratio=a.train_ratio, xyslice=slice(None),
        etaslice=slice(None), tauslice=slice(None), norm_cfg={"name": a.norm},
        grid_params=grid, backend=a.backend, batch_size=a.batch, test_batch_sizes=[a.batch],
        num_workers=a.workers, prefetch_factor=a.prefetch, **dl_kw)
    t_build = time.perf_counter() - t0
    if dev == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    nb, t1, shape = 0, time.perf_counter(), None
    for b in tr:
        x, y = b["x"], b["y"]
        if a.backend == "torch":
            x, y = x.to(dev), y.to(dev)
            if dev == "cuda":
                torch.cuda.synchronize()
        elif to_mx is not None:
            x, y = to_mx(x), to_mx(y)
            mx.eval(x, y)
        shape = tuple(y.shape)
        nb += 1
        del x, y, b
        if nb >= a.batches:
            break
    t_iter = time.perf_counter() - t1
    workers = [p.pid for p in smp.me.children(recursive=True)]
    w_peak = {pid: max(_peak_rss(pid), smp.peaks.get(pid, 0)) for pid in workers}
    smp.stop = True
    main_peak = max(_peak_rss(os.getpid()), smp.peaks.get(os.getpid(), 0))
    out = {
        "code": label, "files": len(files), "events": len(src), "event_shape": list(src.shape[1:]),
        "batch": a.batch, "workers": a.workers, "prefetch": a.prefetch, "device": dev,
        "pin_memory": bool(getattr(tr, "pin_memory", False)),
        "batch_GiB": round(float(np.prod(shape)) * 4 / 2**30, 3) if shape else None,
        "worker_peak_GiB": sorted(round(v / 2**30, 2) for v in w_peak.values()),
        "main_peak_GiB": round(main_peak / 2**30, 2),
        "device_peak_GiB": (round(torch.cuda.max_memory_allocated() / 2**30, 2)
                            if dev == "cuda" else
                            round(mx.get_peak_memory() / 2**30, 2)
                            if to_mx is not None and hasattr(mx, "get_peak_memory") else None),
        "build_s": round(t_build, 1), "batches": nb,
        "batches_per_s": round(nb / t_iter, 2) if t_iter > 0 else None,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
