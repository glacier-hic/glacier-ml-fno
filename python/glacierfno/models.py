"""
glacierfno.models -- the trained runs GLACIER offers for inference, fetched from the OSDF.

    glacierfno-fetch --list
    glacierfno-fetch U800_s2          # -> <cache>/U800_s2/checkpoints/: config.yaml,
                                      #    normalizer.npz, best_model.safetensors (+ .json)
    from glacierfno.models import fetch
    run = fetch("U800_s2")            # the run directory, for FnoPredictor.from_run(run)

GLACIER's Mac wheel calls it as ``glacier-fetch-data fno U800_s2`` (into
``~/Library/Caches/xscape/fno``). Only what inference needs is fetched: the config, the
normalizer and the MLX weights with their export record (1.2 GB a run), not the PyTorch
checkpoints (``best_model_state_dict.pt``, 1.2 GB; ``last_model.pt``, 3.6 GB). The weights'
sha256 is checked against the record ``glacierfno-export-mlx`` wrote. The public namespace
reads without a login; pelicanfs does the transfer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

#: the offered runs: name -> the run's directory on the OSDF and a line about it.  The first is
#: the default (glacier-selftest, the docs): U800_s2, the best fields on the 0-10 % test set.
_LC = "osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check"
_MX = "osdf:///fno4hic/RHIC/models/AuAu_mixed_v1/larger_check"
_U = "four-velocity target (u^x, u^y, tau u^eta), vacuum velocity mask"
RUNS = {
    "U800_s2": {"uri": f"{_LC}/U800_s2",
                "about": f"the default; Au+Au 0-10 % at 200 GeV, 800 training events; {_U}"},
    "U400_s2": {"uri": f"{_LC}/U400_s2",
                "about": f"Au+Au 0-10 % at 200 GeV, 400 training events; {_U}"},
    "MX400_s1": {"uri": f"{_MX}/MX400_s1",
                 "about": f"Au+Au 0-10 % and 30-40 % (400 + 400 events), for 0-40 % "
                          f"(interpolation; not beyond 50 %; v2 at 0-10 % 6 % low, use "
                          f"U800_s2 there); {_U}"},
    "U_s2": {"uri": f"{_LC}/U_s2",
             "about": f"Au+Au 0-10 % at 200 GeV, 160 training events; {_U}"},
    "MV_s2": {"uri": f"{_LC}/MV_s2",
              "about": "Au+Au 0-10 % at 200 GeV, 160 training events; vz - tanh(eta_s) target, "
                       "vacuum velocity mask (the earlier default)"},
}
#: the default run
DEFAULT = next(iter(RUNS))

_SMALL = ("config.yaml", "normalizer.npz")


def default_cache() -> Path:
    """``$GLACIERFNO_CACHE``, else ``~/Library/Caches/glacierfno`` (macOS) or
    ``~/.cache/glacierfno``."""
    if os.environ.get("GLACIERFNO_CACHE"):
        return Path(os.environ["GLACIERFNO_CACHE"]).expanduser()
    base = (Path.home() / "Library" / "Caches" if sys.platform == "darwin"
            else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")))
    return base / "glacierfno"


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(run, cache_dir=None, *, checkpoint="best", overwrite=False, log=print) -> Path:
    """Fetch ``run`` (a name of :data:`RUNS`, or a run's ``osdf://`` directory) into
    ``cache_dir`` (default :func:`default_cache`); returns the local run directory. Files
    already there with the remote size are kept; the weights are checked against their
    export record either way."""
    from .inference import _MLX_WEIGHT_FILES
    from .remote import _fs, _get
    if run in RUNS:
        uri, name = RUNS[run]["uri"], run
    elif str(run).startswith(("osdf://", "gs://")):
        uri, name = str(run).rstrip("/"), str(run).rstrip("/").rsplit("/", 1)[-1]
    else:
        raise ValueError(f"unknown run {run!r}: one of {', '.join(RUNS)}, or an osdf:// "
                         f"run directory")
    if checkpoint not in _MLX_WEIGHT_FILES:
        raise ValueError(f"checkpoint must be one of {', '.join(_MLX_WEIGHT_FILES)}")
    weights = _MLX_WEIGHT_FILES[checkpoint]
    dest = Path(cache_dir or default_cache()) / name / "checkpoints"
    log(f"{name}: {uri}/checkpoints -> {dest}")
    for f in _SMALL + (weights + ".json", weights):
        fs, p = _fs(f"{uri}/checkpoints/{f}")
        try:
            size = fs.info(p).get("size")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"{uri}/checkpoints/{f} does not exist: this run has no MLX weights on the OSDF "
                f"yet (glacierfno-export-mlx makes them where PyTorch is installed)") from None
        _get(fs, p, dest / f, size, overwrite, log)
    record = json.loads((dest / (weights + ".json")).read_text())
    want = record.get("weights_sha256")
    if want and _sha256(dest / weights) != want:
        (dest / weights).unlink()
        raise OSError(f"{dest / weights}: sha256 differs from its export record; removed, "
                      f"fetch again")
    log(f"{name}: ok ({weights}, sha256 {str(want)[:12]}, parity "
        f"{record.get('parity_rel_l2', float('nan')):.1e} against PyTorch)")
    return dest.parent


def cached(cache_dir=None) -> dict:
    """The runs in ``cache_dir`` with MLX weights: name -> run directory."""
    root = Path(cache_dir or default_cache())
    return {d.name: d for d in sorted(root.glob("*"))
            if (d / "checkpoints" / "best_model.safetensors").is_file()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="glacierfno-fetch",
                                 description="Fetch a trained FNO run for inference (MLX).")
    ap.add_argument("run", nargs="?", help=f"one of {', '.join(RUNS)}, or an osdf:// run "
                                           f"directory")
    ap.add_argument("--list", action="store_true", help="the offered runs and the cached ones")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--cache-dir", default=None, help=f"default {default_cache()}")
    ap.add_argument("--force", action="store_true", help="fetch again what is cached")
    a = ap.parse_args(argv)
    if a.list or not a.run:
        have = cached(a.cache_dir)
        print(f"Offered runs (fetch with: {ap.prog} NAME), cache {a.cache_dir or default_cache()}:")
        for n, r in RUNS.items():
            print(f"  {n:9s} {'(cached) ' if n in have else ''}{r['about']}")
        return 0 if a.list else 2
    run = fetch(a.run, a.cache_dir, checkpoint=a.checkpoint, overwrite=a.force)
    print(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
