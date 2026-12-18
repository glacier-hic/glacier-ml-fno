"""
glacierfno.selftest -- the FNO inference of this environment, in a few seconds, without data.

    glacierfno-selftest               # exit status 0 if every check passes

A tiny run (a 4D FNO with 4 modes and 4 channels, written into a temporary directory as a
trained run is) predicted through :class:`~glacierfno.inference.FnoPredictor` with every backend
this environment has:

- **MLX** (mlx installed): on Metal and on the CPU, as ``glacierfno-export-mlx`` writes a run.
  On a Mac MLX is required (GLACIER's Mac wheel runs on it); elsewhere its absence is a note.
- **PyTorch** (torch installed): on the GPU (CUDA, when available) and on the CPU, in full fp32
  (:func:`glacierfno.eval.fp32_math`), from ``best_model_state_dict.pt``. This is the check in the
  Linux images.

Each must be finite, keep the input as frame 0, and agree between its two devices. Then
``backend='auto'`` (MLX on a Mac, PyTorch elsewhere), whether glacier-contrib's PyFnoHydro3d
imports and which runs are cached. GLACIER's Mac wheel runs it inside ``glacier-selftest``; on a
GitHub runner (no usable Metal) the CPU devices alone count (``GLACIERFNO_SELFTEST_CPU_ONLY=1``).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

_GRID = {"tau_min": 0.5, "dtau": 0.1, "eta_min": -1.5, "deta": 0.5,
         "x_min": -3.0, "dx": 1.0, "y_min": -3.0, "dy": 1.0}
_SHAPE = (4, 6, 6, 7)
_NTAU = 5


_CFG = {"model_type": "fno", "n_modes": [4, 4, 4, 4], "hidden_channels": 4,
        "normalization": {"name": "etau75_3d", "vz_target": "minus_tanh_eta"}}


def _tiny_run(root: Path, backend: str):
    """config.yaml, normalizer.npz and the weights of ``backend`` ('mlx' or 'torch')."""
    import yaml
    from .norm_utils import Normalizer
    ckpt = root / "checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt / "config.yaml").write_text(yaml.safe_dump(_CFG))
    nz = Normalizer("etau75_3d", _GRID, _CFG["normalization"])
    nz.fit_transform(_events(2, seed=1))
    nz.save(str(ckpt / "normalizer.npz"))
    if backend == "mlx":
        import mlx.core as mx
        from .model_builder_mlx import build_model
        mx.random.seed(0)
        model = build_model("fno", n_modes=_CFG["n_modes"], hidden_channels=4,
                            log=lambda *a: None)
        mx.eval(model.parameters())
        model.save_weights(str(ckpt / "best_model.safetensors"))
    else:
        import torch
        from .model_builder import build_model
        torch.manual_seed(0)
        model = build_model("fno", n_modes=_CFG["n_modes"], hidden_channels=4, device="cpu",
                            sample_x_shape=(1,) + _SHAPE + (_NTAU - 1,), grid_params=_GRID,
                            log=lambda *a: None)
        torch.save(model.state_dict(), ckpt / "best_model_state_dict.pt")


def _events(n, seed=0):
    rng = np.random.default_rng(seed)
    ev = np.empty((n,) + _SHAPE + (_NTAU,), dtype=np.float32)
    ev[:, 0] = rng.uniform(0.05, 20.0, ev[:, 0].shape)
    ev[:, 1:3] = rng.uniform(-0.4, 0.4, ev[:, 1:3].shape)
    eta = _GRID["eta_min"] + _GRID["deta"] * np.arange(_SHAPE[3])
    ev[:, 3] = np.tanh(eta)[:, None] + rng.uniform(-0.05, 0.05, ev[:, 3].shape)
    return ev


def _tiny_predictions(backend: str, devices) -> dict:
    """{device: evolution} of the tiny run through FnoPredictor with ``backend``."""
    from .inference import FnoPredictor
    ic = _events(2, seed=2)[..., 0]
    out = {}
    with tempfile.TemporaryDirectory(prefix=f"glacierfno-selftest-{backend}-") as tmp:
        _tiny_run(Path(tmp), backend)
        for dev in devices:
            p = FnoPredictor.from_run(tmp, backend=backend, device=dev)
            out[dev] = p.predict(ic, grid=_GRID, n_tau=_NTAU, batch_size=2)
    return out


def _judge(say, label: str, out: dict, names: dict):
    """The tiny run's checks for one backend: finite, frame 0 kept, the two devices agreeing."""
    ic = _events(2, seed=2)[..., 0]
    for dev, evo in out.items():
        if not np.isfinite(evo).all() or not np.array_equal(evo[..., 0], ic):
            say("FAIL", f"FNO: the tiny run on {label} {dev} is not finite or lost its input frame")
    devs = list(out)
    if len(devs) == 2:
        a, b = out[devs[0]][..., 1:], out[devs[1]][..., 1:]
        rel = float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))
        say("ok" if rel < 1e-5 else "FAIL",
            f"FNO: {label}: a tiny run on {names[devs[0]]} and on the CPU agree to {rel:.1e}")
    else:
        say("ok", f"FNO: {label}: a tiny run on the CPU")


def check(log=print) -> bool:
    """Run the checks, one line each (``ok``, ``note`` or ``FAIL``); True if none failed."""
    ok = True

    def say(status, msg):
        nonlocal ok
        ok = ok and status != "FAIL"
        log(f"{status:5s} {msg}")

    import importlib.util
    from . import __version__ as _v
    from .inference import _version_or_pyproject, resolve_backend
    __version__ = _version_or_pyproject(_v)
    mac = sys.platform == "darwin"
    cpu_only = bool(os.environ.get("GLACIERFNO_SELFTEST_CPU_ONLY"))
    try:
        import mlx.core as mx
    except ImportError as e:
        mx, mlx_error = None, e
    have_torch = importlib.util.find_spec("torch") is not None

    if mx is None:
        if mac or not have_torch:
            say("FAIL", f"FNO: mlx does not import ({mlx_error})"
                        + ("" if mac else " and PyTorch is not installed: no backend"))
            return False
        say("note", "FNO: mlx is not installed: MLX is the Mac backend, PyTorch runs here")
    else:
        try:
            out = _tiny_predictions("mlx", ["cpu"] if cpu_only else ["gpu", "cpu"])
        except Exception as e:                                      # noqa: BLE001
            say("FAIL", f"FNO: a tiny run on MLX: {type(e).__name__}: {e}")
            return False
        _judge(say, f"glacierfno {__version__}, mlx {mx.__version__}", out, {"gpu": "Metal"})

    if have_torch:
        import torch
        devices = ["cpu"] if cpu_only or not torch.cuda.is_available() else ["cuda", "cpu"]
        try:
            out = _tiny_predictions("torch", devices)
        except Exception as e:                                      # noqa: BLE001
            say("FAIL", f"FNO: a tiny run on PyTorch: {type(e).__name__}: {e}")
        else:
            gpu = torch.cuda.get_device_name(0) if "cuda" in out else ""
            _judge(say, f"glacierfno {__version__}, torch {torch.__version__}", out,
                   {"cuda": f"CUDA ({gpu})"})
        if mac:
            say("ok", "FNO: PyTorch installed (the MLX backend does not need it)")
    elif mac:
        say("ok", "FNO: PyTorch not installed: not needed")

    auto, want = resolve_backend("auto"), ("mlx" if mac else "torch")
    say("ok" if auto == want else "FAIL", f"FNO: backend 'auto' -> {auto}")
    try:
        import pyfnohydro3d  # noqa: F401
        say("ok", "FNO: PyFnoHydro3d (glacier-contrib) imports: the live FNO hydro")
    except ImportError as e:
        say("note", f"FNO: PyFnoHydro3d does not import ({e}): no live FNO hydro")
    from .models import RUNS, cached
    have = cached()
    say("ok" if have else "note",
        "FNO: cached runs: " + (", ".join(have) if have else
                                f"none yet (glacierfno-fetch {next(iter(RUNS))})"))
    return ok


def main() -> int:
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
