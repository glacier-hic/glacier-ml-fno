"""
glacierfno.selftest -- the FNO inference of this environment, in a few seconds, without data.

    glacierfno-selftest               # exit status 0 if every check passes

A tiny run (a 4D FNO with 4 modes and 4 channels, written into a temporary directory as
``glacierfno-export-mlx`` writes one) predicted through :class:`~glacierfno.inference.FnoPredictor`
with the MLX backend on Metal and on the CPU: finite, the input as frame 0, both devices
agreeing; ``backend='auto'`` choosing MLX on a Mac; whether PyTorch is installed (the MLX
backend does not need it; tests/test_inference_mlx.py runs it with PyTorch blocked). Then
whether glacier-contrib's PyFnoHydro3d imports and which runs are cached. GLACIER's Mac wheel
runs it inside ``glacier-selftest``; on a GitHub runner (no usable Metal) the CPU device alone
counts (``GLACIERFNO_SELFTEST_CPU_ONLY=1``).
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


def _tiny_run(root: Path):
    import mlx.core as mx
    import yaml
    from .model_builder_mlx import build_model
    from .norm_utils import Normalizer
    ckpt = root / "checkpoints"
    ckpt.mkdir(parents=True)
    cfg = {"model_type": "fno", "n_modes": [4, 4, 4, 4], "hidden_channels": 4,
           "normalization": {"name": "etau75_3d", "vz_target": "minus_tanh_eta"}}
    (ckpt / "config.yaml").write_text(yaml.safe_dump(cfg))
    ev = _events(2, seed=1)
    nz = Normalizer("etau75_3d", _GRID, cfg["normalization"])
    nz.fit_transform(ev)
    nz.save(str(ckpt / "normalizer.npz"))
    mx.random.seed(0)
    model = build_model("fno", n_modes=cfg["n_modes"], hidden_channels=4, log=lambda *a: None)
    mx.eval(model.parameters())
    model.save_weights(str(ckpt / "best_model.safetensors"))


def _events(n, seed=0):
    rng = np.random.default_rng(seed)
    ev = np.empty((n,) + _SHAPE + (_NTAU,), dtype=np.float32)
    ev[:, 0] = rng.uniform(0.05, 20.0, ev[:, 0].shape)
    ev[:, 1:3] = rng.uniform(-0.4, 0.4, ev[:, 1:3].shape)
    eta = _GRID["eta_min"] + _GRID["deta"] * np.arange(_SHAPE[3])
    ev[:, 3] = np.tanh(eta)[:, None] + rng.uniform(-0.05, 0.05, ev[:, 3].shape)
    return ev


def check(log=print) -> bool:
    """Run the checks, one line each (``ok``, ``note`` or ``FAIL``); True if none failed."""
    ok = True

    def say(status, msg):
        nonlocal ok
        ok = ok and status != "FAIL"
        log(f"{status:5s} {msg}")

    try:
        import mlx.core as mx
    except ImportError as e:
        say("FAIL", f"FNO: mlx does not import ({e})")
        return False
    import importlib.util
    from . import __version__ as _v
    from .inference import FnoPredictor, _version_or_pyproject, resolve_backend
    __version__ = _version_or_pyproject(_v)
    devices = ["cpu"] if os.environ.get("GLACIERFNO_SELFTEST_CPU_ONLY") else ["gpu", "cpu"]
    ic = _events(2, seed=2)[..., 0]
    out = {}
    with tempfile.TemporaryDirectory(prefix="glacierfno-selftest-") as tmp:
        try:
            _tiny_run(Path(tmp))
            for dev in devices:
                p = FnoPredictor.from_run(tmp, backend="mlx", device=dev)
                out[dev] = p.predict(ic, grid=_GRID, n_tau=_NTAU, batch_size=2)
        except Exception as e:                                      # noqa: BLE001
            say("FAIL", f"FNO: a tiny run on MLX: {type(e).__name__}: {e}")
            return False
    for dev, evo in out.items():
        if not np.isfinite(evo).all() or not np.array_equal(evo[..., 0], ic):
            say("FAIL", f"FNO: the tiny run on mlx:{dev} is not finite or lost its input frame")
    if len(out) == 2:
        a, b = out["gpu"][..., 1:], out["cpu"][..., 1:]
        rel = float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))
        say("ok" if rel < 1e-5 else "FAIL",
            f"FNO: glacierfno {__version__}, mlx {mx.__version__}: a tiny run on Metal and on "
            f"the CPU agree to {rel:.1e}")
    else:
        say("ok", f"FNO: glacierfno {__version__}, mlx {mx.__version__}: a tiny run on the CPU")
    if sys.platform == "darwin":
        auto = resolve_backend("auto")
        say("ok" if auto == "mlx" else "FAIL", f"FNO: backend 'auto' -> {auto}")
    say("ok", "FNO: PyTorch " + ("installed (the MLX backend does not need it)"
                                 if importlib.util.find_spec("torch") else
                                 "not installed: not needed"))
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
