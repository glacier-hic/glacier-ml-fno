"""cpp/neuralop_mlx_cpp: the export of a PyTorch FNO and, if built, the C++ inference.

test_export_end_to_end runs tools/export_weights.py as a script on a small PyTorch FNO and
checks the exported weights in neuralop_mlx against PyTorch (needs torch and mlx; on Linux the
mlx[cpu] wheel will do). test_fno_infer_matches_torch runs the C++ fno_infer on the same input:
it needs the binary, given as NEURALOP_CPP_BIN=<build>/fno_infer, and is skipped otherwise.

Both once failed: export_weights passed fft_norm (no such argument in neuralop_mlx) and
positional_embedding=True (built no embedding), and the C++ GridEmbeddingND spaced the grid by
(hi-lo)/(n-1) instead of neuralop's (hi-lo)/n, an error of ~1e-3 in the output.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "cpp" / "neuralop_mlx_cpp" / "tools"
SHAPE = (1, 4, 16, 16, 8, 12)
CONFIG = "n_modes: [4, 4, 4, 4]\nhidden_channels: 8\nn_layers: 2\n"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A small PyTorch FNO, its output on a fixed input, and its export."""
    from neuralop.models import FNO
    d = tmp_path_factory.mktemp("export")
    torch.manual_seed(0)
    model = FNO(n_modes=(4, 4, 4, 4), in_channels=4, out_channels=4, hidden_channels=8,
                n_layers=2).eval()
    torch.save({"model_state_dict": model.state_dict()}, d / "fno.pt")
    (d / "config.yaml").write_text(CONFIG)
    x = np.random.default_rng(0).standard_normal(SHAPE).astype(np.float32)
    with torch.no_grad():
        y = model(torch.from_numpy(x)).numpy()
    subprocess.run([sys.executable, str(TOOLS / "export_weights.py"), "--pt", str(d / "fno.pt"),
                    "--train-config", str(d / "config.yaml"), "--out", str(d / "fno.safetensors"),
                    "--config-out", str(d / "fno.json")], check=True, capture_output=True)
    return d, x, y


def test_export_end_to_end(exported):
    d, x, y = exported
    sys.path.insert(0, str(TOOLS))
    try:
        import export_weights as ew
    finally:
        sys.path.remove(str(TOOLS))
    params = json.loads((d / "fno.json").read_text())
    assert params["positional_embedding"] is True and params["n_layers"] == 2
    model = ew._build_mlx_model(params)
    assert model.positional_embedding is not None      # True must build the grid embedding
    model.load_weights(str(d / "fno.safetensors"))
    diff = np.abs(np.array(model(mx.array(x))) - y).max()
    assert diff < 1e-5, f"exported MLX vs torch: max diff {diff:.2e}"


@pytest.mark.skipif(not os.environ.get("NEURALOP_CPP_BIN"),
                    reason="set NEURALOP_CPP_BIN to a built fno_infer")
@pytest.mark.parametrize("flag", [[], ["--cpu"]], ids=["default", "matmul"])
def test_fno_infer_matches_torch(exported, flag):
    d, x, y = exported
    mx.save_safetensors(str(d / "x.safetensors"), {"x": mx.array(x)})
    out = d / f"y{'_'.join(flag)}.safetensors"
    subprocess.run([os.environ["NEURALOP_CPP_BIN"], *flag, "--input", str(d / "x.safetensors"),
                    "--output", str(out), str(d / "fno.safetensors"), str(d / "fno.json")],
                   check=True, capture_output=True)
    diff = np.abs(np.array(mx.load(str(out))["y"]) - y).max()
    assert diff < 1e-5, f"C++ {flag or 'default'} vs torch: max diff {diff:.2e}"
