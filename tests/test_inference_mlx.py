"""FnoPredictor's MLX backend and glacierfno-export-mlx: the same prediction as the PyTorch
backend to round-off, the backend choice, the refusals, and a prediction without PyTorch."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

from glacierfno.eval import fp32_math                               # noqa: E402
from glacierfno.export_mlx import export_mlx                        # noqa: E402
from glacierfno.inference import FnoPredictor, resolve_backend      # noqa: E402

# the tiny run of test_inference.py (by file: tests/ is not a package)
_spec = importlib.util.spec_from_file_location(
    "_test_inference", Path(__file__).with_name("test_inference.py"))
_ti = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ti)
GRID, NTAU, SHAPE = _ti.GRID, _ti.NTAU, _ti.SHAPE
PARITY_SHAPE = list(SHAPE[1:]) + [NTAU]
REPO = Path(__file__).resolve().parents[1]


def _rel(a, b):
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))


def _export(run, **kw):
    return export_mlx(run, shape=PARITY_SHAPE, log=lambda *a, **k: None, **kw)


@pytest.mark.parametrize('norm, model_type', [
    ('etau75_3d', 'fno'), ('cosh_etau75_3d', 'fno'), ('etau75_3d', 'causal_fno4d'),
    ('etau75_3d', 'causal_fno4d_tau_eta'), ('etau75_3d', 'loglo_tau_eta')])
def test_mlx_backend_matches_torch(tmp_path, norm, model_type):
    run, _, _ = _ti._make_run(tmp_path, norm=norm, model_type=model_type)
    out = _export(run)
    meta = json.loads(Path(str(out) + '.json').read_text())
    assert meta['parity_rel_l2'] < 1e-5 and meta['model_type'] == model_type
    ic = _ti._events()[..., 0]
    pt = FnoPredictor.from_run(run, backend='torch', device='cpu').predict(
        ic, grid=GRID, n_tau=NTAU, batch_size=2)
    p = FnoPredictor.from_run(run, backend='mlx')
    ml = p.predict(ic, grid=GRID, n_tau=NTAU, batch_size=2)
    assert ml.shape == pt.shape and ml.dtype == np.float32
    np.testing.assert_array_equal(ml[..., 0], ic)                       # frame 0 = the input
    assert _rel(ml[..., 1:], pt[..., 1:]) < 1e-5
    # batch size does not matter on MLX (one event at a time vs both)
    one = np.concatenate([p.predict(ic[i], grid=GRID, n_tau=NTAU) for i in range(len(ic))])
    assert _rel(one[..., 1:], ml[..., 1:]) < 1e-6


def test_mlx_backend_on_the_cpu_device(tmp_path):
    run, _, _ = _ti._make_run(tmp_path)
    _export(run)
    ic = _ti._events(1)[..., 0]
    gpu = FnoPredictor.from_run(run, backend='mlx').predict(ic, grid=GRID, n_tau=NTAU)
    p = FnoPredictor.from_run(run, backend='mlx', device='cpu')
    assert str(p.device) == 'mlx:cpu'
    cpu = p.predict(ic, grid=GRID, n_tau=NTAU)
    assert _rel(cpu[..., 1:], gpu[..., 1:]) < 1e-5


def test_backend_choice_and_info(tmp_path):
    assert resolve_backend('torch') == 'torch' and resolve_backend('mlx') == 'mlx'
    assert resolve_backend('auto', 'cpu') == 'torch'        # a named device is PyTorch's
    assert resolve_backend('auto', 'cuda:0') == 'torch'
    assert resolve_backend('auto', None) == ('mlx' if sys.platform == 'darwin' else 'torch')
    with pytest.raises(ValueError, match='backend'):
        resolve_backend('jax')
    run, _, _ = _ti._make_run(tmp_path)
    _export(run)
    p = FnoPredictor.from_run(run, backend='mlx')
    assert p.device.type == 'mlx'                           # not 'cuda': no CUDA statistics
    info = p.info
    assert info['backend'] == 'mlx' and info['torch_version'] is None
    assert info['mlx_version'] == mx.__version__
    assert info['checkpoint'].endswith('best_model.safetensors')
    t = FnoPredictor.from_run(run, device='cpu').info
    assert t['backend'] == 'torch' and t['torch_version'] == torch.__version__
    with pytest.raises(ValueError, match='gpu'):
        FnoPredictor.from_run(run, backend='mlx', device='cuda:0')


def test_missing_mlx_weights_say_how_to_make_them(tmp_path):
    run, _, _ = _ti._make_run(tmp_path)
    with pytest.raises(FileNotFoundError, match='glacierfno-export-mlx'):
        FnoPredictor.from_run(run, backend='mlx')


def test_export_last_checkpoint_and_no_overwrite(tmp_path):
    run, _, _ = _ti._make_run(tmp_path)
    best = _export(run)
    with pytest.raises(FileExistsError, match='--force'):
        _export(run)
    assert _export(run, force=True) == best
    last = _export(run, checkpoint='last')
    assert last.name == 'last_model.safetensors'
    ic = _ti._events(1)[..., 0]
    a = FnoPredictor.from_run(run, backend='mlx').predict(ic, grid=GRID, n_tau=NTAU)
    b = FnoPredictor.from_run(run, backend='mlx', checkpoint='last').predict(
        ic, grid=GRID, n_tau=NTAU)
    np.testing.assert_array_equal(a, b)                     # the fixture saves the same weights


def test_settings_without_an_mlx_twin_are_refused(tmp_path):
    run, _, cfg = _ti._make_run(tmp_path)
    cfg['domain_padding'] = {'eta': 0.125}
    (run / 'checkpoints' / 'config.yaml').write_text(yaml.safe_dump(cfg))
    with pytest.raises(NotImplementedError, match="backend='torch'"):
        FnoPredictor.from_run(run, backend='mlx')
    with pytest.raises(NotImplementedError, match='domain_padding'):
        _export(run)


def test_prediction_without_pytorch(tmp_path):
    """The MLX backend imports neither torch nor the neuraloperator fork."""
    run, _, _ = _ti._make_run(tmp_path)
    _export(run)
    ic = _ti._events(2)[..., 0]
    np.save(tmp_path / 'ic.npy', ic)
    ref = FnoPredictor.from_run(run, backend='mlx').predict(ic, grid=GRID, n_tau=NTAU)
    script = f"""
import sys
sys.modules['torch'] = None                 # any `import torch` now raises ImportError
sys.modules['neuralop'] = None
import numpy as np
from glacierfno.inference import FnoPredictor
p = FnoPredictor.from_run({str(run)!r})     # backend 'auto': MLX on a Mac
assert p.backend == 'mlx', p.backend
evo = p.predict(np.load({str(tmp_path / 'ic.npy')!r}), grid={GRID!r}, n_tau={NTAU})
np.save({str(tmp_path / 'evo.npy')!r}, evo)
assert 'torch' not in [m for m, v in sys.modules.items() if v is not None]
print(p.info['backend'], p.info['torch_version'])
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(REPO / 'python')] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                                  if p]))
    r = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                       env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ['mlx', 'None']
    np.testing.assert_allclose(np.load(tmp_path / 'evo.npy'), ref, rtol=0, atol=1e-6)


def test_fp32_math_restores_the_flags():
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    old = (cudnn.allow_tf32, matmul.allow_tf32)
    try:
        cudnn.allow_tf32 = matmul.allow_tf32 = True
        with fp32_math():
            assert not cudnn.allow_tf32 and not matmul.allow_tf32
        assert cudnn.allow_tf32 and matmul.allow_tf32
    finally:
        cudnn.allow_tf32, matmul.allow_tf32 = old
