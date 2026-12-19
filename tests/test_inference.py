"""glacierfno.inference.FnoPredictor: a trained run, the physical initial frame in and the
physical evolution out, the same numbers as evaluate.py's inference path."""

from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from glacierfno.eval import iter_inference                          # noqa: E402
from glacierfno.inference import (FnoPredictor, load_normalizer,    # noqa: E402
                                  physical_prediction, resolve_model_dir)
from glacierfno.model_builder import build_model                    # noqa: E402
from glacierfno.norm_utils import Normalizer                        # noqa: E402

GRID = {'tau_min': 0.5, 'dtau': 0.1, 'eta_min': -1.5, 'deta': 0.5,
        'x_min': -3.0, 'dx': 1.0, 'y_min': -3.0, 'dy': 1.0}
SHAPE = (4, 6, 6, 7)          # C, nx, ny, neta
NTAU = 5


def _events(n=3, seed=0):
    """Physical events (n, 4, nx, ny, neta, NTAU): e > 0, |v| < 1, vz near tanh(eta)."""
    rng = np.random.default_rng(seed)
    ev = np.empty((n,) + SHAPE + (NTAU,), dtype=np.float32)
    ev[:, 0] = rng.uniform(0.05, 20.0, ev[:, 0].shape)
    ev[:, 1:3] = rng.uniform(-0.4, 0.4, ev[:, 1:3].shape)
    eta = GRID['eta_min'] + GRID['deta'] * np.arange(SHAPE[3])
    ev[:, 3] = np.tanh(eta)[:, None] + rng.uniform(-0.05, 0.05, ev[:, 3].shape)
    return ev


def _make_run(tmp_path, windowing=None, norm='etau75_3d', model_type='fno'):
    """A tiny trained-looking run: config.yaml, normalizer.npz, best and last weights."""
    model_dir = tmp_path / 'run' / 'checkpoints'
    model_dir.mkdir(parents=True)
    cfg = {'model_type': model_type, 'n_modes': [4, 4, 4, 4], 'hidden_channels': 4,
           'normalization': {'name': norm, 'vz_target': 'minus_tanh_eta'},
           'input_files': ['/nowhere/train_0001.h5'], 'model_dir': '/nowhere/checkpoints'}
    if windowing:
        cfg['windowing'] = windowing
    if model_type == 'loglo_tau_eta':
        cfg['loglo_tau_eta'] = {'patch_size': [2, 2, 7]}      # divides the 6 x 6 x 7 grid
    (model_dir / 'config.yaml').write_text(yaml.safe_dump(cfg))
    nz = Normalizer(norm, GRID, cfg['normalization'])
    nz.fit_transform(_events(4, seed=1))                 # the data-driven refs, if any
    nz.save(str(model_dir / 'normalizer.npz'))
    torch.manual_seed(0)
    model = build_model(model_type, n_modes=cfg['n_modes'], hidden_channels=4,
                        device='cpu', sample_x_shape=(1,) + SHAPE + (NTAU - 1,),
                        grid_params=GRID, loglo_cfg=cfg.get('loglo_tau_eta'),
                        log=lambda *a: None)
    torch.save(model.state_dict(), model_dir / 'best_model_state_dict.pt')
    torch.save({'model_state_dict': model.state_dict()}, model_dir / 'last_model.pt')
    return tmp_path / 'run', model, cfg


@pytest.mark.parametrize('norm, model_type', [
    ('etau75_3d', 'fno'), ('none', 'fno'), ('etau75_eta_3d', 'fno'),
    ('etau75_eta_shape_3d', 'fno'), ('cosh_etau75_3d', 'fno'),
    ('etau75_3d', 'causal_fno4d'), ('etau75_3d', 'causal_fno4d_tau_eta'),
    ('etau75_3d', 'loglo_tau_eta')])
def test_predict_equals_the_evaluation_path(tmp_path, norm, model_type):
    run, model, _ = _make_run(tmp_path, norm=norm, model_type=model_type)
    ev = _events()
    p = FnoPredictor.from_run(run, device='cpu')
    evo = p.predict(ev[..., 0], grid=GRID, n_tau=NTAU, batch_size=2)
    assert evo.shape == ev.shape and evo.dtype == np.float32
    np.testing.assert_array_equal(evo[..., 0], ev[..., 0])            # frame 0 = the input
    nz = load_normalizer(resolve_model_dir(run))
    model.eval()
    got = np.concatenate([b for _, b, _ in iter_inference(
        model, 'torch', torch.device('cpu'), ev, nz, batch_size=2)], axis=0)
    np.testing.assert_array_equal(evo[..., 1:], got)                  # bit for bit


def test_output_is_physical(tmp_path):
    run, _, _ = _make_run(tmp_path)
    ev = _events()
    evo = FnoPredictor.from_run(run, device='cpu').predict(ev[..., 0], grid=GRID,
                                                          n_tau=NTAU)
    assert np.all(np.abs(evo[:, 3]) <= 1.0)                           # vz back, clipped
    # the network output differs from tanh(eta) by a small dvz: undoing the target
    # brings vz back near tanh(eta) (a raw-target model would sit near 0 there)
    eta = GRID['eta_min'] + GRID['deta'] * np.arange(SHAPE[3])
    dev = np.abs(evo[:, 3, ..., 1:] - np.tanh(eta)[:, None]).mean()
    assert dev < np.abs(evo[:, 3, ..., 1:]).mean()


def test_single_event_and_last_checkpoint(tmp_path):
    run, _, _ = _make_run(tmp_path)
    ic = _events(1)[0, ..., 0]
    a = FnoPredictor.from_run(run, device='cpu').predict(ic, grid=GRID, n_tau=NTAU)
    b = FnoPredictor.from_run(run, device='cpu', checkpoint='last').predict(
        ic, grid=GRID, n_tau=NTAU)
    assert a.shape == (1,) + SHAPE + (NTAU,)
    np.testing.assert_array_equal(a, b)                               # same weights saved


def test_grid_mismatch_refused(tmp_path):
    run, _, _ = _make_run(tmp_path)
    p = FnoPredictor.from_run(run, device='cpu')
    with pytest.raises(ValueError, match='not the training grid'):
        p.predict(_events(1)[..., 0], grid=dict(GRID, eta_min=-4.84375), n_tau=NTAU)
    with pytest.raises(ValueError, match='n_tau'):
        p.predict(_events(1)[..., 0], grid=GRID)


def test_one_step_models_refused(tmp_path):
    run, _, _ = _make_run(tmp_path, windowing={'mode': 'autoregressive'})
    with pytest.raises(ValueError, match='trajectory'):
        FnoPredictor.from_run(run, device='cpu')


def test_missing_normalizer_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match='normalizer.npz'):
        FnoPredictor.from_run(tmp_path, device='cpu')


def test_velocity_limit_and_info(tmp_path):
    run, _, _ = _make_run(tmp_path)
    p = FnoPredictor.from_run(run, device='cpu', v_max=0.5)
    evo = p.predict(_events(1)[..., 0], grid=GRID, n_tau=NTAU)
    speed = np.sqrt((evo[:, 1:, ..., 1:] ** 2).sum(axis=1))
    assert speed.max() <= 0.5 + 1e-6
    info = p.info
    assert info['velocity_limit'] == 0.5 and info['vacuum_fill'] is None
    assert info['vz_target'] == 'minus_tanh_eta' and info['normalization'] == 'etau75_3d'
    assert info['checkpoint'].endswith('best_model_state_dict.pt')


def test_predict_source_uses_each_events_initial_frame(tmp_path):
    run, _, _ = _make_run(tmp_path)
    ev = _events(3)
    p = FnoPredictor.from_run(run, device='cpu')
    parts = list(p.predict_source(ev, grid=GRID, indices=[2, 0], batch_size=1))
    assert [list(r) for r, _ in parts] == [[2], [0]]
    direct = p.predict(ev[[2, 0], ..., 0], grid=GRID, n_tau=NTAU, batch_size=1)
    np.testing.assert_array_equal(np.concatenate([e for _, e in parts]), direct)


def test_physical_prediction_without_normalizer():
    out = np.ones((1, 4, 2, 2, 2, 3), dtype=np.float32)
    assert physical_prediction(None, out[..., :1], out) is out


def test_workflow_model_shim_reexports_the_package_builder():
    # by file, not `import _model`: workflow_mlx has a `_model` of its own
    import importlib.util
    from glacierfno import model_builder
    path = Path(__file__).resolve().parents[1] / 'workflow_torch' / '_model.py'
    spec = importlib.util.spec_from_file_location('workflow_torch_model', path)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    for name in ('build_model', 'tau_grid_origin', 'embedding_scales',
                 'parse_domain_padding', 'PADDING_AXES'):
        assert getattr(shim, name) is getattr(model_builder, name)


def test_run_dir_train_yaml_fallback(tmp_path):
    # experiments' layout: the config is run_dir/train.yaml, none in checkpoints/
    run, _, cfg = _make_run(tmp_path)
    (run / 'checkpoints' / 'config.yaml').rename(run / 'train.yaml')
    p = FnoPredictor.from_run(run, device='cpu')
    assert p.train_config == run / 'train.yaml'
    assert p.predict(_events(1)[..., 0], grid=GRID, n_tau=NTAU).shape[-1] == NTAU


def test_predict_source_with_training_slices(tmp_path):
    # a run trained on a crop: the cropped grid (moved eta and tau origins) is the one
    # checked, and the events are cut as in training
    run, _, cfg = _make_run(tmp_path)
    cfg.update(etaslice=[1, 6], tauslice=[1, None])
    (run / 'checkpoints' / 'config.yaml').write_text(yaml.safe_dump(cfg))
    crop = dict(GRID, eta_min=GRID['eta_min'] + GRID['deta'],
                tau_min=GRID['tau_min'] + GRID['dtau'])
    Normalizer('etau75_3d', crop, cfg['normalization']).save(
        str(run / 'checkpoints' / 'normalizer.npz'))
    ev = _events(2)
    p = FnoPredictor.from_run(run, device='cpu')
    (_, evo), = list(p.predict_source(ev, grid=GRID, batch_size=2))
    assert evo.shape == (2, 4, 6, 6, 5, NTAU - 1)
    np.testing.assert_array_equal(evo[..., 0], ev[:, :, :, :, 1:6, 1])
    with pytest.raises(ValueError, match='not the training grid'):
        p.predict(ev[..., 0], grid=GRID, n_tau=NTAU)          # the uncropped grid


def test_training_view_reproduces_predict_source(tmp_path):
    # a live source reads the initial frame itself: the crops, grid and frame count from
    # training_view, then predict() -- the same numbers as predict_source
    run, _, cfg = _make_run(tmp_path)
    cfg.update(etaslice=[1, 6], tauslice=[1, None])
    (run / 'checkpoints' / 'config.yaml').write_text(yaml.safe_dump(cfg))
    crop = dict(GRID, eta_min=GRID['eta_min'] + GRID['deta'],
                tau_min=GRID['tau_min'] + GRID['dtau'])
    Normalizer('etau75_3d', crop, cfg['normalization']).save(
        str(run / 'checkpoints' / 'normalizer.npz'))
    ev = _events(2)
    p = FnoPredictor.from_run(run, device='cpu')
    sl, grid, n_tau = p.training_view(GRID, ev.shape)
    assert n_tau == NTAU - 1
    assert grid['eta_min'] == pytest.approx(crop['eta_min'])
    assert grid['tau_min'] == pytest.approx(crop['tau_min'])
    t0 = range(*sl['tauslice'].indices(NTAU))[0]
    ic = ev[:, :, sl['xyslice'], sl['xyslice'], sl['etaslice'], t0]
    live = p.predict(ic, grid=grid, n_tau=n_tau, batch_size=2)
    (_, ref), = list(p.predict_source(ev, grid=GRID, batch_size=2))
    np.testing.assert_array_equal(live, ref)


def test_build_info_commit(tmp_path):
    """In glacier-ml-fno's image glacierfno has no .git: the commit comes from BUILD_INFO.txt."""
    from glacierfno.inference import _build_info_commit
    bi = tmp_path / 'BUILD_INFO.txt'
    bi.write_text('# glacier-ml-fno image build 2026-12-18T20:30:20Z\n'
                  'glacier-ml-fno 0c108766524eb459c9c264f8febac78cf33a203c (glacier-v0.5.0)\n'
                  'torch 2.11.0+cu130 CUDA 13.0 sm_80 sm_90\n')
    assert _build_info_commit(bi) == 'glacier-v0.5.0'
    bi.write_text('glacier-ml-fno 0c108766524eb459c9c264f8febac78cf33a203c ()\n')
    assert _build_info_commit(bi) == '0c108766524e'
    bi.write_text('glacier-ml-fno 0c108766524eb459c9c264f8febac78cf33a203c\n')
    assert _build_info_commit(bi) == '0c108766524e'
    bi.write_text('torch 2.11.0\n')
    assert _build_info_commit(bi) is None
    assert _build_info_commit(tmp_path / 'missing.txt') is None


def test_git_commit_sees_lightweight_release_tags(tmp_path):
    """The release tags are lightweight: a checkout at glacier-v0.5.0 reported
    glacier-v0.4.0-17-g0c10876 with plain ``git describe``."""
    import shutil
    import subprocess
    from glacierfno.inference import _git_commit
    if shutil.which('git') is None:
        pytest.skip('no git')
    git = ['git', '-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false']
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'f').write_text('x')
    subprocess.run(['git', 'add', 'f'], cwd=tmp_path, check=True)
    subprocess.run(git + ['commit', '-q', '-m', 'c'], cwd=tmp_path, check=True)
    subprocess.run(git + ['tag', '-a', 'glacier-v0.4.0', '-m', 'annotated'], cwd=tmp_path, check=True)
    (tmp_path / 'f').write_text('y')
    subprocess.run(git + ['commit', '-q', '-am', 'c2'], cwd=tmp_path, check=True)
    subprocess.run(['git', 'tag', 'glacier-v0.5.0'], cwd=tmp_path, check=True)   # lightweight
    assert _git_commit(tmp_path) == 'glacier-v0.5.0'
