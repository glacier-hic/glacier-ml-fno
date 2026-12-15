"""Tests for the Tier-1 windowing collate, the leakage gate, and rollout.

PLAN_iterative_rollout.md §8 B' (Tier 1), §7c (the leakage trap) and §8 D
(rollout evaluation).

The decisive tests here are:

* ``test_trajectory_output_is_unchanged`` — the default path must be
  byte-identical to the pre-windowing collate.  Everything else is opt-in.
* ``test_leakage_gate_*`` — ``windowing: autoregressive`` with a tau-mixing
  model is *catastrophic and silent*: the target y_k sits at tau index k+1 of
  the input, plain FNO's joint rfftn reads it, the loss goes to ~0 on an
  identity shift and nothing is learned.  It has to be a hard error.
* ``test_rollout_matches_teacher_forcing_for_an_exact_model`` — the rollout
  driver and the teacher-forced reference must agree when the model is exact,
  or any measured gap is the driver's bug rather than exposure bias.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from glacierfno.data.collate import (AR_MODES, TAU_SAFE_MODEL_TYPES, _Collate,  # noqa: E402
                          make_collate, resolve_windowing, validate_windowing)
from glacierfno.rollout import (growing_prefix_rollout, rollout_gap,           # noqa: E402
                     teacher_forced)
from glacierfno.training_utils import LastPositionLoss                          # noqa: E402

N, C, X, Y, Z, T = 3, 4, 5, 5, 4, 12
GRID = {'tau_min': 0.58, 'dtau': 0.1, 'eta_min': -5.0, 'deta': 0.3125}


@pytest.fixture
def events():
    rng = np.random.default_rng(0)
    # Make the tau index recoverable from the values, so a window's provenance
    # can be asserted exactly rather than by shape alone.
    base = rng.random((N, C, X, Y, Z, 1)).astype(np.float32)
    return [base[i] + np.arange(T, dtype=np.float32) for i in range(N)]


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------
def test_default_is_trajectory():
    assert resolve_windowing(None, T) == {
        'mode': 'trajectory', 'window': T - 1, 'start': 'zero',
        'loss_positions': 'all', 'n_starts': 1, 'per_sample_start': False,
        'skip_freezeout': True}


def test_presets_resolve_to_the_parameterized_form():
    assert resolve_windowing({'mode': 'autoregressive'}, T)['window'] == T - 1
    assert resolve_windowing({'mode': 'pair'}, T)['window'] == 1
    # pair with a fixed start would be the same tau_0 pair every time
    assert resolve_windowing({'mode': 'pair'}, T)['start'] == 'random'
    assert resolve_windowing({'mode': 'pair', 'start': 'zero'}, T)['start'] == 'zero'


@pytest.mark.parametrize('cfg,match', [
    ({'mode': 'sliding'}, 'windowing.mode must be one of'),
    ({'mode': 'window'}, "requires windowing.window"),
    ({'mode': 'window', 'window': 0}, r'1 <= W <= T-1'),
    ({'mode': 'window', 'window': T}, r'1 <= W <= T-1'),
    ({'mode': 'autoregressive', 'window': 4}, "window\\(T-1\\)"),
    ({'mode': 'autoregressive', 'start': 'random'}, "fixes start='zero'"),
    ({'mode': 'pair', 'window': 3}, "is window\\(1\\)"),
    ({'mode': 'trajectory', 'loss_positions': 'last'}, "must be 'all' for mode"),
    ({'mode': 'window', 'window': 3, 'start': 'middle'}, "'zero' or 'random'"),
    ({'mode': 'window', 'window': 3, 'loss_positions': 'first'}, "'all' or 'last'"),
    ({'windo': 3}, 'unknown windowing keys'),
])
def test_resolution_rejects_bad_config(cfg, match):
    with pytest.raises(ValueError, match=match):
        resolve_windowing(cfg, T)


# ---------------------------------------------------------------------------
# the leakage gate (§7c)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mode', AR_MODES)
def test_leakage_gate_rejects_tau_mixing_models(mode):
    cfg = {'mode': mode}
    if mode == 'window':
        cfg['window'] = 4
    with pytest.raises(ValueError, match='leaks'):
        validate_windowing(cfg, 'fno')


@pytest.mark.parametrize('model_type', TAU_SAFE_MODEL_TYPES)
def test_leakage_gate_allows_tau_safe_models(model_type):
    validate_windowing({'mode': 'autoregressive'}, model_type)


def test_leakage_gate_exempts_loss_on_last():
    """Loss-on-last cannot leak whatever the architecture: the supervised target
    u_{s+W} is simply not in the input."""
    validate_windowing({'mode': 'window', 'window': 4, 'loss_positions': 'last'},
                       'fno')


def test_trajectory_is_always_allowed():
    validate_windowing(None, 'fno')
    validate_windowing({'mode': 'trajectory'}, 'fno')


# ---------------------------------------------------------------------------
# the collate
# ---------------------------------------------------------------------------
def test_trajectory_output_is_unchanged(events):
    """The default path must be byte-identical to the pre-windowing collate."""
    out = make_collate(None, T, 'torch')(events)
    assert set(out) == {'x', 'y'}                     # no new keys leak in
    batch = np.stack(events, axis=0)
    assert np.array_equal(out['x'].numpy(), np.repeat(batch[..., :1], T - 1, axis=-1))
    assert np.array_equal(out['y'].numpy(), batch[..., 1:T])


def test_autoregressive_shifts_by_one(events):
    out = make_collate(None, T, 'torch', {'mode': 'autoregressive'},
                       grid_params=GRID)(events)
    batch = np.stack(events, axis=0)
    assert np.array_equal(out['x'].numpy(), batch[..., :T - 1])
    assert np.array_equal(out['y'].numpy(), batch[..., 1:T])
    # y is x shifted one tau step — the property the leakage gate exists for
    assert np.allclose(out['y'].numpy(), out['x'].numpy() + 1.0)


def test_window_slices_at_the_start(events):
    out = make_collate(None, T, 'torch', {'mode': 'window', 'window': 4},
                       grid_params=GRID)(events)
    batch = np.stack(events, axis=0)
    assert np.array_equal(out['x'].numpy(), batch[..., 0:4])
    assert np.array_equal(out['y'].numpy(), batch[..., 1:5])


def test_loss_positions_last_emits_one_target(events):
    out = make_collate(None, T, 'torch',
                       {'mode': 'window', 'window': 4, 'loss_positions': 'last'},
                       grid_params=GRID)(events)
    batch = np.stack(events, axis=0)
    assert out['x'].shape[-1] == 4
    assert out['y'].shape[-1] == 1
    assert np.array_equal(out['y'].numpy(), batch[..., 4:5])
    # the target is NOT in the input — this is why it is exempt from the gate
    assert not np.any(np.all(out['x'].numpy() == out['y'].numpy(), axis=tuple(range(5))))


def test_random_start_stays_in_bounds(events):
    coll = make_collate(None, T, 'torch',
                        {'mode': 'window', 'window': 3, 'start': 'random'},
                        grid_params=GRID)
    batch = np.stack(events, axis=0)
    seen = set()
    for _ in range(200):
        out = coll(events)
        # recover s from the value encoding (base + tau index)
        s = int(round(float(out['x'][0, 0, 0, 0, 0, 0] - batch[0, 0, 0, 0, 0, 0])))
        seen.add(s)
        assert 0 <= s <= T - 3
        assert np.array_equal(out['x'].numpy(), batch[..., s:s + 3])
        assert np.array_equal(out['y'].numpy(), batch[..., s + 1:s + 4])
    assert len(seen) > 1, 'start never varied'
    # n_starts = T - W, so the legal starts are 0 .. T-W-1: at s = T-W the target
    # slice s+W would fall off the end of the trajectory.
    assert coll.win['n_starts'] == T - 3
    assert max(seen) == T - 3 - 1, 'the last legal start was never drawn'
    assert min(seen) == 0


def test_random_start_emits_matching_tau_labels(events):
    coll = make_collate(None, T, 'torch',
                        {'mode': 'window', 'window': 3, 'start': 'random'},
                        grid_params=GRID)
    batch = np.stack(events, axis=0)
    for _ in range(50):
        out = coll(events)
        s = int(round(float(out['x'][0, 0, 0, 0, 0, 0] - batch[0, 0, 0, 0, 0, 0])))
        expected = GRID['tau_min'] + GRID['dtau'] * (s + np.arange(3))
        assert np.allclose(out['tau'].numpy(), expected, atol=1e-5)


def test_random_start_requires_a_grid():
    """Without tau labels a moving start silently feeds the embedding the wrong
    physical tau on every batch."""
    with pytest.raises(ValueError, match='needs grid_params'):
        make_collate(None, T, 'torch', {'mode': 'window', 'window': 3,
                                        'start': 'random'})


def test_windowed_modes_emit_u0(events):
    out = make_collate(None, T, 'torch', {'mode': 'window', 'window': 3,
                                          'start': 'random'}, grid_params=GRID)(events)
    batch = np.stack(events, axis=0)
    assert np.array_equal(out['u0'].numpy(), batch[..., :1])


def test_collate_is_picklable_without_its_rng(events):
    """DataLoader workers pickle the collate; a shared RNG would make every
    worker draw the same starts."""
    import pickle
    coll = make_collate(None, T, 'torch', {'mode': 'pair'}, grid_params=GRID)
    coll(events)                                   # force the RNG into existence
    assert coll._rng is not None
    revived = pickle.loads(pickle.dumps(coll))
    assert revived._rng is None
    assert revived.win == coll.win


def test_normalization_runs_before_windowing(events):
    """Normalising the whole trajectory and then slicing is what makes a window
    equal slice k of the full-sequence normalisation — the bug being avoided is
    normalising after slicing, which treats every sample as tau_0."""
    from glacierfno.norm_utils import Normalizer
    norm = Normalizer('etau75_3d', GRID, {})
    full = norm.transform(np.stack(events, axis=0))
    out = make_collate(norm, T, 'torch', {'mode': 'window', 'window': 4},
                       grid_params=GRID)(events)
    assert np.allclose(out['x'].numpy(), full[..., 0:4], rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# LastPositionLoss
# ---------------------------------------------------------------------------
def test_last_position_loss_slices_the_prediction():
    calls = {}

    def fake(y_pred, y, **kw):
        calls['shape'] = tuple(y_pred.shape)
        return torch.tensor(0.0)

    pred = torch.randn(2, C, X, Y, Z, 5)
    LastPositionLoss(fake)(pred, torch.randn(2, C, X, Y, Z, 1))
    assert calls['shape'][-1] == 1


def test_last_position_loss_is_a_noop_when_shapes_agree():
    pred = torch.randn(2, C, X, Y, Z, 5)
    y = torch.randn(2, C, X, Y, Z, 5)
    wrapped = LastPositionLoss(lambda a, b, **kw: (a - b).abs().sum())
    assert torch.allclose(wrapped(pred, y), (pred - y).abs().sum())


# ---------------------------------------------------------------------------
# rollout (§8 D)
# ---------------------------------------------------------------------------
class _ExactStep(torch.nn.Module):
    """u_{k+1} = u_k + 1 — the map the fixture data satisfies exactly.

    A perfect model must show zero rollout-vs-teacher gap; any gap is the
    driver's own bug.
    """

    def forward(self, x, **kwargs):
        return x + 1.0


class _Drifting(torch.nn.Module):
    """u_{k+1} = u_k + 1 + eps.  Error compounds under rollout and does not under
    teacher forcing — the signature of exposure bias."""

    def __init__(self, eps=0.05):
        super().__init__()
        self.eps = eps

    def forward(self, x, **kwargs):
        return x + 1.0 + self.eps


@pytest.fixture
def traj():
    rng = np.random.default_rng(1)
    base = rng.random((N, C, X, Y, Z, 1)).astype(np.float32)
    return base + np.arange(T, dtype=np.float32)


def test_rollout_is_exact_for_an_exact_model(traj):
    pred = growing_prefix_rollout(_ExactStep(), traj, None, torch.device('cpu'))
    assert pred.shape == (N, C, X, Y, Z, T - 1)
    assert np.allclose(pred, traj[..., 1:], atol=1e-5)


def test_teacher_forcing_is_exact_for_an_exact_model(traj):
    pred = teacher_forced(_ExactStep(), traj, None, torch.device('cpu'))
    assert np.allclose(pred, traj[..., 1:], atol=1e-5)


def test_rollout_matches_teacher_forcing_for_an_exact_model(traj):
    dev = torch.device('cpu')
    gap = rollout_gap(growing_prefix_rollout(_ExactStep(), traj, None, dev),
                      teacher_forced(_ExactStep(), traj, None, dev),
                      traj[..., 1:])
    assert abs(gap['final_gap']) < 1e-5
    assert abs(gap['mean_gap']) < 1e-5


def test_drift_compounds_under_rollout_only(traj):
    """The measurement the whole step exists for: a constant per-step bias grows
    linearly under rollout and stays constant under teacher forcing."""
    dev = torch.device('cpu')
    model = _Drifting(0.05)
    roll = growing_prefix_rollout(model, traj, None, dev)
    tf = teacher_forced(model, traj, None, dev)
    # teacher forcing: every position is off by exactly eps
    assert np.allclose(tf - traj[..., 1:], 0.05, atol=1e-4)
    # rollout: position k is off by (k+1)*eps
    err = (roll - traj[..., 1:]).mean(axis=(0, 1, 2, 3, 4))
    assert np.allclose(err, 0.05 * np.arange(1, T), atol=1e-3)
    gap = rollout_gap(roll, tf, traj[..., 1:])
    assert gap['gap'][0] < gap['gap'][-1]
    assert gap['final_gap'] > 0


def test_rollout_passes_tau_labels_for_each_prefix_length():
    """A tau-embedding model must see the prefix's own tau grid at every step,
    not a grid pinned to one window length."""
    seen = []

    class _Recorder(torch.nn.Module):
        def forward(self, x, tau=None, **kw):
            seen.append(None if tau is None else tuple(np.round(tau.numpy(), 6)))
            return x + 1.0

    traj = np.zeros((1, C, X, Y, Z, 5), dtype=np.float32)
    growing_prefix_rollout(_Recorder(), traj, None, torch.device('cpu'),
                           tau_min=GRID['tau_min'], dtau=GRID['dtau'])
    assert [len(s) for s in seen] == [1, 2, 3, 4]
    assert np.allclose(seen[-1], GRID['tau_min'] + GRID['dtau'] * np.arange(4),
                       atol=1e-5)


def test_rollout_rejects_out_of_range_steps(traj):
    with pytest.raises(ValueError, match='n_steps must satisfy'):
        growing_prefix_rollout(_ExactStep(), traj, None, torch.device('cpu'),
                               n_steps=T)


def test_rollout_inverts_once_on_the_assembled_trajectory(traj):
    """Iterating in normalised space and inverting once must reproduce the
    physical trajectory — per-step inversion is wrong for the normalizers that
    derive tau positionally."""
    from glacierfno.norm_utils import Normalizer

    norm = Normalizer('etau75_3d', GRID, {})
    normed = np.asarray(norm.transform(np.abs(traj) + 1.0), dtype=np.float32)

    class _Replay(torch.nn.Module):
        """Returns the true next normalised slice for whatever prefix it gets."""
        def forward(self, x, **kw):
            k = x.shape[-1]
            return torch.from_numpy(normed[..., 1:k + 1])

    pred = growing_prefix_rollout(_Replay(), np.abs(traj) + 1.0, norm,
                                  torch.device('cpu'), batch_size=N)
    assert np.allclose(pred, (np.abs(traj) + 1.0)[..., 1:], rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# rollout_gap: freeze-out masking
# ---------------------------------------------------------------------------
def _gap_inputs(n_steps=8, dead_from=6):
    """Truth zero-padded past `dead_from`, as real events are."""
    rng = np.random.default_rng(3)
    truth = rng.random((4, C, X, Y, Z, n_steps)).astype(np.float32) + 1.0
    truth[..., dead_from:] = 0.0
    roll = truth * 1.10
    teach = truth * 1.01
    return roll, teach, truth


def test_rollout_gap_excludes_freezeout_padding():
    """A relative error past freeze-out divides by a structurally zero truth and
    produces 1e11-scale garbage that swamps the curve."""
    roll, teach, truth = _gap_inputs()
    gap = rollout_gap(roll, teach, truth)
    assert gap['n_steps_reported'] == 6
    assert gap['last_step_reported'] == 5
    assert np.isnan(gap['gap'][6:]).all()
    assert np.isfinite(gap['gap'][:6]).all()
    # 10% vs 1% relative error -> a gap of ~0.09 at every reported step
    assert np.allclose(gap['gap'][:6], 0.09, atol=1e-4)
    assert gap['final_gap'] == pytest.approx(0.09, abs=1e-4)


def test_fully_dead_steps_stay_excluded_even_at_min_live_frac_zero():
    """min_live_frac=0 lowers the reporting threshold, but a step where *no*
    event is live has nothing to average and stays nan regardless."""
    roll, teach, truth = _gap_inputs()
    gap = rollout_gap(roll, teach, truth, min_live_frac=0.0)
    assert gap['n_steps_reported'] == 6
    assert np.isnan(gap['gap'][6:]).all()
    assert (gap['live_frac'][6:] == 0).all()


def test_rollout_gap_partial_liveness_counts_live_events_only():
    """A tau step where only some events survive must average over those, not
    dilute with zeros from the frozen-out ones."""
    rng = np.random.default_rng(4)
    truth = rng.random((4, C, X, Y, Z, 4)).astype(np.float32) + 1.0
    truth[2:, ..., 3] = 0.0                      # 2 of 4 events dead at k=3
    gap = rollout_gap(truth * 1.10, truth * 1.01, truth, min_live_frac=0.5)
    assert gap['live_frac'][3] == pytest.approx(0.5)
    assert np.isfinite(gap['gap'][3])
    assert gap['gap'][3] == pytest.approx(0.09, abs=1e-4)


def test_rollout_gap_raises_when_everything_is_dead():
    truth = np.zeros((2, C, X, Y, Z, 3), dtype=np.float32)
    with pytest.raises(ValueError, match='past freeze-out'):
        rollout_gap(truth, truth, truth)


def test_rollout_gap_rejects_shape_mismatch():
    roll, teach, truth = _gap_inputs()
    with pytest.raises(ValueError, match='shape mismatch'):
        rollout_gap(roll[..., :-1], teach, truth)


def test_rollout_and_teacher_forcing_agree_at_the_first_step(traj):
    """Step 0 sees the same real u_0 either way, so the two must coincide there.
    A nonzero gap at k=0 means the driver is wrong, not that the model drifts."""
    dev = torch.device('cpu')
    model = _Drifting(0.05)
    gap = rollout_gap(growing_prefix_rollout(model, traj, None, dev),
                      teacher_forced(model, traj, None, dev),
                      traj[..., 1:])
    assert abs(gap['gap'][0]) < 1e-6
    assert gap['gap'][-1] > gap['gap'][0]


# ---------------------------------------------------------------------------
# run_inference must score the model on the task it was trained for
# ---------------------------------------------------------------------------
def test_run_inference_respects_the_windowing_mode():
    """A trajectory-trained model needs the IC-repeat input; an autoregressive
    one never saw a constant input and must be fed the true prefix.  Feeding the
    wrong one scores the model on a task it never trained on, silently."""
    from glacierfno.eval import run_inference

    rng = np.random.default_rng(0)
    events = rng.random((3, C, X, Y, Z, T)).astype(np.float32) + 1.0

    class _Echo(torch.nn.Module):
        """Returns its input, so the output identifies which x it was given."""
        def forward(self, x, **kw):
            return x

    for mode in ('trajectory', 'autoregressive'):
        pred, true = run_inference(_Echo(), 'torch', torch.device('cpu'), events,
                                   None, batch_size=2, windowing={'mode': mode})
        assert pred.shape == true.shape == (3, C, X, Y, Z, T - 1)
        assert np.allclose(true, events[..., 1:], atol=1e-5)
        if mode == 'trajectory':
            assert np.allclose(pred, np.repeat(events[..., :1], T - 1, -1), atol=1e-5)
        else:
            assert np.allclose(pred, events[..., :T - 1], atol=1e-5)


def test_run_inference_defaults_to_trajectory():
    from glacierfno.eval import run_inference
    rng = np.random.default_rng(0)
    events = rng.random((2, C, X, Y, Z, T)).astype(np.float32) + 1.0

    class _Echo(torch.nn.Module):
        def forward(self, x, **kw):
            return x

    a, _ = run_inference(_Echo(), 'torch', torch.device('cpu'), events, None,
                         batch_size=2)
    b, _ = run_inference(_Echo(), 'torch', torch.device('cpu'), events, None,
                         batch_size=2, windowing={'mode': 'trajectory'})
    assert np.allclose(a, b)


def test_run_inference_rejects_a_windowed_mode():
    """One short window per batch cannot be assembled into a trajectory."""
    from glacierfno.eval import run_inference
    events = np.zeros((2, C, X, Y, Z, T), dtype=np.float32)
    with pytest.raises(ValueError, match="supports windowing modes"):
        run_inference(torch.nn.Identity(), 'torch', torch.device('cpu'), events,
                      None, windowing={'mode': 'pair'})


# ---------------------------------------------------------------------------
# rollout_from_ic — the deployment entry point
# ---------------------------------------------------------------------------
def test_rollout_from_ic_needs_only_the_initial_condition(traj):
    """The distinction that matters in a simulation: you have u_0 and nothing
    else.  Anything that needs the true trajectory is a diagnostic."""
    from glacierfno.rollout import rollout_from_ic
    dev = torch.device('cpu')
    ic = traj[..., :1]
    pred = rollout_from_ic(_ExactStep(), ic, T - 1, None, dev)
    assert pred.shape == (N, C, X, Y, Z, T - 1)
    assert np.allclose(pred, traj[..., 1:], atol=1e-5)


def test_growing_prefix_ignores_everything_after_the_seed(traj):
    """Same computation, and demonstrably not a disguised teacher forcing."""
    from glacierfno.rollout import rollout_from_ic
    dev = torch.device('cpu')
    blinded = traj.copy()
    blinded[..., 1:] = np.nan
    a = growing_prefix_rollout(_Drifting(0.03), traj, None, dev)
    b = growing_prefix_rollout(_Drifting(0.03), blinded, None, dev)
    c = rollout_from_ic(_Drifting(0.03), traj[..., :1], T - 1, None, dev)
    assert np.allclose(a, b) and np.allclose(a, c)
    assert np.isfinite(b).all()


def test_teacher_forcing_cannot_run_without_the_truth(traj):
    """The converse, stated as a test so nobody mistakes it for a deploy path."""
    blinded = traj.copy()
    blinded[..., 1:] = np.nan
    out = teacher_forced(_ExactStep(), blinded, None, torch.device('cpu'))
    assert np.isnan(out).any()


@pytest.mark.parametrize('name', ['none', 'etau75_3d', 'cosh_etau75_3d'])
def test_rollout_from_ic_normalizes_the_seed_correctly(traj, name):
    """A length-1 transform is correct for the SEED only -- the normalizers index
    their per-tau parameters positionally and the seed really is at index 0.  The
    inverse still runs once on the assembled trajectory."""
    from glacierfno.norm_utils import Normalizer
    from glacierfno.rollout import rollout_from_ic
    nz = Normalizer(name, GRID, {})
    pos = np.abs(traj) + 1.0
    dev = torch.device('cpu')
    a = rollout_from_ic(_Drifting(0.02), pos[..., :1], T - 1, nz, dev,
                        tau_min=GRID['tau_min'], dtau=GRID['dtau'])
    b = growing_prefix_rollout(_Drifting(0.02), pos, nz, dev,
                               tau_min=GRID['tau_min'], dtau=GRID['dtau'])
    assert np.allclose(a, b, rtol=1e-5, atol=1e-6)
    assert np.isfinite(a).all()


def test_rollout_from_ic_accepts_a_5d_seed(traj):
    from glacierfno.rollout import rollout_from_ic
    dev = torch.device('cpu')
    a = rollout_from_ic(_ExactStep(), traj[..., 0], 3, None, dev)
    b = rollout_from_ic(_ExactStep(), traj[..., :1], 3, None, dev)
    assert np.allclose(a, b)


def test_rollout_from_ic_rejects_a_trajectory_as_seed(traj):
    """Passing a whole trajectory is the mistake this signature exists to catch."""
    from glacierfno.rollout import rollout_from_ic
    with pytest.raises(ValueError, match='Pass ONE slice'):
        rollout_from_ic(_ExactStep(), traj, 3, None, torch.device('cpu'))
    with pytest.raises(ValueError, match='n_steps must be'):
        rollout_from_ic(_ExactStep(), traj[..., :1], 0, None, torch.device('cpu'))


# ---------------------------------------------------------------------------
# restarting mid-trajectory, and injecting mid-rollout
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('name', ['etau75_3d', 'cosh_etau75_3d'])
def test_restart_mid_trajectory_needs_tau_index0(name):
    """Seeding at tau_k without tau_index0 is silently wrong: the normalizers
    index their per-tau factors positionally, so the seed is treated as tau_0."""
    from glacierfno.norm_utils import Normalizer
    from glacierfno.rollout import rollout_from_ic

    nz = Normalizer(name, GRID, {})
    dev = torch.device('cpu')
    rng = np.random.default_rng(5)
    traj = rng.random((2, C, X, Y, Z, T)).astype(np.float32) + 1.0
    K = 4

    class _Replay(torch.nn.Module):
        """Returns the true next normalised slice for the segment at index K."""
        def __init__(self, seg_norm):
            super().__init__()
            self.seg = seg_norm

        def forward(self, x, **kw):
            k = x.shape[-1]
            return torch.from_numpy(self.seg[..., 1:k + 1])

    from glacierfno.norm_utils import shifted_normalizer
    seg = np.ascontiguousarray(traj[..., K:])
    seg_norm = np.asarray(shifted_normalizer(nz, K, seg.shape[-1]).transform(seg),
                          dtype=np.float32)

    good = rollout_from_ic(_Replay(seg_norm), traj[..., K:K + 1], T - K - 1, nz,
                           dev, batch_size=2, tau_index0=K)
    assert np.allclose(good, traj[..., K + 1:], rtol=1e-4, atol=1e-4)

    bad = rollout_from_ic(_Replay(seg_norm), traj[..., K:K + 1], T - K - 1, nz,
                          dev, batch_size=2)          # tau_index0 omitted
    assert not np.allclose(bad, traj[..., K + 1:], rtol=1e-2)


def test_tau_index0_is_a_noop_at_zero(traj):
    from glacierfno.rollout import rollout_from_ic
    dev = torch.device('cpu')
    a = rollout_from_ic(_Drifting(0.02), traj[..., :1], 4, None, dev)
    b = rollout_from_ic(_Drifting(0.02), traj[..., :1], 4, None, dev, tau_index0=0)
    assert np.allclose(a, b)


def test_perturb_hook_sees_physical_units_and_the_right_tau(traj):
    """The seam for injecting a source mid-rollout."""
    from glacierfno.norm_utils import Normalizer
    from glacierfno.rollout import rollout_from_ic

    nz = Normalizer('etau75_3d', GRID, {})
    dev = torch.device('cpu')
    pos = np.abs(traj) + 1.0
    seen = []

    def spy(u_phys, step, tau):
        seen.append((step, tau, float(u_phys[0, 0, 0, 0, 0, 0])))
        return u_phys

    # batch_size=N so there is exactly one chunk: perturb fires once per
    # (chunk, step), not once per step globally.
    base = rollout_from_ic(_Drifting(0.01), pos[..., :1], 4, nz, dev,
                           batch_size=N, tau_min=GRID['tau_min'], dtau=GRID['dtau'])
    same = rollout_from_ic(_Drifting(0.01), pos[..., :1], 4, nz, dev,
                           batch_size=N, tau_min=GRID['tau_min'],
                           dtau=GRID['dtau'], perturb=spy)
    # an identity perturb must not change the result at all
    assert np.allclose(base, same, rtol=1e-4, atol=1e-5)
    assert [s for s, _, _ in seen] == [0, 1, 2, 3]
    assert np.allclose([t for _, t, _ in seen],
                       GRID['tau_min'] + GRID['dtau'] * np.arange(1, 5))
    # and the values handed over are physical, matching the returned trajectory
    assert np.allclose([v for _, _, v in seen], base[0, 0, 0, 0, 0, :], rtol=1e-4)


def test_perturb_actually_propagates(traj):
    """A modification at one step must change every later step — that is what
    makes it an injection rather than a post-hoc edit."""
    from glacierfno.rollout import rollout_from_ic
    dev = torch.device('cpu')
    pos = np.abs(traj) + 1.0

    def inject(u, step, tau):
        if step == 1:
            u = u + 10.0
        return u

    base = rollout_from_ic(_ExactStep(), pos[..., :1], 4, None, dev)
    hit = rollout_from_ic(_ExactStep(), pos[..., :1], 4, None, dev, perturb=inject)
    assert np.allclose(hit[..., 0], base[..., 0])            # before the injection
    assert np.allclose(hit[..., 1], base[..., 1] + 10.0)     # at it
    assert np.allclose(hit[..., 3], base[..., 3] + 10.0)     # carried forward


def test_perturb_is_called_once_per_chunk_per_step(traj):
    """Chunking is visible to the hook: it receives the chunk, not the whole set."""
    from glacierfno.rollout import rollout_from_ic
    for bs, expect in ((1, N * 3), (N, 3)):
        calls = []
        rollout_from_ic(_ExactStep(), traj[..., :1], 3, None, torch.device('cpu'),
                        batch_size=bs,
                        perturb=lambda u, s_, t: (calls.append(u.shape[0]), u)[1])
        assert len(calls) == expect
        assert set(calls) == {bs}


def test_perturb_shape_is_checked(traj):
    from glacierfno.rollout import rollout_from_ic
    with pytest.raises(ValueError, match='perturb returned shape'):
        rollout_from_ic(_ExactStep(), traj[..., :1], 3, None, torch.device('cpu'),
                        perturb=lambda u, step, tau: u[..., :0])


def test_data_driven_ref_refuses_to_extrapolate_past_its_table():
    """§9's tau-extrapolation guard: a ref is a TABLE, so stepping past its last
    column must raise rather than clamp or wrap to column -1."""
    from glacierfno.norm_utils import Normalizer, shifted_normalizer
    rng = np.random.default_rng(0)
    events = rng.random((3, C, X, Y, Z, T)).astype(np.float32) + 1.0
    nz = Normalizer('etau75_eta_3d', GRID, {})
    nz.fit_lazy(events, 3, slice(None), slice(None), slice(None))
    shifted_normalizer(nz, T - 2, 2)                       # just fits
    with pytest.raises(ValueError, match='reference table covering'):
        shifted_normalizer(nz, T - 2, 5)                   # runs off the end


# ---------------------------------------------------------------------------
# Tier 2 — per-sample window starts
# ---------------------------------------------------------------------------
def test_tier2_index_space_is_event_times_starts(events):
    """One epoch visits every (event, start) pair instead of one per event."""
    from glacierfno.data import FluidDataset, WindowIndexDataset
    base = FluidDataset(np.stack(events))
    ds = WindowIndexDataset(base, n_starts=5)
    assert len(ds) == len(base) * 5
    pairs = set()
    for i in range(len(ds)):
        ev, s = ds[i]
        assert ev.shape == events[0].shape
        pairs.add((i // 5, s))
    assert len(pairs) == len(base) * 5


def test_tier2_layout_is_event_major(events):
    """Consecutive indices must share an event, or the size-1 cache never hits."""
    from glacierfno.data import FluidDataset, WindowIndexDataset
    ds = WindowIndexDataset(FluidDataset(np.stack(events)), n_starts=4)
    starts = [ds[i][1] for i in range(8)]
    assert starts == [0, 1, 2, 3, 0, 1, 2, 3]


def test_tier2_cache_collapses_reads(events):
    """Without it an epoch decompresses every event up to n_starts times."""
    from glacierfno.data import FluidDataset, WindowIndexDataset
    base = FluidDataset(np.stack(events))
    for cache, expect_reads in ((True, len(base)), (False, len(base) * 6)):
        ds = WindowIndexDataset(base, n_starts=6, cache=cache)
        for i in range(len(ds)):
            ds[i]
        assert ds.misses == expect_reads
        assert ds.hits == len(ds) - expect_reads


def test_tier2_rejects_out_of_range_index(events):
    from glacierfno.data import FluidDataset, WindowIndexDataset
    ds = WindowIndexDataset(FluidDataset(np.stack(events)), n_starts=3)
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_tier2_collate_gathers_per_sample_windows(events):
    """Each sample takes its OWN window, and normalisation still runs on the full
    trajectory first."""
    from glacierfno.norm_utils import Normalizer
    norm = Normalizer('etau75_3d', GRID, {})
    full = norm.transform(np.stack(events))
    coll = make_collate(norm, T, 'torch',
                        {'mode': 'window', 'window': 2,
                         'per_sample_start': True}, grid_params=GRID)
    starts = [0, 4, 7]
    out = coll(list(zip(events, starts)))
    assert out['x'].shape == (3, C, X, Y, Z, 2)
    for i, s in enumerate(starts):
        assert np.allclose(out['x'][i].numpy(), full[i, ..., s:s + 2], rtol=1e-5, atol=1e-6)
        assert np.allclose(out['y'][i].numpy(), full[i, ..., s + 1:s + 3], rtol=1e-5, atol=1e-6)


def test_tier2_emits_a_per_sample_tau_grid(events):
    coll = make_collate(None, T, 'torch',
                        {'mode': 'window', 'window': 3,
                         'per_sample_start': True}, grid_params=GRID)
    starts = [0, 2, 8]
    out = coll(list(zip(events, starts)))
    assert out['tau'].shape == (3, 3)
    for i, s in enumerate(starts):
        assert np.allclose(out['tau'][i].numpy(),
                           GRID['tau_min'] + GRID['dtau'] * (s + np.arange(3)), atol=1e-5)


def test_tier2_loss_positions_last(events):
    coll = make_collate(None, T, 'torch',
                        {'mode': 'window', 'window': 3,
                         'per_sample_start': True, 'loss_positions': 'last'},
                        grid_params=GRID)
    starts = [0, 5]
    out = coll(list(zip(events[:2], starts)))
    batch = np.stack(events[:2])
    assert out['y'].shape == (2, C, X, Y, Z, 1)
    for i, s in enumerate(starts):
        assert np.allclose(out['y'][i].numpy(), batch[i, ..., s + 3:s + 4])


def test_tier2_rejects_out_of_range_starts(events):
    coll = make_collate(None, T, 'torch',
                        {'mode': 'window', 'window': 3,
                         'per_sample_start': True}, grid_params=GRID)
    with pytest.raises(ValueError, match='fall outside'):
        coll([(events[0], T)])


@pytest.mark.parametrize('cfg,match', [
    ({'mode': 'trajectory', 'per_sample_start': True}, 'no meaning for mode'),
    ({'mode': 'autoregressive', 'per_sample_start': True}, 'no-op for mode'),
    ({'mode': 'pair', 'start': 'zero', 'per_sample_start': True}, 'has no effect'),
    ({'mode': 'pair', 'start': 'random', 'per_sample_start': True}, 'has no effect'),
])
def test_tier2_rejects_meaningless_combinations(cfg, match):
    with pytest.raises(ValueError, match=match):
        resolve_windowing(cfg, T)


def test_tier1_is_unchanged_by_the_tier2_code_path(events):
    """Bare events (no start) must still take the Tier-1 per-batch path."""
    coll = make_collate(None, T, 'torch', {'mode': 'window', 'window': 3},
                        grid_params=GRID)
    out = coll(events)
    assert out['x'].shape == (3, C, X, Y, Z, 3)
    assert out['tau'].ndim == 1               # (W,), not (B, W)


def test_batched_tau_reaches_the_embedding_per_sample():
    """A per-sample tau must move only that sample's output — otherwise Tier 2
    silently mislabels every row but one."""
    import warnings
    from neuralop.models import LogLoTauEta
    from neuralop.models.causal_fno_4d import make_tau_tensor
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LogLoTauEta(in_channels=C, out_channels=C, hidden_channels=8,
                        n_modes_spatial=(4, 4, 3), patch_size=(5, 5, 4),
                        n_layers=1, tau_min=GRID['tau_min'], dtau=GRID['dtau'],
                        eta_min=GRID['eta_min'], deta=GRID['deta']).eval()
    x = torch.randn(3, C, 5, 5, 4, 2)
    shared = make_tau_tensor(GRID['tau_min'], GRID['dtau'], 2)
    with torch.no_grad():
        a = m(x, tau=shared)
        assert torch.allclose(a, m(x, tau=shared.expand(3, 2)), atol=1e-6)
        mixed = shared.expand(3, 2).clone()
        mixed[1] = mixed[1] + 1.0
        b = m(x, tau=mixed)
    changed = [k for k in range(3) if not torch.allclose(a[k], b[k], atol=1e-6)]
    assert changed == [1]


def test_tau_length_mismatch_raises():
    import warnings
    from neuralop.models import LogLoTauEta
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LogLoTauEta(in_channels=C, out_channels=C, hidden_channels=8,
                        n_modes_spatial=(4, 4, 3), patch_size=(5, 5, 4),
                        n_layers=1, tau_min=GRID['tau_min'], dtau=GRID['dtau'],
                        eta_min=GRID['eta_min'], deta=GRID['deta']).eval()
    with pytest.raises(ValueError, match='tau has 5 entries but x has 2'):
        m(torch.randn(1, C, 5, 5, 4, 2), tau=torch.zeros(5))


# ---------------------------------------------------------------------------
# Tier 2 — freeze-out trimming
# ---------------------------------------------------------------------------
def _padded_events(n=4, live=(5, 3, 4, 2)):
    """Events zero-padded past their own freeze-out, as the real ones are."""
    rng = np.random.default_rng(0)
    evs = []
    for k in range(n):
        ev = rng.random((C, X, Y, Z, T)).astype(np.float32) + 1.0
        ev[..., live[k]:] = 0.0
        evs.append(ev)
    return evs, list(live)


def test_live_tau_lengths_finds_each_events_freezeout():
    from glacierfno.data import FluidDataset
    from glacierfno.data.dataset import live_tau_lengths
    evs, live = _padded_events()
    assert list(live_tau_lengths(FluidDataset(np.stack(evs)))) == live


def test_trimming_drops_windows_whose_target_is_padding():
    """A window whose target lands past freeze-out trains against a structural
    zero, which a relative loss divides by.  Measured 22% of pairs on the real
    smoke grid; Tier 1 missed them only by drawing few starts."""
    from glacierfno.data import FluidDataset, WindowIndexDataset
    from glacierfno.data.dataset import live_tau_lengths
    evs, live = _padded_events()
    base = FluidDataset(np.stack(evs))
    W = 1
    untrimmed = WindowIndexDataset(base, T - W)
    trimmed = WindowIndexDataset(base, T - W,
                                 starts_per_event=live_tau_lengths(base) - W)
    assert len(untrimmed) == len(base) * (T - W)
    assert len(trimmed) == sum(l - W for l in live)
    assert trimmed.trimmed > 0
    # every surviving pair must have a live target
    stacked = np.stack(evs)
    for i in range(len(trimmed)):
        ev, s = trimmed[i]
        assert np.abs(ev[0, ..., s + W]).max() > 0, f'sample {i} targets padding'


def test_trimmed_index_is_still_event_major():
    """Ragged offsets must not break the locality the cache depends on."""
    from glacierfno.data import FluidDataset, WindowIndexDataset
    from glacierfno.data.dataset import live_tau_lengths
    evs, live = _padded_events()
    base = FluidDataset(np.stack(evs))
    ds = WindowIndexDataset(base, T - 1, starts_per_event=live_tau_lengths(base) - 1)
    seen = [ds[i][1] for i in range(len(ds))]
    expected = [s for l in live for s in range(l - 1)]
    assert seen == expected
    ds.hits = ds.misses = 0
    for i in range(len(ds)):
        ds[i]
    assert ds.misses == len(base)                 # one read per event


def test_trimming_rejects_events_shorter_than_the_window():
    from glacierfno.data import FluidDataset, WindowIndexDataset
    evs, _ = _padded_events()
    base = FluidDataset(np.stack(evs))
    with pytest.raises(ValueError, match='no event offers'):
        WindowIndexDataset(base, T - 1, starts_per_event=np.zeros(len(base)))


def test_starts_per_event_shape_is_checked():
    from glacierfno.data import FluidDataset, WindowIndexDataset
    evs, _ = _padded_events()
    base = FluidDataset(np.stack(evs))
    with pytest.raises(ValueError, match='one entry per event'):
        WindowIndexDataset(base, T - 1, starts_per_event=[1, 2])


def test_skip_freezeout_is_on_by_default():
    assert resolve_windowing({'mode': 'pair',
                              'per_sample_start': True}, T)['skip_freezeout'] is True
    assert resolve_windowing({'mode': 'pair', 'per_sample_start': True,
                              'skip_freezeout': False}, T)['skip_freezeout'] is False


# ---------------------------------------------------------------------------
# an inert temporal conv is refused, not warned about
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('model_type,model_cfg', [
    ('loglo_tau_eta', {'causal': True}),
    ('causal_fno4d', {}),            # always causal, no off switch
    ('causal_fno4d_tau_eta', {}),
])
def test_causal_with_window_one_is_refused(model_type, model_cfg):
    """At W=1 every history tap multiplies a padding zero, so the dilated causal
    Conv1d reduces exactly to a pointwise channel map.

    A hard error rather than a warning because of where it bites: the 2x2 of
    PLAN_LogLo_CNO.md §5a crosses {causal on/off} with {LOGLO on/off}, and
    PLAN_next_steps.md §4 prefers the one-step regime for it.  At W=1 the causal
    cells become "the other cell plus a pointwise map", so the tau-mixing axis
    collapses and the interaction term measures nothing — a vacuous result that
    looks like a real one.
    """
    for cfg in ({'mode': 'pair'},
                {'mode': 'window', 'window': 1}):
        with pytest.raises(ValueError, match='degenerates exactly to a pointwise'):
            validate_windowing(cfg, model_type, model_cfg)


def test_markovian_loglo_at_window_one_is_fine():
    """causal: false is the correct way to say "one-step"."""
    validate_windowing({'mode': 'pair'}, 'loglo_tau_eta', {'causal': False})
    validate_windowing({'mode': 'pair'}, 'loglo_tau_eta', {})


@pytest.mark.parametrize('cfg', [
    {'mode': 'window', 'window': 4},
    {'mode': 'autoregressive'},
])
def test_causal_with_a_real_window_is_fine(cfg):
    validate_windowing(cfg, 'causal_fno4d_tau_eta', {})
    validate_windowing(cfg, 'loglo_tau_eta', {'causal': True})


def test_inert_causal_can_be_opted_into():
    """The one legitimate use is ablating the extra pointwise parameters."""
    validate_windowing({'mode': 'pair'}, 'loglo_tau_eta',
                       {'causal': True, 'allow_inert_causal': True})


def test_the_degeneracy_is_real_not_asserted():
    """conv(left_pad(x)) == W_last @ x + b, exactly, at W = 1."""
    import torch.nn.functional as F
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(6, 6, kernel_size=2, dilation=4, padding=0)
    z = torch.randn(3, 6, 1)
    lhs = conv(F.pad(z, ((2 - 1) * 4, 0)))
    rhs = torch.einsum('oi,nit->not', conv.weight[..., -1], z) + conv.bias[None, :, None]
    assert torch.allclose(lhs, rhs, atol=1e-6)


def test_tier2_enumerates_rather_than_samples():
    """Tier 2 visits every legal start once per epoch; nothing is drawn, so the
    Tier-1 `start` key is rejected rather than silently ignored."""
    win = resolve_windowing({'mode': 'pair', 'per_sample_start': True}, T)
    assert win['start'] == 'enumerated'
    for given in ('random', 'zero'):
        with pytest.raises(ValueError, match='has no effect with'):
            resolve_windowing({'mode': 'pair', 'start': given,
                               'per_sample_start': True}, T)


def test_tier2_never_draws_a_start(events):
    """The collate's RNG must stay unbuilt on the Tier-2 path."""
    coll = make_collate(None, T, 'torch',
                        {'mode': 'pair', 'per_sample_start': True}, grid_params=GRID)
    coll._rng = None
    coll([(events[0], 0), (events[1], 4)])
    assert coll._rng is None
