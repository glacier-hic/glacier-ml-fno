"""glacierfno.lr_schedule: the YAML lr_schedule, its PyTorch scheduler and the MLX lr(epoch)."""

import math

import pytest
import torch

from glacierfno.lr_schedule import (build_torch_scheduler, describe_lr_schedule, lr_at_epoch,
                                    make_lr_fn, parse_lr_schedule)

LR = 8e-3


def _torch_curve(spec, n):
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=LR)
    sch = build_torch_scheduler(opt, spec)
    out = []
    for _ in range(n):                     # read at the start of each epoch, then step
        out.append(opt.param_groups[0]['lr'])
        opt.step()
        sch.step()
    return out


def test_default_is_one_cosine_over_n_epochs():
    spec = parse_lr_schedule(None, 60)
    assert spec == {'name': 'cosine', 'period': 60, 'period_mult': 1, 'eta_min': 0.0}
    curve = _torch_curve(spec, 60)
    assert curve[0] == pytest.approx(LR)
    assert all(a >= b for a, b in zip(curve, curve[1:]))      # never rises
    assert curve[-1] < 0.01 * LR


@pytest.mark.parametrize('cfg,n', [
    (None, 45),
    ({'name': 'cosine', 'eta_min': 1e-5}, 40),
    ({'name': 'cosine_fixed'}, 90),
    ({'name': 'cosine_fixed', 'period': 20}, 70),
    ({'name': 'cosine_restarts'}, 90),
    ({'name': 'cosine_restarts', 'period': 30, 'period_mult': 2}, 150),
    ({'name': 'cosine_restarts', 'period': 7, 'period_mult': 3, 'eta_min': 1e-4}, 100),
])
def test_closed_form_matches_torch(cfg, n):
    spec = parse_lr_schedule(cfg, n)
    fn = make_lr_fn(spec, LR)
    for e, v in enumerate(_torch_curve(spec, n)):
        assert fn(e) == pytest.approx(v, rel=1e-6, abs=1e-12), e


def test_cosine_fixed_is_the_old_schedule():
    old_opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=LR)
    old = torch.optim.lr_scheduler.CosineAnnealingLR(old_opt, T_max=30)
    ref = []
    for _ in range(75):
        ref.append(old_opt.param_groups[0]['lr'])
        old_opt.step()
        old.step()
    assert _torch_curve(parse_lr_schedule({'name': 'cosine_fixed'}, 75), 75) == \
        pytest.approx(ref)
    # and with n_epochs 30 the new default is the same curve
    assert _torch_curve(parse_lr_schedule(None, 30), 30) == pytest.approx(ref[:30])


def test_restarts_jump_back_at_cycle_ends():
    spec = parse_lr_schedule({'name': 'cosine_restarts', 'period': 30, 'period_mult': 2}, 90)
    assert lr_at_epoch(spec, LR, 29) < 0.01 * LR
    assert lr_at_epoch(spec, LR, 30) == pytest.approx(LR)
    assert lr_at_epoch(spec, LR, 89) < 0.01 * LR
    assert '[30, 90]' in describe_lr_schedule(spec, 90)


def test_resume_restores_period_and_position():
    spec = parse_lr_schedule({'name': 'cosine_restarts', 'period': 10, 'period_mult': 2}, 50)
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=LR)
    sch = build_torch_scheduler(opt, spec)
    for _ in range(13):
        opt.step(); sch.step()
    state_o, state_s = opt.state_dict(), sch.state_dict()
    # rebuilt from a config with another period: the checkpoint state wins
    opt2 = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=LR)
    sch2 = build_torch_scheduler(opt2, parse_lr_schedule({'name': 'cosine_restarts'}, 50))
    opt2.load_state_dict(state_o); sch2.load_state_dict(state_s)
    for e in range(13, 30):
        assert opt2.param_groups[0]['lr'] == pytest.approx(lr_at_epoch(spec, LR, e)), e
        opt2.step(); sch2.step()


def test_validation():
    with pytest.raises(ValueError, match='name'):
        parse_lr_schedule({'name': 'step'}, 10)
    with pytest.raises(ValueError, match='unknown'):
        parse_lr_schedule({'T_max': 10}, 10)
    with pytest.raises(ValueError, match='period_mult'):
        parse_lr_schedule({'name': 'cosine', 'period_mult': 2}, 10)
    with pytest.raises(ValueError, match='period'):
        parse_lr_schedule({'period': 0}, 10)
    assert 'rising' in describe_lr_schedule(parse_lr_schedule({'name': 'cosine_fixed'}, 60), 60)
    assert math.isclose(lr_at_epoch(parse_lr_schedule(None, 10), 1.0, 5), 0.5)
