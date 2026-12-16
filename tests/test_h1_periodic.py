"""h1_periodic: per-axis periodicity of the H1 training loss (glacierfno.h1_periodic)."""

import math

import pytest
import torch

from glacierfno.h1_periodic import (ALL_PERIODIC, build_torch_h1_loss,
                                    describe_h1_periodic, parse_h1_periodic)


# --- parsing ---------------------------------------------------------------

@pytest.mark.parametrize('value, expected', [
    (None, (True, True, True, True)),
    (True, (True, True, True, True)),
    (False, (False, False, False, False)),
    ([True, True, False, False], (True, True, False, False)),
    ({'eta': False, 'tau': False}, (True, True, False, False)),
    ({'tau': False}, (True, True, True, False)),
])
def test_parse_forms(value, expected):
    assert parse_h1_periodic(value) == expected


@pytest.mark.parametrize('value, exc', [
    ([True, False], ValueError),                  # wrong length
    ({'z': False}, ValueError),                   # unknown axis name
    (['true', 'true', 'false', 'false'], TypeError),   # strings would read as True
    ({'eta': 0}, TypeError),
    ('false', TypeError),
])
def test_parse_rejects(value, exc):
    with pytest.raises(exc):
        parse_h1_periodic(value)


def test_describe():
    assert 'default' in describe_h1_periodic(ALL_PERIODIC)
    d = describe_h1_periodic((True, True, False, False))
    assert d == 'periodic in x, y; one-sided at the eta, tau edges'


# --- the torch loss ----------------------------------------------------------

def test_all_periodic_is_plain_neuralop():
    from neuralop import H1Loss
    loss = build_torch_h1_loss(ALL_PERIODIC)
    assert type(loss) is H1Loss
    x, y = torch.randn(2, 4, 6, 6, 5, 7), torch.randn(2, 4, 6, 6, 5, 7)
    assert torch.equal(loss(x, y), H1Loss(d=4)(x, y))


def test_short_axis_falls_back_to_periodic():
    # loss_positions: last leaves tau one slice; one-sided differences need 3 points.
    loss = build_torch_h1_loss((True, True, False, False))
    for T in (1, 2):
        x, y = torch.randn(1, 4, 6, 6, 5, T), torch.randn(1, 4, 6, 6, 5, T)
        assert torch.isfinite(loss(x, y))
    assert torch.isfinite(loss(torch.randn(1, 4, 6, 6, 5, 9), torch.randn(1, 4, 6, 6, 5, 9)))


def _ramp_and_wave(T=40):
    t = torch.arange(T, dtype=torch.float32)
    ramp = (t / T).expand(1, 1, 4, 4, 4, T).contiguous()           # jumps 1 -> 0 at the wrap
    wave = torch.sin(2 * math.pi * t / T).expand(1, 1, 4, 4, 4, T).contiguous()  # periodic
    return ramp, wave


def test_wrap_jump_enters_only_the_periodic_norm():
    """A ramp along tau has a jump at the wrap; a full sine period has none.

    The periodic H1 norm of the ramp is dominated by the wrap derivative, the one-sided
    one is not; for the sine both agree.  That is the whole point of the option.
    """
    ramp, wave = _ramp_and_wave()
    zero = torch.zeros_like(ramp)
    per = build_torch_h1_loss(ALL_PERIODIC)
    one = build_torch_h1_loss((True, True, True, False))
    r_per, r_one = per.abs(ramp, zero), one.abs(ramp, zero)
    w_per, w_one = per.abs(wave, zero), one.abs(wave, zero)
    assert r_per > 2.5 * r_one
    assert abs(float(w_per / w_one) - 1) < 0.05


def test_relative_loss_not_diluted_by_the_wrap():
    # The same small error is a larger relative H1 loss once the wrap jump no longer
    # inflates the target norm in the denominator.
    ramp, _ = _ramp_and_wave()
    pred = ramp + 0.01
    per = build_torch_h1_loss(ALL_PERIODIC)(pred, ramp)
    one = build_torch_h1_loss((True, True, True, False))(pred, ramp)
    assert one > 2 * per


# --- the MLX twin ----------------------------------------------------------

def test_mlx_twin_handles_short_axes():
    mx = pytest.importorskip('mlx.core')
    from glacierfno.h1_periodic import build_mlx_h1_loss
    import numpy as np
    loss = build_mlx_h1_loss((True, True, False, False))
    for T in (1, 2, 9):
        x = mx.array(np.random.randn(1, 4, 6, 6, 5, T).astype('float32'))
        y = mx.array(np.random.randn(1, 4, 6, 6, 5, T).astype('float32'))
        assert np.isfinite(float(loss(x, y)))
