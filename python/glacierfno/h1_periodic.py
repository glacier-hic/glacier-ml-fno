"""Per-axis periodicity of the H1 training loss's finite differences.

neuralop's ``H1Loss`` takes its derivatives with ``torch.roll`` on every axis by
default, so the gradient term differences the last and first slice of each axis.
On our grids that compares the two ends of a non-periodic domain:

* eta: raw Cartesian vz goes from about -1 to +1 across the wrap, so the target
  derivative there is about 2 / deta -- the largest gradient in the whole field;
* tau: every channel is zero after the hydro ends, so the wrap steps from 0 back
  to the tau0 value.

The loss then rewards reproducing a jump that is an artefact of the wrap, and the
jump also inflates the norm a relative loss divides by.  ``h1_periodic`` picks,
per axis, periodic differences (the neuralop default) or one-sided differences at
the two edges.

YAML forms (axes x, y, eta, tau)::

    h1_periodic: true                         # all periodic (default, as before)
    h1_periodic: [true, true, false, false]   # one-sided along eta and tau
    h1_periodic: {eta: false, tau: false}     # same; unnamed axes stay periodic

Axes shorter than ``MIN_NONPERIODIC`` points always use periodic differences: the
one-sided stencil needs three points, and a derivative along an axis of one or two
points (``loss_positions: last`` leaves tau a single slice) carries no information.
"""

from __future__ import annotations

AXES = ('x', 'y', 'eta', 'tau')
MIN_NONPERIODIC = 3
ALL_PERIODIC = (True, True, True, True)


def parse_h1_periodic(value) -> tuple[bool, bool, bool, bool]:
    """YAML value -> (x, y, eta, tau) booleans; ``None`` means all periodic."""
    if value is None:
        return ALL_PERIODIC
    if isinstance(value, bool):
        return (value,) * 4
    if isinstance(value, dict):
        unknown = set(value) - set(AXES)
        if unknown:
            raise ValueError(f'h1_periodic: unknown axis {sorted(unknown)}; '
                             f'expected some of {list(AXES)}')
        for k, v in value.items():
            _check_bool(v, f'h1_periodic.{k}')
        return tuple(value.get(a, True) for a in AXES)
    if isinstance(value, (list, tuple)):
        if len(value) != 4:
            raise ValueError(f'h1_periodic: a list needs 4 entries {list(AXES)}, '
                             f'got {len(value)}')
        for a, v in zip(AXES, value):
            _check_bool(v, f'h1_periodic[{a}]')
        return tuple(value)
    raise TypeError(f'h1_periodic: expected a bool, a list of 4 bools or a dict, '
                    f'got {type(value).__name__}')


def _check_bool(v, where):
    # bool('false') is True: refuse strings rather than silently flip their meaning.
    if not isinstance(v, bool):
        raise TypeError(f'{where}: expected true or false, got {v!r}')


def describe_h1_periodic(periodic) -> str:
    """One log line, e.g. 'periodic in x, y; one-sided at the eta, tau edges'."""
    per = [a for a, p in zip(AXES, periodic) if p]
    one = [a for a, p in zip(AXES, periodic) if not p]
    if not one:
        return 'periodic in x, y, eta, tau (neuralop default)'
    if not per:
        return 'one-sided at the x, y, eta, tau edges'
    return f'periodic in {", ".join(per)}; one-sided at the {", ".join(one)} edges'


def build_torch_h1_loss(periodic=ALL_PERIODIC):
    """``neuralop.H1Loss(d=4)`` with per-axis periodicity.

    All periodic returns the plain neuralop loss, so a config without
    ``h1_periodic`` trains exactly as before.
    """
    from neuralop import H1Loss

    periodic = tuple(periodic)
    if periodic == ALL_PERIODIC:
        return H1Loss(d=4)

    class EdgeAwareH1Loss(H1Loss):
        """H1Loss whose non-periodic axes fall back to periodic below 3 points."""

        def compute_terms(self, x, y, quadrature):
            for name, want, n in zip('xyzt', periodic, x.shape[-4:]):
                setattr(self, f'periodic_in_{name}', want or n < MIN_NONPERIODIC)
            return super().compute_terms(x, y, quadrature)

        def __repr__(self):
            return f'EdgeAwareH1Loss({describe_h1_periodic(periodic)})'

    x, y, z, t = periodic
    return EdgeAwareH1Loss(d=4, periodic_in_x=x, periodic_in_y=y,
                           periodic_in_z=z, periodic_in_t=t)


def build_mlx_h1_loss(periodic=ALL_PERIODIC):
    """The MLX twin of :func:`build_torch_h1_loss` (``neuralop_mlx.H1Loss``)."""
    from neuralop_mlx import H1Loss

    periodic = tuple(periodic)
    if periodic == ALL_PERIODIC:
        return H1Loss(d=4)

    class EdgeAwareH1Loss(H1Loss):
        def _finite_diff(self, x, axis, periodic_axis):
            return super()._finite_diff(
                x, axis, periodic_axis or x.shape[axis] < MIN_NONPERIODIC)

    x, y, z, t = periodic
    return EdgeAwareH1Loss(d=4, periodic_in_x=x, periodic_in_y=y,
                           periodic_in_z=z, periodic_in_t=t)
