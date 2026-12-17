"""Plots of an evaluation: slices, contours, error maps and the field diagnostics.

Every function takes one ``EvalPredictions`` or a list of them (``glacierfno.eval_store``)
and returns a matplotlib ``Figure``; nothing is shown or saved. With several sets (runs
evaluated on the same events) the truth is drawn once and each run gets its prediction and
its difference to the truth, on shared colour scales, so the runs compare directly.

Coordinates are physical: x and y in fm, η_s, τ in fm/c; a slice is taken at the cell
nearest the value asked for, and the titles give the value actually used.

    from glacierfno.eval_store import EvalPredictions
    from glacierfno import eval_plots as ep
    a = EvalPredictions.open("runs/smoke_2x2/P1/eval_view")
    b = EvalPredictions.open("runs/smoke_2x2/P1h/eval_view")
    ep.plot_planes([a, b], event=0, channel="ε", plane=("x", "eta"), at={"y": 0})
    ep.plot_contours([a, b], event=0, sweep=("tau", [1.0, 3.0, 6.0]))
    ep.plot_error_map([a, b], channel="ε", keep=("eta", "tau"))

This replaces the plotting of FNO4d's ``contour_v_plot`` (kept, unused) for the current
grids: the axes come from the stored grid, and the channels are named.
"""

from __future__ import annotations

import warnings

import numpy as np

from .eval_store import AXES, AXIS_LABELS, UNITS, abs_error_map, same_events

SET_COLORS = ('#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', '#8c564b')


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _as_list(sets, fields=False):
    sets = list(sets) if isinstance(sets, (list, tuple)) else [sets]
    if not sets:
        raise ValueError('no evaluation given')
    if fields:
        for s in sets:
            s._need_fields()
    if len(sets) > 1 and not same_events(sets):
        raise ValueError('the evaluations do not hold the same events on the same grid: '
                         + ', '.join(f'{s.label} {s.shape} events {list(s.event_index)}'
                                     for s in sets))
    return sets


def common_cut(sets):
    """One velocity cut for a comparison: the largest ``v_cut`` of the sets (a model
    trained with a vacuum mask has unconstrained velocities below its cut, so all are
    shown only above it), or None."""
    cuts = [s.v_cut for s in (sets if isinstance(sets, (list, tuple)) else [sets])
            if getattr(s, 'v_cut', None)]
    return max(cuts) if cuts else None


def cut_note(v_cut):
    """The figure note for a velocity cut."""
    return f'velocities only where true e ≥ {v_cut:g} GeV/fm³' if v_cut else ''


def channel_label(ep, channel, v_cut=None):
    name = ep.channel_names[ep.channel(channel)]
    unit = UNITS.get(name)
    lab = f'{name} ({unit})' if unit and unit != 'c' else name
    if v_cut and ep.is_velocity(channel):
        lab += f' [{cut_note(v_cut)}]'
    return lab


def cdf_level(field, frac):
    """The value above which the cells hold ``frac`` of the field's total.

    For a non-negative field such as the energy density: the contour at
    ``cdf_level(e, 0.3)`` encloses the hottest cells that together carry 30 % of the
    energy (the CDF levels of FNO4d's contour plots).
    """
    v = np.sort(np.asarray(field, dtype=np.float64).ravel())[::-1]
    v = v[v > 0]
    if v.size == 0:
        return np.nan
    c = np.cumsum(v)
    i = min(int(np.searchsorted(c, frac * c[-1])), v.size - 1)
    return float(v[i])


def _edges(c):
    c = np.asarray(c, dtype=np.float64)
    d = (c[1] - c[0]) if c.size > 1 else 1.0
    return c[0] - d / 2, c[-1] + d / 2


def _extent(ep, plane):
    a, b = plane
    return (*_edges(ep.coords[a]), *_edges(ep.coords[b]))


def _aspect(plane):
    return 'equal' if set(plane) == {'x', 'y'} else 'auto'


def sweep_values(ep, axis):
    """Three cell centres of ``axis`` for the columns of a figure: for tau the first
    predicted step and ~2 and ~5 fm/c later; for eta 0 and half and 90 % of the edge;
    for x or y 0 and a quarter and half of the edge."""
    c = ep.coords[axis]
    if axis == 'tau':
        vals = [c[0], c[0] + 2.0, c[0] + 5.0]
    elif axis == 'eta':
        vals = [0.0, 0.5 * c[-1], 0.9 * c[-1]]
    else:
        vals = [0.0, 0.25 * c[-1], 0.5 * c[-1]]
    vals = [float(c[np.argmin(np.abs(c - v))]) for v in vals]
    return list(dict.fromkeys(vals))               # unique, in order


def default_sweep(ep, plane):
    """``(axis, values)`` for the columns: the first of tau, eta, y, x not on the plane."""
    ax = next(a for a in ('tau', 'eta', 'y', 'x') if a not in plane)
    return ax, sweep_values(ep, ax)


def _fixed_title(ep, plane, at):
    vals = ep.fixed_values(plane, at)
    return ', '.join(f'{"η" if k == "eta" else "τ" if k == "tau" else k}={v:.2f}'
                     for k, v in vals.items())


def plot_planes(sets, event=0, channel=0, plane=('x', 'y'), at=None, sweep=None,
                show_diff=True, cmap='viridis', figsize_per=(3.4, 3.0)):
    """Truth, then each run's prediction (and difference) on a plane, for a few slices.

    Rows: the truth, then per run its prediction and, with ``show_diff``, prediction minus
    truth. Columns: the values of ``sweep = (axis, [values])`` (default: three τ, or
    three η if τ is on the plane). ``at`` fixes the remaining axis in physical units.
    Truth and predictions share a colour scale per column; the differences share a
    symmetric one per column.
    """
    plt = _plt()
    sets = _as_list(sets, fields=True)
    ref = sets[0]
    cut = common_cut(sets)
    plane = tuple(plane)
    sax, svals = sweep if sweep is not None else default_sweep(ref, plane)
    if sax in plane:
        raise ValueError(f'the sweep axis {sax!r} is on the plane {plane}')
    rows = [('true', ref)]
    for s in sets:
        rows.append(('pred', s))
        if show_diff:
            rows.append(('diff', s))
    ncol = len(svals)
    fig, axes = plt.subplots(len(rows), ncol, squeeze=False,
                             figsize=(figsize_per[0] * ncol, figsize_per[1] * len(rows)),
                             constrained_layout=True)
    ext, asp = _extent(ref, plane), _aspect(plane)
    for j, v in enumerate(svals):
        at_j = dict(at or {})
        at_j[sax] = v
        data = [r[1].plane(r[0], event, channel, plane, at_j, v_cut=cut or 0) for r in rows]
        val = [d for (w, _), d in zip(rows, data) if w != 'diff']
        lo, hi = min(np.nanmin(d) for d in val), max(np.nanmax(d) for d in val)
        dif = [d for (w, _), d in zip(rows, data) if w == 'diff']
        dm = max((np.nanmax(np.abs(d)) for d in dif), default=0.0) or 1e-12
        for i, ((which, s), d) in enumerate(zip(rows, data)):
            ax = axes[i, j]
            if which == 'diff':
                im = ax.imshow(d.T, origin='lower', extent=ext, aspect=asp, cmap='RdBu_r',
                               vmin=-dm, vmax=dm, interpolation='nearest')
            else:
                im = ax.imshow(d.T, origin='lower', extent=ext, aspect=asp, cmap=cmap,
                               vmin=lo, vmax=hi, interpolation='nearest')
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            name = {'true': 'truth', 'pred': s.label, 'diff': f'{s.label} − truth'}[which]
            ax.set_title(f'{name}\n{_fixed_title(ref, plane, at_j)}', fontsize=9)
            if i == len(rows) - 1:
                ax.set_xlabel(AXIS_LABELS[plane[0]])
            if j == 0:
                ax.set_ylabel(AXIS_LABELS[plane[1]])
    fig.suptitle(f'{channel_label(ref, channel, cut)}, event {event} '
                 f'(row {int(ref.event_index[event])})', fontsize=11)
    return fig


def plot_contours(sets, event=0, channel=0, plane=('x', 'y'), at=None, sweep=None,
                  fracs=(0.1, 0.3, 0.6, 0.9), levels=None, cmap='viridis',
                  figsize_per=(4.2, 3.8)):
    """The truth as an image with its contours (solid) and each run's (dashed).

    Contour levels: for the energy density the CDF levels of ``fracs`` (the hottest cells
    that hold that fraction of the total, ``cdf_level``) of the truth in each panel; for
    a velocity, or with ``levels`` given, those values. The same levels are drawn for
    truth and predictions, so a shifted or swollen dashed line is the model's error.
    """
    plt = _plt()
    from matplotlib.lines import Line2D
    sets = _as_list(sets, fields=True)
    ref = sets[0]
    cut = common_cut(sets)
    plane = tuple(plane)
    c = ref.channel(channel)
    sax, svals = sweep if sweep is not None else default_sweep(ref, plane)
    ncol = len(svals)
    fig, axes = plt.subplots(1, ncol, squeeze=False,
                             figsize=(figsize_per[0] * ncol, figsize_per[1]),
                             constrained_layout=True)
    ext, asp = _extent(ref, plane), _aspect(plane)
    xa, yb = ref.coords[plane[0]], ref.coords[plane[1]]
    energy = ref.channel_names[c] in ('ε', 'e')
    for j, v in enumerate(svals):
        at_j = dict(at or {})
        at_j[sax] = v
        ax = axes[0, j]
        t = ref.plane('true', event, c, plane, at_j, v_cut=cut or 0)
        im = ax.imshow(t.T, origin='lower', extent=ext, aspect=asp, cmap=cmap,
                       interpolation='nearest')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        if levels is not None:
            lev = sorted(levels)
        elif energy:
            lev = sorted({cdf_level(t, f) for f in fracs})
        else:
            nz = t[np.isfinite(t) & (t != 0)]
            q = np.nanpercentile(nz, [5, 95]) if nz.size else [0, 0]
            lev = list(np.linspace(q[0], q[1], 6)[1:-1])
        lev = [x for x in lev if np.isfinite(x)]
        if len(lev) and np.any(np.isfinite(t)) and np.nanmax(t) > min(lev):
            ax.contour(xa, yb, np.ma.masked_invalid(t).T, levels=lev, colors='white',
                       linewidths=1.2)
        for k, s in enumerate(sets):
            p = s.plane('pred', event, c, plane, at_j, v_cut=cut or 0)
            if len(lev) and np.any(np.isfinite(p)) and np.nanmax(p) > min(lev):
                ax.contour(xa, yb, np.ma.masked_invalid(p).T, levels=lev,
                           colors=SET_COLORS[k % len(SET_COLORS)],
                           linewidths=1.2, linestyles='dashed')
        ax.set_title(_fixed_title(ref, plane, at_j), fontsize=9)
        ax.set_xlabel(AXIS_LABELS[plane[0]])
        if j == 0:
            ax.set_ylabel(AXIS_LABELS[plane[1]])
    handles = [Line2D([], [], color='white', lw=1.2, label='truth',
                      markeredgecolor='k')]
    handles += [Line2D([], [], color=SET_COLORS[k % len(SET_COLORS)], lw=1.2, ls='--',
                       label=s.label) for k, s in enumerate(sets)]
    leg = fig.legend(handles=handles, loc='outside lower center', ncol=len(handles),
                     fontsize=9, facecolor='0.85')
    leg.get_frame().set_edgecolor('0.5')
    what = (f'CDF levels {", ".join(f"{f:g}" for f in fracs)}'
            if energy and levels is None else 'levels ' + ', '.join(f'{x:.3g}' for x in lev))
    fig.suptitle(f'{channel_label(ref, c, cut)}, event {event}: {what}', fontsize=11)
    return fig


def plot_error_map(sets, channel=0, keep=('eta', 'tau'), stat='max', events=None,
                   log=False, source='auto', figsize_per=(4.4, 3.4)):
    """|prediction − truth| over two axes, reduced over the rest and the events.

    ``stat='max'`` finds where the worst cells sit (an edge of the η or τ window shows as a
    band along that edge); ``'mean'`` the typical error. One panel per run, one scale.
    For keep = (η, τ) or (x, y) the error summary covers all scored events; other planes,
    or ``events`` given, read the stored fields (``source``: ``'auto'``, ``'summary'``,
    ``'fields'``; see ``eval_store.abs_error_map``).
    """
    plt = _plt()
    from matplotlib.colors import LogNorm
    sets = _as_list(sets)
    keep = tuple(keep)
    if len(keep) != 2 or any(k not in AXES for k in keep):
        raise ValueError(f'keep must name two axes of {AXES}; got {keep}')
    keep_sorted = tuple(sorted(keep, key=AXES.index))
    cut = common_cut(sets)
    got = [abs_error_map(s, channel, keep_sorted, stat, events, source=source, return_n=True,
                         v_cut=cut or 0)
           for s in sets]
    maps, counts = [g[0] for g in got], [g[1] for g in got]
    if keep != keep_sorted:
        maps = [m.T for m in maps]
    hi = max(float(np.nanmax(m)) for m in maps) or 1e-12
    pos = [m[m > 0] for m in maps]
    lo = min((float(p.min()) for p in pos if p.size), default=hi * 1e-3)
    norm = LogNorm(vmin=max(lo, hi * 1e-4), vmax=hi) if log else None
    fig, axes = plt.subplots(1, len(sets), squeeze=False,
                             figsize=(figsize_per[0] * len(sets), figsize_per[1]),
                             constrained_layout=True)
    ext = _extent(sets[0], keep)
    for k, (s, m, n) in enumerate(zip(sets, maps, counts)):
        ax = axes[0, k]
        kw = {'norm': norm} if log else {'vmin': 0, 'vmax': hi}
        im = ax.imshow(m.T, origin='lower', extent=ext, aspect='auto', cmap='magma_r',
                       interpolation='nearest', **kw)
        ax.set_title(f'{s.label}: {stat} = {np.nanmax(m):.3g} ({n} events)', fontsize=9)
        ax.set_xlabel(AXIS_LABELS[keep[0]])
        if k == 0:
            ax.set_ylabel(AXIS_LABELS[keep[1]])
    fig.colorbar(im, ax=list(axes[0]), fraction=0.03, pad=0.02,
                 label=f'|Δ{sets[0].channel_names[sets[0].channel(channel)]}|')
    fig.suptitle(f'{stat} |pred − truth| of {channel_label(sets[0], channel, cut)} over the '
                 f'other axes and the events', fontsize=11)
    return fig


PROFILE_QUANTITIES = ('ε', 'vx', 'vy', 'vz', 'vr')
_PROFILE_LABELS = {'ε': '⟨ε⟩ over x, y (GeV/fm³)', 'vx': '⟨vx⟩, e-weighted',
                   'vy': '⟨vy⟩, e-weighted', 'vz': '⟨vz⟩, e-weighted',
                   'vr': '⟨v_r⟩, e-weighted', 'vT': '⟨|v_T|⟩, e-weighted'}


def _profile_events(ep, events):
    if events is None:
        return list(range(ep.n_events))
    return [events] if isinstance(events, (int, np.integer)) else list(events)


def eta_profiles(ep, quantities=PROFILE_QUANTITIES, tau=None, events=None, v_cut=None):
    """Transverse averages against eta_s at one tau: ``{q: (truth, prediction)}`` and eta.

    Quantities: ``'ε'`` (or ``'e'``) the plain mean over x and y; ``'vx'``, ``'vy'``,
    ``'vz'`` the energy-weighted means sum(e v) / sum(e); ``'vr'`` the energy-weighted
    radial velocity about the slice's energy centroid; ``'vT'`` the energy-weighted
    |v_T|. The weights are the TRUE e for both truth and prediction, so a difference is
    a velocity error, not a shift of the weights. Averaged over the stored events
    (``events``: one event or a list); a slice without energy gives NaN.  With a velocity
    cut (``v_cut``, default the set's own; 0 = none) the velocity averages use only cells
    with true e at or above it.
    """
    ep._need_fields()
    qs = ['ε' if q == 'e' else q for q in quantities]
    for q in qs:
        if q not in _PROFILE_LABELS:
            raise ValueError(f'unknown quantity {q!r}; use {tuple(_PROFILE_LABELS)}')
    it = ep.nearest('tau', ep.coords['tau'][0] if tau is None else tau)
    ce, cx, cy, cz = (ep.channel(n) for n in ('ε', 'vx', 'vy', 'vz'))
    x = ep.coords['x'][:, None, None]
    y = ep.coords['y'][None, :, None]
    evs = _profile_events(ep, events)
    acc = {q: [np.zeros(len(ep.coords['eta'])), np.zeros(len(ep.coords['eta']))] for q in qs}
    for e in evs:
        t = np.asarray(ep.true[e, :, :, :, :, it], dtype=np.float64)   # (C, nx, ny, neta)
        p = np.asarray(ep.pred[e, :, :, :, :, it], dtype=np.float64)
        w = np.clip(t[ce], 0, None)
        ws = w.sum(axis=(0, 1))
        cut = ep.v_cut if v_cut is None else v_cut
        wv = np.where(t[ce] >= cut, w, 0.0) if cut else w
        wvs = wv.sum(axis=(0, 1))
        with np.errstate(invalid='ignore', divide='ignore'):
            xc = (w * x).sum(axis=(0, 1)) / ws
            yc = (w * y).sum(axis=(0, 1)) / ws
            dx, dy = x - xc, y - yc
            r = np.sqrt(dx ** 2 + dy ** 2)
            r = np.where(r > 0, r, np.inf)
            for k, f in enumerate((t, p)):
                for q in qs:
                    if q == 'ε':
                        val = f[ce].mean(axis=(0, 1))
                    else:
                        if q in ('vx', 'vy', 'vz'):
                            v = f[{'vx': cx, 'vy': cy, 'vz': cz}[q]]
                        elif q == 'vr':
                            v = (f[cx] * dx + f[cy] * dy) / r
                        else:
                            v = np.sqrt(f[cx] ** 2 + f[cy] ** 2)
                        val = (wv * v).sum(axis=(0, 1)) / wvs
                    acc[q][k] += val
    n = max(len(evs), 1)
    return ep.coords['eta'], {q: (a[0] / n, a[1] / n) for q, a in acc.items()}


def eta_profile(ep, channel=0, tau=None, events=None):
    """One quantity of ``eta_profiles``: ``(eta, truth, prediction)``. ``channel`` is a
    channel (index or name) or ``'vr'`` / ``'vT'``."""
    q = channel if isinstance(channel, str) else ep.channel_names[ep.channel(channel)]
    eta, prof = eta_profiles(ep, [q], tau, events)
    t, p = prof['ε' if q == 'e' else q]
    return eta, t, p


def plot_eta_profile(sets, channel=0, taus=None, events=None, ratio=True,
                     figsize_per=(4.2, 3.6)):
    """Transverse averages against η_s at a few τ: the truth (black) and each run.

    ``channel``: one channel (index or name), ``'vr'`` or ``'vT'``, a list of them, or
    ``'all'`` (ε, vx, vy, vz, v_r; one pair of rows each). ε is the plain mean over x and
    y; velocities are energy-weighted (``eta_profiles``). One column per τ (default: the
    first step, ~2 and ~5 fm/c later), averaged over the stored events (``events``: one
    event or a list). Under each profile, with ``ratio``, prediction / truth for ε and
    prediction − truth for a velocity.
    """
    plt = _plt()
    sets = _as_list(sets, fields=True)
    ref = sets[0]
    cut = common_cut(sets)
    if isinstance(channel, str) and channel == 'all':
        qs = list(PROFILE_QUANTITIES)
    elif isinstance(channel, (list, tuple)):
        qs = list(channel)
    else:
        qs = [channel]
    qs = [q if isinstance(q, str) else ref.channel_names[ref.channel(q)] for q in qs]
    qs = ['ε' if q == 'e' else q for q in qs]
    taus = sweep_values(ref, 'tau') if taus is None else list(taus)
    per = 2 if ratio else 1
    fig, axes = plt.subplots(per * len(qs), len(taus), squeeze=False, sharex=True,
                             figsize=(figsize_per[0] * len(taus),
                                      figsize_per[1] * len(qs)),
                             gridspec_kw={'height_ratios': [2, 1][:per] * len(qs)},
                             constrained_layout=True)
    profiles = [[eta_profiles(s, qs, tau, events, v_cut=cut or 0) for tau in taus]
                for s in sets]
    for j, tau in enumerate(taus):
        eta = profiles[0][j][0]
        for qi, q in enumerate(qs):
            ax = axes[per * qi, j]
            t = profiles[0][j][1][q][0]
            ax.plot(eta, t, color='k', lw=2, label='truth')
            for k, s in enumerate(sets):
                pr = profiles[k][j][1][q][1]
                col = SET_COLORS[k % len(SET_COLORS)]
                ax.plot(eta, pr, color=col, lw=1.3, ls='--', label=s.label)
                if ratio:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        y = np.where(np.abs(t) > 0, pr / t, np.nan) if q == 'ε' else pr - t
                    axes[per * qi + 1, j].plot(eta, y, color=col, lw=1.3)
            if qi == 0:
                ax.set_title(f'τ = {ref.coords["tau"][ref.nearest("tau", tau)]:.2f} fm/c',
                             fontsize=10)
            if j == 0:
                ax.set_ylabel(_PROFILE_LABELS[q], fontsize=9)
            if ratio:
                axes[per * qi + 1, j].axhline(1.0 if q == 'ε' else 0.0, color='0.4', lw=0.8,
                                              ls=':')
                if j == 0:
                    axes[per * qi + 1, j].set_ylabel('pred / truth' if q == 'ε'
                                                     else 'pred − truth', fontsize=9)
    for j in range(len(taus)):
        axes[-1, j].set_xlabel(AXIS_LABELS['eta'])
    axes[0, 0].legend(fontsize=8)
    if events is None:
        what = f'mean over {ref.n_events} stored events'
    elif isinstance(events, (int, np.integer)):
        what = f'event {events}'
    else:
        what = f'events {list(events)}'
    note = (f'; {cut_note(cut)}' if cut and any(q != 'ε' for q in qs) else '')
    fig.suptitle(f'Transverse averages against η_s, {what}{note}', fontsize=11)
    return fig


DIAG_PANELS = (
    ('S_ratio_tau', 'S with flow, |η| < window'),
    ('S0_ratio_tau', 'S0 (flow-free), whole grid'),
    ('E_ratio_tau', 'energy, |η| < window'),
    ('S_ratio_forward_tau', 'S with flow, forward'),
    ('fo_ratio_tau', 'cells above e_fo'),
    ('peak_ratio_tau', 'peak e'),
    ('e_edge_ratio_tau', 'e at the η edges'),
)
FLOW_PANELS = (
    ('vr_rel_mid_tau', 'v_r at mid-rapidity, pred/truth − 1'),
    ('drift_tau', 'net transverse drift (rms over η)'),
)


def plot_diag(sets, panels=DIAG_PANELS, vz=True, figsize_per=(3.8, 3.0)):
    """The field-diagnostics curves against τ, one line per run (prediction / truth).

    Needs ``diag/field_diagnostics.npz`` next to each evaluation (``field_diagnostics:
    enabled``). With ``vz``, two more panels: the rms over η of the odd and the even part
    of the vz bias, per τ.
    """
    plt = _plt()
    sets = sets if isinstance(sets, (list, tuple)) else [sets]
    sets = [s for s in sets if s.diag is not None]
    if not sets:
        raise ValueError('no diagnostics: evaluate with field_diagnostics: {enabled: true}')
    panels = list(panels) + list(FLOW_PANELS) + (
        [('vz_bias_odd', 'vz bias, odd part (rms over η)'),
         ('vz_bias_even', 'vz bias, even part (rms over η)')] if vz else [])
    ncol = min(4, len(panels))
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(figsize_per[0] * ncol, figsize_per[1] * nrow),
                             constrained_layout=True)
    for i, (key, title) in enumerate(panels):
        ax = axes[i // ncol, i % ncol]
        for k, s in enumerate(sets):
            if key not in s.diag:
                continue
            tau = s.diag['tau']
            y = s.diag[key]
            if y.ndim == 2:                                  # (eta, tau) -> rms over eta
                with np.errstate(invalid='ignore'), warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)   # all-nan after freeze-out
                    y = np.sqrt(np.nanmean(y ** 2, axis=0))
            ax.plot(tau, y, color=SET_COLORS[k % len(SET_COLORS)], lw=1.3, label=s.label)
        if not key.startswith('vz') and key not in dict(FLOW_PANELS):
            ax.axhline(1.0, color='0.4', lw=0.8, ls=':')
        elif key == 'vr_rel_mid_tau':
            ax.axhline(0.0, color='0.4', lw=0.8, ls=':')
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(AXIS_LABELS['tau'])
    for i in range(len(panels), nrow * ncol):
        axes[i // ncol, i % ncol].axis('off')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Field diagnostics: prediction / truth', fontsize=11)
    return fig


def plot_vz_bias(sets, part='odd', figsize_per=(4.4, 3.4)):
    """The vz bias (``part`` = 'odd', 'even' or 'all') over (η, τ), one panel per run."""
    plt = _plt()
    sets = sets if isinstance(sets, (list, tuple)) else [sets]
    sets = [s for s in sets if s.diag is not None]
    if not sets:
        raise ValueError('no diagnostics: evaluate with field_diagnostics: {enabled: true}')
    key = {'odd': 'vz_bias_odd', 'even': 'vz_bias_even', 'all': 'vz_bias'}[part]
    hi = max(float(np.nanmax(np.abs(s.diag[key]))) for s in sets) or 1e-12
    fig, axes = plt.subplots(1, len(sets), squeeze=False,
                             figsize=(figsize_per[0] * len(sets), figsize_per[1]),
                             constrained_layout=True)
    for k, s in enumerate(sets):
        ax = axes[0, k]
        eta, tau = s.diag['eta'], s.diag['tau']
        im = ax.imshow(s.diag[key], origin='lower', aspect='auto', cmap='RdBu_r',
                       vmin=-hi, vmax=hi, interpolation='nearest',
                       extent=(*_edges(tau), *_edges(eta)))
        ax.set_title(s.label, fontsize=9)
        ax.set_xlabel(AXIS_LABELS['tau'])
        if k == 0:
            ax.set_ylabel(AXIS_LABELS['eta'])
    fig.colorbar(im, ax=list(axes[0]), fraction=0.03, pad=0.02, label='Δvz')
    fig.suptitle(f'vz bias, {part} part in η (weighted by the true e)', fontsize=11)
    return fig


SUMMARY_KEYS = ('vz_bias_rms', 'vz_bias_odd_rms', 'vz_bias_even_rms',
                'vz_bias_odd_rms_first3', 'S0_ratio_first3', 'S_ratio_midrap_first3',
                'S_ratio_first3', 'S_ratio_mean', 'S_ratio_forward_mean', 'E_ratio_first3',
                'fo_ratio_mean', 'vr_rel_mid_mean', 'drift_rms_first3', 'vel_err_ew_vx',
                'vel_err_ew_vy', 'vel_err_ew_vz', 'peak_ratio_first3', 'e_edge_ratio_first3')


def summary_rows(sets, keys=SUMMARY_KEYS):
    """One row per metric, one column per run: per-field nRMSE and MaxError from
    ``metrics_eval.json`` and the diagnostics summary. For a table widget or pandas."""
    sets = sets if isinstance(sets, (list, tuple)) else [sets]
    rows = []

    def add(name, vals):
        if any(v is not None for v in vals):
            rows.append({'metric': name, **{s.label: (None if v is None else round(float(v), 4))
                                            for s, v in zip(sets, vals)}})

    names = sets[0].channel_names
    add('events scored', [s.n_scored for s in sets])
    add('events stored', [s.n_events for s in sets])
    for m in ('nRMSE', 'MaxError'):
        for ch in names:
            add(f'{m} {ch}', [((s.metrics or {}).get('per_field') or {}).get(m, {}).get(ch)
                              for s in sets])
    add('nRMSE all', [(s.metrics or {}).get('nRMSE') for s in sets])
    for k in keys:
        add(k, [((s.diag or {}).get('summary') or {}).get(k) for s in sets])
    return rows
