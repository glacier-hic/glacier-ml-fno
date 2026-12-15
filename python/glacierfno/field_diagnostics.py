"""Field-level diagnostics of a trajectory prediction against the hydro truth.

Written for the vz / tau-wrap smoke test (docs/notes, "Glacier FNO improvements"):
the checks that separate the open residuals of the 3+1D FNO, computed on the
physical fields, without hadronization.

* **vz bias profile** -- the e-weighted mean of (pred - true) vz per (eta, tau),
  split into the part odd in eta (allowed by mirror symmetry; the signature of the
  periodic-eta wrap, H1) and the even part (parity-violating; H2/H3).
* **Entropy and energy per eta slice** -- dS/deta and dE/deta of the prediction
  over the truth, per tau step.  The first steps are where a tau-wrap error lands
  (H5); a smooth excess at all tau would point at smoothing (H4).
* **High-k power** -- the transverse power spectrum of e, prediction over truth,
  per |k| bin: below 1 at high k = too smooth.
* **Freeze-out cells** -- cells above e_fo, prediction over truth, per tau.

Conformal proxies throughout: s = e^(3/4) (up to a constant that cancels in the
ratios), P = e/3.  ``u^tau = gamma (cosh eta - vz sinh eta)`` from the Cartesian
lab velocities glacier writes.

Arrays come in as ``(N, 4, nx, ny, neta, ntau)`` in physical units (the output of
``glacierfno.eval.run_inference``), channels (e, vx, vy, vz).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ['field_diagnostics', 'save_field_diagnostics']


V_MAX = 0.999


def _nanmean(a):
    """np.nanmean without the all-NaN warning (an empty region gives NaN)."""
    a = np.asarray(a, dtype=np.float64)
    return float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else float('nan')


def _u_tau(v, cosh_eta, sinh_eta):
    """u^tau per cell from (vx, vy, vz) of shape (3, nx, ny, neta, ntau).

    A predicted |v| >= 1 is scaled back to V_MAX (keeping its direction), so u^tau
    stays positive.  Near the eta edges the Cartesian vz is close to tanh(eta) ~ +-1
    and u^tau = gamma (cosh eta - vz sinh eta) is a near-cancellation: small vz
    errors there make large u^tau errors.  The flow-weighted sums are therefore
    reported inside an |eta| window (``eta_window``)."""
    vmag = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    scale = np.where(vmag > V_MAX, V_MAX / np.maximum(vmag, 1e-30), 1.0)
    vz = v[2] * scale
    gamma = 1.0 / np.sqrt(1.0 - (vmag * scale) ** 2)
    return gamma * (cosh_eta - vz * sinh_eta)


def _slice_sums(ev, tau, cosh_eta, sinh_eta):
    """Per (neta, ntau), for one event (4, nx, ny, neta, ntau): the flow-free
    sum of e^(3/4) tau, dS/deta (s u^tau tau) and dE/deta (T^tautau tau)."""
    e = np.clip(ev[0].astype(np.float64), 0.0, None)
    ut = _u_tau(ev[1:4].astype(np.float64), cosh_eta, sinh_eta)
    s0 = (e ** 0.75) * tau                                   # s tau, local rest frame
    t_tautau = (4.0 / 3.0) * e * ut * ut - e / 3.0           # (e+P) u u - P, P = e/3
    return (s0.sum(axis=(0, 1)), (s0 * ut).sum(axis=(0, 1)),
            (t_tautau * tau).sum(axis=(0, 1)))


def _radial_power(field2d_stack, nbins):
    """Mean |FFT2|^2 of a stack (..., nx, ny) in |k| bins (grid units)."""
    f = np.fft.fft2(field2d_stack, axes=(-2, -1))
    p = (np.abs(f) ** 2).reshape(-1, *f.shape[-2:]).mean(axis=0)
    nx, ny = p.shape
    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    kr = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    edges = np.linspace(0, min(nx, ny) / 2, nbins + 1)
    idx = np.clip(np.digitize(kr, edges) - 1, 0, nbins - 1)
    out = np.bincount(idx.ravel(), weights=p.ravel(), minlength=nbins)
    cnt = np.bincount(idx.ravel(), minlength=nbins)
    return out / np.maximum(cnt, 1), 0.5 * (edges[1:] + edges[:-1])


def field_diagnostics(pred, true, eta, tau, *, weight_threshold=0.3, e_fo=0.18,
                      eta_window=3.0, power_tau_index=(0, 10, 30), n_kbins=16):
    """Compute the diagnostics; returns ``(arrays, summary)``.

    Parameters
    ----------
    pred, true : (N, 4, nx, ny, neta, ntau) physical fields
    eta, tau : (neta,), (ntau,) coordinates of the arrays' eta and tau axes
    weight_threshold : cells with true e above this (GeV/fm^3) weight the vz bias
    e_fo : energy density of the freeze-out cell count (GeV/fm^3)
    eta_window : |eta| range of the flow-weighted (S, E) ratios; the region outside it
        is reported separately (S_ratio_forward_*, S0_ratio_forward_*); the flow-free
        e^(3/4) tau ratio (S0) uses the whole grid
    power_tau_index : tau indices at which the transverse power spectrum is taken
    """
    pred = np.asarray(pred)
    true = np.asarray(true)
    eta = np.asarray(eta, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    N, C, nx, ny, neta, ntau = true.shape
    if C < 4:
        raise ValueError(f'need channels (e, vx, vy, vz); got {C}')
    ch, sh = np.cosh(eta)[:, None], np.sinh(eta)[:, None]

    num = np.zeros((neta, ntau))
    den = np.zeros((neta, ntau))
    S_p = np.zeros((N, neta, ntau)); S_t = np.zeros_like(S_p)
    S0_p = np.zeros_like(S_p);       S0_t = np.zeros_like(S_p)
    E_p = np.zeros_like(S_p);        E_t = np.zeros_like(S_p)
    fo_p = np.zeros(ntau); fo_t = np.zeros(ntau)
    for i in range(N):
        et = true[i, 0].astype(np.float64)
        w = np.where(et > weight_threshold, et, 0.0)
        num += (w * (pred[i, 3] - true[i, 3])).sum(axis=(0, 1))
        den += w.sum(axis=(0, 1))
        S0_p[i], S_p[i], E_p[i] = _slice_sums(pred[i], tau, ch, sh)
        S0_t[i], S_t[i], E_t[i] = _slice_sums(true[i], tau, ch, sh)
        fo_p += (pred[i, 0] > e_fo).sum(axis=(0, 1, 2))
        fo_t += (true[i, 0] > e_fo).sum(axis=(0, 1, 2))

    with np.errstate(invalid='ignore', divide='ignore'):
        vz_bias = np.where(den > 0, num / den, np.nan)               # (neta, ntau)
    symmetric = np.allclose(eta, -eta[::-1], atol=1e-6 * max(1.0, np.abs(eta).max()))
    vz_odd = 0.5 * (vz_bias - vz_bias[::-1]) if symmetric else np.full_like(vz_bias, np.nan)
    vz_even = 0.5 * (vz_bias + vz_bias[::-1]) if symmetric else np.full_like(vz_bias, np.nan)

    Sp, St = S_p.sum(axis=0), S_t.sum(axis=0)                        # (neta, ntau)
    S0p, S0t = S0_p.sum(axis=0), S0_t.sum(axis=0)
    Ep, Et = E_p.sum(axis=0), E_t.sum(axis=0)
    win = np.abs(eta) < eta_window
    live = S0t.sum(axis=0) > 0                                       # tau steps before freeze-out
    with np.errstate(invalid='ignore', divide='ignore'):
        S0_ratio_tau = np.where(live, S0p.sum(axis=0) / S0t.sum(axis=0), np.nan)
        S_ratio_tau = np.where(live, Sp[win].sum(axis=0) / St[win].sum(axis=0), np.nan)
        E_ratio_tau = np.where(live, Ep[win].sum(axis=0) / Et[win].sum(axis=0), np.nan)
        # the forward region separately: ill-conditioned u^tau there, but this is where
        # the eta wrap acts, so it is reported, not dropped
        fwd = ~win
        S_ratio_fwd_tau = (np.where(live, Sp[fwd].sum(axis=0) / St[fwd].sum(axis=0), np.nan)
                           if fwd.any() else np.full(ntau, np.nan))
        S0_ratio_fwd_tau = (np.where(live, S0p[fwd].sum(axis=0) / S0t[fwd].sum(axis=0), np.nan)
                            if fwd.any() else np.full(ntau, np.nan))
        S_ratio_eta_tau = np.where(St > 0, Sp / St, np.nan)
        fo_ratio = np.where(fo_t > 0, fo_p / fo_t, np.nan)

    power = {}
    for it in power_tau_index:
        if it >= ntau:
            continue
        pp, k = _radial_power(pred[:, 0, :, :, :, it].transpose(0, 3, 1, 2), n_kbins)
        pt, _ = _radial_power(true[:, 0, :, :, :, it].transpose(0, 3, 1, 2), n_kbins)
        with np.errstate(invalid='ignore', divide='ignore'):
            power[it] = np.where(pt > 0, pp / pt, np.nan)
    k_centers = k if power else np.array([])

    arrays = {
        'eta': eta, 'tau': tau,
        'vz_bias': vz_bias, 'vz_bias_odd': vz_odd, 'vz_bias_even': vz_even,
        'S_pred_eta_tau': Sp, 'S_true_eta_tau': St,
        'E_pred_eta_tau': Ep, 'E_true_eta_tau': Et,
        'S0_pred_eta_tau': S0p, 'S0_true_eta_tau': S0t,
        'S0_ratio_tau': S0_ratio_tau, 'S_ratio_tau': S_ratio_tau, 'E_ratio_tau': E_ratio_tau,
        'S_ratio_forward_tau': S_ratio_fwd_tau, 'S0_ratio_forward_tau': S0_ratio_fwd_tau,
        'S_ratio_eta_tau': S_ratio_eta_tau,
        'fo_cells_pred': fo_p, 'fo_cells_true': fo_t, 'fo_ratio_tau': fo_ratio,
        'power_k': k_centers,
        'power_tau_index': np.array(sorted(power)),
        'power_ratio': (np.stack([power[i] for i in sorted(power)]) if power
                        else np.zeros((0, n_kbins))),
    }

    def _rms(a):
        a = a[np.isfinite(a)]
        return float(np.sqrt((a ** 2).mean())) if a.size else float('nan')

    first = [i for i in range(min(3, ntau)) if live[i]]
    hi = slice(2 * n_kbins // 3, n_kbins)
    summary = {
        'n_events': int(N),
        'weight_threshold': weight_threshold, 'e_fo': e_fo, 'eta_window': eta_window,
        'eta_symmetric': bool(symmetric),
        'vz_bias_rms': _rms(vz_bias),
        'vz_bias_odd_rms': _rms(vz_odd),
        'vz_bias_even_rms': _rms(vz_even),
        'vz_bias_odd_rms_first3': _rms(vz_odd[:, :3]),
        'S0_ratio_first3': (_nanmean(S0_ratio_tau[first])) if first else float('nan'),
        'S0_ratio_mean': (_nanmean(S0_ratio_tau)),
        'S_ratio_first3': (_nanmean(S_ratio_tau[first])) if first else float('nan'),
        'S_ratio_mean': (_nanmean(S_ratio_tau)),
        'S_ratio_max_dev': float(np.nanmax(np.abs(S_ratio_tau - 1))),
        'E_ratio_first3': (_nanmean(E_ratio_tau[first])) if first else float('nan'),
        'E_ratio_mean': (_nanmean(E_ratio_tau)),
        'S_ratio_forward_first3': ((_nanmean(S_ratio_fwd_tau[first]))
                                   if first else float('nan')),
        'S_ratio_forward_mean': (_nanmean(S_ratio_fwd_tau)),
        'S0_ratio_forward_mean': (_nanmean(S0_ratio_fwd_tau)),
        'S_ratio_midrap_first3': (_nanmean(
            S_ratio_eta_tau[np.abs(eta) < 1.0][:, first])) if first else float('nan'),
        'fo_ratio_first3': (_nanmean(fo_ratio[first])) if first else float('nan'),
        'fo_ratio_mean': (_nanmean(fo_ratio)),
        'power_ratio_high_k': {int(i): (_nanmean(power[i][hi])) for i in sorted(power)},
        'live_tau_steps': int(live.sum()),
    }
    return arrays, summary


def save_field_diagnostics(arrays, summary, out_dir, *, title='', figures=True):
    """Write ``field_diagnostics.npz``, ``field_diagnostics.json`` and plots to *out_dir*."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'field_diagnostics.npz', **arrays)
    with open(out / 'field_diagnostics.json', 'w') as f:
        json.dump(summary, f, indent=2)
    if not figures:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    eta, tau = arrays['eta'], arrays['tau']
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for it in (0, 2, 10, 30):
        if it < len(tau):
            ax[0, 0].plot(eta, arrays['vz_bias_odd'][:, it], label=f'tau={tau[it]:.2f}')
            ax[0, 1].plot(eta, arrays['vz_bias_even'][:, it], label=f'tau={tau[it]:.2f}')
    ax[0, 0].set_title('vz bias, odd part (e-weighted)')
    ax[0, 1].set_title('vz bias, even part (e-weighted)')
    for a in ax[0]:
        a.axhline(0, color='k', lw=0.5); a.set_xlabel('eta_s'); a.legend(fontsize=8)
    ax[1, 0].plot(tau, arrays['S0_ratio_tau'], label='e^(3/4) tau, all eta')
    ax[1, 0].plot(tau, arrays['S_ratio_tau'], label='s u^tau tau, |eta| window')
    ax[1, 0].plot(tau, arrays['E_ratio_tau'], label='T^tautau tau, |eta| window')
    ax[1, 0].plot(tau, arrays['fo_ratio_tau'], label='cells above e_fo', ls=':')
    ax[1, 0].axhline(1, color='k', lw=0.5)
    ax[1, 0].set_xscale('log'); ax[1, 0].set_xlabel('tau (fm)')
    ax[1, 0].set_title('prediction / truth, summed over x, y, eta'); ax[1, 0].legend(fontsize=8)
    for row, it in zip(arrays['power_ratio'], arrays['power_tau_index']):
        ax[1, 1].plot(arrays['power_k'], row, label=f'tau={tau[it]:.2f}')
    ax[1, 1].axhline(1, color='k', lw=0.5)
    ax[1, 1].set_xlabel('|k| (grid units)'); ax[1, 1].set_title('transverse power of e, pred / true')
    ax[1, 1].legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / 'field_diagnostics.png', dpi=110)
    plt.close(fig)
