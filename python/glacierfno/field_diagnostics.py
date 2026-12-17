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
* **Flow** (weights: the TRUE e, for prediction and truth alike, so a difference is a
  velocity error, not a shift of the weights) -- the radial velocity v_r about each
  slice's energy centroid at mid-rapidity (transverse expansion, hence mean p_T); the
  net transverse drift, e-weighted <vx>, <vy> per eta (zero in the truth on average);
  and the e-weighted velocity error sqrt(sum e dv^2 / sum e) per component, a steadier
  measure than the per-slice nRMSE, whose denominator vanishes in the first tau steps.
* **Peak e** -- the largest e per event and tau, prediction over truth (smoothing of
  hot spots) -- and **e at the eta edges**, sum over |eta| >= edge_eta, prediction over
  truth (the periodic eta of the Fourier layers).

Conformal proxies throughout: s = e^(3/4) (up to a constant that cancels in the
ratios), P = e/3.  ``u^tau = gamma (cosh eta - vz sinh eta)`` from the Cartesian
lab velocities glacier writes.

Arrays come in as ``(N, 4, nx, ny, neta, ntau)`` in physical units (the output of
``glacierfno.eval.run_inference``), channels (e, vx, vy, vz).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

__all__ = ['field_diagnostics', 'FieldDiagnosticsAccumulator', 'save_field_diagnostics']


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


def _bin_power(p, nbins):
    """A 2D power map (nx, ny) of an FFT2 averaged into |k| bins (grid units):
    ``(binned, bin centres)``."""
    nx, ny = p.shape
    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    kr = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    edges = np.linspace(0, min(nx, ny) / 2, nbins + 1)
    idx = np.clip(np.digitize(kr, edges) - 1, 0, nbins - 1)
    out = np.bincount(idx.ravel(), weights=p.ravel(), minlength=nbins)
    cnt = np.bincount(idx.ravel(), minlength=nbins)
    return out / np.maximum(cnt, 1), 0.5 * (edges[1:] + edges[:-1])


def _radial_power(field2d_stack, nbins):
    """Mean |FFT2|^2 of a stack (..., nx, ny) in |k| bins (grid units)."""
    f = np.fft.fft2(field2d_stack, axes=(-2, -1))
    p = (np.abs(f) ** 2).reshape(-1, *f.shape[-2:]).mean(axis=0)
    return _bin_power(p, nbins)


def _centroid_dirs(w, x, y):
    """Unit vectors from each (eta, tau) slice's e-weighted centroid: (dx, dy), each
    (nx, ny, neta, ntau), zero where a slice has no weight or at the centroid."""
    ws = w.sum(axis=(0, 1))
    with np.errstate(invalid='ignore', divide='ignore'):
        xc = np.where(ws > 0, (w * x[:, None, None, None]).sum(axis=(0, 1)) / ws, 0.0)
        yc = np.where(ws > 0, (w * y[None, :, None, None]).sum(axis=(0, 1)) / ws, 0.0)
    dx = x[:, None, None, None] - xc[None, None]
    dy = y[None, :, None, None] - yc[None, None]
    r = np.sqrt(dx ** 2 + dy ** 2)
    inv = np.where(r > 0, 1.0 / np.where(r > 0, r, 1.0), 0.0)
    return dx * inv, dy * inv


class FieldDiagnosticsAccumulator:
    """The diagnostics of :func:`field_diagnostics`, fed batch by batch.

    ``add(pred, true)`` takes the next events, ``(b, 4, nx, ny, neta, ntau)``;
    ``result()`` returns ``(arrays, summary)`` for all events added, the same numbers as
    ``field_diagnostics`` on the stacked arrays.  Every quantity is a sum over events (or
    one value per event), so memory is one batch.  Parameters as for
    ``field_diagnostics``.
    """

    def __init__(self, eta, tau, *, weight_threshold=0.3, e_fo=0.18, eta_window=3.0,
                 power_tau_index=(0, 10, 30), n_kbins=16, x=None, y=None, midrap_eta=1.0,
                 edge_eta=4.0, vr_min=0.05):
        self.eta = np.asarray(eta, dtype=np.float64)
        self.tau = np.asarray(tau, dtype=np.float64)
        self.weight_threshold, self.e_fo, self.eta_window = weight_threshold, e_fo, eta_window
        self.power_tau_index, self.n_kbins = tuple(power_tau_index), n_kbins
        self.x, self.y = x, y
        self.midrap_eta, self.edge_eta, self.vr_min = midrap_eta, edge_eta, vr_min
        self.N = 0
        self._init = False

    def _setup(self, shape):
        _, C, nx, ny, neta, ntau = shape
        if C < 4:
            raise ValueError(f'need channels (e, vx, vy, vz); got {C}')
        if neta != len(self.eta) or ntau != len(self.tau):
            raise ValueError(f'arrays have (neta, ntau) = ({neta}, {ntau}); coordinates '
                             f'({len(self.eta)}, {len(self.tau)})')
        self.shape = (C, nx, ny, neta, ntau)
        self.ch, self.sh = np.cosh(self.eta)[:, None], np.sinh(self.eta)[:, None]
        self.xg = (np.arange(nx, dtype=np.float64) if self.x is None
                   else np.asarray(self.x, dtype=np.float64))
        self.yg = (np.arange(ny, dtype=np.float64) if self.y is None
                   else np.asarray(self.y, dtype=np.float64))
        self.edge = np.abs(self.eta) >= self.edge_eta
        z = lambda *s: np.zeros(s)                               # noqa: E731
        self.num, self.den = z(neta, ntau), z(neta, ntau)
        self.Sp, self.St = z(neta, ntau), z(neta, ntau)          # sums over events
        self.S0p, self.S0t = z(neta, ntau), z(neta, ntau)
        self.Ep, self.Et = z(neta, ntau), z(neta, ntau)
        self.fo_p, self.fo_t = z(ntau), z(ntau)
        # flow, pooled over events: sums of w, w*v per (eta, tau), w = true e
        self.fw = z(neta, ntau)
        self.fl = {k: z(neta, ntau) for k in
                   ('vx_p', 'vx_t', 'vy_p', 'vy_t', 'vr_p', 'vr_t')}
        self.dv2 = z(3, ntau)                                    # sum w dv^2 per component
        self.fw_tau = z(ntau)
        self.peak_p, self.peak_t = [], []                        # one row (ntau,) per event
        self.edge_p, self.edge_t = z(ntau), z(ntau)
        # transverse power of e at the chosen tau steps: sum of |FFT2|^2 over events and
        # eta slices, and their count
        self.pw = {it: [np.zeros((nx, ny)), np.zeros((nx, ny)), 0]
                   for it in self.power_tau_index if it < ntau}
        self._init = True

    def add(self, pred, true):
        pred = np.asarray(pred)
        true = np.asarray(true)
        if pred.shape != true.shape or pred.ndim != 6:
            raise ValueError(f'pred and true must both be (b, 4, nx, ny, neta, ntau); got '
                             f'{pred.shape} and {true.shape}')
        if not self._init:
            self._setup(true.shape)
        elif tuple(true.shape[1:]) != self.shape:
            raise ValueError(f'event shape {true.shape[1:]}, earlier {self.shape}')
        tau, ch, sh = self.tau, self.ch, self.sh
        for i in range(true.shape[0]):
            et = true[i, 0].astype(np.float64)
            w = np.where(et > self.weight_threshold, et, 0.0)
            self.num += (w * (pred[i, 3] - true[i, 3])).sum(axis=(0, 1))
            self.den += w.sum(axis=(0, 1))
            s0, s, e = _slice_sums(pred[i], tau, ch, sh)
            self.S0p += s0; self.Sp += s; self.Ep += e
            s0, s, e = _slice_sums(true[i], tau, ch, sh)
            self.S0t += s0; self.St += s; self.Et += e
            self.fo_p += (pred[i, 0] > self.e_fo).sum(axis=(0, 1, 2))
            self.fo_t += (true[i, 0] > self.e_fo).sum(axis=(0, 1, 2))
            # flow, peak, edges
            wf = np.clip(et, 0.0, None)
            ux, uy = _centroid_dirs(wf, self.xg, self.yg)
            self.fw += wf.sum(axis=(0, 1))
            self.fw_tau += wf.sum(axis=(0, 1, 2))
            for tag, f in (('p', pred[i]), ('t', true[i])):
                vx, vy = f[1].astype(np.float64), f[2].astype(np.float64)
                self.fl[f'vx_{tag}'] += (wf * vx).sum(axis=(0, 1))
                self.fl[f'vy_{tag}'] += (wf * vy).sum(axis=(0, 1))
                self.fl[f'vr_{tag}'] += (wf * (vx * ux + vy * uy)).sum(axis=(0, 1))
            for c in range(3):
                self.dv2[c] += (wf * (pred[i, c + 1].astype(np.float64)
                                      - true[i, c + 1]) ** 2).sum(axis=(0, 1, 2))
            self.peak_p.append(pred[i, 0].max(axis=(0, 1, 2)))
            self.peak_t.append(et.max(axis=(0, 1, 2)))
            if self.edge.any():
                self.edge_p += pred[i, 0][:, :, self.edge].astype(np.float64).sum(axis=(0, 1, 2))
                self.edge_t += et[:, :, self.edge].sum(axis=(0, 1, 2))
            for it, acc in self.pw.items():
                for j, f in ((0, pred[i, 0, :, :, :, it]), (1, true[i, 0, :, :, :, it])):
                    ff = np.fft.fft2(f.transpose(2, 0, 1), axes=(-2, -1))
                    acc[j] += (np.abs(ff) ** 2).sum(axis=0)
                acc[2] += f.shape[2]
        self.N += true.shape[0]

    def result(self):
        """``(arrays, summary)`` over all events added (see ``field_diagnostics``)."""
        if not self._init:
            raise ValueError('no events added')
        eta, tau, N = self.eta, self.tau, self.N
        _, nx, ny, neta, ntau = self.shape
        weight_threshold, e_fo, eta_window = self.weight_threshold, self.e_fo, self.eta_window
        midrap_eta, edge_eta, vr_min = self.midrap_eta, self.edge_eta, self.vr_min
        n_kbins, edge, fl, fw = self.n_kbins, self.edge, self.fl, self.fw
        num, den, fo_p, fo_t = self.num, self.den, self.fo_p, self.fo_t
        dv2, fw_tau, edge_p, edge_t = self.dv2, self.fw_tau, self.edge_p, self.edge_t
        peak_p = np.array(self.peak_p, dtype=np.float64).reshape(N, ntau)
        peak_t = np.array(self.peak_t, dtype=np.float64).reshape(N, ntau)

        with np.errstate(invalid='ignore', divide='ignore'):
            vz_bias = np.where(den > 0, num / den, np.nan)               # (neta, ntau)
        symmetric = np.allclose(eta, -eta[::-1], atol=1e-6 * max(1.0, np.abs(eta).max()))
        vz_odd = 0.5 * (vz_bias - vz_bias[::-1]) if symmetric else np.full_like(vz_bias, np.nan)
        vz_even = 0.5 * (vz_bias + vz_bias[::-1]) if symmetric else np.full_like(vz_bias, np.nan)

        Sp, St, S0p, S0t, Ep, Et = self.Sp, self.St, self.S0p, self.S0t, self.Ep, self.Et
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

        with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # all-NaN after freeze-out
            fmean = {k: np.where(fw > 0, v / fw, np.nan) for k, v in fl.items()}  # (neta, ntau)
            mid = np.abs(eta) < midrap_eta
            fw_mid = fw[mid].sum(axis=0)
            vr_mid_p = np.where(fw_mid > 0, fl['vr_p'][mid].sum(axis=0) / fw_mid, np.nan)
            vr_mid_t = np.where(fw_mid > 0, fl['vr_t'][mid].sum(axis=0) / fw_mid, np.nan)
            vr_rel_mid_tau = np.where(live & (vr_mid_t > vr_min), vr_mid_p / vr_mid_t - 1, np.nan)
            drift_tau = np.sqrt(np.nanmean((fmean['vx_p'] - fmean['vx_t']) ** 2
                                           + (fmean['vy_p'] - fmean['vy_t']) ** 2, axis=0)
                                ) if np.isfinite(fmean['vx_p']).any() else np.full(ntau, np.nan)
            drift_tau = np.where(live, drift_tau, np.nan)
            vel_err_ew = np.where(live & (fw_tau > 0),
                                  np.sqrt(dv2 / np.where(fw_tau > 0, fw_tau, 1)),
                                  np.nan)                                # (3, ntau)
            pk = np.where(peak_t > 0, peak_p / np.where(peak_t > 0, peak_t, 1), np.nan)
            peak_ratio_tau = (np.where(live, np.nanmean(pk, axis=0), np.nan) if N
                              else np.full(ntau, np.nan))
            e_edge_ratio_tau = (np.where(live & (edge_t > 0),
                                         edge_p / np.where(edge_t > 0, edge_t, 1), np.nan)
                                if edge.any() else np.full(ntau, np.nan))

        power = {}
        k = None
        for it, (sp, st, cnt) in self.pw.items():
            pp, k = _bin_power(sp / max(cnt, 1), n_kbins)
            pt, _ = _bin_power(st / max(cnt, 1), n_kbins)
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
            'vx_pred_eta_tau': fmean['vx_p'], 'vx_true_eta_tau': fmean['vx_t'],
            'vy_pred_eta_tau': fmean['vy_p'], 'vy_true_eta_tau': fmean['vy_t'],
            'vr_pred_eta_tau': fmean['vr_p'], 'vr_true_eta_tau': fmean['vr_t'],
            'vr_mid_pred_tau': vr_mid_p, 'vr_mid_true_tau': vr_mid_t,
            'vr_rel_mid_tau': vr_rel_mid_tau, 'drift_tau': drift_tau,
            'vel_err_ew_tau': vel_err_ew, 'peak_ratio_tau': peak_ratio_tau,
            'e_edge_ratio_tau': e_edge_ratio_tau,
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
            'midrap_eta': midrap_eta, 'edge_eta': edge_eta, 'vr_min': vr_min,
            'vr_rel_mid_mean': _nanmean(vr_rel_mid_tau),
            'vr_diff_mid_first3': (_nanmean((vr_mid_p - vr_mid_t)[first])) if first
                                  else float('nan'),
            'drift_rms_first3': (_nanmean(drift_tau[first])) if first else float('nan'),
            'drift_rms_mean': _nanmean(drift_tau),
            'vel_err_ew_vx': _nanmean(vel_err_ew[0]),
            'vel_err_ew_vy': _nanmean(vel_err_ew[1]),
            'vel_err_ew_vz': _nanmean(vel_err_ew[2]),
            'peak_ratio_first3': (_nanmean(peak_ratio_tau[first])) if first else float('nan'),
            'peak_ratio_mean': _nanmean(peak_ratio_tau),
            'e_edge_ratio_first3': (_nanmean(e_edge_ratio_tau[first])) if first
                                   else float('nan'),
            'e_edge_ratio_mean': _nanmean(e_edge_ratio_tau),
        }
        return arrays, summary


def field_diagnostics(pred, true, eta, tau, *, weight_threshold=0.3, e_fo=0.18,
                      eta_window=3.0, power_tau_index=(0, 10, 30), n_kbins=16,
                      x=None, y=None, midrap_eta=1.0, edge_eta=4.0, vr_min=0.05):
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
    x, y : (nx,), (ny,) transverse coordinates for the radial direction (default: the
        grid indices, the same direction when dx = dy)
    midrap_eta : |eta| range of the mid-rapidity radial flow
    edge_eta : |eta| from which a cell counts for the eta-edge energy ratio
    vr_min : the mid-rapidity v_r ratio is averaged over the tau steps where the true
        v_r exceeds this (early on it is near zero and a ratio is meaningless)
    """
    acc = FieldDiagnosticsAccumulator(
        eta, tau, weight_threshold=weight_threshold, e_fo=e_fo, eta_window=eta_window,
        power_tau_index=power_tau_index, n_kbins=n_kbins, x=x, y=y, midrap_eta=midrap_eta,
        edge_eta=edge_eta, vr_min=vr_min)
    acc.add(pred, true)
    return acc.result()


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
