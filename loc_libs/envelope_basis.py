"""Fixed smooth bases for the multiplicative envelope, and least-squares
projection of a reference table onto them.

The envelope of ``PLAN_learned_norm.md`` is

    u(tau, x, y, eta) = M(tau, eta) * u_tilde(tau, x, y, eta)
    log M             = - sum_j a_j phi_j(ln tau/tau_0) + sum_k b_k psi_k(eta)

with **fixed** bases ``phi_j`` (low-order polynomials in ln tau, 2-3 terms, D8)
and ``psi_k`` (smooth functions of eta).  Nothing here is learned; this module
builds the design matrix and solves for ``(a_j, b_k)`` in closed form.

Two uses, both offline and model-free:

* the **pre-check** of ``PLAN_learned_norm_deviations.md`` — project the existing
  per-(eta, tau) reference table and read off (i) whether a 2-3 term ``psi_k`` is
  expressive enough, (ii) reference coefficients that beat ``a_1 = 1`` as an
  initialization, and (iii) a target the learned per-event coefficients should
  scatter around;
* later, the same basis the learned envelope predicts coefficients *for*, so the
  two cannot drift apart (D14).

Sign convention: ``a_j`` carries the minus sign of the formula above, so the
classic Bjorken behaviour ``M ~ tau^(-1)`` is ``a_1 = 1`` with every other
coefficient zero.  ``b_k`` is returned with the plus sign.

The constant term lives in the ``phi`` block only — putting it in both blocks
makes the design matrix rank-deficient, since one constant is indistinguishable
from the other.
"""

import numpy as np

__all__ = ['tau_basis', 'eta_basis', 'design_matrix', 'project_log_ref',
           'EnvelopeFit']


# ---------------------------------------------------------------------------
# bases
# ---------------------------------------------------------------------------
def tau_basis(tau, n_terms=3, tau0=None):
    """``phi_j(s) = s^j`` for ``s = ln(tau / tau_0)``, j = 0 .. n_terms-1.

    j = 0 is the constant (overall scale), j = 1 the power law -- ``a_1 = 1``
    reproduces Bjorken ``tau^-1`` -- and j >= 2 the curvature in ``ln tau`` that
    D8 argues a single exponent cannot capture.

    Returns
    -------
    (n_tau, n_terms) ndarray, and the ``tau0`` used.
    """
    tau = np.asarray(tau, dtype=np.float64)
    if np.any(tau <= 0):
        raise ValueError('tau must be positive to take ln(tau/tau0)')
    if n_terms < 1:
        raise ValueError(f'n_terms must be >= 1, got {n_terms}')
    tau0 = float(tau[0]) if tau0 is None else float(tau0)
    s = np.log(tau / tau0)
    return np.stack([s ** j for j in range(n_terms)], axis=1), tau0


def eta_basis(eta, n_terms=2, kind='even_poly', eta_scale=None, odd=False):
    """Smooth basis functions of eta, **excluding the constant**.

    Parameters
    ----------
    eta : (n_eta,) array
    n_terms : int
        Number of basis functions returned (0 is legal and yields an empty
        block -- the "no eta correction" null model).
    kind : {'even_poly', 'logcosh'}
        ``even_poly``  -- ``(eta/eta_s)^2, (eta/eta_s)^4, ...``
        ``logcosh``    -- ``ln cosh(eta/eta_s)``, then even powers for any
                          further terms.  The first term is exactly the
                          phenomenological ``cosh(eta)^alpha`` correction, so its
                          coefficient is directly comparable to a fitted alpha.
    eta_scale : float, optional
        Divisor applied to eta before evaluating (default: ``max|eta|``, which
        keeps every column O(1) and the normal equations well conditioned).
    odd : bool
        Append odd terms ``(eta/eta_s)^1, ^3, ...`` interleaved after the even
        ones.  Needed for forward/backward-asymmetric systems such as d+Au --
        a purely even basis cannot represent a tilted eta profile at all.

    Returns
    -------
    (n_eta, n_terms) ndarray, and the ``eta_scale`` used.
    """
    eta = np.asarray(eta, dtype=np.float64)
    if n_terms < 0:
        raise ValueError(f'n_terms must be >= 0, got {n_terms}')
    eta_scale = float(np.max(np.abs(eta))) if eta_scale is None else float(eta_scale)
    if eta_scale == 0:
        raise ValueError('eta_scale is zero — eta grid is a single point at 0')
    e = eta / eta_scale

    cols = []
    if kind == 'logcosh':
        cols.append(np.log(np.cosh(e)))
        evens = [e ** (2 * k) for k in range(2, 16)]
    elif kind == 'even_poly':
        evens = [e ** (2 * k) for k in range(1, 16)]
    else:
        raise ValueError(f"kind must be 'even_poly' or 'logcosh', got {kind!r}")

    odds = [e ** (2 * k + 1) for k in range(16)] if odd else []
    # Interleave so truncating at n_terms keeps the lowest orders of both parities.
    rest = []
    for i in range(16):
        if i < len(evens):
            rest.append(evens[i])
        if odd and i < len(odds):
            rest.append(odds[i])
    cols.extend(rest)

    if n_terms > len(cols):
        raise ValueError(f'requested {n_terms} eta terms, basis provides {len(cols)}')
    if n_terms == 0:
        return np.zeros((eta.size, 0)), eta_scale
    return np.stack(cols[:n_terms], axis=1), eta_scale


# ---------------------------------------------------------------------------
# projection
# ---------------------------------------------------------------------------
class EnvelopeFit:
    """Result of :func:`project_log_ref`.

    Attributes
    ----------
    a : (n_tau_terms,) ndarray
        tau coefficients, sign-flipped to the ``- sum_j a_j phi_j`` convention.
        ``a[1]`` is the effective Bjorken exponent; ``a[0]`` is minus the overall
        log scale and carries no physics.
    b : (n_eta_terms,) ndarray
        eta coefficients, ``+ sum_k b_k psi_k``.
    log_fit : (n_eta, n_tau) ndarray
        The fitted ``log M``, evaluated on the **whole** grid even where the fit
        was masked out, so it can be compared against any event.
    residual : (n_eta, n_tau) ndarray
        ``log_ref - log_fit``.  ``nan`` outside the mask.
    mask : (n_eta, n_tau) bool ndarray
        Which cells entered the least-squares.
    rms, max_abs, r2 : float
        Residual statistics over the masked cells only.
    tau0, eta_scale : float
        Basis normalisations, needed to evaluate the fit on another grid.
    """

    def __init__(self, a, b, log_fit, log_ref, tau0, eta_scale, mask):
        self.a, self.b = a, b
        self.log_fit, self.log_ref, self.mask = log_fit, log_ref, mask
        self.residual = np.where(mask, log_ref - log_fit, np.nan)
        sel = self.residual[mask]
        self.rms = float(np.sqrt(np.mean(sel ** 2))) if sel.size else float('nan')
        self.max_abs = float(np.max(np.abs(sel))) if sel.size else float('nan')
        var = float(np.var(log_ref[mask])) if sel.size else 0.0
        self.r2 = float(1.0 - np.var(sel) / var) if var > 0 else float('nan')
        self.tau0, self.eta_scale = float(tau0), float(eta_scale)

    def rms_against(self, other_log_fit):
        """Residual rms of **this table** against *another* fit's prediction,
        over this fit's mask.

        ``fit.rms`` is what this table costs under its own best coefficients;
        ``fit.rms_against(shared.log_fit)`` is what it costs under a shared set.
        The gap between them is what a learned per-event envelope could buy.
        """
        d = (self.log_ref - other_log_fit)[self.mask]
        return float(np.sqrt(np.mean(d ** 2)))

    def __repr__(self):
        return (f'EnvelopeFit(a={np.round(self.a, 4).tolist()}, '
                f'b={np.round(self.b, 4).tolist()}, '
                f'rms={self.rms:.4g}, max={self.max_abs:.4g}, r2={self.r2:.5f}, '
                f'cells={int(self.mask.sum())}/{self.mask.size})')


def design_matrix(tau, eta, n_tau_terms=3, n_eta_terms=2, *,
                  eta_kind='even_poly', eta_odd=False,
                  tau0=None, eta_scale=None):
    """Build the ``(n_eta*n_tau, n_tau_terms + n_eta_terms)`` design matrix.

    Rows are raveled in ``(eta, tau)`` order, matching the layout of the
    reference table produced by ``Normalizer._ref_per_event``.
    """
    phi, tau0 = tau_basis(tau, n_tau_terms, tau0)              # (nT, J)
    psi, eta_scale = eta_basis(eta, n_eta_terms, eta_kind, eta_scale, eta_odd)  # (nE, K)
    nE, nT = len(eta), len(tau)

    # phi varies along tau only, psi along eta only; broadcast both to (nE, nT).
    phi_block = np.broadcast_to(phi[None, :, :], (nE, nT, phi.shape[1]))
    psi_block = np.broadcast_to(psi[:, None, :], (nE, nT, psi.shape[1]))
    A = np.concatenate([phi_block, psi_block], axis=2).reshape(nE * nT, -1)
    return A, tau0, eta_scale


def project_log_ref(ref, tau, eta, n_tau_terms=3, n_eta_terms=2, *,
                    eta_kind='even_poly', eta_odd=False,
                    tau0=None, eta_scale=None, mask=None, eps=1e-30):
    """Least-squares project ``log(ref)`` onto the (phi, psi) basis.

    Parameters
    ----------
    ref : (n_eta, n_tau) ndarray
        A reference table -- the dataset-averaged one from
        ``Normalizer.fit_lazy``, or one event's own profile.
    tau, eta : 1-D arrays matching ``ref``'s axes, in physical units.
    mask : (n_eta, n_tau) bool ndarray, optional
        Cells to fit on.  **Pass one whenever the table has dead cells.**  The
        hydro events are zero-padded to a common tau length past their own
        freeze-out, and the reference tables floor those cells at ``eps``; a
        floored cell is ``log 1e-6 = -13.8``, which no smooth basis can follow
        and which would otherwise dominate the residual and drag every
        coefficient with it.  Default: every strictly positive cell.

    Returns
    -------
    EnvelopeFit
    """
    ref = np.asarray(ref, dtype=np.float64)
    if ref.shape != (len(eta), len(tau)):
        raise ValueError(f'ref shape {ref.shape} does not match '
                         f'(n_eta, n_tau) = ({len(eta)}, {len(tau)})')

    if mask is None:
        mask = ref > 0
    else:
        mask = np.asarray(mask, dtype=bool) & (ref > 0)
    if mask.shape != ref.shape:
        raise ValueError(f'mask shape {mask.shape} does not match ref {ref.shape}')
    n_coef = n_tau_terms + n_eta_terms
    if mask.sum() < n_coef:
        raise ValueError(f'only {int(mask.sum())} usable cells for {n_coef} '
                         f'coefficients — the table is almost entirely dead')

    log_ref = np.log(np.maximum(ref, eps))
    A, tau0, eta_scale = design_matrix(tau, eta, n_tau_terms, n_eta_terms,
                                       eta_kind=eta_kind, eta_odd=eta_odd,
                                       tau0=tau0, eta_scale=eta_scale)
    sel = mask.ravel()
    coef, *_ = np.linalg.lstsq(A[sel], log_ref.ravel()[sel], rcond=None)
    log_fit = (A @ coef).reshape(log_ref.shape)   # whole grid, incl. masked-out
    a = -coef[:n_tau_terms]          # the formula carries a minus on the tau block
    b = coef[n_tau_terms:]
    return EnvelopeFit(a, b, log_fit, log_ref, tau0, eta_scale, mask)
