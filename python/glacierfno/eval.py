"""Reusable evaluation/inference helpers shared by the eval notebooks and the
``workflow_torch`` CLI scripts.

This centralises the two pieces that were previously copy-pasted across
``eval_model/eval.py``, ``eval_model/eval_gcs_setup.py`` and
``eval_model_web/app.py``:

* :func:`run_inference`     — batched inference through the shared data pipeline
                              (:func:`iter_inference` yields it batch by batch)
                              (``FluidDataset`` + collate), bit-identical to the
                              training first-tau-repeat windowing + normalizer.
* :func:`compute_grid_coords` — physical (x, y, η, τ_out) coordinate arrays from
                              the test array shape + grid params.

plus a small torch checkpoint loader (:func:`load_torch_state_dict` /
:func:`load_torch_model`) that understands the several state-dict layouts the
training scripts emit.

The heavy metric machinery still lives in :mod:`model_eval` (``ModelEval``);
this module only covers the data → pred/true → coordinates path that feeds it.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# batched inference (DATA_PIPELINE_PLAN.md §7–§8 collate reuse)
# ---------------------------------------------------------------------------
def iter_inference(model, backend: str, device, data, normalizer, batch_size: int = 8,
                   windowing=None, *, indices=None, xyslice=None, etaslice=None,
                   tauslice=None):
    """Batched inference, one batch at a time: yields ``(pos, pred_b, true_b)``.

    The same computation as :func:`run_inference` (shared ``FluidDataset`` + collate,
    the training windowing and normalizer), without collecting the results: ``pos`` is
    the position of the batch's first event among the scored events, ``pred_b`` and
    ``true_b`` are ``(b, C, nx, ny, neta, full_T - 1)`` in physical units.  Memory is
    one batch, whatever the number of events, so callers that reduce each batch
    (``evaluate.py``: metrics, error summary, diagnostics, ``predictions.h5``) can score
    any number of events.

    ``data`` is any ``ArraySource`` (ndarray, ``EvolutionArray``, ...); ``indices`` picks
    events (rows) and ``xyslice``/``etaslice``/``tauslice`` trim each event as training
    did, read lazily per batch (see ``FluidDataset``).  The other arguments as for
    :func:`run_inference`.
    """
    from .data import FluidDataset, make_collate
    from torch.utils.data import DataLoader

    mode = (windowing or {}).get('mode', 'trajectory')
    if mode not in ('trajectory', 'autoregressive'):
        raise ValueError(
            f"run_inference supports windowing modes 'trajectory' and "
            f"'autoregressive'; got {mode!r}.  A windowed mode emits one short "
            f"window per batch and cannot be assembled into a trajectory — score "
            f"a window-trained model with 'autoregressive' (it is still a "
            f"one-step operator) plus a rollout.")
    ds = FluidDataset(data, indices=indices, xyslice=xyslice, etaslice=etaslice,
                      tauslice=tauslice)
    # Window length so the collate emits all post-IC steps: under `trajectory`
    # it builds x = repeat(IC, T-1), under `autoregressive` x = steps 0..T-2;
    # y = steps 1..T-1 either way.  Each event has full_T tau slices, so
    # T = full_T gives full_T-1 output steps (IC excluded).
    T = ds.shape_out[-1]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=make_collate(normalizer, T, backend,
                                                windowing={'mode': mode}))

    if backend == 'torch':
        import torch
    else:
        import mlx.core as mx

    pos = 0
    try:
        for b in loader:
            x, y = b['x'], b['y']                      # normalised: x=IC-repeat, y=truth
            if backend == 'torch':
                with torch.no_grad(), fp32_math():
                    out = model(x.to(device)).cpu().numpy()
                x = x.numpy(); y = y.numpy()
            else:
                o = model(mx.array(x)); mx.eval(o)
                out = np.array(o)                      # x, y already numpy

            # x0 = first slice of the input = the normalised initial condition under
            # BOTH modes (trajectory repeats it; autoregressive starts at it); concat
            # it back so normalizer.inverse sees the IC at tau-index 0 (its per-tau
            # params line up), then strip the IC.
            # The same reconstruction as glacierfno.inference.FnoPredictor; inverse
            # preserves the input dtype (float32 here) — see Normalizer._match_dtype.
            from .inference import physical_prediction
            x0 = x[..., :1]
            pred_b = physical_prediction(normalizer, x0, out)
            true_b = physical_prediction(normalizer, x0, y)
            yield pos, pred_b, true_b
            pos += pred_b.shape[0]
    finally:
        # MLX's caching allocator keeps the freed batched-forward activation slabs in
        # a reuse pool, which otherwise pins process RSS at the forward high-water
        # mark long after inference ends.  Return that pool to the OS.
        if backend != 'torch':
            mx.clear_cache()


def run_inference(model, backend: str, device, data_test, normalizer,
                  batch_size: int = 8, windowing=None):
    """Batched inference via the SHARED data pipeline (FluidDataset + collate).

    The collate builds the model input exactly as training does (first-tau
    repeat) and applies the SAME normalizer, so eval preprocessing is
    bit-identical to the train path — no hand-rolled repeat/normalize.  Batching
    the forward pass replaces the old one-event-at-a-time loop (the main
    GPU-utilisation win).  ``shuffle=False`` keeps pred/true aligned with event
    order; ``num_workers=0`` because ``data_test`` is typically already an
    in-memory ndarray (workers would only add fork/IPC overhead).

    Parameters
    ----------
    model      : torch.nn.Module | mlx model
        Tau-preserving model mapping (B, C, nx, ny, neta, T-1) -> same shape.
    backend    : {'torch', 'mlx'}
    device     : torch.device | None
        Target device for the torch path; ignored for MLX.
    data_test  : ArraySource | np.ndarray
        Test events ``(N, C, nx, ny, neta, full_T)``.  Any object the
        ``FluidDataset`` accepts (ndarray, EvolutionArray, DownsampledArrayView, …).
    normalizer : Normalizer | None
        Applied per batch by the collate; ``None`` (or a ``name == 'none'``
        normalizer) is a no-op and inference runs on raw data.
    batch_size : int
        Forward-pass batch size.
    windowing  : dict | None
        Windowing mode for the input, matching what the model was trained with.
        ``None`` (default) is ``trajectory`` — ``x`` is the initial condition
        repeated, which is the *only* correct input for a trajectory-trained
        model and the *wrong* one for an autoregressive model, which never saw a
        constant input.  ``{'mode': 'autoregressive'}`` feeds the true prefix
        instead: one-pass teacher forcing.  Either way ``y`` is tau steps
        ``1..T-1`` and the output is ``full_T - 1`` long, so the two are
        interchangeable from the caller's side.

        Only ``trajectory`` and ``autoregressive`` make sense here: a windowed
        mode emits one short window per batch, which cannot be assembled into a
        trajectory.  A model trained on windows is still a one-step operator, so
        score it with ``autoregressive`` (and with a rollout, see
        ``glacierfno/rollout.py``).

    Returns
    -------
    (model_out_phys, y_true_phys) : tuple[np.ndarray, np.ndarray]
        Physical-unit prediction and ground truth, each
        ``(N, C, nx, ny, neta, full_T - 1)`` (initial condition stripped).
    """
    N = len(data_test)
    model_out_phys = None
    y_true_phys    = None
    # Pre-allocate the two output arrays and write each batch slice in place: the
    # peak is the two outputs plus one batch (not a list of batches + a concatenated
    # copy).  For scoring many events without holding them all, use iter_inference.
    for pos, pred_b, true_b in iter_inference(model, backend, device, data_test, normalizer,
                                              batch_size=batch_size, windowing=windowing):
        if model_out_phys is None:                     # first batch fixes shape + dtype
            full_shape     = (N,) + pred_b.shape[1:]   # (N, C, nx, ny, neta, T-1)
            model_out_phys = np.empty(full_shape, dtype=pred_b.dtype)
            y_true_phys    = np.empty(full_shape, dtype=true_b.dtype)
        bs = pred_b.shape[0]
        model_out_phys[pos:pos + bs] = pred_b
        y_true_phys[pos:pos + bs]    = true_b

    if model_out_phys is None:                         # empty loader (N == 0)
        empty_shape    = (0,) + tuple(data_test.shape[1:-1]) + (data_test.shape[-1] - 1,)
        model_out_phys = np.empty(empty_shape, dtype=np.float32)
        y_true_phys    = np.empty(empty_shape, dtype=np.float32)
    return model_out_phys, y_true_phys


# ---------------------------------------------------------------------------
# grid coordinates
# ---------------------------------------------------------------------------
def compute_grid_coords(data_test, grid: dict) -> dict:
    """Physical coordinate arrays for an eval array + grid params.

    ``data_test`` is shaped ``(N, C, nx, ny, neta, full_T)`` and the returned
    ``tau_out_coords`` corresponds to the ``full_T - 1`` predicted steps (the
    initial condition at tau-index 0 is excluded).

    Returns a dict with ``eta_coords, tau_out_coords, x_coords, y_coords,
    xy_extent, dtau, tau_min, neta_eff, ntau_out``.
    """
    neta_eff = data_test.shape[4]
    ntau_out = data_test.shape[5] - 1

    x_min   = grid.get('x_min',   0.0);  dx   = grid.get('dx',   1.0)
    y_min   = grid.get('y_min',   0.0);  dy   = grid.get('dy',   1.0)
    eta_min = grid.get('eta_min', 0.0);  deta = grid.get('deta', 1.0)
    tau_min = grid.get('tau_min', 0.6);  dtau = grid.get('dtau', 0.1)

    x_coords       = x_min   + np.arange(data_test.shape[2]) * dx
    y_coords       = y_min   + np.arange(data_test.shape[3]) * dy
    eta_coords     = eta_min + np.arange(neta_eff) * deta
    tau_out_coords = tau_min + (np.arange(ntau_out) + 1) * dtau
    xy_extent      = [x_coords[0] - dx/2, x_coords[-1] + dx/2,
                      y_coords[0] - dy/2, y_coords[-1] + dy/2]

    return dict(
        eta_coords=eta_coords, tau_out_coords=tau_out_coords,
        x_coords=x_coords, y_coords=y_coords, xy_extent=xy_extent,
        dtau=dtau, tau_min=tau_min, neta_eff=neta_eff, ntau_out=ntau_out,
    )


# ---------------------------------------------------------------------------
# torch checkpoint loading
# ---------------------------------------------------------------------------
def load_torch_state_dict(raw):
    """Extract a plain ``{name: tensor}`` state dict from a loaded checkpoint.

    Handles the layouts the training scripts emit:
      * a full checkpoint dict with a ``'model_state_dict'`` key,
      * a bare state dict (all values are tensors),
      * a ``module.``-prefixed (DataParallel) dict — the prefix is stripped.
    """
    import torch
    if isinstance(raw, dict) and 'model_state_dict' in raw:
        return raw['model_state_dict']
    if isinstance(raw, dict) and all(isinstance(v, torch.Tensor) for v in raw.values()):
        return raw
    return {
        (k[7:] if k.startswith('module.') else k): v
        for k, v in raw.items() if isinstance(v, torch.Tensor)
    }


@contextmanager
def fp32_math():
    """PyTorch's convolutions and matrix products in full fp32 inside the block, whatever the
    process defaults; the previous settings come back after it.

    PyTorch enables TF32 for cuDNN convolutions by default (``torch.backends.cudnn.allow_tf32``).
    On the GB10 (cuDNN 9.19, cu130) cuDNN then runs the FNO's channel MLPs and skip convolutions
    in TF32: the prediction moves by about 4e-4 in e (rel. L2) and by up to 0.45 % in cells near
    the switching temperature, at any batch size, while the GH200 (cu126) and the CPU stay fp32.
    Off, every device agrees to below 1e-6 (MLX on a Mac too), at no measurable speed cost."""
    import torch
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    old = (cudnn.allow_tf32, matmul.allow_tf32)
    cudnn.allow_tf32 = matmul.allow_tf32 = False
    try:
        yield
    finally:
        cudnn.allow_tf32, matmul.allow_tf32 = old


def load_torch_model(model, ckpt_path, device, *, eval_mode: bool = True):
    """Load a torch checkpoint file into ``model`` in place and return it.

    ``ckpt_path`` may point at any of the layouts :func:`load_torch_state_dict`
    understands (``best_model_state_dict.pt``, ``last_model.pt``, …).
    """
    import torch
    raw = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(load_torch_state_dict(raw))
    if eval_mode:
        model.eval()
    return model


# ---------------------------------------------------------------------------
# causality: |v| < 1
# ---------------------------------------------------------------------------
def limit_speed(fields, v_max: float = 0.999):
    """Scale the velocity of every cell with |v| > ``v_max`` down to ``v_max``, keeping its
    direction, in place.  ``fields`` is ``(..., 4, nx, ny, neta, T)`` with channels
    (e, vx, vy, vz), physical units; e is untouched.  Returns ``fields``.

    The network output is not bounded: near the eta edges the true vz is close to
    tanh(eta_max) ~ 0.9999, and in vacuum the velocities are unconstrained, so predicted
    |v| > 1 is common there.  Anything that builds u^mu = gamma (1, v) (Cooper-Frye, the
    hadronization in X-SCAPE) needs |v| < 1.
    """
    v = fields[..., 1:4, :, :, :, :]
    speed = np.sqrt((v.astype(np.float64) ** 2).sum(axis=-5, keepdims=True))
    over = speed > v_max
    if over.any():
        scale = np.where(over, v_max / np.where(over, speed, 1.0), 1.0)
        v *= scale.astype(v.dtype)
    return fields


class SpeedCheck:
    """Counts of predicted |v| > 1, fed batch by batch: overall, in matter (true e above
    ``e_active``) and in vacuum (true e below ``e_vacuum``), and the largest |v| in
    matter.  ``result()`` is the ``causality`` block of ``metrics_eval.json``."""

    def __init__(self, e_active: float = 0.3, e_vacuum: float = 0.05):
        self.e_active, self.e_vacuum = float(e_active), float(e_vacuum)
        self.n = {'all': 0, 'active': 0, 'vacuum': 0}
        self.over = {'all': 0, 'active': 0, 'vacuum': 0}
        self.v_max_active = 0.0

    def add(self, pred, true):
        v = np.sqrt((pred[:, 1:4].astype(np.float64) ** 2).sum(axis=1))   # (b, nx, ny, neta, T)
        e = true[:, 0]
        over = v > 1.0
        for k, sel in (('all', None), ('active', e > self.e_active), ('vacuum', e < self.e_vacuum)):
            if sel is None:
                self.n[k] += over.size
                self.over[k] += int(over.sum())
            else:
                self.n[k] += int(sel.sum())
                self.over[k] += int((over & sel).sum())
        act = e > self.e_active
        if act.any():
            self.v_max_active = max(self.v_max_active, float(v[act].max()))

    def result(self):
        frac = {k: (self.over[k] / self.n[k] if self.n[k] else float('nan')) for k in self.n}
        return {'superluminal_frac_all': frac['all'],
                'superluminal_frac_active': frac['active'],
                'superluminal_frac_vacuum': frac['vacuum'],
                'v_max_active': self.v_max_active,
                'e_active': self.e_active, 'e_vacuum': self.e_vacuum}


def limit_speed_bjorken(fields, eta, w_max: float = 0.9, v_lab: float = 1.0 - 1e-6):
    """Rein in cells at or past the speed of light, in place, as glacier-contrib's PyFnoHydro3d
    does before freeze-out: each such cell is boosted by -eta_s along z (the local Bjorken
    frame), its speed there capped at ``w_max`` (direction kept) and boosted back; a cell whose
    boost is singular gets Bjorken flow.  Cells below ``v_lab`` are not touched.  ``fields``
    is ``(..., 4, nx, ny, neta, T)``, ``eta`` the cell-centre eta_s.  Returns the count changed."""
    v = fields[..., 1:4, :, :, :, :]
    speed = np.sqrt((v.astype(np.float64) ** 2).sum(axis=-5))
    over = speed > v_lab
    if not over.any():
        return 0
    eta_b = np.broadcast_to(np.asarray(eta, dtype=np.float64)[:, None], speed.shape)[over]
    th, ch = np.tanh(eta_b), np.cosh(eta_b)
    vx, vy, vz = (v[..., i, :, :, :, :][over].astype(np.float64) for i in range(3))
    den = 1.0 - vz * th
    bad = den <= 1e-12
    den = np.where(bad, 1.0, den)
    wx, wy, wz = vx / (ch * den), vy / (ch * den), (vz - th) / den
    w = np.sqrt(wx ** 2 + wy ** 2 + wz ** 2)
    f = np.where(bad, 0.0, np.where(w > w_max, w_max / np.where(w > 0, w, 1.0), 1.0))
    wx, wy, wz = wx * f, wy * f, wz * f
    back = 1.0 + wz * th
    for i, c in enumerate((wx / (ch * back), wy / (ch * back), (wz + th) / back)):
        v[..., i, :, :, :, :][over] = c.astype(v.dtype)
    return int(over.sum())


#: the fields FireballMRE scores, in order
MRE_FIELDS = ('e', 'T', 'P', 'ux', 'uy', 'tau_ueta')


class EosTable:
    """MUSIC's hotQCD table (e, P, s, T), linear interpolation: T(e) and P(e) for
    :class:`FireballMRE`.  ``EosTable.for_eos('91')`` finds the table as pyglacier does."""

    def __init__(self, table_path):
        t = np.fromfile(str(table_path), dtype='<f8').reshape(-1, 4)
        t = t[np.argsort(t[:, 0])]
        self.path = str(table_path)
        self.e, self._P, self._T = t[:, 0].copy(), t[:, 1].copy(), t[:, 3].copy()

    @classmethod
    def for_eos(cls, eos='91'):
        from pyglacier.pair_file import find_eos_table
        return cls(find_eos_table({'eos': str(eos)}, None))

    def T(self, e):
        return np.interp(e, self.e, self._T)

    def P(self, e):
        return np.interp(e, self.e, self._P)


class FireballMRE:
    """The fireball-weighted mean relative error, fed batch by batch:

        MRE_k = mean over frames t of  sum_{A_t} |pred - true| / sum_{A_t} |true|,
        A_t = the cells with true e > e_cut at frame t,

    per event, then averaged over events (frames with an empty A_t do not count).  The fields
    are e, T and P (``eos``: an :class:`EosTable`; without one T and P are skipped) and the
    four-velocity in Milne coordinates, u^x = g vx, u^y = g vy, tau u^eta = g (vz cosh eta_s -
    sinh eta_s).  This is the metric of S. Lee et al.'s 3+1D neural-operator surrogate (TC-QGP,
    with e_cut = 1e-3 GeV/fm^3), so our models can be compared with theirs; it weights the
    dilute edge, which nRMSE (true e > 0.3) leaves out.

    Each ``e_cut`` gives the whole-fireball value and one per |eta_s| window.  Predicted speeds
    at or past c are reined in first, as PyFnoHydro3d does (:func:`limit_speed_bjorken`), and
    counted (``superluminal_frac`` of the cells above the smallest cut)."""

    def __init__(self, eta, eos=None, e_cuts=(1e-3, 0.05, 0.3),
                 eta_windows=((0.0, 1.0), (1.0, 3.0), (3.0, 99.0))):
        self.eta = np.asarray(eta, dtype=np.float64)
        self.eos = eos
        self.e_cuts = tuple(float(c) for c in e_cuts)
        self.windows = tuple((float(a), float(b)) for a, b in eta_windows)
        self.fields = MRE_FIELDS if eos is not None else ('e', 'ux', 'uy', 'tau_ueta')
        aeta = np.abs(self.eta)
        self._wmask = [(aeta >= a) & (aeta < b) for a, b in self.windows]
        # per event: {(cut, field, window or None): MRE}
        self.events = []
        self.n_super = self.n_region = 0

    def _derived(self, f):
        e = np.asarray(f[:, 0], dtype=np.float64)
        vx, vy, vz = (np.asarray(f[:, i], dtype=np.float64) for i in (1, 2, 3))
        g = 1.0 / np.sqrt(1.0 - np.minimum(vx * vx + vy * vy + vz * vz, 1.0 - 1e-12))
        ch = np.cosh(self.eta)[:, None]
        sh = np.sinh(self.eta)[:, None]
        out = {'e': e, 'ux': g * vx, 'uy': g * vy, 'tau_ueta': g * (vz * ch - sh)}
        if self.eos is not None:
            ep = np.clip(e, 0.0, None)
            out['T'] = self.eos.T(ep)
            out['P'] = self.eos.P(ep)
        return out

    def add(self, pred, true):
        """``pred``, ``true``: ``(b, 4, nx, ny, neta, T)`` physical, the scored frames."""
        pred = np.array(pred, dtype=np.float32, copy=True)
        sp = np.sqrt((pred[:, 1:4].astype(np.float64) ** 2).sum(axis=1))
        base = np.asarray(true[:, 0]) > min(self.e_cuts)
        self.n_super += int((sp[base] > 1.0 - 1e-6).sum())
        self.n_region += int(base.sum())
        limit_speed_bjorken(pred, self.eta)
        fp, ft = self._derived(pred), self._derived(true)
        for b in range(pred.shape[0]):
            ev = {}
            for cut in self.e_cuts:
                reg = np.asarray(true[b, 0]) > cut                       # (nx, ny, neta, T)
                for k in self.fields:
                    d = np.where(reg, np.abs(fp[k][b] - ft[k][b]), 0.0).sum(axis=(0, 1))
                    a = np.where(reg, np.abs(ft[k][b]), 0.0).sum(axis=(0, 1))   # (neta, T)
                    for wi, wm in [(None, None)] + list(enumerate(self._wmask)):
                        dd = d.sum(axis=0) if wm is None else d[wm].sum(axis=0)    # (T,)
                        aa = a.sum(axis=0) if wm is None else a[wm].sum(axis=0)
                        ok = aa > 0
                        ev[(cut, k, wi)] = float((dd[ok] / aa[ok]).mean()) if ok.any() else np.nan
            self.events.append(ev)

    def result(self):
        """``{cut: {field: MRE, field|eta a-b: MRE, ...}, 'superluminal_frac': ...}``."""
        out = {'e_cuts': list(self.e_cuts), 'n_events': len(self.events),
               'eta_windows': [list(w) for w in self.windows],
               'superluminal_frac': self.n_super / self.n_region if self.n_region else np.nan,
               'eos_table': getattr(self.eos, 'path', None)}
        for cut in self.e_cuts:
            blk = {}
            for k in self.fields:
                for wi in [None] + list(range(len(self.windows))):
                    vals = [ev[(cut, k, wi)] for ev in self.events]
                    name = k if wi is None else f'{k}|eta {self.windows[wi][0]:g}-{self.windows[wi][1]:g}'
                    blk[name] = float(np.nanmean(vals)) if vals else np.nan
            ideal = [blk[k] for k in self.fields]
            blk['MRE_ideal'] = float(np.mean(ideal))
            out[f'{cut:g}'] = blk
        return out


def fill_vacuum(fields, eta, e_min: float = 0.05):
    """Bjorken flow where the PREDICTED energy density is below ``e_min``: vx = vy = 0,
    vz = tanh(eta_s), in place.  ``fields`` is ``(..., 4, nx, ny, neta, T)`` with channels
    (e, vx, vy, vz); ``eta`` the eta_s of its eta axis.  Returns ``fields``.

    A model trained with ``vacuum_velocity_mask`` has unconstrained velocities there (the
    loss never saw them): they are as large as the true values, and often superluminal.
    The prediction's own e decides, as it would at inference; e is untouched.
    """
    e = fields[..., 0, :, :, :, :]
    vac = e < e_min                                              # (..., nx, ny, neta, T)
    if vac.any():
        tanh_eta = np.tanh(np.asarray(eta, dtype=np.float64))[:, None].astype(fields.dtype)
        fields[..., 1, :, :, :, :][vac] = 0
        fields[..., 2, :, :, :, :][vac] = 0
        vz = fields[..., 3, :, :, :, :]
        vz[vac] = np.broadcast_to(tanh_eta, vz.shape)[vac]
    return fields
