"""
norm_utils.py

Thin wrapper around NormFn3d that manages the full normalisation lifecycle
for a training run:

    fit_transform(train_data)   — forward pass; computes ref from training data
    transform(data)             — forward pass with the training ref (val/test)
    inverse(data)               — undo normalisation (physical units)
    save(path)                  — persist params + ref to .npz alongside the model
    Normalizer.load(path)       — restore a saved normalizer at inference time

Usage in a training script
--------------------------
    grid_params = {k: arr_data[0][k] for k in ('tau_min', 'dtau', 'eta_min', 'deta')}
    normalizer  = build_normalizer(cfg.get('normalization'), grid_params)

    data_train  = normalizer.fit_transform(data_train)
    data_verify = normalizer.transform(data_verify)
    normalizer.save(f'{model_dir}/normalizer.npz')

    # after inference:
    pred_physical = normalizer.inverse(model_output)

Supported names (set via YAML key  normalization: {name: ...})
--------------------------------------------------------------
    none                — identity; no-op in all directions
    etau75_3d           — ed^0.75 * tau  (tau scaling only)
    etau75_eta_3d       — (ed^0.75 * tau) / ref[ieta, itau]  (data-driven)
    etau75_eta_shape_3d — (ed^0.75 * tau) / shape_ref        (shape-only eta)
    cosh_etau75_3d      — (ed * cosh(eta)^alpha)^0.75 * tau  (analytic eta)

Velocity target (YAML key  normalization: {vz_target: ...})
------------------------------------------------------------
    raw             — vz (feature 3) as stored: the Cartesian lab velocity (default)
    minus_tanh_eta  — vz - tanh(eta_s): the deviation from Bjorken flow.  Cartesian
                      vz runs from -1 to +1 across the eta grid, so the periodic
                      eta axis of the spectral layers sees a jump of 2 where the
                      edges meet; the difference has none (truncation error about
                      100x smaller on the AuAu test grid).  Applied after the
                      energy normalisation, independent of ``name``; the inverse
                      adds tanh(eta_s) back and clips |vz| <= 1.  Needs the eta
                      grid (eta_min, deta) in grid_params.
    four_velocity   — all three velocity channels become the four-velocity in Milne
                      coordinates: (u^x, u^y, tau u^eta) = gamma (vx, vy,
                      vz cosh(eta_s) - sinh(eta_s)).  Bjorken flow is (0, 0, 0), as
                      with minus_tanh_eta, and the inverse
                      u^tau = sqrt(1 + u^2), v = (u^x, u^y, u^z) / u^t with
                      u^t = u^tau cosh(eta_s) + tau u^eta sinh(eta_s),
                      u^z = u^tau sinh(eta_s) + tau u^eta cosh(eta_s)
                      gives |v| < 1 for any network output.  Vacuum cells (e <= 0;
                      GLACIER's files store them at rest in the lab, where
                      tau u^eta = -sinh(eta_s) would reach about 60 at the eta edges)
                      get the target (0, 0, 0), Bjorken flow; each component is
                      clipped to |u| <= FOUR_VELOCITY_MAX.  The dilute edge still
                      carries large u (u^x up to about 15 at e < 1e-3): train with
                      the vacuum velocity mask.

Per-event energy scale (YAML key  normalization: {event_scale: ...})
--------------------------------------------------------------------
    None (default)  — none: the energy channel as the normalization above leaves it.
    input_mean      — after the steps above, each event's scale s is the mean of its energy
                      channel over the input frame (tau index 0, all x, y, eta cells); the
                      energy channel is divided by s / s_ref and log(s / s_ref) is appended
                      as a fifth channel, constant over the event.  s_ref is the geometric
                      mean of s over the training events (fitted once, from their tau_0
                      frames, and saved): an event at the training set's typical scale keeps
                      the values it has without the option, and its fifth channel is 0.  A single-
                      centrality model ties its output energy to the training set's
                      (0-10 % applied to 30-40 %: +18 % in dN_ch; FNO note, 2026-12-19);
                      the scaled energy channel does not depend on that scale.  The
                      model input has 5 channels (``extra_input_channels``), the target 4;
                      the inverse takes s / s_ref back from the fifth channel.  Trajectory
                      training only.
    event_scale_channel: everywhere (default) puts log(s / s_ref) into every cell; matter
                      only into the cells with e > event_scale_e_min (GeV/fm^3, default 0.05)
                      in the input frame, 0 elsewhere, so vacuum enters the network as in a
                      run without the option.  The inverse and the vacuum mask take one scale
                      per event from the channel's nonzero cells.

YAML example
------------
    normalization:
      name: none          # default; change to one of the names above
      alpha: 1.0          # only used by cosh_etau75_3d
      vz_target: raw      # raw | minus_tanh_eta | four_velocity
      event_scale: null   # null | input_mean
      event_scale_channel: everywhere   # everywhere | matter (with event_scale)
      event_scale_e_min: 0.05           # GeV/fm^3, the matter threshold at tau_0
"""

import numpy as np
from .NormFn3d import NormFn3d

_VALID = frozenset({
    'none',
    'etau75_3d',
    'etau75_eta_3d',
    'etau75_eta_shape_3d',
    'cosh_etau75_3d',
})

#: vz target variants (YAML ``normalization.vz_target``)
VZ_TARGETS = ('raw', 'minus_tanh_eta', 'four_velocity')

#: four_velocity: each target component is clipped to this magnitude (matter, e > 0.05
#: GeV/fm^3, stays below about 3; the dilute edge reaches about 15)
FOUR_VELOCITY_MAX = 10.0

#: feature indices of the velocities (vx, vy, vz)
V_SLICE = slice(1, 4)

#: feature index of vz in the 4-channel layout (energy_density, vx, vy, vz)
VZ_INDEX = 3

#: per-event energy scales (YAML ``normalization.event_scale``); None = off
EVENT_SCALES = ('input_mean',)

#: the fields of an event (e, vx, vy, vz); the event scale adds a fifth, model-input only
N_FIELDS = 4

#: floor on an event's scale s (normalized energy units), so log(s) stays finite
EVENT_SCALE_FLOOR = 1e-12

#: where the log-scale channel is set (YAML ``normalization.event_scale_channel``)
EVENT_SCALE_CHANNELS = ('everywhere', 'matter')


def parse_event_scale(norm_cfg):
    """``normalization.event_scale`` as None or one of EVENT_SCALES."""
    v = (norm_cfg or {}).get('event_scale')
    if v in (None, False, 'none', 'None', 'null'):
        return None
    v = str(v)
    if v not in EVENT_SCALES:
        raise ValueError(f'Unknown event_scale {v!r}. Choose from {EVENT_SCALES} or null')
    return v


def parse_event_scale_channel(norm_cfg):
    """``normalization.event_scale_channel`` (default everywhere) and ``event_scale_e_min``
    (GeV/fm^3, default 0.05)."""
    cfg = norm_cfg or {}
    mode = str(cfg.get('event_scale_channel') or 'everywhere')
    if mode not in EVENT_SCALE_CHANNELS:
        raise ValueError(f'Unknown event_scale_channel {mode!r}. Choose from {EVENT_SCALE_CHANNELS}')
    e_min = float(cfg.get('event_scale_e_min', 0.05))
    if not e_min > 0:
        raise ValueError(f'event_scale_e_min must be > 0; got {e_min}')
    return mode, e_min


def event_log_scale_from_channel(ch, xp=np):
    """Each event's log(s / s_ref) from the log-scale channel ``ch`` ``(B, ...)``: the mean
    over its nonzero cells (all of them hold the same value; none: the event is at s_ref).
    ``xp`` is numpy or torch."""
    flat = ch.reshape(ch.shape[0], -1)
    nz = (flat != 0)
    if xp is np:
        return flat.sum(axis=1) / np.maximum(nz.sum(axis=1), 1)
    return flat.sum(dim=1) / nz.sum(dim=1).clamp(min=1)


def extra_input_channels(norm_cfg) -> int:
    """Model input channels beyond the 4 fields that a normalization config adds: 1 with
    ``event_scale`` (log s), else 0."""
    return 1 if parse_event_scale(norm_cfg) else 0


def normalizer_is_active(normalizer) -> bool:
    """True when *normalizer* changes the data: not ``None``, and not the identity
    (``name == 'none'`` with the raw vz target)."""
    if normalizer is None:
        return False
    return (getattr(normalizer, 'name', 'none') != 'none'
            or getattr(normalizer, 'vz_target', 'raw') != 'raw'
            or bool(getattr(normalizer, 'event_scale', None)))


def accumulate_chunked(arr, n_events, xyslice, etaslice, tauslice,
                       accumulate, chunk_size: int = 64):
    """Chunked mean of a per-event contribution over ``arr``'s first *n_events*.

    Reads *chunk_size* events at a time via ``arr[start:stop]`` and applies the
    spatial slices, so peak RAM is one chunk rather than the whole split — the
    same loop ``Normalizer.fit_lazy`` needs and the one the offline eta-profile
    pre-check reuses with a different *accumulate*.

    Parameters
    ----------
    arr : lazy array-like
        Indexable as ``arr[start:stop]`` returning
        ``(n, n_features, nx, ny, neta, ntau)``.
    n_events : int
        Number of leading events to read (e.g. the train split size).
    accumulate : callable
        ``chunk -> ndarray``.  Must return a **sum** over the chunk's events, not
        a mean — this function divides by the total event count once at the end.
        ``Normalizer._ref_accumulate`` is the reference implementation.
    """
    if n_events <= 0:
        raise ValueError(f'n_events must be positive, got {n_events}')
    acc, total = None, 0
    if hasattr(arr, 'read'):
        # an EvolutionArray: one event's energy channel at a time, the slices read as
        # one hyperslab -- the accumulators use channel 0 only (``chunk[:, 0]``)
        for e in range(n_events):
            chunk = arr.read(e, channels=0, xy=xyslice, eta=etaslice, tau=tauslice,
                             live_only=True)[None]
            contrib = accumulate(chunk)
            acc = contrib if acc is None else acc + contrib
        return acc / n_events
    for start in range(0, n_events, chunk_size):
        stop  = min(start + chunk_size, n_events)
        chunk = arr[start:stop][:, :, xyslice, xyslice, etaslice, tauslice]
        contrib = accumulate(chunk)
        acc = contrib if acc is None else acc + contrib
        total += stop - start
    return acc / total


class Normalizer:
    """Stateful normalizer; holds grid params and (optionally) a data-driven ref."""

    def __init__(self, name: str, grid_params: dict, norm_cfg: dict):
        if name not in _VALID:
            raise ValueError(f"Unknown normalisation {name!r}. Choose from {sorted(_VALID)}")
        self.name    = name
        self.tau_min = float(grid_params['tau_min'])
        self.dtau    = float(grid_params['dtau'])
        self.eta_min = float(grid_params['eta_min']) if 'eta_min' in grid_params else None
        self.deta    = float(grid_params['deta'])    if 'deta'    in grid_params else None
        self.alpha   = float(norm_cfg.get('alpha', 1.0))
        self.vz_target = str(norm_cfg.get('vz_target', 'raw') or 'raw')
        if self.vz_target not in VZ_TARGETS:
            raise ValueError(f'Unknown vz_target {self.vz_target!r}. Choose from {VZ_TARGETS}')
        if self.vz_target != 'raw' and (self.eta_min is None or self.deta is None):
            raise ValueError(f'vz_target {self.vz_target!r} needs eta_min and deta in grid_params')
        self.event_scale = parse_event_scale(norm_cfg)
        self.event_scale_channel, self.event_scale_e_min = parse_event_scale_channel(norm_cfg)
        self.event_scale_log_ref = None   # log s_ref: fit_event_scale / fit_transform
        self._matter_thr = {}             # (neta, dtype) -> e_min at tau_0, normalized
        self.ref     = None  # populated by fit_transform for data-driven norms

    @property
    def extra_input_channels(self) -> int:
        """Channels the normalized data carries beyond the 4 fields (model input only)."""
        return 1 if self.event_scale else 0

    # ------------------------------------------------------------------
    # per-event energy scale (applied last, undone first)
    # ------------------------------------------------------------------

    @staticmethod
    def _event_log_scale(data: np.ndarray) -> np.ndarray:
        """``(B,)`` float64: log of each event's mean normalized energy over tau index 0."""
        s = data[:, 0, ..., 0].reshape(data.shape[0], -1).mean(axis=1, dtype=np.float64)
        return np.log(np.maximum(s, EVENT_SCALE_FLOOR))

    def fit_event_scale(self, arr, n_train: int, xyslice=None, etaslice=None, tauslice=None,
                        chunk_size: int = 64) -> float:
        """Set ``event_scale_log_ref`` = the mean of log s over the first *n_train* events of
        a lazy array, reading their first tau frame only (after the slices).  Returns it."""
        sl = lambda v: v if v is not None else slice(None)                    # noqa: E731
        t0 = (tauslice.start or 0) if isinstance(tauslice, slice) else 0
        first = slice(t0, t0 + 1)

        def acc(chunk):
            chunk = np.asarray(chunk, dtype=np.float32)
            full = np.zeros((chunk.shape[0], N_FIELDS) + chunk.shape[2:], np.float32)
            full[:, 0] = chunk[:, 0]                     # velocities 0: only e enters s
            out = self.transform(full, inplace=True, apply_event_scale=False)
            return np.array(self._event_log_scale(out).sum())
        self.event_scale_log_ref = float(accumulate_chunked(
            arr, n_train, sl(xyslice), sl(etaslice), first, acc, chunk_size=chunk_size))
        return self.event_scale_log_ref

    def _event_scale_forward(self, data: np.ndarray) -> np.ndarray:
        """``(B, 4, ...)`` -> ``(B, 5, ...)``: channel 0 divided by s / s_ref, each event's
        scale relative to the training set's, and log(s / s_ref) appended.  A new array in
        the data's dtype."""
        if data.shape[1] != N_FIELDS:
            raise ValueError(f'event_scale: expected {N_FIELDS} fields, got {data.shape[1]}')
        if self.event_scale_log_ref is None:
            raise RuntimeError('event_scale: s_ref is not fitted (fit_event_scale or '
                               'fit_transform on the training data, or load a saved normalizer)')
        rel = self._event_log_scale(data) - self.event_scale_log_ref        # log(s / s_ref)
        shape = (data.shape[0],) + (1,) * (data.ndim - 2)
        out = np.empty(data.shape[:1] + (N_FIELDS + 1,) + data.shape[2:], dtype=data.dtype)
        out[:, :N_FIELDS] = data
        if self.event_scale_channel == 'matter':
            # the matter cells of the input frame (before the per-event division)
            matter = data[:, 0, ..., :1] > self._matter_threshold(data.shape[-2], data.dtype)
            out[:, N_FIELDS] = np.where(matter, rel.reshape(shape).astype(data.dtype), 0)
        else:
            out[:, N_FIELDS] = rel.reshape(shape).astype(data.dtype)
        out[:, 0] /= np.exp(rel).reshape(shape).astype(data.dtype)
        return out

    def _matter_threshold(self, n_eta, dtype):
        """``(n_eta, 1)``: event_scale_e_min in the normalized units of tau index 0."""
        key = (int(n_eta), np.dtype(dtype).str)
        if key not in self._matter_thr:
            arr = np.zeros((1, N_FIELDS, 1, 1, int(n_eta), 1), dtype=dtype)
            arr[:, 0] = self.event_scale_e_min
            arr = self.transform(arr, apply_event_scale=False)
            self._matter_thr[key] = np.ascontiguousarray(arr[0, 0, 0, 0, :, :1])
        return self._matter_thr[key]

    @staticmethod
    def _event_scale_inverse(data: np.ndarray) -> np.ndarray:
        """``(B, 5, ...)`` -> ``(B, 4, ...)``: channel 0 times s / s_ref, the event's value
        of channel 4 (its nonzero cells: everywhere, or the matter cells)."""
        if data.shape[1] != N_FIELDS + 1:
            raise ValueError(f'event_scale: the inverse needs the log-scale channel '
                             f'({N_FIELDS + 1} channels), got {data.shape[1]}')
        out = np.array(data[:, :N_FIELDS], copy=True)
        rel = event_log_scale_from_channel(np.asarray(data[:, N_FIELDS], dtype=np.float64))
        out[:, 0] *= np.exp(rel).reshape((data.shape[0],) + (1,) * (data.ndim - 2)).astype(out.dtype)
        return out

    # ------------------------------------------------------------------
    # vz target (applied after / undone before the energy normalisation)
    # ------------------------------------------------------------------

    def _tanh_eta(self, data: np.ndarray) -> np.ndarray:
        """tanh(eta_s) per eta cell, shaped to broadcast over ``(..., neta, ntau)``."""
        n_eta = data.shape[-2]
        eta = self.eta_min + self.deta * np.arange(n_eta, dtype=np.float64)
        return np.tanh(eta).astype(data.dtype if np.issubdtype(data.dtype, np.floating)
                                   else np.float64)[:, None]

    def _eta_profiles(self, data: np.ndarray):
        """(cosh, sinh) of eta_s per eta cell, float64, broadcasting over
        ``(..., neta, ntau)``."""
        n_eta = data.shape[-2]
        eta = self.eta_min + self.deta * np.arange(n_eta, dtype=np.float64)
        return np.cosh(eta)[:, None], np.sinh(eta)[:, None]

    def _four_velocity_forward(self, data: np.ndarray) -> np.ndarray:
        """In place on *data*: (vx, vy, vz) -> (u^x, u^y, tau u^eta); vacuum -> 0."""
        self._vz_view(data)                      # the layout check
        v = data[..., V_SLICE, :, :, :, :]
        vx, vy, vz = (np.asarray(v[..., i, :, :, :, :], dtype=np.float64) for i in range(3))
        ch, sh = self._eta_profiles(data)
        v2 = np.minimum(vx * vx + vy * vy + vz * vz, 1.0 - 1e-12)
        g = 1.0 / np.sqrt(1.0 - v2)
        vac = np.asarray(data[..., 0, :, :, :, :]) <= 0
        for i, u in enumerate((g * vx, g * vy, g * (vz * ch - sh))):
            u = np.clip(u, -FOUR_VELOCITY_MAX, FOUR_VELOCITY_MAX)
            u[vac] = 0.0
            v[..., i, :, :, :, :] = u
        return data

    def _four_velocity_inverse(self, data: np.ndarray) -> np.ndarray:
        """In place on *data*: (u^x, u^y, tau u^eta) -> (vx, vy, vz), |v| < 1."""
        self._vz_view(data)
        v = data[..., V_SLICE, :, :, :, :]
        ux, uy, ue = (np.asarray(v[..., i, :, :, :, :], dtype=np.float64) for i in range(3))
        ch, sh = self._eta_profiles(data)
        utau = np.sqrt(1.0 + ux * ux + uy * uy + ue * ue)
        ut = utau * ch + ue * sh
        uz = utau * sh + ue * ch
        v[..., 0, :, :, :, :] = ux / ut
        v[..., 1, :, :, :, :] = uy / ut
        v[..., 2, :, :, :, :] = uz / ut
        return data

    def _vz_view(self, data: np.ndarray) -> np.ndarray:
        if data.ndim < 5 or data.shape[-5] <= VZ_INDEX:
            raise ValueError(
                f'vz_target {self.vz_target!r} needs the feature axis at -5 with vz at '
                f'index {VZ_INDEX}; got an array of shape {data.shape}')
        return data[..., VZ_INDEX, :, :, :, :]

    def _vz_forward(self, data: np.ndarray) -> np.ndarray:
        """In place on *data* (the caller owns it): vz -> vz - tanh(eta_s)."""
        if self.vz_target == 'minus_tanh_eta':
            self._vz_view(data)[...] -= self._tanh_eta(data)
        elif self.vz_target == 'four_velocity':
            self._four_velocity_forward(data)
        return data

    def _vz_inverse(self, data: np.ndarray) -> np.ndarray:
        """In place on *data*: dvz -> clip(dvz + tanh(eta_s), -1, 1)."""
        if self.vz_target == 'minus_tanh_eta':
            vz = self._vz_view(data)
            vz += self._tanh_eta(data)
            np.clip(vz, -1.0, 1.0, out=vz)
        elif self.vz_target == 'four_velocity':
            self._four_velocity_inverse(data)
        return data

    # ------------------------------------------------------------------
    # forward passes
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # data-driven reference: one accumulate/finalize pair, three call sites
    # ------------------------------------------------------------------
    # Previously the per-(eta, tau) reference math was written out twice — inline
    # in fit_lazy and again via NormFn3d.compute_ref_* in fit_transform — so a new
    # data-driven normalizer had to be added in both places, and the offline
    # eta-profile pre-check had nowhere to hook in.  These three helpers are the
    # extension point the module's own FUTURE REFACTOR note specified; the math is
    # unchanged, and ``ref`` is bit-identical to what NormFn3d.compute_ref_*
    # produces on the same events.

    #: names whose ``ref`` is fitted from data rather than derived analytically
    _REF_FITTED = ('etau75_eta_3d', 'etau75_eta_shape_3d')

    def _ref_needs_fit(self) -> bool:
        """True when ``self.ref`` has to be accumulated from training events."""
        return self.name in self._REF_FITTED

    def _ref_per_event(self, chunk: np.ndarray) -> np.ndarray:
        """The per-event ``(n, neta, ntau)`` profile the reference averages.

        ``max_{x,y}(ed^0.75 * tau)`` for each event separately.  Split out from
        ``_ref_accumulate`` because the offline eta-profile pre-check needs the
        events *before* they are averaged away — event-to-event spread in this
        profile is exactly what a learned per-event envelope would buy over the
        dataset-averaged table.

        Parameters
        ----------
        chunk : (n_events, n_features, nx, ny, neta, ntau)
        """
        nT  = chunk.shape[-1]
        tau = (np.arange(nT) * self.dtau + self.tau_min).reshape(1, 1, 1, 1, nT)
        ed_scaled = chunk[:, 0] ** 0.75 * tau       # (n, nx, ny, neta, ntau)
        return ed_scaled.max(axis=(1, 2))           # (n, neta, ntau)

    def _ref_accumulate(self, chunk: np.ndarray) -> np.ndarray:
        """Per-chunk contribution to the raw reference: a ``(neta, ntau)`` **sum**
        over the chunk's events of the spatial maximum of ``ed^0.75 * tau``.

        Summing (not averaging) is what makes the chunked and whole-array paths
        agree exactly — the caller divides by the total event count once.
        """
        return self._ref_per_event(chunk).sum(axis=0)

    def _ref_finalize(self, raw_ref: np.ndarray, eps: float = 1e-6) -> None:
        """Turn the accumulated mean into ``self.ref`` — one dispatch for all
        data-driven variants."""
        raw_ref = np.maximum(raw_ref, eps)
        if self.name == 'etau75_eta_3d':
            self.ref = raw_ref
        elif self.name == 'etau75_eta_shape_3d':
            ref_peak = raw_ref.max(axis=0, keepdims=True)           # (1, ntau)
            self.ref = np.maximum(raw_ref / np.maximum(ref_peak, eps), eps)
        else:
            raise AssertionError(f'_ref_finalize called for {self.name!r}')

    def fit_lazy(self, arr, n_train: int,
                 xyslice, etaslice, tauslice,
                 chunk_size: int = 64,
                 eps: float = 1e-6) -> None:
        """Compute self.ref from a lazy array in chunks without materialising all events.

        Reads `chunk_size` events at a time via arr[start:stop], applies the
        spatial slices, and accumulates the per-(eta, tau) running mean of the
        spatial maximum of ed^0.75*tau.  Peak RAM is bounded to one chunk rather
        than the full training split.

        Only sets self.ref — does not return a normalised array.
        No-op for analytic normalizers that carry no ref.
        """
        if not self._ref_needs_fit():
            return
        self._ref_finalize(
            accumulate_chunked(arr, n_train, xyslice, etaslice, tauslice,
                               self._ref_accumulate, chunk_size=chunk_size),
            eps=eps)

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Normalise *training* data.  Computes and stores ref for data-driven norms."""
        if self.vz_target != 'raw':
            out = self._fit_transform_energy(data)
            if out is data:
                out = data.copy()
            out = self._vz_forward(out)
        else:
            out = self._fit_transform_energy(data)
        if not self.event_scale:
            return out
        self.event_scale_log_ref = float(self._event_log_scale(out).mean())
        return self._event_scale_forward(out)

    def _fit_transform_energy(self, data: np.ndarray) -> np.ndarray:
        if self.name == 'none':
            return data
        if self.name == 'etau75_3d':
            return NormFn3d.etau75_3d(data, self.tau_min, self.dtau)
        if self.name == 'etau75_eta_3d':
            self._ref_finalize(self._ref_accumulate(data) / len(data))
            out, _   = NormFn3d.etau75_eta_3d(data, self.tau_min, self.dtau, ref=self.ref)
            return out
        if self.name == 'etau75_eta_shape_3d':
            self._ref_finalize(self._ref_accumulate(data) / len(data))
            out, _   = NormFn3d.etau75_eta_shape_3d(data, self.tau_min, self.dtau, shape_ref=self.ref)
            return out
        if self.name == 'cosh_etau75_3d':
            self._require_eta_params(data)
            return NormFn3d.cosh_etau75_3d(
                data, self.tau_min, self.dtau, self.eta_min, self.deta, self.alpha)
        raise AssertionError('unreachable')

    @staticmethod
    def _match_dtype(out: np.ndarray, data: np.ndarray) -> np.ndarray:
        """Downcast a result back to *data*'s dtype.

        NormFn3d builds its tau grid in float64, so every transform/inverse
        promotes a float32 input to float64 — silently doubling the memory of
        every normalised/physical array.  The normalisation math still runs in
        float64 internally (precision preserved); we only store the result at the
        caller's input precision.  No-op when the input isn't a lower-precision
        float (e.g. float64 in → float64 out is untouched).
        """
        if (np.issubdtype(data.dtype, np.floating)
                and out.dtype.itemsize > data.dtype.itemsize):
            return out.astype(data.dtype, copy=False)
        return out

    def transform(self, data: np.ndarray, inplace: bool = False,
                  apply_event_scale: bool = True) -> np.ndarray:
        """Normalise *validation/test* data using the ref from fit_transform.

        Computed in the data's own float dtype (float32 data stays float32: no float64
        temporaries over the batch). ``inplace=True`` overwrites ``data`` (the caller owns
        it, e.g. a freshly stacked batch) instead of copying it.  With ``event_scale`` the
        result has a fifth channel (a new array); ``apply_event_scale=False`` stops before
        that step (4 channels: e.g. a threshold in the units before the per-event scale)."""
        if self.vz_target != 'raw':
            out = self._transform_energy(data, inplace=inplace)
            if out is data and not inplace:
                out = data.copy()
            out = self._vz_forward(out)
        else:
            out = self._transform_energy(data, inplace=inplace)
        if self.event_scale and apply_event_scale:
            return self._event_scale_forward(out)
        return out

    def _transform_energy(self, data: np.ndarray, inplace: bool = False) -> np.ndarray:
        if self.name == 'none':
            return data
        if self.name == 'etau75_3d':
            out = NormFn3d.etau75_3d(data, self.tau_min, self.dtau, inplace=inplace)
        elif self.name == 'etau75_eta_3d':
            self._require_ref()
            out, _ = NormFn3d.etau75_eta_3d(data, self.tau_min, self.dtau, ref=self.ref,
                                            inplace=inplace)
        elif self.name == 'etau75_eta_shape_3d':
            self._require_ref()
            out, _ = NormFn3d.etau75_eta_shape_3d(data, self.tau_min, self.dtau, shape_ref=self.ref,
                                                  inplace=inplace)
        elif self.name == 'cosh_etau75_3d':
            self._require_eta_params(data)
            out = NormFn3d.cosh_etau75_3d(
                data, self.tau_min, self.dtau, self.eta_min, self.deta, self.alpha,
                inplace=inplace)
        else:
            raise AssertionError('unreachable')
        return self._match_dtype(out, data)

    # ------------------------------------------------------------------
    # inverse
    # ------------------------------------------------------------------

    def inverse(self, data: np.ndarray, inplace: bool = False) -> np.ndarray:
        """Undo normalisation — recover physical energy density units (in the data's
        dtype; ``inplace=True`` overwrites ``data``).  With ``event_scale`` the data carry
        the log-scale channel (5 channels; the result has 4)."""
        if self.event_scale:
            data, inplace = self._event_scale_inverse(data), True
        if self.vz_target != 'raw':
            out = self._inverse_energy(data, inplace=inplace)
            if out is data and not inplace:
                out = data.copy()
            return self._vz_inverse(out)
        return self._inverse_energy(data, inplace=inplace)

    def _inverse_energy(self, data: np.ndarray, inplace: bool = False) -> np.ndarray:
        if self.name == 'none':
            return data
        if self.name == 'etau75_3d':
            out = NormFn3d.inv_etau75_3d(data, self.tau_min, self.dtau, inplace=inplace)
        elif self.name == 'etau75_eta_3d':
            self._require_ref()
            out = NormFn3d.inv_etau75_eta_3d(data, self.ref, self.tau_min, self.dtau,
                                             inplace=inplace)
        elif self.name == 'etau75_eta_shape_3d':
            self._require_ref()
            out = NormFn3d.inv_etau75_eta_shape_3d(data, self.ref, self.tau_min, self.dtau,
                                                   inplace=inplace)
        elif self.name == 'cosh_etau75_3d':
            self._require_eta_params(data)
            out = NormFn3d.inv_cosh_etau75_3d(
                data, self.tau_min, self.dtau, self.eta_min, self.deta, self.alpha,
                inplace=inplace)
        else:
            raise AssertionError('unreachable')
        return self._match_dtype(out, data)

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save normalizer state to *path* (a .npz file)."""
        kw = dict(
            name    = np.array(self.name),
            tau_min = np.array(self.tau_min),
            dtau    = np.array(self.dtau),
            alpha   = np.array(self.alpha),
            vz_target = np.array(self.vz_target),
            event_scale = np.array(self.event_scale or 'none'),
            event_scale_channel = np.array(self.event_scale_channel),
            event_scale_e_min = np.array(self.event_scale_e_min),
        )
        if self.event_scale_log_ref is not None:
            kw['event_scale_log_ref'] = np.array(self.event_scale_log_ref)
        if self.eta_min is not None:
            kw['eta_min'] = np.array(self.eta_min)
        if self.deta is not None:
            kw['deta'] = np.array(self.deta)
        if self.ref is not None:
            kw['ref'] = self.ref
        np.savez(path, **kw)

    @classmethod
    def load(cls, path: str) -> 'Normalizer':
        """Restore a saved normalizer from *path*."""
        d    = np.load(path, allow_pickle=False)
        name = str(d['name'])
        grid = {'tau_min': float(d['tau_min']), 'dtau': float(d['dtau'])}
        if 'eta_min' in d:
            grid['eta_min'] = float(d['eta_min'])
        if 'deta' in d:
            grid['deta'] = float(d['deta'])
        cfg = {'alpha': float(d['alpha']),
               'vz_target': str(d['vz_target']) if 'vz_target' in d else 'raw',
               'event_scale': str(d['event_scale']) if 'event_scale' in d else None,
               'event_scale_channel': (str(d['event_scale_channel'])
                                       if 'event_scale_channel' in d else 'everywhere'),
               'event_scale_e_min': (float(d['event_scale_e_min'])
                                     if 'event_scale_e_min' in d else 0.05)}
        obj = cls(name, grid, cfg)
        if 'event_scale_log_ref' in d:
            obj.event_scale_log_ref = float(d['event_scale_log_ref'])
        if 'ref' in d:
            obj.ref = d['ref']
        return obj

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _require_ref(self):
        if self.ref is None:
            raise RuntimeError(
                f"Normalizer '{self.name}' requires a ref array. "
                "Call fit_transform() on training data first, or load() a saved normalizer."
            )

    def _require_eta_params(self, data=None):
        if self.eta_min is None or self.deta is None:
            raise RuntimeError(
                f"Normalizer '{self.name}' requires eta_min and deta in grid_params."
            )
        # A single eta slice has no spacing to speak of, so deta == 0 is fine there.
        n_eta = None if data is None else data.shape[4]
        if self.deta == 0.0 and (n_eta is None or n_eta > 1):
            # eta = arange(n_eta)*0 + eta_min collapses to a constant, so
            # cosh(eta)**alpha is a constant and the correction quietly does
            # nothing -- the transform degrades to plain etau75_3d.  That is the
            # signature of an h5 converted from a native-mode FastRootBulkWriter
            # ROOT file without the *_MUSIC grid fallback (the converter is in
            # the fno4d-final tag); fail loudly rather than train on a silent no-op.
            raise RuntimeError(
                f"Normalizer '{self.name}' got deta=0, which makes the cosh(eta) "
                "correction a no-op. The source file's eta grid is missing -- "
                "reconvert it (the fno4d-final tag's ROOT converter repairs it) or pass "
                "the real deta/eta_min in grid_params."
            )

    def __repr__(self):
        ref_shape = None if self.ref is None else self.ref.shape
        return (f"Normalizer(name={self.name!r}, tau_min={self.tau_min}, dtau={self.dtau}, "
                f"alpha={self.alpha}, vz_target={self.vz_target!r}, "
                f"event_scale={self.event_scale!r}, event_scale_channel="
                f"{self.event_scale_channel!r}, event_scale_log_ref="
                f"{self.event_scale_log_ref}, ref={ref_shape})")


# ------------------------------------------------------------------
# factory
# ------------------------------------------------------------------

def shifted_normalizer(normalizer, tau_index: int, n_tau: int = None):
    """A Normalizer whose tau index 0 is *tau_index* of the original.

    Every normalizer here indexes its per-tau factors **positionally** — the tau
    grid is rebuilt as ``arange(nT)*dtau + tau_min`` on whatever array it is
    handed.  So transforming a segment that starts partway through a trajectory
    treats its first slice as tau_0 and is silently wrong: measured 12-18% off at
    tau indices 5-15 for ``etau75_3d`` and ``cosh_etau75_3d``, growing with the
    index.  This is the hazard PLAN_iterative_rollout.md §9 names as "single-slice
    inverse must never be silently wrong".

    Shifting ``tau_min`` by ``tau_index * dtau`` makes the rebuilt grid land on
    the right physical times, and slicing ``ref`` realigns the data-driven table.
    Verified exact (transform and inverse) against the full-trajectory result for
    ``etau75_3d``, ``cosh_etau75_3d`` and ``etau75_eta_3d``.

    Parameters
    ----------
    normalizer : Normalizer | None
        ``None`` or ``name == 'none'`` is returned unchanged.
    tau_index : int
        Index, in the original grid, of the segment's first slice.
    n_tau : int | None
        Length of the segment.  Required to bound-check a data-driven ``ref``;
        without it the ref is sliced to the end of the table.

    Returns
    -------
    Normalizer starting at ``tau_index``.  ``tau_index == 0`` returns an
    equivalent copy, so callers need no special case.
    """
    if getattr(normalizer, 'event_scale', None):
        raise ValueError('event_scale works with trajectory training only (no shifted normalizer)')
    if not normalizer_is_active(normalizer):
        return normalizer
    tau_index = int(tau_index)
    if tau_index < 0:
        raise ValueError(f'tau_index must be >= 0, got {tau_index}')

    grid = {'tau_min': normalizer.tau_min + tau_index * normalizer.dtau,
            'dtau': normalizer.dtau}
    if normalizer.eta_min is not None:
        grid['eta_min'] = normalizer.eta_min
    if normalizer.deta is not None:
        grid['deta'] = normalizer.deta

    out = Normalizer(normalizer.name, grid, {'alpha': normalizer.alpha,
                                             'vz_target': normalizer.vz_target})
    if normalizer.ref is not None:
        n_ref = normalizer.ref.shape[-1]
        stop = n_ref if n_tau is None else tau_index + int(n_tau)
        if tau_index >= n_ref or stop > n_ref:
            # The tau-extrapolation guard of §9: a data-driven ref is a TABLE, so
            # stepping past its last column must raise rather than clamp or wrap.
            raise ValueError(
                f"normalizer '{normalizer.name}' has a reference table covering "
                f'{n_ref} tau bins; a segment at tau_index={tau_index} of length '
                f'{n_tau} would need bin {stop - 1}.  Refit the reference over the '
                f'full tau range, or stop the rollout at bin {n_ref - 1}.')
        out.ref = normalizer.ref[:, tau_index:stop]
    return out


def build_normalizer(norm_cfg, grid_params: dict) -> Normalizer:
    """Create a Normalizer from a YAML config dict and data grid params.

    Parameters
    ----------
    norm_cfg    : dict from YAML  normalization: {...}, or None for identity
    grid_params : dict with keys tau_min, dtau (and eta_min, deta for cosh variant)
                  — typically taken directly from read_3d_data() output
    """
    if norm_cfg is None:
        norm_cfg = {}
    name = norm_cfg.get('name', 'none')
    return Normalizer(name, grid_params, norm_cfg)
