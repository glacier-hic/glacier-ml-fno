"""Visualisation for fast_data output files.

Everything here reads the HDF5 lazily -- one frame at a time, never the whole `arr` -- so a
5 GiB file can be browsed interactively without loading it.

    from fast_data import viz
    ds = viz.EventBrowser("out/fastdata_AuAu200.h5")
    ds.plot_slice(event=0, itau=20, ieta=16)      # x-y heatmap + flow, at one (tau, eta)
    ds.plot_evolution(event=0)                    # the whole history at a glance
    ds.plot_initial_state(event=0)                # the 3D scatter of glauber.plot_initial_state

`workflow_fastdata/explore_fastdata.ipynb` wires these to sliders for event, eta and tau.

The channel convention is the FNO4d one -- (energy_density, vx, vy, vz) with CARTESIAN LAB
three-velocities -- so the arrows drawn on an x-y slice are lab-frame vx, vy and are directly
comparable between slices at different eta.  See README_FastData.md.
"""

from __future__ import annotations

import numpy as np

__all__ = ["EventBrowser", "plot_slice", "plot_evolution", "plot_initial_state_3d",
           "flow_mask"]

_E, _VX, _VY, _VZ = 0, 1, 2, 3
CHANNEL_LABELS = (r"$e$ [GeV/fm$^3$]", r"$v_x$", r"$v_y$", r"$v_z$")
SOURCE_LABELS = (r"$S^\tau$ [GeV/fm$^2$]", r"$S^x$ [GeV/fm$^2$]",
                 r"$S^y$ [GeV/fm$^2$]", r"$S^\eta$ [GeV/fm$^3$]")


class EventBrowser:
    """Lazy handle on a fast_data (or MUSIC-format) file, with the plotting helpers attached."""

    def __init__(self, path):
        import h5py

        self.path = str(path)
        self._f = h5py.File(self.path, "r")
        a = dict(self._f.attrs)
        self.attrs = a
        self.nevents = int(self._f["arr"].shape[0])
        self.ntau = int(self._f["arr"].shape[-1])
        self.nx, self.ny, self.neta = (int(a["nx"]), int(a["ny"]), int(a["neta"]))
        self.x = float(a["x_min"]) + np.arange(self.nx) * float(a["dx"])
        self.y = float(a["y_min"]) + np.arange(self.ny) * float(a["dy"])
        self.eta = float(a["eta_min"]) + np.arange(self.neta) * float(a["deta"])
        self.tau = float(a["tau_min"]) + np.arange(self.ntau) * float(a["dtau"])
        self.ntau_fo = self._f["ntau_freezeout"][:]
        self.tau_fo = self._f["tau_freezeout"][:]
        self.has_source = bool(a.get("has_source", False)) and "source/S" in self._f

    # ------------------------------------------------------------------ data access
    def frame(self, event, itau, channel=None):
        """One (4, nx, ny, neta) frame, or one channel of it.  Reads only that frame."""
        if channel is None:
            return self._f["arr"][event, :, :, :, :, itau]
        return self._f["arr"][event, channel, :, :, :, itau]

    def source_frame(self, event, itau, channel=0):
        if not self.has_source:
            return None
        return self._f["source/S"][event, channel, :, :, :, itau]

    def initial_energy(self, event):
        return self.frame(event, 0, _E)

    def droplets(self, event):
        """The droplets of one event as (M, 8), or None."""
        if "source/droplets" not in self._f:
            return None
        off = self._f["source/offsets"][:]
        return self._f["source/droplets"][off[event]:off[event + 1]]

    def live(self, event):
        """The number of non-zero frames, i.e. ntau_freezeout - 1 (see README_FastData.md)."""
        return max(int(self.ntau_fo[event]) - 1, 0)

    def summary(self):
        """A per-event table of the diagnostics, as a dict of arrays."""
        out = {"event": np.arange(self.nevents),
               "ntau_freezeout": self.ntau_fo, "tau_freezeout": self.tau_fo}
        if "diag" in self._f:
            for k in self._f["diag"]:
                v = self._f[f"diag/{k}"][:]
                if v.shape == (self.nevents,):
                    out[k] = v
        return out

    def describe(self):
        a = self.attrs
        lines = [f"{self.path}",
                 f"  {self.nevents} events, grid {self.nx}x{self.ny}x{self.neta}, "
                 f"{self.ntau} tau frames",
                 f"  x, y in [{self.x[0]:.2f}, {self.x[-1]:.2f}] fm;  "
                 f"eta in [{self.eta[0]:.2f}, {self.eta[-1]:.2f}];  "
                 f"tau {self.tau[0]:.2f} .. {self.tau[-1]:.2f} fm",
                 f"  freeze-out frames: min {self.ntau_fo.min()}, median "
                 f"{int(np.median(self.ntau_fo))}, max {self.ntau_fo.max()}"]
        for k in ("generator", "eos_desc", "transport_mode", "source_model", "proj", "targ"):
            if k in a:
                lines.append(f"  {k}: {a[k]}")
        return "\n".join(lines)

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------------ plots
    def plot_slice(self, event=0, itau=0, ieta=None, **kw):
        return plot_slice(self, event, itau, ieta, **kw)

    def plot_evolution(self, event=0, **kw):
        return plot_evolution(self, event, **kw)

    def plot_initial_state(self, event=0, **kw):
        return plot_initial_state_3d(self, event, **kw)


def flow_mask(e_slice, floor=1e-3):
    """Which cells hold enough medium for their flow velocity to mean anything.

    In a near-vacuum cell the Landau match is ill-conditioned and |v| runs up to the solver's
    cap, so an arrow there describes the reconstruction rather than the fluid -- and there are
    far more such cells than real ones, so they dominate a quiver plot.  Cells at or below
    `floor` times the slice's peak energy density are masked out.
    """
    e_slice = np.asarray(e_slice)
    peak = float(np.max(e_slice)) if e_slice.size else 0.0
    return e_slice > floor * max(peak, 1e-30)


def _fig(figsize):
    import matplotlib.pyplot as plt
    return plt.subplots(1, 3, figsize=figsize, constrained_layout=True)


def plot_slice(br: EventBrowser, event=0, itau=0, ieta=None, *, channel=_E, quiver=True,
               n_arrows=18, quiver_floor=1e-3, log=False, vmax=None, cmap="inferno",
               show_source=None, figsize=(15, 4.4)):
    """x-y heatmap at one (tau, eta), the x-eta slice at y=0, and the tau history.

    The middle panel is the longitudinal view, which is where the tilt of the Glauber initial
    state and any forward jet deposit actually show up; the right panel puts the chosen frame in
    the context of the whole evolution, with freeze-out and any jet deposits marked.

    `quiver_floor` hides the flow arrows in cells below that fraction of the frame's peak energy
    density -- without it the near-vacuum cells, where |v| runs to the solver's cap, dominate
    the picture.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    if ieta is None:
        ieta = br.neta // 2
    itau = int(np.clip(itau, 0, br.ntau - 1))
    ieta = int(np.clip(ieta, 0, br.neta - 1))
    if show_source is None:
        show_source = False

    f = br.frame(event, itau)
    field = br.source_frame(event, itau, channel) if show_source else f[channel]
    lbl = (SOURCE_LABELS if show_source else CHANNEL_LABELS)[channel]

    fig, axes = _fig(figsize)
    live = br.live(event)
    dead = itau >= live

    # --- (1) transverse slice -------------------------------------------------------
    ax = axes[0]
    img = field[:, :, ieta].T
    norm = None
    if log:
        pos = img[img > 0]
        if pos.size:
            norm = LogNorm(vmin=max(pos.min(), pos.max() * 1e-4), vmax=pos.max())
    im = ax.pcolormesh(br.x, br.y, img, cmap=cmap, shading="auto", norm=norm,
                       vmax=(None if norm is not None else vmax))
    fig.colorbar(im, ax=ax, label=lbl)
    if quiver and not show_source and channel == _E:
        s = max(br.nx // n_arrows, 1)
        X, Y = np.meshgrid(br.x[::s], br.y[::s], indexing="ij")
        u, v = f[_VX, ::s, ::s, ieta], f[_VY, ::s, ::s, ieta]
        keep = flow_mask(f[_E, :, :, ieta], quiver_floor)[::s, ::s]
        u = np.where(keep, u, np.nan)
        v = np.where(keep, v, np.nan)
        ax.quiver(X, Y, u, v, color="cyan", alpha=0.75, scale=8, width=0.004)
    ax.set_xlabel("x [fm]"); ax.set_ylabel("y [fm]"); ax.set_aspect("equal")
    ax.set_title(rf"$\tau$ = {br.tau[itau]:.2f} fm,  $\eta$ = {br.eta[ieta]:+.2f}"
                 + ("   (past freeze-out)" if dead else ""))

    # --- (2) longitudinal slice ------------------------------------------------------
    ax = axes[1]
    iy0 = br.ny // 2
    im = ax.pcolormesh(br.eta, br.x, field[:, iy0, :], cmap=cmap, shading="auto")
    fig.colorbar(im, ax=ax, label=lbl)
    ax.axvline(br.eta[ieta], color="cyan", lw=1.2, ls="--")
    ax.set_xlabel(r"$\eta$"); ax.set_ylabel("x [fm]")
    ax.set_title(rf"x-$\eta$ slice at y = {br.y[iy0]:.2f} fm")

    # --- (3) the frame in context ----------------------------------------------------
    ax = axes[2]
    prof = _tau_profile(br, event)
    ax.plot(br.tau[:len(prof)], prof, color="crimson", lw=1.6)
    ax.axvline(br.tau[itau], color="cyan", lw=1.2, ls="--", label="this frame")
    if live < br.ntau:
        ax.axvline(br.tau_fo[event], color="k", lw=1.0, ls=":",
                   label=rf"freeze-out ({br.tau_fo[event]:.2f} fm)")
    d = br.droplets(event)
    if d is not None and len(d):
        for k, row in enumerate(d):
            tdep = row[0] + float(br.attrs.get("liquefier_tau_delay", 0.0))
            ax.axvline(tdep, color="tab:green", lw=1.0, alpha=0.8,
                       label="jet deposit" if k == 0 else None)
    ax.set_yscale("log"); ax.set_xlabel(r"$\tau$ [fm]")
    ax.set_ylabel(r"max $e$ [GeV/fm$^3$]")
    ax.set_title(f"event {event} history")
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"{_title(br, event)}", fontsize=10)
    return fig


def _tau_profile(br, event, channel=_E):
    """max over cells of one channel, per frame, up to freeze-out."""
    live = max(br.live(event), 1)
    return np.array([np.abs(br.frame(event, k, channel)).max() for k in range(live)])


def _title(br, event):
    a = br.attrs
    sys_ = f"{a.get('proj', '?')}+{a.get('targ', '?')}" if "proj" in a else a.get("generator", "")
    d = br.summary()
    bits = [f"event {event}/{br.nevents - 1}", sys_]
    for k, fmt in (("b", "b = {:.2f} fm"), ("npart", "Npart = {:.0f}"), ("ncoll", "Ncoll = {:.0f}")):
        if k in d:
            bits.append(fmt.format(d[k][event]))
    if br.has_source:
        bits.append("with jet source")
    return "   ".join(b for b in bits if b)


def plot_evolution(br: EventBrowser, event=0, *, n_frames=6, ieta=None, cmap="inferno",
                   figsize=None):
    """A filmstrip of x-y slices from tau0 to freeze-out, plus the eta-tau history."""
    import matplotlib.pyplot as plt

    if ieta is None:
        ieta = br.neta // 2
    live = max(br.live(event), 1)
    idx = np.unique(np.linspace(0, live - 1, n_frames).astype(int))
    figsize = figsize or (2.5 * len(idx), 5.4)

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(2, len(idx))
    vmax = float(np.abs(br.frame(event, 0, _E)).max())
    for j, k in enumerate(idx):
        ax = fig.add_subplot(gs[0, j])
        ax.pcolormesh(br.x, br.y, br.frame(event, int(k), _E)[:, :, ieta].T,
                      cmap=cmap, shading="auto", vmin=0, vmax=vmax)
        ax.set_title(rf"$\tau$={br.tau[k]:.2f}", fontsize=9)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel(rf"$e$ at $\eta$={br.eta[ieta]:+.1f}", fontsize=9)

    # eta-tau map of the transverse-maximum energy density
    ax = fig.add_subplot(gs[1, :])
    m = np.array([br.frame(event, k, _E).max(axis=(0, 1)) for k in range(live)])
    im = ax.pcolormesh(br.tau[:live], br.eta, m.T, cmap=cmap, shading="auto")
    fig.colorbar(im, ax=ax, label=r"max$_{x,y}$ $e$ [GeV/fm$^3$]")
    ax.set_xlabel(r"$\tau$ [fm]"); ax.set_ylabel(r"$\eta$")
    d = br.droplets(event)
    if d is not None and len(d):
        delay = float(br.attrs.get("liquefier_tau_delay", 0.0))
        ax.scatter(d[:, 0] + delay, d[:, 3], marker="x", s=60, c="cyan", label="jet deposits")
        ax.legend(fontsize=8)
    fig.suptitle(_title(br, event), fontsize=10)
    return fig


def plot_initial_state_3d(br: EventBrowser, event=0, *, threshold=0.02, **kw):
    """The initial state of one stored event, drawn like glauber.plot_initial_state."""
    from . import glauber

    e = br.initial_energy(event).astype(np.float64)
    return glauber.plot_initial_state(e, br.x, br.y, br.eta,
                                      title=_title(br, event), threshold=threshold, **kw)
