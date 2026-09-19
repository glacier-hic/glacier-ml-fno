"""Droplets: the objects the liquefier deposits, and how a YAML parton spec becomes them.

A droplet is a row ``(tau, x, y, eta, E, px, py, pz)``: the position is Milne, the momentum is
Cartesian, exactly as X-SCAPE's `Droplet` stores them (`LiquefierBase.h:40-84`).  In X-SCAPE a
droplet is built by `add_hydro_sources` as ``dP = sum(p_in) - sum(kept p_out)`` at the midpoint of
the shower vertices; here one parton becomes one droplet carrying its full four-momentum, i.e. the
"everything is quenched" limit.  A replay path that ingests real X-SCAPE droplets would use the
same array unchanged.

The YAML grammar, per key:

    x: 2.5                    explicit
    x: [-5.0, 5.0]            uniform on [lo, hi]
    x: {uniform: [lo, hi]}    the same, spelled out
    x: {normal: [mu, sigma]}  Gaussian
    x: {choice: [a, b, c]}    discrete uniform

`partons` itself is either one mapping or a list of mappings, so "a single parton" and "a list of
partons" are both natural.  Momentum comes as Cartesian ``E, px, py, pz`` or as massless-polar
``E, phi, rapidity`` (pT = E/cosh y, which gives E^2 = px^2+py^2+pz^2 by construction); mixing the
two spellings is an error rather than a guess.

Flags are recorded, never used to silently drop a droplet: the caller decides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["COLUMNS", "DropletFlags", "DropletArray", "parton_to_droplet",
           "partons_from_config", "sample_value", "flag_names"]

COLUMNS = ("tau", "x", "y", "eta", "E", "px", "py", "pz")

_POS_KEYS = ("x", "y", "eta", "tau", "tau_dep")
_MOM_CART = ("E", "px", "py", "pz")
_MOM_POLAR = ("E", "phi", "rapidity")
_META_KEYS = ("n", "label", "back_to_back", "E_partner", "mass")
_ALL_KEYS = set(_POS_KEYS) | set(_MOM_CART) | set(_MOM_POLAR) | set(_META_KEYS)


class DropletFlags:
    """Bitmask recorded per droplet.  Nothing here drops a droplet by itself."""
    BEFORE_TAU0 = 1          #: deposits before the hydro starts
    AFTER_FREEZEOUT = 2      #: deposits at or after this event's freeze-out
    OUT_OF_GRID = 4          #: a significant part of the kernel falls outside the grid
    SUBCELL = 8              #: the whole causal support fits inside one cell -> CIC fallback
    SHELL_DOMINATED = 16     #: the thin wave front carries most of the momentum
    HOLE = 32                #: negative energy (a recoil hole)
    VACUUM = 64              #: deposited into a cell with essentially no medium
    NEVER_FIRED = 128        #: tau_dep is past the end of the evolution
    UNDER_RESOLVED = 256     #: the grid cannot resolve the deposit shape; the total
                             #: is still exact (renormalised), but the shape is not


_FLAG_NAMES = [(v, k) for k, v in vars(DropletFlags).items() if isinstance(v, int) and not k.startswith("_")]


def flag_names(flags):
    """Human-readable names for a flag bitmask, for logs and diagnostics."""
    return [name for bit, name in sorted(_FLAG_NAMES) if int(flags) & bit]


@dataclass
class DropletArray:
    """(M,8) droplets plus per-event offsets, matching the HDF5 layout."""

    data: np.ndarray                 # (M, 8) float64
    offsets: np.ndarray              # (N+1,) int64
    flags: np.ndarray = None         # (M,) uint32
    labels: tuple = ()               # (M,) str, free-form

    def __post_init__(self):
        self.data = np.atleast_2d(np.asarray(self.data, dtype=np.float64)).reshape(-1, 8)
        self.offsets = np.asarray(self.offsets, dtype=np.int64)
        if self.flags is None:
            self.flags = np.zeros(len(self.data), dtype=np.uint32)
        else:
            self.flags = np.asarray(self.flags, dtype=np.uint32)
        if self.offsets[-1] != len(self.data):
            raise ValueError(f"offsets[-1]={self.offsets[-1]} != {len(self.data)} droplets")

    def __len__(self):
        return len(self.data)

    @property
    def nevents(self):
        return len(self.offsets) - 1

    def tau_dep(self, params):
        """The tau at which each droplet deposits."""
        return self.data[:, 0] + params.tau_delay

    def event(self, i):
        """The droplets of event `i` as a fresh single-event DropletArray."""
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return DropletArray(self.data[a:b], np.array([0, b - a], dtype=np.int64),
                            self.flags[a:b], self.labels[a:b] if self.labels else ())

    def as_float32(self):
        """Round-trip through float32, which is what Jetscape::real does on ingest."""
        return DropletArray(self.data.astype(np.float32).astype(np.float64),
                            self.offsets, self.flags, self.labels)

    def validate(self, allow_spacelike=True):
        """Flag holes; check the momentum is not spacelike unless explicitly allowed."""
        d = self.data
        self.flags |= np.where(d[:, 4] < 0, DropletFlags.HOLE, 0).astype(np.uint32)
        m2 = d[:, 4] ** 2 - (d[:, 5] ** 2 + d[:, 6] ** 2 + d[:, 7] ** 2)
        bad = m2 < -1e-6 * np.maximum(d[:, 4] ** 2, 1.0)
        if bad.any() and not allow_spacelike:
            raise ValueError(f"{int(bad.sum())} droplet(s) have spacelike momentum (E^2 < p^2)")
        if not np.all(np.isfinite(d)):
            raise ValueError("droplet array contains non-finite entries")
        if np.any(d[:, 0] <= 0):
            raise ValueError("droplet tau must be > 0 (it is a Milne proper time)")
        return self

    @classmethod
    def empty(cls, nevents=1):
        return cls(np.zeros((0, 8)), np.zeros(nevents + 1, dtype=np.int64))

    @classmethod
    def concatenate(cls, per_event):
        """Stack per-event DropletArrays (or (M,8) arrays) into one, building the offsets."""
        arrs = [np.atleast_2d(np.asarray(getattr(a, "data", a), dtype=np.float64)).reshape(-1, 8)
                for a in per_event]
        flags = [np.asarray(getattr(a, "flags", np.zeros(len(x), np.uint32)), dtype=np.uint32)
                 for a, x in zip(per_event, arrs)]
        labels = tuple(l for a in per_event for l in (getattr(a, "labels", ()) or
                                                      ("",) * len(getattr(a, "data", a))))
        offs = np.cumsum([0] + [len(a) for a in arrs]).astype(np.int64)
        data = np.concatenate(arrs, 0) if arrs else np.zeros((0, 8))
        fl = np.concatenate(flags, 0) if flags else np.zeros(0, np.uint32)
        return cls(data, offs, fl, labels)


# --------------------------------------------------------------------------- sampling

def sample_value(spec, rng, key="value"):
    """Resolve one YAML field: a scalar is explicit, a 2-list is a uniform range."""
    if spec is None:
        raise ValueError(f"'{key}' is required")
    if isinstance(spec, (int, float, np.floating, np.integer)) and not isinstance(spec, bool):
        return float(spec)
    if isinstance(spec, (list, tuple)):
        if len(spec) != 2:
            raise ValueError(f"'{key}': a list means a uniform range [lo, hi] and must have 2 "
                             f"entries (got {len(spec)}: {spec!r}); use {{choice: [...]}} for a "
                             f"discrete draw")
        lo, hi = float(spec[0]), float(spec[1])
        if hi < lo:
            raise ValueError(f"'{key}': range [lo, hi] has hi < lo ({spec!r})")
        return float(rng.uniform(lo, hi))
    if isinstance(spec, dict):
        if len(spec) != 1:
            raise ValueError(f"'{key}': a distribution mapping takes exactly one of "
                             f"uniform/normal/choice (got {sorted(spec)})")
        (kind, arg), = spec.items()
        if kind == "uniform":
            return float(rng.uniform(float(arg[0]), float(arg[1])))
        if kind == "normal":
            return float(rng.normal(float(arg[0]), float(arg[1])))
        if kind == "choice":
            return float(rng.choice(np.asarray(arg, dtype=np.float64)))
        raise ValueError(f"'{key}': unknown distribution {kind!r}; expected uniform|normal|choice")
    raise ValueError(f"'{key}': cannot interpret {spec!r} as a scalar, a [lo, hi] range or a "
                     f"{{uniform|normal|choice: ...}} mapping")


def parton_to_droplet(spec, rng, params, *, tau_window=None):
    """One resolved parton spec -> one droplet row (8,) plus its label.

    `tau_window` is (tau_lo, tau_hi) for the DEPOSIT time, used by `tau: auto`.
    """
    unknown = set(spec) - _ALL_KEYS
    if unknown:
        raise ValueError(f"unknown parton key(s) {sorted(unknown)}; known: {sorted(_ALL_KEYS)}")

    has_cart = any(k in spec for k in ("px", "py", "pz"))
    has_polar = any(k in spec for k in ("phi", "rapidity"))
    if has_cart and has_polar:
        raise ValueError("give the momentum either as (E, px, py, pz) or as "
                         "(E, phi, rapidity), not a mix of both")
    if "E" not in spec:
        raise ValueError("a parton needs 'E' (the energy transferred to the medium, GeV)")

    E = sample_value(spec["E"], rng, "E")
    if has_polar:
        phi = sample_value(spec.get("phi", 0.0), rng, "phi")
        yrap = sample_value(spec.get("rapidity", 0.0), rng, "rapidity")
        pT = E / np.cosh(yrap)                 # massless: E = pT cosh(y)
        px, py, pz = pT * np.cos(phi), pT * np.sin(phi), pT * np.sinh(yrap)
    else:
        px = sample_value(spec.get("px", 0.0), rng, "px")
        py = sample_value(spec.get("py", 0.0), rng, "py")
        pz = sample_value(spec.get("pz", 0.0), rng, "pz")

    x = sample_value(spec.get("x", 0.0), rng, "x")
    y = sample_value(spec.get("y", 0.0), rng, "y")
    eta = sample_value(spec.get("eta", 0.0), rng, "eta")

    # tau may be given directly, as a deposit time, or as `auto` (sample inside the fireball).
    if "tau_dep" in spec:
        tau = sample_value(spec["tau_dep"], rng, "tau_dep") - params.tau_delay
    elif spec.get("tau", None) == "auto":
        if tau_window is None:
            raise ValueError("tau: auto needs a deposit window; the caller must supply the "
                             "event's tau0 and freeze-out time")
        lo, hi = tau_window
        if hi <= lo:
            raise ValueError(f"tau: auto has an empty deposit window [{lo:.3f}, {hi:.3f}] -- the "
                             f"event freezes out before tau_delay={params.tau_delay} elapses; "
                             f"lower source.params.tau_delay or use an explicit tau")
        tau = float(rng.uniform(lo, hi)) - params.tau_delay
    else:
        tau = sample_value(spec.get("tau", 0.6), rng, "tau")

    return np.array([tau, x, y, eta, E, px, py, pz], dtype=np.float64), str(spec.get("label", ""))


def partons_from_config(spec, rng, params, *, tau_window=None):
    """The `source.partons` block -> a single-event DropletArray.

    `spec` is one mapping or a list of mappings.  `n:` repeats an entry, each copy drawing its own
    random values; `back_to_back: true` adds a partner at phi + pi with the same position.
    """
    if spec is None:
        return DropletArray.empty(1)
    entries = [spec] if isinstance(spec, dict) else list(spec)
    rows, labels = [], []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"each parton must be a mapping, got {type(entry).__name__}: {entry!r}")
        n_spec = entry.get("n", 1)
        n = int(sample_value(n_spec, rng, "n")) if not isinstance(n_spec, int) else n_spec
        if n < 0:
            raise ValueError(f"parton 'n' must be >= 0 (got {n})")
        for _ in range(n):
            row, label = parton_to_droplet(entry, rng, params, tau_window=tau_window)
            rows.append(row)
            labels.append(label)
            if entry.get("back_to_back", False):
                away = row.copy()
                away[5:8] *= -1.0                       # flip the momentum, keep the position
                if "E_partner" in entry:
                    Ep = sample_value(entry["E_partner"], rng, "E_partner")
                    scale = Ep / row[4] if row[4] != 0 else 1.0
                    away[4] = Ep
                    away[5:8] *= scale
                rows.append(away)
                labels.append((label + "_away") if label else "away")
    if not rows:
        return DropletArray.empty(1)
    data = np.stack(rows, 0)
    return DropletArray(data, np.array([0, len(data)], dtype=np.int64),
                        labels=tuple(labels)).validate()
