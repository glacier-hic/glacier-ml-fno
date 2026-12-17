"""
glacierfno.hadronic -- the hadronic comparison of hydro evolutions: per-event observables from
the hadron files and smooth Cooper-Frye files that glacier-contrib's PyFnoHydro3d writes
(``hadronize_evolution.py``: an evolution file -> X-SCAPE's SurfaceFinder -> iSS), for MUSIC
and for FNO predictions of the same events.

    from glacierfno.hadronic import load_source, paired
    music = load_source("hadrons_a5/MUSIC")            # every *_hadrons.h5 in the folder
    fno = load_source("hadrons_a5/MV_s2")
    a, b = paired(music, fno)                          # the same events, in the same order
    a["dnch_deta"].mean(0), b["dnch_deta"].mean(0)

Per event (one hadron-file unit, its iSS samples averaged), from the sampled hadrons at the
standard decay level (pyglacier.hadrons_h5.read_units).  The samples of an event are
independent draws from the same surface: ``*_err`` is the error of the event's mean over its
samples (its sampling noise).  The events are the independent units of an ensemble average:
its error is the spread over the events, never over all samples.

  dnch_deta    (E, len(ETA_EDGES) - 1)   charged dN/deta (and dnch_deta_err; likewise
                                         dndy_err, meanpt_err, spectra_err)
  dndy         (E, 3)                    pi, K, p (both charges), |y| < 0.5
  meanpt       (E, 3)                    their <pT> [GeV]
  spectra      (E, 3, len(PT_EDGES) - 1) their dN/(dy dpT) [GeV^-1], |y| < 0.5
  v2, v3       (E,)  v_n{2} across samples: charged, |eta| < 1, 0.2 < pT < 3 GeV, the first
               half of the event's iSS samples correlated with the second half (independent
               samples of the same surface: no non-flow); v*_err, psi2, psi3 (both halves)
  dndphi2      (E, NPHI) charged |eta| < 1 per unit of phi - Psi_2, each half of the samples
               against the other half's plane, normalized to its mean
  surface      the per-event surface checks of the hadron file's units/ (energy_ratio, ...)

and from the ``*_smoothcf.npz`` next to each hadron file (noise free: direct pi+, K+, p,
Boltzmann, ideal; use ratios between evolutions):

  sm_spectra   (E, 3, npt)  dN/(dy pT dpT), |y| < 0.5;  sm_pt the pT grid
  sm_v2, sm_v3, sm_v4 (E,), sm_psi2.. : pT-integrated (0.2-3 GeV) over the three species
  sm_vn_pt[n]  (E, npt)  v_n(pT) of the three species together

Events are identified by (MUSIC test file, row): ``key`` (E,) strings, so a prediction's events
pair with MUSIC's (:func:`paired`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["ETA_EDGES", "PT_EDGES", "NPHI", "SPECIES", "file_observables", "load_source",
           "paired", "smooth_observables"]

ETA_EDGES = np.linspace(-5.0, 5.0, 41)
PT_EDGES = np.linspace(0.0, 3.0, 31)
NPHI = 24
#: bump when the observables change: older caches are recomputed
CACHE_VERSION = 2
#: name -> |pid| (both charges)
SPECIES = {"pi": 211, "K": 321, "p": 2212}


def _str(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def _source_key(attrs):
    """The MUSIC test file an hadron file's events come from: a prediction's source_file, else
    the evolution file itself."""
    src = attrs.get("evolution_source_file") or attrs.get("source", "")
    return Path(_str(src)).name


def _cross_sample_vn(phi, eta, pt, ch, samp, ns, n):
    """v_n{2} of one event from its iSS samples: the charged particles at |eta| < 1 and
    0.2 < pT < 3 GeV of the first half of the samples correlated with those of the second half,
    v_n^2 = Re<Q_A Q_B*> / (M_A M_B).  The halves are independent samples of the same surface, so
    decays and momentum conservation add no correlation between them (no non-flow).
    -> (v_n, error, Psi_n, Q_A, Q_B); v_n is signed (negative when Re<Q_A Q_B*> < 0)."""
    sel = ch & (np.abs(eta) < 1.0) & (pt > 0.2) & (pt < 3.0)
    half = samp < ns // 2
    q = []
    for h in (half, ~half):
        m = sel & h
        q.append((np.sum(np.exp(1j * n * phi[m])), max(int(m.sum()), 1)))
    (qa, ma), (qb, mb) = q
    v2n = float(np.real(qa * np.conj(qb)) / (ma * mb))
    v = np.sign(v2n) * np.sqrt(abs(v2n))
    err = 1.0 / np.sqrt(ma * mb) / (2.0 * max(abs(v), 1e-4))   # d(v^2) ~ 1/sqrt(M_A M_B)
    return v, err, float(np.angle(qa + qb) / n), qa, qb


def _sem_over_samples(x):
    """Error of the mean over the samples (axis 0) of one event."""
    x = np.asarray(x, dtype=float)
    return x.std(axis=0, ddof=1) / np.sqrt(len(x))


def file_observables(path, decay_to="standard"):
    """Per-event observables of one hadron file (see the module docstring) -> dict of arrays."""
    import h5py
    import hdf5plugin  # noqa: F401
    from pyglacier.hadrons_h5 import CHARGED_ABS, pseudorapidity, read_units

    with h5py.File(path, "r") as f:
        attrs = dict(f.attrs)
        n = len(f["units"]["unit"])
        units = {k: f["units"][k][:n] for k in f["units"]}
        r = read_units(f, n, decay_to)
    p, pid = r["p"], np.abs(np.asarray(r["pid"]))
    so, uo = r["sample_offsets"], r["unit_offsets"]
    E_, px, py, pz = (p[:, i] for i in range(4))
    pt, phi, eta = np.hypot(px, py), np.arctan2(py, px), pseudorapidity(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 0.5 * np.log((E_ + pz) / (E_ - pz))
    ch = np.isin(pid, CHARGED_ABS)
    out = {k: [] for k in ("dnch_deta", "dnch_deta_err", "dndy", "dndy_err", "meanpt",
                           "meanpt_err", "spectra", "spectra_err", "v2", "v2_err", "psi2",
                           "v3", "v3_err", "psi3", "dndphi2", "n_samples")}
    deta, dpt = np.diff(ETA_EDGES), np.diff(PT_EDGES)
    for u in range(n):
        a, b = int(so[uo[u]]), int(so[uo[u + 1]])
        ns = int(uo[u + 1] - uo[u])
        sl = slice(a, b)
        samp = np.repeat(np.arange(ns), np.diff(so[uo[u]:uo[u + 1] + 1]))
        e_, pt_, phi_, y_, ch_, pid_ = eta[sl], pt[sl], phi[sl], y[sl], ch[sl], pid[sl]
        out["n_samples"].append(ns)
        # per sample, then mean and error of the mean over the event's samples: the samples
        # are independent draws from the same surface (the sampling error of this event)
        sedges = np.arange(ns + 1) - 0.5
        h = np.histogram2d(samp[ch_], e_[ch_], (sedges, ETA_EDGES))[0] / deta
        out["dnch_deta"].append(h.mean(0))
        out["dnch_deta_err"].append(_sem_over_samples(h))
        mid = np.abs(y_) < 0.5
        dn, dne, mp, mpe, sp, spe = [], [], [], [], [], []
        for code in SPECIES.values():
            m = mid & (pid_ == code)
            cnt = np.bincount(samp[m], minlength=ns).astype(float)
            dn.append(cnt.mean())
            dne.append(_sem_over_samples(cnt))
            mp.append(pt_[m].mean() if m.any() else np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                mps = np.bincount(samp[m], weights=pt_[m], minlength=ns) / cnt
            mpe.append(_sem_over_samples(mps[cnt > 0]) if (cnt > 0).sum() > 1 else np.nan)
            hs = np.histogram2d(samp[m], pt_[m], (sedges, PT_EDGES))[0] / dpt
            sp.append(hs.mean(0))
            spe.append(_sem_over_samples(hs))
        out["dndy"].append(dn)
        out["dndy_err"].append(dne)
        out["meanpt"].append(mp)
        out["meanpt_err"].append(mpe)
        out["spectra"].append(sp)
        out["spectra_err"].append(spe)
        for k in (2, 3):
            v, err, psi, qa, qb = _cross_sample_vn(phi_, e_, pt_, ch_, samp, ns, k)
            out[f"v{k}"].append(v)
            out[f"v{k}_err"].append(err)
            out[f"psi{k}"].append(psi)
            if k == 2:
                psi_a, psi_b = np.angle(qa) / 2, np.angle(qb) / 2
        # each half against the other half's plane: no autocorrelation
        m = ch_ & (np.abs(e_) < 1.0)
        other = np.where(samp < ns // 2, psi_b, psi_a)
        d = np.angle(np.exp(1j * (phi_[m] - other[m])))
        h = np.histogram(d, np.linspace(-np.pi, np.pi, NPHI + 1))[0].astype(float)
        out["dndphi2"].append(h / h.mean())
    res = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    res["event"] = np.asarray(units["event"], dtype=int)
    src = _source_key(attrs)
    res["key"] = np.asarray([f"{src}:{e}" for e in res["event"]])
    res["surface"] = {k: np.asarray(v) for k, v in units.items()
                      if k not in ("unit", "event", "seed", "n_samples")}
    res["attrs"] = {k: _str(attrs[k]) for k in ("source", "source_hydro", "evolution_source",
                                                 "T_sw", "speed_limit", "hadron_list",
                                                 "iss_decays", "decay_level") if k in attrs}
    smooth = Path(path).with_name(Path(path).stem + "_smoothcf.npz")
    if smooth.exists():
        res.update(smooth_observables(smooth))
    return res


def smooth_observables(path, pt_min=0.2, pt_max=3.0):
    """The smooth Cooper-Frye file of a hadron file -> sm_* arrays (module docstring)."""
    z = np.load(path)
    pt, spectra = z["pt"], z["spectra"]                     # (E, 3, npt)
    m = (pt >= pt_min) & (pt <= pt_max)
    out = {"sm_pt": pt, "sm_spectra": spectra, "sm_vn_pt": {}, "sm_info": json.loads(str(z["info"]))}
    den = np.trapezoid(spectra[:, :, m].sum(1) * pt[m], pt[m], axis=-1)
    for key in z.files:
        if not key.startswith("V"):
            continue
        n = int(key[1:])
        V = z[key]                                          # (E, 3, npt) complex
        num = np.trapezoid(V[:, :, m].sum(1) * pt[m], pt[m], axis=-1)
        out[f"sm_v{n}"] = np.abs(num) / den
        out[f"sm_psi{n}"] = np.angle(num) / n
        out["sm_vn_pt"][n] = np.abs(V.sum(1)) / spectra.sum(1)
    out["sm_dndy"] = np.trapezoid(spectra * pt, pt, axis=-1)  # (E, 3) direct pi+, K+, p
    return out


def _concat(parts):
    """Per-event arrays (first axis = the file's events) joined; the rest (the pT grid,
    attributes) taken from the first file."""
    out = {}
    for k, v in parts[0].items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(parts[0]["key"]):
            out[k] = np.concatenate([p[k] for p in parts])
        elif k in ("surface", "sm_vn_pt"):
            out[k] = {kk: np.concatenate([p[k][kk] for p in parts]) for kk in v}
        else:
            out[k] = v
    return out


def load_source(folder, cache=True, decay_to="standard"):
    """Every ``*_hadrons.h5`` in ``folder`` (with its smooth Cooper-Frye file) -> one dict of
    per-event arrays.  ``cache``: keep the result in ``folder/observables_cache.npz`` and reuse
    it while no hadron file is newer."""
    import pickle
    folder = Path(folder)
    files = sorted(folder.glob("*_hadrons.h5"))
    if not files:
        raise FileNotFoundError(f"no *_hadrons.h5 in {folder}")
    cpath = folder / "observables_cache.pkl"
    newest = max(f.stat().st_mtime for f in files)
    if cache and cpath.exists() and cpath.stat().st_mtime > newest:
        with open(cpath, "rb") as fh:
            res = pickle.load(fh)
        if res.get("cache_version") == CACHE_VERSION and res.get("decay_to") == decay_to:
            return res
    res = _concat([file_observables(f, decay_to) for f in files])
    res["label"] = folder.name
    res["cache_version"], res["decay_to"] = CACHE_VERSION, decay_to
    if cache:
        with open(cpath, "wb") as fh:
            pickle.dump(res, fh)
    return res


def paired(*sources):
    """The events all ``sources`` share, in one order -> the sources restricted to them."""
    common = set(sources[0]["key"])
    for s in sources[1:]:
        common &= set(s["key"])
    order = sorted(common)
    out = []
    for s in sources:
        idx = {k: i for i, k in enumerate(s["key"])}
        sel = np.array([idx[k] for k in order], dtype=int)
        r = {}
        for k, v in s.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(s["key"]):
                r[k] = v[sel]
            elif isinstance(v, dict) and all(isinstance(x, np.ndarray) and len(x) == len(s["key"])
                                             for x in v.values()):
                r[k] = {kk: x[sel] for kk, x in v.items()}
            else:
                r[k] = v
        out.append(r)
    return out
