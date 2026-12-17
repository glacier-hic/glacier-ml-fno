"""glacierfno.hadronic: per-event observables from hadron files (pyglacier's format, as
glacier-contrib's PyFnoHydro3d writes them) and their smooth Cooper-Frye files."""

import json

import numpy as np
import pytest

hadrons_h5 = pytest.importorskip("pyglacier.hadrons_h5")

from glacierfno.hadronic import (ETA_EDGES, file_observables, load_source,  # noqa: E402
                                 paired)


def _sample(rng, n, v2, psi2):
    """n charged pions, |eta| < 4 uniform, pT exponential, dN/dphi ~ 1 + 2 v2 cos 2(phi-psi2)."""
    phi = rng.uniform(-np.pi, np.pi, 4 * n)
    keep = rng.uniform(0, 1 + 2 * v2, 4 * n) < 1 + 2 * v2 * np.cos(2 * (phi - psi2))
    phi = phi[keep][:n]
    eta = rng.uniform(-4, 4, n)
    pt = rng.exponential(0.5, n) + 0.21
    m = 0.13957
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    E = np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m * m)
    return {"pid": np.where(rng.uniform(size=n) < 0.5, 211, -211).astype(np.int32),
            "pstat": np.zeros(n, np.int32), "p": np.stack([E, px, py, pz], 1),
            "x": np.zeros((n, 4))}


def _file(path, source, units, smooth=True):
    """A bulk_bg hadron file of ``units`` = [(v2, psi2), ...], 4 samples of 4000 pions each,
    and its smooth Cooper-Frye npz."""
    rng = np.random.default_rng(len(units))
    w = hadrons_h5.HadronH5Writer(str(path), tag="bulk_bg", n_samples=4,
                                  attrs={"source": source, "evolution_source": "hydro"})
    for e, (v2, psi2) in enumerate(units):
        w.append_unit([_sample(rng, 4000, v2, psi2) for _ in range(4)], unit=e, event=e,
                      seed=e + 1, n_cells=10, energy_ratio=1.0 + 0.01 * e)
    w.close(complete=True)
    if smooth:
        pt = np.linspace(0.1, 3.0, 30)
        spec = np.exp(-pt / 0.4)[None, None, :].repeat(len(units), 0).repeat(3, 1)
        V2 = spec * np.array([v2 * np.exp(2j * psi) for v2, psi in units])[:, None, None]
        np.savez(str(path).replace(".h5", "_smoothcf.npz"), events=np.arange(len(units)),
                 pt=pt, species=np.array(["pi+", "K+", "p"]), spectra=spec, V2=V2,
                 V3=np.zeros_like(V2), info=json.dumps({"what": "test"}))
    return path


def test_file_observables(tmp_path):
    f = _file(tmp_path / "A_hadrons.h5", "A.h5", [(0.10, 0.3), (0.05, -0.5)])
    o = file_observables(f)
    assert list(o["key"]) == ["A.h5:0", "A.h5:1"] and list(o["n_samples"]) == [4, 4]
    # 4000 pions per sample over |eta| < 4: 500 per unit of eta
    centre = (np.abs(0.5 * (ETA_EDGES[1:] + ETA_EDGES[:-1])) < 3.5)
    assert o["dnch_deta"][:, centre].mean() == pytest.approx(500, rel=0.05)
    assert o["v2"][0] == pytest.approx(0.10, abs=0.02) and o["v2"][1] == pytest.approx(0.05, abs=0.02)
    assert o["psi2"][0] == pytest.approx(0.3, abs=0.1)
    assert abs(o["v3"][0]) < 0.03                                   # none put in
    d = o["dndphi2"][0]                                             # 1 + 2 v2 cos 2(phi - Psi2)
    assert d[[11, 12]].mean() > d[[5, 6, 17, 18]].mean() + 0.2      # 0 above +-pi/2
    assert o["dndphi2"].shape == (2, 24) and o["dndphi2"].mean() == pytest.approx(1.0)
    # sampling errors, Poisson: ~125 pions per 0.25 bin per sample, so the error of the 4-sample
    # mean of dN/deta is about sqrt(125) / sqrt(4) / 0.25
    err = o["dnch_deta_err"][:, centre]
    assert err.shape == o["dnch_deta"][:, centre].shape
    assert np.median(err) == pytest.approx(np.sqrt(125) / 2 / 0.25, rel=0.5)
    assert np.all(o["meanpt_err"][:, 0] > 0) and o["spectra_err"].shape == o["spectra"].shape
    np.testing.assert_allclose(o["sm_v2"], [0.10, 0.05])
    np.testing.assert_allclose(o["sm_psi2"], [0.3, -0.5])
    np.testing.assert_allclose(o["surface"]["energy_ratio"], [1.0, 1.01])


def test_load_source_cache_and_paired(tmp_path):
    da, db = tmp_path / "MUSIC", tmp_path / "FNO"
    da.mkdir()
    db.mkdir()
    _file(da / "A_hadrons.h5", "A.h5", [(0.1, 0.3), (0.05, 0.0), (0.02, 1.0)])
    _file(da / "B_hadrons.h5", "B.h5", [(0.1, 0.3), (0.05, 0.0), (0.02, 1.0)])
    _file(db / "A_pred_hadrons.h5", "A_pred.h5", [(0.1, 0.3), (0.05, 0.0)])
    import h5py
    with h5py.File(db / "A_pred_hadrons.h5", "a") as f:        # a prediction names its source
        f.attrs["evolution_source_file"] = "/somewhere/A.h5"
    a, b = load_source(da), load_source(db)
    assert (da / "observables_cache.pkl").exists()
    assert load_source(da)["key"].tolist() == a["key"].tolist()   # from the cache
    import pickle
    with open(da / "observables_cache.pkl", "rb") as fh:          # an old cache is recomputed
        old = pickle.load(fh)
    old["cache_version"] = -1
    with open(da / "observables_cache.pkl", "wb") as fh:
        pickle.dump(old, fh)
    import os
    os.utime(da / "observables_cache.pkl")
    assert load_source(da)["cache_version"] != -1
    pa, pb = paired(a, b)
    assert pa["key"].tolist() == pb["key"].tolist() == ["A.h5:0", "A.h5:1"]
    assert pa["dnch_deta"].shape == (2, len(ETA_EDGES) - 1)
    assert pa["surface"]["energy_ratio"].shape == (2,)
    assert len(a["key"]) == 6 and a["sm_pt"].shape == (30,)      # two files: the grid once
    assert a["sm_vn_pt"][2].shape == (6, 30)
