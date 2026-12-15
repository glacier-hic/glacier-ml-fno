"""glacierfno/repad_h5.py (vendored from js-contrib) and glacierfno/h5_inspect.py.

Synthetic single and pair files with a growable tau axis, as PyJetscape / FastHydro /
fast_data write them, plus a pre-allocated one as convert_root_to_hdf5 writes it.
Needs only h5py and numpy.
"""

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(__file__)

h5py = pytest.importorskip("h5py")

pytest.importorskip("pyglacier.evolution_layout")

from glacierfno import h5_inspect                                         # noqa: E402
from glacierfno.data.dataset import live_tau_lengths                 # noqa: E402
from glacierfno.data.evolution_array import EvolutionArray           # noqa: E402
from glacierfno.repad_h5 import main, repad_to, tau_datasets         # noqa: E402

SP = (4, 3, 3, 2)                                          # (nFeatures, nx, ny, neta)


def _write(path, T, lives, *, pair=True, growable=True, tau_attr=True, nx=SP[1]):
    """One event per entry of `lives` = (live_jet, live_bg); frames past a lifetime unwritten."""
    n = len(lives)
    sp = (SP[0], nx) + SP[2:]
    maxshape = (None,) + sp + ((None,) if growable else (T,))
    with h5py.File(path, "w") as f:
        f.attrs.update(nevents=n, choose_ntau=T, nFeatures=4, nx=nx, ny=SP[2], neta=SP[3],
                       tau_min=0.4, dtau=0.1, eta_min=-0.5, deta=1.0,
                       x_min=-1.0, dx=1.0, y_min=-1.0, dy=1.0)
        names = ("arr", "arr_bg") if pair else ("arr",)
        for leg, name in enumerate(names):
            ds = f.create_dataset(name, (n,) + sp + (T,), dtype="f4", maxshape=maxshape,
                                  chunks=(1,) + sp + (1,))
            if tau_attr:
                ds.attrs["tau_axis"] = 5
            for i, lv in enumerate(lives):
                for t in range(lv[leg]):
                    ds[i, ..., t] = 1.0
            sfx = "" if name == "arr" else "_bg"
            f[f"ntau_freezeout{sfx}"] = np.array([lv[leg] for lv in lives], np.int32)
            f[f"tau_freezeout{sfx}"] = np.array([0.4 + 0.1 * lv[leg] for lv in lives], "f4")


def _load(paths, **kw):
    """EvolutionArray(paths, **kw).load(), with the files closed again on return."""
    return EvolutionArray(paths, **kw).load()


def test_repad_pair_and_single_then_load(tmp_path):
    p1, p2, p3 = (str(tmp_path / n) for n in ("a.h5", "b.h5", "c.h5"))
    _write(p1, 6, [(6, 5)])
    _write(p2, 9, [(9, 7), (8, 8)])
    _write(p3, 4, [(4, 4)], pair=False)                   # a single (H5BulkWriter-like) file
    padded = _load([p1, p2], key="arr_bg")               # EvolutionArray pads: no repad needed
    assert padded.shape == (3,) + SP + (9,)
    size_before = os.path.getsize(p1)

    target, changed = repad_to([p1, p2, p3], verbose=False)
    assert target == 9 and sorted(changed) == sorted([p1, p3])
    assert os.path.getsize(p1) <= size_before + 4096      # metadata only
    with h5py.File(p1) as f:
        assert f["arr"].shape[-1] == f["arr_bg"].shape[-1] == 9
        assert int(f.attrs["choose_ntau"]) == 9
        np.testing.assert_array_equal(f["arr_bg"][0, ..., 5:], 0.0)   # reads as 0.0

    ea = EvolutionArray([p1, p2], key="arr_bg", unique_bg=None)
    assert ea.shape == (3,) + SP + (9,) and ea.file_ntau == [9, 9]
    np.testing.assert_array_equal(ea.load(), padded)     # repadding changes no value
    np.testing.assert_array_equal(ea.freezeout()[0], [5, 7, 8])
    np.testing.assert_array_equal(live_tau_lengths(ea), [5, 7, 8])
    ea = EvolutionArray([p1, p2, p3])                     # pair jet legs + single file
    np.testing.assert_array_equal(live_tau_lengths(ea), [6, 9, 8, 4])


def test_pinned_target_and_dry_run(tmp_path):
    p = str(tmp_path / "a.h5")
    _write(p, 5, [(5, 4)])
    target, changed = repad_to([p], choose_ntau=12, dry_run=True, verbose=False)
    assert (target, changed) == (12, [p])
    with h5py.File(p) as f:
        assert f["arr"].shape[-1] == 5                    # untouched
    repad_to([p], choose_ntau=12, verbose=False)
    assert repad_to([p], choose_ntau=12, verbose=False) == (12, [])   # idempotent


def test_refuses_shrink_dims_and_pinned_files(tmp_path):
    a, b, c = (str(tmp_path / n) for n in ("a.h5", "b.h5", "c.h5"))
    _write(a, 8, [(8, 8)])
    with pytest.raises(ValueError, match="Shrinking"):
        repad_to([a], choose_ntau=6, verbose=False)
    _write(b, 8, [(8, 8)], nx=5)
    with pytest.raises(ValueError, match="disagree"):
        repad_to([a, b], verbose=False)
    _write(c, 4, [(4, 4)], growable=False)                # convert_root_to_hdf5-style
    with pytest.raises(ValueError, match="not growable"):
        repad_to([a, c], verbose=False)


def test_legacy_names_without_tau_axis_attr(tmp_path):
    p = str(tmp_path / "a.h5")
    _write(p, 5, [(5, 3)], tau_attr=False)                # FastHydro files predating tau_axis
    with h5py.File(p) as f:
        assert tau_datasets(f) == [("arr", 5), ("arr_bg", 5)]
    repad_to([p], choose_ntau=7, verbose=False)
    with h5py.File(p) as f:
        assert f["arr"].shape[-1] == f["arr_bg"].shape[-1] == 7


def test_cli(tmp_path, capsys):
    a, b = str(tmp_path / "a.h5"), str(tmp_path / "b.h5")
    _write(a, 5, [(5, 5)])
    _write(b, 7, [(7, 6)])
    assert main([a, b, "--dry-run"]) == 0
    assert "would be updated" in capsys.readouterr().out
    assert main([a, b]) == 0
    assert "choose_ntau = 7; 1 of 2" in capsys.readouterr().out
    assert main([a, "--choose-ntau", "3"]) == 1           # shrink -> clean error, no trace
    assert "error:" in capsys.readouterr().err


def test_h5_inspect_runs_on_pair_file(tmp_path):
    # as a script, the way it is used; h5_inspect binds sys.stdout at import, so
    # in-process capture misses most of its output
    import subprocess
    p = str(tmp_path / "a.h5")
    _write(p, 5, [(5, 4)])
    r = subprocess.run([sys.executable, h5_inspect.__file__, p, "--stats"],
                       capture_output=True, text=True, check=True)
    assert "arr_bg" in r.stdout and "ntau_freezeout_bg" in r.stdout
