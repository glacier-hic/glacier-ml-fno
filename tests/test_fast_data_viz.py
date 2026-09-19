"""Gates for the visualisation layer and the notebook it backs.

Rendering is checked under the Agg backend, so this needs no display.  The point is not that the
pictures look nice -- it is that EventBrowser reads the schema correctly, stays lazy, and that
every figure the notebook can ask for actually builds.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "loc_libs"))

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
h5py = pytest.importorskip("h5py")

import matplotlib.pyplot as plt          # noqa: E402

from fast_data import viz, writer        # noqa: E402

NX = NY = 10
NZ, NT, NEV = 6, 9, 2


@pytest.fixture
def sample(tmp_path):
    """A two-event file with a source group, shaped like a real run."""
    attrs = writer.grid_attrs(NX, NY, NZ, 0.5, 0.5, 0.5, tau_min=0.6, dtau=0.1, choose_ntau=NT)
    path = str(tmp_path / "viz.h5")
    rng = np.random.default_rng(0)
    drops = np.array([[0.6, 0.5, -0.5, 0.3, 12.0, 4.0, 1.0, 2.0]])
    with writer.FnoH5Writer(path, attrs, NEV, force=True, write_source=True,
                            extra_attrs={"generator": "fast_data", "proj": "Au", "targ": "Au",
                                         "liquefier_tau_delay": 0.5}) as w:
        for i in range(NEV):
            a = np.zeros((4, NX, NY, NZ, NT), dtype=np.float32)
            nfo = 6 + i
            for t in range(nfo - 1):
                a[0, ..., t] = rng.random((NX, NY, NZ)) * (5.0 - 0.5 * t) + 0.1
                a[1:4, ..., t] = (rng.random((3, NX, NY, NZ)) - 0.5) * 0.6
            S = np.zeros_like(a)
            S[0, ..., 2] = 1.0
            w.append_event(i, a, nfo, 0.6 + (nfo - 1) * 0.1, S_ev=S,
                           P_cart=np.ones((NT, 4)), droplets=drops,
                           diag={"b": 7.0 + i, "npart": 100 - 10 * i, "ncoll": 180})
    return path


def test_browser_reads_the_schema(sample):
    with viz.EventBrowser(sample) as br:
        assert (br.nevents, br.ntau) == (NEV, NT)
        assert (br.nx, br.ny, br.neta) == (NX, NY, NZ)
        # the axes must be reconstructed from the attributes, not guessed
        assert br.x[0] == pytest.approx(-0.5 * (NX - 1) * 0.5)
        assert br.tau[0] == pytest.approx(0.6)
        assert br.tau[1] - br.tau[0] == pytest.approx(0.1)
        assert br.has_source
        # live == ntau_freezeout - 1, the measured MUSIC convention
        assert [br.live(i) for i in range(NEV)] == [int(n) - 1 for n in br.ntau_fo]
        assert "Au+Au" in viz._title(br, 0) and "b = 7.00 fm" in viz._title(br, 0)


def test_browser_is_lazy(sample):
    """One frame at a time: a multi-GiB file has to be browsable without loading it."""
    with viz.EventBrowser(sample) as br:
        f = br.frame(0, 3)
        assert f.shape == (4, NX, NY, NZ)
        assert br.frame(0, 3, channel=0).shape == (NX, NY, NZ)
        assert br.source_frame(0, 2, 0).shape == (NX, NY, NZ)
        assert br.droplets(0).shape == (1, 8)


def test_summary_and_describe(sample):
    with viz.EventBrowser(sample) as br:
        s = br.summary()
        for k in ("event", "ntau_freezeout", "tau_freezeout", "b", "npart"):
            assert k in s and len(s[k]) == NEV
        text = br.describe()
        assert "2 events" in text and "tau" in text


@pytest.mark.parametrize("channel", [0, 1, 3])
def test_plot_slice_builds(sample, channel):
    with viz.EventBrowser(sample) as br:
        fig = br.plot_slice(event=0, itau=2, ieta=NZ // 2, channel=channel)
        assert len(fig.axes) >= 3
        plt.close(fig)


def test_plot_slice_handles_the_edges(sample):
    """Frame 0, the last frame, and a frame past freeze-out must all render."""
    with viz.EventBrowser(sample) as br:
        for itau in (0, NT - 1, int(br.ntau_fo[0])):
            fig = br.plot_slice(event=0, itau=itau, ieta=0)
            plt.close(fig)
        fig = br.plot_slice(event=0, itau=2, ieta=NZ // 2, show_source=True)
        plt.close(fig)
        fig = br.plot_slice(event=0, itau=2, ieta=NZ // 2, log=True)
        plt.close(fig)


def test_flow_mask_hides_vacuum_cells():
    """Arrows in near-vacuum cells say nothing about the fluid -- |v| there runs to the solver's
    cap -- and drawing them buries the ones that mean something."""
    e = np.array([[10.0, 1.0], [1e-9, 0.0]])
    keep = viz.flow_mask(e, floor=1e-3)
    assert keep.tolist() == [[True, True], [False, False]]
    assert viz.flow_mask(e, floor=0.5).tolist() == [[True, False], [False, False]]
    assert viz.flow_mask(np.zeros((2, 2))).sum() == 0        # an all-zero frame masks everything
    assert viz.flow_mask(np.array([])).size == 0             # and an empty one does not divide by 0


def test_quiver_is_drawn_and_respects_the_floor(sample):
    with viz.EventBrowser(sample) as br:
        fig = br.plot_slice(event=0, itau=2, quiver_floor=1e-3)
        assert [c for c in fig.axes[0].collections if hasattr(c, "U")], "no quiver was drawn"
        plt.close(fig)
        plt.close(br.plot_slice(event=0, itau=2, quiver=False))


def test_plot_evolution_and_initial_state(sample):
    with viz.EventBrowser(sample) as br:
        fig = br.plot_evolution(event=1, n_frames=4)
        plt.close(fig)
        fig = br.plot_initial_state(event=0)
        assert len(fig.axes) >= 2
        plt.close(fig)


def test_plot_initial_state_does_not_call_show_under_agg(sample):
    """plot_initial_state used to call plt.show() unconditionally, which warns under a
    non-interactive backend and draws twice in a notebook."""
    import warnings
    with viz.EventBrowser(sample) as br:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = br.plot_initial_state(event=0)
            plt.close(fig)
        assert not [w for w in caught if "non-interactive" in str(w.message)]


def test_browser_opens_a_file_without_a_source_group(tmp_path):
    attrs = writer.grid_attrs(NX, NY, NZ, 0.5, 0.5, 0.5, tau_min=0.6, dtau=0.1, choose_ntau=NT)
    path = str(tmp_path / "nosrc.h5")
    with writer.FnoH5Writer(path, attrs, 1, force=True, write_source=False) as w:
        a = np.zeros((4, NX, NY, NZ, NT), dtype=np.float32)
        a[0, ..., :4] = 1.0
        w.append_event(0, a, 5, 1.0)
    with viz.EventBrowser(path) as br:
        assert not br.has_source
        assert br.droplets(0) is None
        assert br.source_frame(0, 1) is None
        plt.close(br.plot_slice(event=0, itau=1))
