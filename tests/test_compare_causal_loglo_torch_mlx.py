"""Cross-backend parity: torch CausalFNO4D / CausalFNO4DTauEta / LogLoTauEta vs MLX.

Transfers weights from a torch model into its MLX twin and asserts the forward
passes agree. Modelled on ``tests/test_weight_transfer.py`` rather than
``tests/test_compare_torch_mlx.py``: failures here must FAIL, not turn into skips.

Tolerances follow PORTING_NOTES.md §7 — 1e-3 absolute through a float32 FFT chain
is the documented bar, and 1e-6 for purely real per-weight comparisons. Measured
headroom on these models is ~5e-7 relative, so the relative assertion below is
the tighter, more informative one.

Both ``factorization=None`` and ``factorization='tucker'`` sources are covered:
the MLX SpectralConvND is dense-only, and the Tucker path is densified on load by
``weight_transfer._get_complex_weight``, which is exact.

Run: python -m pytest tests/test_compare_causal_loglo_torch_mlx.py -v
"""

import warnings

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

_NEURALOP = Path(__file__).resolve().parent.parent / "external" / "neuraloperator-4d-2.0.0"
if str(_NEURALOP) not in sys.path:
    sys.path.insert(0, str(_NEURALOP))

warnings.filterwarnings("ignore", message=".*metadata.*")

from neuralop.models import CausalFNO4D as TCausal  # noqa: E402
from neuralop.models import CausalFNO4DTauEta as TCausalTE  # noqa: E402
from neuralop.models import LogLoTauEta as TLogLo  # noqa: E402

from neuralop_mlx.models import CausalFNO4D as MCausal  # noqa: E402
from neuralop_mlx.models import CausalFNO4DTauEta as MCausalTE  # noqa: E402
from neuralop_mlx.models import LogLoTauEta as MLogLo  # noqa: E402
from neuralop_mlx.weight_transfer import (  # noqa: E402
    load_causal_fno4d_from_torch,
    load_loglo_from_torch,
)

GRID = dict(tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125)
FACTORIZATIONS = [(None, 1.0), ("tucker", 0.5)]
FACT_IDS = ["dense", "tucker"]

# PORTING_NOTES.md §7: 1e-3 is the documented floor for a float32 FFT chain.
ABS_BAR = 1e-3
REL_BAR = 1e-5


def _compare(tm, mm, x, **coords):
    tm.eval()
    with torch.no_grad():
        t_kw = {k: torch.from_numpy(v) for k, v in coords.items()}
        yt = tm(torch.from_numpy(x), **t_kw).numpy()
    mm.train(False)
    m_kw = {k: mx.array(v) for k, v in coords.items()}
    ym = np.array(mm(mx.array(x), **m_kw))
    assert yt.shape == ym.shape, f"{yt.shape} != {ym.shape}"
    diff = np.abs(yt - ym).max()
    rel = diff / max(np.abs(yt).max(), 1e-12)
    assert diff < ABS_BAR, f"max abs diff {diff:.3e} exceeds {ABS_BAR:.0e}"
    assert rel < REL_BAR, f"max rel diff {rel:.3e} exceeds {REL_BAR:.0e}"
    return rel


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


class TestCausalFNO4D:
    @pytest.mark.parametrize("fac,rank", FACTORIZATIONS, ids=FACT_IDS)
    def test_forward_parity(self, fac, rank):
        t = TCausal(4, 2, 6, (4, 4, 4), n_layers=3, factorization=fac, rank=rank)
        m = MCausal(4, 2, 6, (4, 4, 4), n_layers=3)
        load_causal_fno4d_from_torch(t, m)
        _compare(t, m, np.random.randn(1, 4, 8, 8, 8, 16).astype(np.float32))

    @pytest.mark.parametrize("n_layers", [1, 4])
    def test_depth_variants(self, n_layers):
        t = TCausal(3, 3, 5, (4, 4, 2), n_layers=n_layers, factorization=None)
        m = MCausal(3, 3, 5, (4, 4, 2), n_layers=n_layers)
        load_causal_fno4d_from_torch(t, m)
        _compare(t, m, np.random.randn(1, 3, 8, 8, 4, 8).astype(np.float32))

    def test_transfer_from_a_checkpoint_file(self, tmp_path):
        t = TCausal(4, 2, 6, (4, 4, 4), n_layers=2, factorization="tucker", rank=0.5)
        path = tmp_path / "causal.pt"
        torch.save(t.state_dict(), path)
        m = MCausal(4, 2, 6, (4, 4, 4), n_layers=2)
        load_causal_fno4d_from_torch(str(path), m)
        _compare(t, m, np.random.randn(1, 4, 8, 8, 8, 8).astype(np.float32))

    def test_mismatched_architecture_raises(self):
        t = TCausal(4, 2, 6, (4, 4, 4), n_layers=3, factorization=None)
        m = MCausal(4, 2, 6, (4, 4, 4), n_layers=2)      # one block short
        with pytest.raises((KeyError, ValueError)):
            load_causal_fno4d_from_torch(t, m)


class TestCausalFNO4DTauEta:
    @pytest.mark.parametrize("fac,rank", FACTORIZATIONS, ids=FACT_IDS)
    def test_forward_parity_stored_grid(self, fac, rank):
        t = TCausalTE(4, 2, 6, (4, 4, 4), n_layers=3, factorization=fac, rank=rank,
                      **GRID)
        m = MCausalTE(4, 2, 6, (4, 4, 4), n_layers=3, **GRID)
        load_causal_fno4d_from_torch(t, m)
        _compare(t, m, np.random.randn(1, 4, 8, 8, 8, 16).astype(np.float32))

    def test_forward_parity_explicit_grid(self):
        t = TCausalTE(4, 2, 6, (4, 4, 4), n_layers=2, factorization=None, **GRID)
        m = MCausalTE(4, 2, 6, (4, 4, 4), n_layers=2, **GRID)
        load_causal_fno4d_from_torch(t, m)
        _compare(t, m, np.random.randn(1, 4, 8, 8, 8, 16).astype(np.float32),
                 tau=np.linspace(0.58, 2.0, 16).astype(np.float32),
                 eta=np.linspace(-5, 5, 8).astype(np.float32))

    def test_forward_parity_per_sample_tau(self):
        """(B, T) tau — what a Tier-2 per-sample window start produces."""
        t = TCausalTE(4, 2, 6, (4, 4, 4), n_layers=2, factorization=None, **GRID)
        m = MCausalTE(4, 2, 6, (4, 4, 4), n_layers=2, **GRID)
        load_causal_fno4d_from_torch(t, m)
        base = np.linspace(0.58, 2.0, 16).astype(np.float32)
        _compare(t, m, np.random.randn(2, 4, 8, 8, 8, 16).astype(np.float32),
                 tau=np.stack([base, base + 0.37]).astype(np.float32),
                 eta=np.linspace(-5, 5, 8).astype(np.float32))


class TestLogLoTauEta:
    @pytest.mark.parametrize("fac,rank", FACTORIZATIONS, ids=FACT_IDS)
    @pytest.mark.parametrize("causal", [False, True], ids=["markovian", "causal"])
    def test_forward_parity(self, fac, rank, causal):
        kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                  n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=2,
                  causal=causal, **GRID)
        t = TLogLo(factorization=fac, rank=rank, **kw)
        m = MLogLo(**kw)
        load_loglo_from_torch(t, m)
        _compare(t, m, np.random.randn(1, 4, 16, 16, 8, 5).astype(np.float32))

    def test_forward_parity_with_delta_tau(self):
        kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                  n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=2,
                  use_delta_tau=True, **GRID)
        t = TLogLo(factorization=None, **kw)
        m = MLogLo(**kw)
        load_loglo_from_torch(t, m)
        _compare(t, m, np.random.randn(1, 4, 16, 16, 8, 5).astype(np.float32))

    def test_forward_parity_explicit_grid(self):
        kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                  n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=2,
                  **GRID)
        t = TLogLo(factorization=None, **kw)
        m = MLogLo(**kw)
        load_loglo_from_torch(t, m)
        _compare(t, m, np.random.randn(1, 4, 16, 16, 8, 5).astype(np.float32),
                 tau=np.linspace(0.58, 1.1, 5).astype(np.float32),
                 eta=np.linspace(-5, 5, 8).astype(np.float32))

    # The 2x2 of PLAN_LogLo_CNO.md §5a, times both branch-combination modes.
    # This is the matrix that would have caught the branch_sum divergence
    # immediately: after torch switched its default from 'sum' to 'mean' (D5) and
    # MLX had not, the plain parity test failed at max|Δ| = 3.8 — a gross
    # disagreement, not numerical drift.
    @pytest.mark.parametrize("use_local,use_hfp", [
        (False, False), (True, False), (False, True), (True, True)],
        ids=["A_global_only", "B_local", "C_hfp", "D_all_three"])
    @pytest.mark.parametrize("branch_sum", ["mean", "sum"])
    def test_forward_parity_across_the_2x2_and_branch_sum(self, use_local,
                                                          use_hfp, branch_sum):
        kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                  n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=2,
                  use_local_branch=use_local, use_hfp_branch=use_hfp,
                  branch_sum=branch_sum, **GRID)
        t = TLogLo(factorization=None, **kw)
        m = MLogLo(**kw)
        load_loglo_from_torch(t, m)
        _compare(t, m, np.random.randn(1, 4, 16, 16, 8, 5).astype(np.float32))

    def test_branch_sum_default_agrees_with_torch(self):
        """Both sides must default to the same combination rule. They diverged
        once already, silently, when torch changed its default."""
        kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                  n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=1,
                  **GRID)
        assert MLogLo(**kw).branch_sum == TLogLo(factorization=None, **kw).branch_sum

    def test_parameter_counts_match_across_the_2x2(self):
        """A disabled branch must cost nothing on either side, or the factorial
        is not comparing what it claims to."""
        from mlx.utils import tree_flatten
        for use_local, use_hfp in [(False, False), (True, False),
                                   (False, True), (True, True)]:
            kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                      n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=2,
                      use_local_branch=use_local, use_hfp_branch=use_hfp, **GRID)
            t = TLogLo(factorization=None, **kw)
            m = MLogLo(**kw)
            n_t = sum(p.numel() for p in t.parameters())
            # MLX stores each complex spectral weight as two float32 arrays.
            n_m = sum(v.size for k, v in tree_flatten(m.parameters())
                      if not k.endswith("weight_i"))
            assert n_t == n_m, (use_local, use_hfp, n_t, n_m)

    def test_transfer_from_a_checkpoint_file(self, tmp_path):
        kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                  n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=2,
                  **GRID)
        t = TLogLo(factorization="tucker", rank=0.5, **kw)
        path = tmp_path / "loglo.pt"
        torch.save({"model_state_dict": t.state_dict()}, path)
        m = MLogLo(**kw)
        load_loglo_from_torch(str(path), m)
        _compare(t, m, np.random.randn(1, 4, 16, 16, 8, 5).astype(np.float32))


class TestPerWeightEquality:
    """Purely real parameters should match to 1e-6, not merely 1e-3."""

    def test_loglo_weights_match(self):
        kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                  n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=2,
                  **GRID)
        t = TLogLo(factorization=None, **kw)
        m = MLogLo(**kw)
        load_loglo_from_torch(t, m)
        sd = t.state_dict()
        pairs = [
            ("lift.lin.weight", m.lift.lin.weight),
            ("blocks.0.global_skip.lin.weight", m.blocks[0].global_skip.lin.weight),
            ("blocks.0.global_mlp.net.0.lin.weight", m.blocks[0].global_mlp.fc1.lin.weight),
            ("blocks.0.global_mlp.net.2.lin.weight", m.blocks[0].global_mlp.fc2.lin.weight),
            ("blocks.0.global_gate.weight", m.blocks[0].global_gate.weight),
            ("proj.0.lin.weight", m.proj.fc1.lin.weight),
            ("proj.2.lin.weight", m.proj.fc2.lin.weight),
            ("tau_biases.0.proj.weight", m.tau_biases[0].proj.weight),
        ]
        for key, arr in pairs:
            ref = sd[key].detach().numpy()
            got = np.array(arr)
            assert ref.shape == got.shape, f"{key}: {ref.shape} != {got.shape}"
            assert np.abs(ref - got).max() < 1e-6, key

    def test_branch_mlp_stages_are_not_swapped(self):
        """torch's Sequential puts GELU at index 1, so the Linears are net.0 and
        net.2. Mapping net.2 to fc1 would copy one stage into both slots and this
        assertion is what notices."""
        kw = dict(in_channels=4, out_channels=4, hidden_channels=8,
                  n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4), n_layers=1,
                  **GRID)
        t = TLogLo(factorization=None, **kw)
        m = MLogLo(**kw)
        load_loglo_from_torch(t, m)
        f1 = np.array(m.blocks[0].global_mlp.fc1.lin.weight)
        f2 = np.array(m.blocks[0].global_mlp.fc2.lin.weight)
        assert np.abs(f1 - f2).max() > 0, "fc1 and fc2 received identical weights"
