"""Training loop tests for MLX FNO.

Run with: python -m pytest tests/test_training_mlx.py -v
"""

import numpy as np
import pytest

pytest.importorskip("mlx", reason="MLX runs on Apple silicon only")

import mlx.core as mx
from torch.utils.data import DataLoader, Dataset


class SyntheticFluidDataset(Dataset):
    """Synthetic dataset matching FluidDataset in test_train.py.

    Data shape: (n, in_channels, nx, ny, neta, ntau)
    x: initial field repeated ntau-1 times along last axis
    y: evolution field (tau=1..end)
    """

    def __init__(self, n_samples=8, in_channels=4, nx=8, ny=8, neta=4, ntau=5):
        self.n = n_samples
        self.c = in_channels
        self.T = ntau
        np.random.seed(42)
        # shape: (n, in_channels, nx, ny, neta, ntau) — 4 spatial/temporal dims
        self.data = np.random.randn(n_samples, in_channels, nx, ny, neta, ntau).astype(np.float32)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Matches FluidDataset.__getitem__ from test_train.py
        x_init = self.data[idx, :, :, :, :, :1]          # (c, nx, ny, neta, 1)
        x = np.repeat(x_init, self.T - 1, axis=-1)        # (c, nx, ny, neta, T-1)
        y = self.data[idx, :, :, :, :, 1:self.T]          # (c, nx, ny, neta, T-1)
        return {"x": x, "y": y}


@pytest.fixture
def setup():
    from neuralop_mlx.models import FNO
    from neuralop_mlx.training.losses import H1Loss, LpLoss
    from neuralop_mlx.training.adamw import AdamW

    model = FNO(in_channels=4, out_channels=4, n_modes=[4, 4, 3, 3], hidden_channels=8, n_layers=2)
    optimizer = AdamW(lr=1e-3, weight_decay=1e-4)
    h1loss = H1Loss(d=4)
    l2loss = LpLoss(d=4, p=2)

    ds = SyntheticFluidDataset(n_samples=8)
    train_loader = DataLoader(ds, batch_size=2, shuffle=True)
    test_loader = DataLoader(ds, batch_size=2, shuffle=False)
    test_loaders = {100: test_loader}

    return model, optimizer, h1loss, l2loss, train_loader, test_loaders


class TestTrainer:
    def test_loss_decreases(self, setup):
        """Loss should drop after a few epochs on the same synthetic data."""
        from neuralop_mlx.training.trainer import Trainer

        model, optimizer, h1loss, l2loss, train_loader, test_loaders = setup

        # Evaluate initial loss
        total_init = 0.0
        n = 0
        for batch in train_loader:
            x = mx.array(batch["x"].numpy())
            y = mx.array(batch["y"].numpy())
            loss_val = h1loss(model(x), y)
            mx.eval(loss_val)
            total_init += loss_val.item()
            n += 1
        avg_init = total_init / n

        trainer = Trainer(model=model, n_epochs=5, eval_interval=5, verbose=False)
        trainer.train(
            train_loader=train_loader,
            test_loaders=test_loaders,
            optimizer=optimizer,
            training_loss=h1loss,
            eval_losses={"h1": h1loss, "l2": l2loss},
            save_dir="/tmp/fno_mlx_trainer_test",
            save_best=None,
        )

        total_final = 0.0
        n = 0
        for batch in train_loader:
            x = mx.array(batch["x"].numpy())
            y = mx.array(batch["y"].numpy())
            loss_val = h1loss(model(x), y)
            mx.eval(loss_val)
            total_final += loss_val.item()
            n += 1
        avg_final = total_final / n

        assert avg_final < avg_init, f"Loss did not decrease: {avg_init:.4f} → {avg_final:.4f}"

    def test_checkpoint_roundtrip(self, setup, tmp_path):
        """Saved and loaded model should produce identical outputs."""
        from neuralop_mlx.training.trainer import Trainer
        import mlx.utils

        model, optimizer, h1loss, l2loss, train_loader, test_loaders = setup

        x = mx.array(np.random.randn(1, 4, 8, 8, 4, 4).astype(np.float32))
        out_before = model(x)
        mx.eval(out_before)

        trainer = Trainer(model=model, n_epochs=1, eval_interval=1, verbose=False)
        trainer.checkpoint(tmp_path, name="ckpt")
        trainer.load_checkpoint(tmp_path, name="ckpt")

        out_after = model(x)
        mx.eval(out_after)

        diff = mx.max(mx.abs(out_before - out_after)).item()
        assert diff < 1e-6, f"Checkpoint roundtrip mismatch: max_diff={diff}"


class TestLosses:
    def test_lp_loss_zero_on_identical(self):
        from neuralop_mlx.training.losses import LpLoss
        loss = LpLoss(d=4, p=2)
        x = mx.array(np.random.randn(2, 4, 8, 8, 4, 4).astype(np.float32))
        val = loss(x, x)
        mx.eval(val)
        assert abs(val.item()) < 1e-5

    def test_h1_loss_zero_on_identical(self):
        from neuralop_mlx.training.losses import H1Loss
        loss = H1Loss(d=4)
        x = mx.array(np.random.randn(2, 4, 8, 8, 4, 4).astype(np.float32))
        val = loss(x, x)
        mx.eval(val)
        assert abs(val.item()) < 1e-5

    def test_lp_loss_nonzero_on_different(self):
        from neuralop_mlx.training.losses import LpLoss
        loss = LpLoss(d=4, p=2)
        x = mx.array(np.random.randn(2, 4, 8, 8, 4, 4).astype(np.float32))
        y = mx.zeros_like(x)
        val = loss(x, y)
        mx.eval(val)
        assert val.item() > 0

    def test_h1_loss_positive(self):
        from neuralop_mlx.training.losses import H1Loss
        loss = H1Loss(d=4)
        x = mx.array(np.random.randn(2, 4, 8, 8, 4, 4).astype(np.float32))
        y = mx.zeros_like(x)
        val = loss(x, y)
        mx.eval(val)
        assert val.item() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# End-to-end training for the 4D models (CausalFNO4D*, LogLoTauEta)
# ---------------------------------------------------------------------------

class Test4DModelTraining:
    """One real training step per model, plus a checkpoint round-trip.

    The checkpoint key-count assertion is the test that would have caught the
    ``self._fno`` bug: MLX's ``parameters()`` silently omits underscore-prefixed
    submodule attributes, so a model can train "successfully" while most of it
    never updates and never reaches the checkpoint file.
    """

    GRID = dict(tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125)
    SHAPE = (2, 4, 16, 16, 8, 5)

    def _models(self):
        import mlx.core as mx  # noqa: F401
        from neuralop_mlx.models import (CausalFNO4D, CausalFNO4DTauEta,
                                         FNOTauEta, LogLoTauEta)
        return {
            "CausalFNO4D": CausalFNO4D(4, 4, 8, (4, 4, 3), n_layers=2),
            "CausalFNO4DTauEta": CausalFNO4DTauEta(4, 4, 8, (4, 4, 3), n_layers=2,
                                                   **self.GRID),
            "FNOTauEta": FNOTauEta(4, 4, 8, (4, 4, 3, 2), n_layers=2, **self.GRID),
            "LogLoTauEta": LogLoTauEta(4, 4, 8, (8, 8, 7), patch_size=(8, 8, 4),
                                       n_layers=2, **self.GRID),
        }

    def test_one_training_step_updates_every_parameter(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from neuralop_mlx import AdamW, LpLoss

        for name, model in self._models().items():
            before = {k: mx.array(v) for k, v in tree_flatten(model.parameters())}
            opt = AdamW(lr=1e-2)
            loss_fn = LpLoss(d=4)
            x = mx.random.normal(self.SHAPE)
            y = mx.random.normal(self.SHAPE)

            def fwd(m):
                return loss_fn(m(x), y)

            loss, grads = nn.value_and_grad(model, fwd)(model)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)

            after = dict(tree_flatten(model.parameters()))
            assert bool(mx.isfinite(loss)), f"{name}: non-finite loss"
            unchanged = [k for k in before
                         if float(mx.max(mx.abs(after[k] - before[k]))) == 0.0]
            assert not unchanged, f"{name}: parameters never updated: {unchanged}"

    def test_checkpoint_round_trip_preserves_every_parameter(self, tmp_path):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from neuralop_mlx import Trainer

        for name, model in self._models().items():
            n_params = len(tree_flatten(model.parameters()))
            trainer = Trainer(model=model, n_epochs=1, verbose=False)
            trainer.checkpoint(str(tmp_path), name=name)

            saved = mx.load(str(tmp_path / f"{name}.safetensors"))
            # _tau_max / _eta_max are scalar sidecars, not parameters.
            n_saved = len([k for k in saved if not k.startswith("_")])
            assert n_saved == n_params, (
                f"{name}: checkpoint holds {n_saved} tensors but the model has "
                f"{n_params} parameters — part of the model is invisible to "
                f"parameters(), most likely an underscore-prefixed submodule.")

            model.train(False)
            x = mx.random.normal(self.SHAPE)
            before = model(x)
            mx.eval(before)
            trainer.load_checkpoint(str(tmp_path), name=name)
            after = model(x)
            mx.eval(after)
            assert float(mx.max(mx.abs(before - after))) < 1e-6, name


# ---------------------------------------------------------------------------
# learning-rate schedule: stepped once per epoch, as the PyTorch Trainer does
# ---------------------------------------------------------------------------

def _tiny_setup(n_batches=5):
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(4, 4)

        def __call__(self, x):
            return self.l(x)

    rng = np.random.default_rng(0)
    batches = [{"x": rng.normal(size=(2, 4)).astype("float32"),
                "y": rng.normal(size=(2, 4)).astype("float32")} for _ in range(n_batches)]
    return _M(), batches, (lambda a, b: mx.mean((a - b) ** 2))


def test_cosine_annealing_matches_torch_per_epoch(tmp_path):
    """The MLX Trainer runs epoch k at the rate torch's CosineAnnealingLR(T_max) gives epoch k,
    past T_max too; before, the scheduler was accepted and never used (constant rate)."""
    torch = pytest.importorskip("torch")
    from neuralop_mlx import Trainer, AdamW
    from neuralop_mlx.training import cosine_annealing
    lr0, T_max, n = 8e-3, 4, 10
    p = torch.nn.Parameter(torch.zeros(1))
    topt = torch.optim.SGD([p], lr=lr0)
    tsched = torch.optim.lr_scheduler.CosineAnnealingLR(topt, T_max=T_max)
    want = []
    for _ in range(n):
        want.append(topt.param_groups[0]["lr"])
        topt.step()
        tsched.step()
    model, batches, loss = _tiny_setup()
    opt = AdamW(lr=lr0)
    trainer = Trainer(model=model, n_epochs=n, verbose=False)
    seen = []
    trainer.on_epoch_start = lambda epoch: None
    orig = trainer._train_one_epoch

    def spy(epoch, *a, **k):
        seen.append(float(opt.learning_rate))
        return orig(epoch, *a, **k)

    trainer._train_one_epoch = spy
    trainer.train(batches, {}, opt, scheduler=cosine_annealing(lr0, T_max),
                  training_loss=loss, eval_losses={}, save_dir=tmp_path)
    assert seen == pytest.approx(want, rel=1e-6, abs=1e-12)
    assert seen[0] == pytest.approx(lr0) and seen[T_max] == pytest.approx(0.0, abs=1e-12)


def test_schedule_resumes_from_start_epoch(tmp_path):
    from neuralop_mlx import Trainer, AdamW
    from neuralop_mlx.training import cosine_annealing
    model, batches, loss = _tiny_setup()
    opt = AdamW(lr=1.0)
    sched = cosine_annealing(1.0, 10)
    Trainer(model=model, n_epochs=1, verbose=False).train(
        batches, {}, opt, scheduler=sched, training_loss=loss, eval_losses={},
        save_dir=tmp_path, start_epoch=5)
    assert float(opt.learning_rate) == pytest.approx(sched(5))


def test_step_objects_and_bad_schedulers(tmp_path):
    import mlx.optimizers as optim
    from neuralop_mlx import Trainer, AdamW

    class Stepper:
        n = 0

        def step(self):
            Stepper.n += 1

    model, batches, loss = _tiny_setup()
    Trainer(model=model, n_epochs=3, verbose=False).train(
        batches, {}, AdamW(lr=1e-3), scheduler=Stepper(), training_loss=loss,
        eval_losses={}, save_dir=tmp_path)
    assert Stepper.n == 3
    with pytest.raises(TypeError):
        Trainer(model=model, n_epochs=1, verbose=False).train(
            batches, {}, AdamW(lr=1e-3), scheduler=0.5, training_loss=loss,
            eval_losses={}, save_dir=tmp_path)
    with pytest.raises(ValueError, match="already has a learning-rate schedule"):
        Trainer(model=model, n_epochs=1, verbose=False).train(
            batches, {}, optim.AdamW(learning_rate=optim.cosine_decay(1e-3, 30)),
            scheduler=lambda e: 1e-3, training_loss=loss, eval_losses={},
            save_dir=tmp_path)
