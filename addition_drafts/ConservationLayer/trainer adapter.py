"""
trainer_adapter.py
==================
Make CausalLogLoLoss + FireballMask compatible with neuralop's Trainer.

Why an adapter is needed
------------------------
neuralop 2.0's Trainer drives the loop itself. Per the source:

    out  = self.model(**sample)                 # model gets the batch dict
    loss += training_loss(out, **sample)        # loss(out, x=..., y=...)
    ...
    loss.backward()

Two hard constraints follow:

  1. CALL SIGNATURE.  The training loss is called as ``loss(out, **sample)``.
     The first positional arg is the model output; the ground truth arrives as
     the keyword ``y`` (whatever the dataset names it), NOT as a positional
     ``target``. Any extra batch keys (``x``, grids, metadata) are also passed
     as kwargs and must be tolerated.

  2. RETURN TYPE.  The Trainer does ``loss += training_loss(...)`` then
     ``loss.backward()``. The loss MUST return a bare scalar tensor — not the
     ``(total, breakdown)`` tuple our CausalLogLoLoss.forward returns.

On top of that, the fireball mask depends on BOTH the prediction (detached)
and the target at runtime. Outside the Trainer we computed it by hand between
the forward pass and the loss call. The Trainer exposes no such hook, so the
mask must be built INSIDE the loss, from ``out`` and ``sample['y']``.

This module provides that wrapper. It owns a FireballMask, builds the mask on
every call, delegates to CausalLogLoLoss, stashes the breakdown for logging,
and returns the scalar the Trainer expects.

Warm-up note
------------
CausalLogLoLoss's warm-up schedule needs ``set_epoch(epoch)`` once per epoch.
neuralop 2.0's Trainer has NO callback system — ``on_epoch_start(epoch)`` is a
stub METHOD on the Trainer, meant to be overridden by subclassing. So the way
to advance the schedule is a tiny Trainer subclass (``EpochSyncTrainer`` below)
that forwards the epoch to the loss. Without it the loss stays frozen at
epoch 0 (L²-only) for the whole run.

Usage
-----
    from fireball_mask import FireballMask
    from combined_causal_loglo_loss import CausalLogLoLoss
    from trainer_adapter import TrainerMaskedLoss, EpochSyncTrainer

    base = CausalLogLoLoss(alpha_spectral=0.001, alpha_h1=0.03,
                           warmup_epochs=20)
    masker = FireballMask(epsilon=1e-3, smooth_sigma=1.0)
    train_loss = TrainerMaskedLoss(base, masker, target_key="y")

    # Trainer subclass that syncs the warm-up schedule each epoch.
    trainer = EpochSyncTrainer(
        managed_losses=[train_loss],
        model=model, n_epochs=100, device=device,
    )
    trainer.train(
        train_loader=train_loader,
        test_loaders={"test": test_loader},
        optimizer=optimizer,
        scheduler=scheduler,
        training_loss=train_loss,
        eval_losses={"l2": train_loss.as_eval("lp"),
                     "h1": train_loss.as_eval("h1")},
    )

If you don't use the warm-up schedule (warmup_epochs=0), a plain
``neuralop.training.Trainer`` works directly with ``train_loss`` as the
``training_loss`` — no subclass needed.

Important: the Trainer warns if the training loss has ``reduction != 'sum'``
because it accumulates across batches. CausalLogLoLoss already sums over
batch·channel in every term, so this wrapper advertises ``reduction='sum'``
to silence that check and keep accumulation correct.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Training-loss wrapper
# ─────────────────────────────────────────────────────────────────────────────


class TrainerMaskedLoss(nn.Module):
    """
    Adapter exposing CausalLogLoLoss + FireballMask under the neuralop Trainer
    contract: ``__call__(out, **sample) -> scalar tensor``.

    Parameters
    ----------
    base_loss : CausalLogLoLoss
        The three-term masked loss. Its ``forward`` returns (total, breakdown).
    masker : FireballMask | None
        Builds the (B, 1, X, Y, Z, T) mask from (out, target). If None, the
        wrapper runs the unmasked path (still fixes signature + return type).
    target_key : str
        Key under which the ground truth lives in the batch dict. neuralop
        datasets conventionally use ``"y"``.
    detach_pred_for_mask : bool
        Detach the prediction before mask construction (default True), so no
        gradient flows through the support estimate. Matches the standalone
        FireballMask usage.

    Notes
    -----
    * Returns a SCALAR (``total``), as the Trainer requires.
    * The most recent breakdown dict is kept on ``self.last_breakdown`` for
      logging (the Trainer cannot thread it through, so retrieve it from a
      callback or after a manual step).
    * ``reduction='sum'`` is advertised to satisfy the Trainer's accumulation
      check; CausalLogLoLoss already sums over batch·channel.
    """

    # The Trainer inspects ``training_loss.reduction`` and warns if it is not
    # 'sum'. CausalLogLoLoss sums across batch·channel, so declare 'sum'.
    reduction: str = "sum"

    def __init__(
        self,
        base_loss: nn.Module,
        masker: nn.Module | None = None,
        target_key: str = "y",
        detach_pred_for_mask: bool = True,
    ):
        super().__init__()
        self.base_loss = base_loss
        self.masker = masker
        self.target_key = target_key
        self.detach_pred_for_mask = detach_pred_for_mask
        self.last_breakdown: dict[str, float] = {}

    # ── Epoch sync (delegates to the base loss warm-up schedule) ──────────

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.base_loss, "set_epoch"):
            self.base_loss.set_epoch(epoch)

    # ── Trainer-facing call ───────────────────────────────────────────────

    def forward(self, out: torch.Tensor, **sample) -> torch.Tensor:
        """
        Trainer contract: positional model output + batch dict as kwargs.

        Pulls the target from ``sample[self.target_key]``, builds the mask,
        delegates to the base loss, stores the breakdown, returns the scalar.
        """
        if self.target_key not in sample:
            raise KeyError(
                f"TrainerMaskedLoss expected target under key "
                f"'{self.target_key}' in the batch; got keys "
                f"{list(sample.keys())}. Set target_key to match your dataset."
            )
        target = sample[self.target_key]

        mask = None
        if self.masker is not None:
            pred_for_mask = out.detach() if self.detach_pred_for_mask else out
            mask = self.masker(pred_for_mask, target)

        total, breakdown = self.base_loss(out, target, mask=mask)
        self.last_breakdown = breakdown
        return total

    # ── Eval-metric views ─────────────────────────────────────────────────

    def as_eval(self, term: str) -> "_MaskedEvalMetric":
        """
        Return a lightweight ``loss(out, **sample) -> scalar`` callable for a
        single term ('lp', 'h1', or 'spectral'), suitable for ``eval_losses``.
        Eval metrics are reported unweighted (no alpha, no warm-up).
        """
        if term not in ("lp", "h1", "spectral"):
            raise ValueError(f"term must be lp/h1/spectral, got {term!r}")
        return _MaskedEvalMetric(self, term)


class _MaskedEvalMetric(nn.Module):
    """Single-term eval metric matching the Trainer's ``loss(out, **sample)``."""

    reduction: str = "sum"

    def __init__(self, parent: TrainerMaskedLoss, term: str):
        super().__init__()
        self.parent = parent
        self.term = term

    def forward(self, out: torch.Tensor, **sample) -> torch.Tensor:
        target = sample[self.parent.target_key]
        mask = None
        if self.parent.masker is not None:
            mask = self.parent.masker(out.detach(), target)
        base = self.parent.base_loss
        if self.term == "lp":
            return base.lp_loss(out, target, mask)
        if self.term == "h1":
            return base.h1_spatial_loss(out, target, mask)
        return base.spectral_loss(out, target, mask)

    @property
    def name(self) -> str:
        return f"masked_{self.term}"


# ─────────────────────────────────────────────────────────────────────────────
# Epoch-sync callback (advances the warm-up schedule)
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Epoch-sync Trainer subclass (advances the warm-up schedule)
# ─────────────────────────────────────────────────────────────────────────────


from neuralop.training.trainer import Trainer as _Trainer


class EpochSyncTrainer(_Trainer):
    """
    neuralop Trainer that forwards the epoch counter to managed losses each
    epoch, so the masked loss's warm-up schedule (H¹ then spectral phase-in)
    advances. This is the correct extension point in neuralop 2.0: the base
    Trainer has no callbacks — ``on_epoch_start`` is a stub method designed to
    be overridden.

    Without this (or an equivalent ``set_epoch`` call), the warm-up schedule
    is frozen at epoch 0 and the loss stays L²-only for the entire run.

    Parameters
    ----------
    managed_losses : list of objects exposing ``set_epoch(epoch)``
        Typically ``[train_loss]``. Eval-metric views need no syncing
        (they are unweighted), so only the training loss must be listed.
    *args, **kwargs : forwarded verbatim to neuralop.training.Trainer.
    """

    def __init__(self, managed_losses=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._managed_losses = list(managed_losses or [])

    def on_epoch_start(self, epoch):
        # Preserve the base behavior (sets self.epoch) then sync the losses.
        super().on_epoch_start(epoch)
        for loss in self._managed_losses:
            if hasattr(loss, "set_epoch"):
                loss.set_epoch(epoch)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Self-test: simulate the Trainer's exact calling convention
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    from fireball_mask import FireballMask
    from combined_causal_loglo_loss import CausalLogLoLoss

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    B, C, X, Y, Z, T = 2, 1, 16, 16, 8, 16
    target = torch.randn(B, C, X, Y, Z, T, device=device)
    out = (target + 0.3 * torch.randn_like(target)).requires_grad_(True)
    # The Trainer's `sample` dict: ground truth under 'y', plus an extra key.
    sample = {"y": target, "x": torch.randn_like(target)}

    base = CausalLogLoLoss(alpha_spectral=0.001, alpha_h1=0.03, warmup_epochs=4)
    masker = FireballMask(epsilon=0.5, smooth_sigma=1.0).to(device)
    train_loss = TrainerMaskedLoss(base, masker, target_key="y").to(device)

    # ── Test 1: Trainer call signature + scalar return + accumulation ──────
    print("── Test 1: loss(out, **sample) returns an accumulable scalar ──")
    loss = 0.0
    loss += train_loss(out, **sample)          # exactly the Trainer's line
    assert torch.is_tensor(loss) and loss.ndim == 0, "must return a scalar"
    loss.backward()
    assert out.grad is not None and torch.isfinite(out.grad).all()
    print(f"  scalar={loss.item():.4f}, breakdown keys="
          f"{sorted(train_loss.last_breakdown)} ✓\n")

    # ── Test 2: tolerates extra kwargs, errors clearly on missing target ───
    print("── Test 2: kwargs tolerance + clear error on missing target ──")
    _ = train_loss(out, y=target, x=sample["x"], grid=torch.zeros(1))
    try:
        train_loss(out, x=sample["x"])         # no 'y'
        raise AssertionError("should have raised KeyError")
    except KeyError as e:
        print(f"  missing-target KeyError raised correctly ✓")
    print()

    # ── Test 3: EpochSyncTrainer.on_epoch_start advances warm-up ───────────
    print("── Test 3: EpochSyncTrainer syncs warm-up via on_epoch_start ──")
    import torch.nn as _nn
    dummy_model = _nn.Identity()
    synctrainer = EpochSyncTrainer(
        managed_losses=[train_loss],
        model=dummy_model, n_epochs=10, device="cpu", verbose=False,
    )
    assert isinstance(synctrainer, _Trainer), "must subclass neuralop Trainer"
    seen = []
    for epoch in [0, 2, 4, 8]:
        synctrainer.on_epoch_start(epoch)      # the real overridden hook
        _ = train_loss(out, **sample)
        bd = train_loss.last_breakdown
        seen.append((epoch, bd["h1_weighted"], bd["spectral_weighted"]))
        print(f"  epoch={epoch}: h1_w={bd['h1_weighted']:.4f}, "
              f"sp_w={bd['spectral_weighted']:.6f}")
    assert synctrainer.epoch == 8, "base on_epoch_start must still set epoch"
    assert seen[0][1] == 0.0, "H¹ should be off at epoch 0"
    assert seen[-1][1] > 0.0, "H¹ should be active by epoch 8"
    assert seen[-1][2] > 0.0, "spectral should be active by epoch 8"
    print("  warm-up advances through the Trainer subclass ✓\n")

    # ── Test 4: eval-metric views ──────────────────────────────────────────
    print("── Test 4: as_eval single-term metrics ───────────────────────")
    for term in ("lp", "h1", "spectral"):
        m = train_loss.as_eval(term)
        v = m(out, **sample)
        assert torch.is_tensor(v) and v.ndim == 0
        print(f"  eval[{term}] = {v.item():.4f}  (name={m.name})")
    print("  eval metrics OK ✓\n")

    # ── Test 5: reduction advertised as 'sum' (Trainer accumulation check) ─
    print("── Test 5: reduction attribute ───────────────────────────────")
    assert train_loss.reduction == "sum", "Trainer expects reduction='sum'"
    print("  reduction='sum' advertised ✓\n")

    print("All tests passed. ✓")
