"""Minimal MLX Trainer — mirrors the public interface of neuralop Trainer.

Key differences from PyTorch version:
- Uses mlx.nn.value_and_grad for gradient computation (no .backward())
- mx.eval() must be called to materialise lazy computations
- Checkpoint via mx.save_safetensors / mx.load
- No DDP or wandb (minimal scope)
- Mixed precision: model runs in float32; SpectralConv weight contraction
  can be optionally cast to float16 (handled in SpectralConvND if requested)
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Union

import mlx.core as mx
import mlx.nn as nn
import mlx.utils


class Trainer:
    def __init__(
        self,
        *,
        model,
        n_epochs: int,
        device: str = "gpu",
        eval_interval: int = 1,
        verbose: bool = True,
        mixed_precision: bool = False,
        wandb_log: bool = False,
        use_distributed: bool = False,
        log_fn=None,
    ):
        self.model = model
        self.n_epochs = n_epochs
        self.device = device
        self.eval_interval = eval_interval
        self.verbose = verbose
        self.mixed_precision = mixed_precision
        self.log_fn = log_fn if log_fn is not None else print
        # wandb and distributed are accepted but not implemented
        if wandb_log:
            self.log_fn("[Trainer] wandb_log=True is not supported in MLX trainer, ignoring.")
        if use_distributed:
            self.log_fn("[Trainer] use_distributed=True is not supported in MLX trainer, ignoring.")

    # ------------------------------------------------------------------
    # Public API (matches neuralop Trainer.train)
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader,
        test_loaders: Dict,
        optimizer,
        scheduler=None,
        regularizer=False,
        training_loss=None,
        eval_losses: Dict = None,
        save_dir: Union[str, Path] = "./ckpt",
        save_best: Optional[str] = None,
        min_save_epoch: int = 0,
        start_epoch: int = 0,
        **kwargs,
    ):
        """Train for ``n_epochs`` epochs.

        ``scheduler``: the learning-rate schedule, stepped once per epoch as in PyTorch.
        Either a callable ``epoch -> lr`` (e.g. ``neuralop_mlx.training.cosine_annealing``),
        evaluated at the start of every epoch and written into ``optimizer.learning_rate``,
        or an object with ``.step()``, called after every epoch. ``None`` keeps the
        optimizer's rate. ``start_epoch``: the epoch the schedule starts from (a resumed
        run continues it).
        """
        from neuralop_mlx.training.losses import LpLoss

        if scheduler is not None and not (callable(scheduler) or hasattr(scheduler, "step")):
            raise TypeError(
                f"scheduler must be a callable epoch -> lr or have .step(), got "
                f"{type(scheduler).__name__}")
        if callable(scheduler) and getattr(optimizer, "_schedulers", None):
            raise ValueError(
                "the optimizer already has a learning-rate schedule (learning_rate=callable, "
                "stepped per update) and a scheduler= was given too; use one of them")

        if training_loss is None:
            training_loss = LpLoss(d=2, p=2)
        if eval_losses is None:
            eval_losses = {"l2": training_loss}

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        best_metric = float("inf")
        epoch_metrics = {}

        for epoch in range(self.n_epochs):
            if hasattr(self, 'on_epoch_start'):
                self.on_epoch_start(epoch)
            if callable(scheduler) and not hasattr(scheduler, "step"):
                optimizer.learning_rate = float(scheduler(start_epoch + epoch))
            lr = float(optimizer.learning_rate)
            t0 = time.perf_counter()
            train_err, avg_loss = self._train_one_epoch(
                epoch, train_loader, training_loss, optimizer, scheduler
            )
            epoch_time = time.perf_counter() - t0
            if hasattr(scheduler, "step"):
                scheduler.step()

            if self.verbose:
                self.log_training(epoch, epoch_time, avg_loss, train_err, lr=lr)

            epoch_metrics = {"train_err": train_err, "avg_loss": avg_loss}

            if epoch % self.eval_interval == 0:
                eval_metrics = self._evaluate_all(test_loaders, eval_losses)
                epoch_metrics.update(eval_metrics)

                if self.verbose:
                    self.log_eval(epoch, eval_metrics)

                if save_best is not None:
                    metric_val = eval_metrics.get(save_best, None)
                    if metric_val is None:
                        # try to find a matching key
                        for k, v in eval_metrics.items():
                            if save_best in k:
                                metric_val = v
                                break
                    if metric_val is not None and epoch >= min_save_epoch and metric_val < best_metric:
                        best_metric = metric_val
                        self.checkpoint(save_dir, name="best_model")
                        if self.verbose:
                            self.log_fn(f"         Saved best model (metric={best_metric:.6f})")

        return epoch_metrics

    # ------------------------------------------------------------------
    # Logging (mirrors the PyTorch neuralop Trainer interface so that
    # patch_trainer_logging works identically for both frameworks)
    # ------------------------------------------------------------------

    def log_training(self, epoch, time, avg_loss, train_err,
                     avg_lasso_loss=None, lr=None):
        self.log_fn(
            f"Epoch {epoch:4d} | train_err={train_err:.6f} | "
            f"avg_loss={avg_loss:.6f} | time={time:.2f}s"
            + (f" | lr={lr:.3e}" if lr is not None else "")
        )

    def log_eval(self, epoch, eval_metrics):
        metrics_str = " | ".join(f"{k}={v:.6f}" for k, v in eval_metrics.items())
        self.log_fn(f"         eval: {metrics_str}")

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def checkpoint(self, save_dir: Union[str, Path], name: str = "model"):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        flat = dict(mlx.utils.tree_flatten(self.model.parameters()))
        # Persist tau_max / eta_max for FNOTauEta (and any model that exposes them).
        for attr in ("tau_max", "eta_max"):
            if hasattr(self.model, attr):
                flat[f"_{attr}"] = mx.array(float(getattr(self.model, attr)))
        mx.save_safetensors(str(save_dir / f"{name}.safetensors"), flat)

    def load_checkpoint(self, save_dir: Union[str, Path], name: str = "model"):
        save_dir = Path(save_dir)
        path = save_dir / f"{name}.safetensors"
        params = dict(mx.load(str(path)))
        # Restore tau_max / eta_max scalars before loading weights.
        for attr in ("tau_max", "eta_max"):
            key = f"_{attr}"
            if key in params and hasattr(self.model, attr):
                setattr(self.model, attr, float(params.pop(key)))
            else:
                params.pop(key, None)
        # Rebuild the nested structure and load into model
        nested = mlx.utils.tree_unflatten(list(params.items()))
        self.model.update(nested)
        mx.eval(self.model.parameters())

    # ------------------------------------------------------------------
    # Internal training loop
    # ------------------------------------------------------------------

    def _train_one_epoch(self, epoch, train_loader, training_loss, optimizer, scheduler):
        self.model.train(True)
        total_loss = 0.0
        n_batches = 0

        def forward(model, batch_x, batch_y, extras):
            out = model(batch_x, **extras)
            return training_loss(out, batch_y)

        loss_and_grad = nn.value_and_grad(self.model, forward)

        for batch in train_loader:
            batch_x, batch_y, extras = self._prepare_batch(batch)
            loss, grads = loss_and_grad(self.model, batch_x, batch_y, extras)
            optimizer.update(self.model, grads)
            mx.eval(self.model.parameters(), optimizer.state)

            loss_val = loss.item()
            total_loss += loss_val
            n_batches += 1

        if n_batches == 0:
            return 0.0, 0.0

        avg_loss = total_loss / n_batches
        train_err = avg_loss  # consistent with neuralop output
        return train_err, avg_loss

    def _evaluate_all(self, test_loaders: Dict, eval_losses: Dict) -> Dict:
        self.model.train(False)
        metrics = {}
        for loader_name, loader in test_loaders.items():
            for loss_name, loss_fn in eval_losses.items():
                key = f"{loader_name}_{loss_name}"
                val = self._evaluate_loader(loader, loss_fn)
                metrics[key] = val
        return metrics

    def _evaluate_loader(self, loader, loss_fn) -> float:
        total = 0.0
        n = 0
        for batch in loader:
            batch_x, batch_y, extras = self._prepare_batch(batch)
            out = self.model(batch_x, **extras)
            loss = loss_fn(out, batch_y)
            mx.eval(loss)
            total += loss.item()
            n += 1
        return total / max(n, 1)

    #: Batch keys forwarded to the model as keyword arguments, for models that
    #: take a coordinate grid alongside x (CausalFNO4DTauEta, LogLoTauEta).  A
    #: per-sample tau grid — what a Tier-2 random window start produces — arrives
    #: this way; the torch Trainer achieves the same with ``model(**sample)``.
    COORD_KEYS = ("tau", "eta")

    def _prepare_batch(self, batch):
        """Extract (x, y, extras) from a batch dict or tuple, as mx.array.

        ``extras`` holds any recognised coordinate keys and is empty for an
        ordinary ``{"x", "y"}`` batch, so the plain FNO path is unchanged.
        """
        extras = {}
        if isinstance(batch, dict):
            x = batch["x"]
            y = batch["y"]
            for key in self.COORD_KEYS:
                if batch.get(key) is not None:
                    extras[key] = self._as_array(batch[key])
        else:
            x, y = batch[0], batch[1]

        return self._as_array(x), self._as_array(y), extras

    @staticmethod
    def _as_array(v):
        """A batch entry as mx.array: numpy, or a torch tensor from a DataLoader (taken
        as a numpy view, no copy). A broadcast view -- the trajectory input, frame 0
        expanded along tau with stride 0 -- is copied as its one slice and broadcast in
        MLX, so the repeat is never materialised on the host."""
        if isinstance(v, mx.array):
            return v
        import numpy as np
        if not isinstance(v, np.ndarray) and hasattr(v, "numpy"):
            v = v.numpy()
        a = np.asarray(v, dtype=np.float32)
        bcast = [ax for ax in range(a.ndim) if a.strides[ax] == 0 and a.shape[ax] > 1]
        if bcast:
            one = tuple(slice(0, 1) if ax in bcast else slice(None) for ax in range(a.ndim))
            return mx.broadcast_to(mx.array(np.ascontiguousarray(a[one])), a.shape)
        return mx.array(a)
