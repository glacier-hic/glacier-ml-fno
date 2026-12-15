"""Learning-rate schedules for the MLX Trainer, indexed by epoch.

The MLX ``Trainer`` takes a schedule as ``scheduler=``: a callable ``epoch -> lr`` that it
evaluates at the start of every epoch and writes into ``optimizer.learning_rate``, which is
what PyTorch's per-epoch ``scheduler.step()`` does. ``mlx.optimizers.cosine_decay`` and its
relatives count optimizer UPDATES (batches), not epochs: given as ``scheduler=`` they would be
read per epoch, given to the optimizer as ``learning_rate=`` they run out after that many
batches. Use the epoch schedules here instead.
"""

import math


def cosine_annealing(base_lr, T_max, eta_min=0.0):
    """``epoch -> lr`` equal to PyTorch's ``CosineAnnealingLR(optimizer, T_max, eta_min)``
    stepped once per epoch, its closed form
    ``eta_min + (base_lr - eta_min) * (1 + cos(pi * epoch / T_max)) / 2``, past ``T_max``
    too (where the rate rises again, as in PyTorch; ``mlx.optimizers.cosine_decay`` stays at
    its end value instead)."""
    if T_max <= 0:
        raise ValueError(f"T_max must be positive, got {T_max}")

    def lr(epoch):
        return eta_min + (base_lr - eta_min) * (1.0 + math.cos(math.pi * epoch / T_max)) / 2.0

    lr.T_max, lr.base_lr, lr.eta_min = T_max, base_lr, eta_min
    return lr
