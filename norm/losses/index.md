# Losses

`workflow_torch` trains on neuraloperator's relative `$H^1$` loss over all four axes and selects the best model by the relative `$L^2$` loss on the validation events. Both are computed in normalized space, on the field the model actually predicts. A per-τ alternative, `CombinedTemporalLoss`, is in the package but not wired into `train.py`. This page gives the formulas from the code and what they mean for reading a training log.

## What train.py uses

`train.py` and `resume.py` set up the losses in the same few lines:

```python
l2loss = LpLoss(d=4, p=2)
h1loss = H1Loss(d=4)
train_loss  = h1loss
eval_losses = {'h1': h1loss, 'l2': l2loss}
```

| loss               | role                                           | logged as                          |
| ------------------ | ---------------------------------------------- | ---------------------------------- |
| `H1Loss(d=4)`      | training, and reported on the validation split | `avg_loss`, `train_err`; `<nx>_h1` |
| `LpLoss(d=4, p=2)` | validation; picks `best_model_state_dict.pt`   | `<nx>_l2`                          |

`<nx>` is the transverse grid size, e.g. `64_l2`. The best model is the epoch with the lowest `64_l2`, from epoch `min_save_epoch` on.

### The relative L² loss

For one event `$b$` and one channel `$c$`, over all cells of the predicted volume (`LpLoss.rel` in the vendored [`neuralop/losses/data_losses.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/neuralop/losses/data_losses.py)):

`$L^2_{bc} = \frac{\left(\sum_{x,y,\eta_s,\tau} (\hat u_{bc} - u_{bc})^2\right)^{1/2}} {\left(\sum_{x,y,\eta_s,\tau} u_{bc}^2\right)^{1/2} + \epsilon}, \qquad \epsilon = 10^{-8}.$`

### The relative H¹ loss

`H1Loss.rel` adds the first derivatives along all four axes, `$x$`, `$y$`, `$\eta_s$` and τ, to both numerator and denominator:

`$H^1_{bc} = \frac{\left(\sum (\hat u - u)^2 + \sum_{i} \sum (\partial_i \hat u - \partial_i u)^2\right)^{1/2}} {\left(\sum u^2 + \sum_{i} \sum (\partial_i u)^2\right)^{1/2} + \epsilon}, \qquad i \in \{x, y, \eta_s, \tau\}.$`

The derivatives are central differences on the index grid, `$h_i = 1/n_i$`, and periodic in every axis (the `H1Loss` defaults): the τ derivative at the last frame wraps around to the first.

### Reading the numbers

Both losses are summed over events and channels (`reduction="sum"`), and the trainer divides by the number of events. A logged value is therefore **the sum of the four channels' relative errors, per event**: a prediction of zero gives exactly 4. The first epoch of the default configuration logs `avg_loss=4.0001`, i.e. the model has not yet started to predict. A value of 0.4 means, for example, a relative error of 0.1 in each channel.

Because the losses are relative, they do not depend on the overall scale of the field, but they do depend on how the normalization distributes the field over `$(\eta_s, \tau)$`: the same model gives different loss values under `none` and `etau75_3d`. **Training losses are not comparable across normalizations**; compare runs with the metrics of [Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md), which are computed after the inverse, in physical units.

## LastPositionLoss

With `windowing: loss_positions: last` ([Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md)) the collate emits a target of one τ slice while the model still returns all `$W$` positions. `train.py` then wraps every loss in `glacierfno.training_utils.LastPositionLoss`, which keeps the last positions of the prediction to match the target:

```python
from glacierfno.training_utils import LastPositionLoss
train_loss  = LastPositionLoss(H1Loss(d=4))      # y_pred[..., -n:] against y (n = y.shape[-1])
```

The slice is a no-op when the shapes already agree. Under the default `trajectory` windowing it is not used.

## CombinedTemporalLoss

[`glacierfno/LossFn.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/LossFn.py) treats τ as an evolution axis rather than a fourth spatial one: it computes a value term and a spatial-gradient term **per τ slice** and sums the slices with weights `$w_t$` (uniform `$1/T$` by default):

`$L = \alpha \sum_t w_t\, L_{\text{value}}(t) + \beta \sum_t w_t\, L_{\text{grad}}(t),$`

`$L_{\text{value}}(t) = \frac{\sum_{x,y,\eta_s} |\hat u_t - u_t|^2}{\sum_{x,y,\eta_s} |u_t|^2 + \epsilon}, \qquad L_{\text{grad}}(t) = \frac{\sum |\nabla(\hat u_t - u_t)|^2}{\sum |\nabla u_t|^2 + \epsilon}$`

in `mode='relative'` (in `'absolute'`, the means over cells of the numerators). The gradient is spatial only, `$\nabla = (\partial_x, \partial_y, \partial_{\eta_s})$`, periodic central differences with `$h = 1$`, which cancels in the relative form. Both terms are averaged over channels, then over the batch. Unlike the neuraloperator losses these are squared ratios, not their square roots.

| preset         | `$\alpha$` | `$\beta$` | the code's intent                                       |
| -------------- | ---------- | --------- | ------------------------------------------------------- |
| `l2`           | 1.0        | 0.0       | pure per-slice `$L^2$`                                  |
| `h1` (default) | 1.0        | 1.0       | balanced, the per-slice counterpart of `H1Loss`         |
| `grad_focus`   | 0.5        | 2.0       | emphasise spatial structure (aimed at `$v_2$`, `$v_3$`) |
| `smooth`       | 1.0        | 0.1       | mild gradient regularization                            |
| `boundary`     | 0.0        | 1.0       | gradient only                                           |
| `custom`       | given      | given     | set `alpha`, `beta`                                     |

```python
import torch
from glacierfno.LossFn import CombinedTemporalLoss

loss_fn = CombinedTemporalLoss(preset="h1", mode="relative")
parts = loss_fn.forward_dict(pred, y)          # {'total', 'l2', 'grad', 'h1'}

w = torch.softmax(torch.linspace(0, 3, y.shape[-1]), dim=0)    # later slices weigh more
loss_fn = CombinedTemporalLoss(preset="grad_focus", tau_weights=w)   # weights must sum to 1
```

To train with it, replace `train_loss` and `eval_losses` in `train.py` by `loss_fn` and `loss_fn.as_eval_dict()` (which logs `l2`, `grad` and `h1`). An MLX version with the same API is in `neuralop_mlx` ([MLX training](https://glacier-hic.github.io/glacier-ml-fno/mlx/training/index.md)). No training run with it is recorded in the repository.

Per-slice relative losses and freeze-out padding

Events end at different τ and are zero-padded to a common τ axis. A τ slice that is zero everywhere makes the relative per-slice denominator `$\epsilon = 10^{-8}$`: a prediction off by 0.01 in such a slice gives `$L_{\text{value}} \approx 4\times10^{5}$` for a batch of one event with one padded slice out of six. Use `mode='absolute'`, or a `tauslice` that stops before the padded frames of every event. The whole-volume `H1Loss` and `LpLoss` are not affected this way, since their denominators sum over all τ.
