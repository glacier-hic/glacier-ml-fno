# Trajectory or autoregressive

The same architecture can learn two different operators, and which one it learns is decided by the data, not by the model. Trained in the `trajectory` mode, a model learns the one-shot map from the initial condition to every later time, and runs as one forward pass. Trained in an autoregressive mode, it learns one step, `$u_k \to u_{k+1}$`, and runs as a rollout from the initial condition. The main use of this repository is the first: one-shot trajectory training, the default and what every run before the windowing work used. The one-step path is implemented and optional; what it is meant for, a jet source injected during the rollout, is planned and not implemented. This page explains the difference, the guards around it, and which inference path a simulation can use. The config keys are on [Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md).

## What the collate feeds

`windowing.mode` decides how the input `x` and the target `y` are cut from each event (`glacierfno/data/collate.py`). With `$\tau_{\min} = 0.58$` and `$\Delta\tau = 0.1$`, writing each supervised pair as `$(x \to y)$`:

| mode                   | `x` shape         | pairs                                                         |
| ---------------------- | ----------------- | ------------------------------------------------------------- |
| `trajectory` (default) | `(B,C,X,Y,Z,T−1)` | `$(0.58 \to 0.68), (0.58 \to 0.78), (0.58 \to 0.88), \ldots$` |
| `autoregressive`       | `(B,C,X,Y,Z,T−1)` | `$(0.58 \to 0.68), (0.68 \to 0.78), (0.78 \to 0.88), \ldots$` |
| `window` (width `$W$`) | `(B,C,X,Y,Z,W)`   | `$W$` adjacent pairs from a common start                      |
| `pair`                 | `(B,C,X,Y,Z,1)`   | one adjacent pair `$(\tau_k \to \tau_{k+1})$`                 |

`trajectory` and `autoregressive` have the same shapes and the same `y`, the slices `$1 \ldots T-1$`. Only the content of `x` differs: the initial condition repeated `$T-1$` times, or the true states `$u_0 \ldots u_{T-2}$`. `window` and `pair` are the adjacent pairing, shorter.

## Two operators

- **`trajectory` learns `$f(u_0, \tau_k)$`**, a direct jump from the initial condition to `$\tau_k$`. Every input slice is `$u_0$`; what tells the model which output time is asked for is the coordinate channel: the grid embedding of the [FNO](https://glacier-hic.github.io/glacier-ml-fno/models/fno4d/index.md), or the physical `$\tau$` of the [τ/η embedding](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/index.md).
- **`autoregressive`, `window` and `pair` learn `$u_k \to u_{k+1}$`.** `autoregressive` supervises `$T-1$` such steps in one pass. For the Markovian [`LogLoTauEta`](https://glacier-hic.github.io/glacier-ml-fno/models/loglo/index.md) they are exactly independent problems; for the [causal](https://glacier-hic.github.io/glacier-ml-fno/models/causal/index.md) trunk the prefix identity `model(x)[..., :k+1] == model(x[..., :k+1])` makes position `$k$` the computation a rollout performs at step `$k$`.

**They do not cross.** A trajectory-trained model has only ever seen a constant input field, so a predicted `$u_k$` fed back to it is out of distribution: it cannot be rolled out. An autoregressive-trained model never saw the constant field, so it cannot make the one-shot jump.

```mermaid
flowchart LR
  subgraph T["trajectory (default)"]
    direction LR
    U0a["u(τ₀) repeated"] --> M1["model, one call"] --> OUT1["u(τ₁) … u(τ_T−1)"]
  end
  subgraph A["autoregressive / window / pair"]
    direction LR
    U0b["u(τ₀)"] --> M2["model"] --> U1["u(τ₁)"]
    U1 -->|"fed back"| M2
  end
```

## The model cannot tell you which mode it is in

No layer of any model depends on the windowing mode: shapes, parameters and state-dict keys are identical. The mode reaches the model only through the values in `x` and the `$\tau$` labels of the embedding. For the τ/η models one number differs, the origin of the `$\tau$` grid: output-labelled in `trajectory` mode (`$\tau_0 + \Delta\tau$`, because slice `$i$` is asked for `$\tau_{i+1}$`), input-labelled in the autoregressive modes (`$\tau_0$`). `tau_grid_origin` in `build_model` (`glacierfno.model_builder`) chooses it, and it is stored with the checkpoint.

Feed a trajectory-trained model an autoregressive batch and nothing complains: the shapes fit and plausible numbers come out for a task it never learned.

### The guards

Because the model cannot check, every guard is outside it:

| Guard                                                       | Catches                                                                                                                    | Fires at                              |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| `glacierfno.data.validate_windowing`                        | a model that mixes `$\tau$` in both directions (`fno`) under an autoregressive window, and a causal model at a window of 1 | config load, before any data is read  |
| `glacierfno.training_utils.verify_embedding_grid`           | a rebuilt `$\tau$` grid that disagrees with the checkpoint's `embedding_grid.json`                                         | model build, on resume and evaluation |
| `evaluate.py`'s mapping of training mode to evaluation mode | one-pass metrics scored on the wrong task                                                                                  | evaluation                            |

The first guard exists because the leak is silent: in an autoregressive window the target `$y_k$` sits at position `$k+1$` of the input, and a joint FFT over `$\tau$` can represent a one-step shift as a phase per mode. Measured on 8 real events, `fno` reached an `LpLoss` of 1.15 under `autoregressive` against 2.30 under `trajectory`: a loss curve that looks better, not broken ([README_Iter_LogLo.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_Iter_LogLo.md) §4). The `$\tau$`-safe model types are `causal_fno4d`, `causal_fno4d_tau_eta` and `loglo_tau_eta`. `loss_positions: last` is exempt for every model, since the supervised target is then not in the input.

## Which inference path a simulation can use

A simulation has `$u_0$`, and after that only the model's own output:

| Path                                                                                          | Calls     | `x` per call                            | Needs                     | Role                                     |
| --------------------------------------------------------------------------------------------- | --------- | --------------------------------------- | ------------------------- | ---------------------------------------- |
| `glacierfno.eval.run_inference` (default `trajectory`)                                        | 1         | `$u_0$` repeated, `(N,C,X,Y,Z,T−1)`     | `$u_0$` only              | deployment of a trajectory-trained model |
| `glacierfno.rollout.rollout_from_ic`                                                          | `n_steps` | a prefix that grows, `(N,C,X,Y,Z,k+1)`  | `$u_0$` only              | deployment of a one-step operator        |
| `glacierfno.rollout.growing_prefix_rollout`                                                   | `$T-1$`   | the same, seeded from `events[..., :1]` | `$u_0$` only              | the same rollout, shaped for evaluation  |
| `glacierfno.rollout.teacher_forced`, or `run_inference(windowing={'mode': 'autoregressive'})` | 1         | the true prefix                         | the whole true trajectory | diagnostic only                          |

Teacher forcing cannot predict anything: blank every slice after `$u_0$` with `NaN` and its output is all `NaN`, while the three rollout paths are unchanged. It is the training regime, and at evaluation it is the ceiling, how well the one-step map does with perfect history. Subtracting it from a rollout on the same events separates the one-step error from the accumulated drift (`rollout_gap`); that difference is the exposure bias.

**Trajectory-trained model:**

```python
import torch
from neuralop.models import FNO
from glacierfno.data import build_source
from glacierfno.eval import run_inference
from glacierfno.norm_utils import Normalizer

model_dir = "workflow_torch/checkpoints"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FNO.from_checkpoint(model_dir, "best_model", map_location=device).to(device).eval()
normalizer = Normalizer.load(f"{model_dir}/normalizer.npz")

src, grid = build_source(["data/cache/osdf/fno4hic/test/glacierfno/AuAu_0_10_hydro/"
                          "AuAu_0_10_glacierfno_test_0002.h5"])
pred, true = run_inference(model, "torch", device, src[0:2], normalizer, batch_size=1)
# pred: (2, 4, 64, 64, 32, 111), tau_1 .. tau_111 in physical units
```

**One-step operator:**

```python
import torch
from neuralop.models import LogLoTauEta
from glacierfno.data import build_source
from glacierfno.rollout import rollout_from_ic
from glacierfno.norm_utils import Normalizer

model_dir = "workflow_torch/checkpoints"          # a run with windowing: pair
device = torch.device("cuda")
model = LogLoTauEta.from_checkpoint(model_dir, "best_model",
                                    map_location=device).to(device).eval()
normalizer = Normalizer.load(f"{model_dir}/normalizer.npz")

src, grid = build_source(["path/to/test_file.h5"])
ic = src[0:2][..., :1]                            # (2, 4, X, Y, Z, 1)
pred = rollout_from_ic(model, ic, n_steps=10, normalizer=normalizer, device=device,
                       tau_min=grid["tau_min"], dtau=grid["dtau"])
# pred: (2, 4, X, Y, Z, 10), tau_min + dtau ... tau_min + 10 dtau
```

The rollout feeds back `output[..., -1:]` and calls the model on a prefix of length `$1, 2, \ldots$`, `n_steps`, passing each prefix its own `$\tau$` labels. A growing prefix, not a sliding window, because the causal trunk's receptive field at 7 layers (128) exceeds the trajectory length, and a shorter window would put the left padding where it never was in training. For the Markovian `LogLoTauEta` each slice is independent anyway. The cost is about `$T^2/2$` slice passes, which is why the rollout is opt-in in `config_eval.yaml`. It iterates in normalized space and inverts once at the end.

### Starting later, and changing the state

`rollout_from_ic` starts from any state, including an edited prediction. `tau_min` labels the model's `$\tau$` embedding; `tau_index0` gives the seed's index in the normalizer's `$\tau$` grid, which every normalizer here indexes by position (without it a mid-trajectory seed is normalized as `$\tau_0$`: 12–18 % off at indices 5–15). `perturb(u_phys, step, tau)` is called on each new slice, in physical units at its own `$\tau$`, before it is fed back: the place where a source would enter. The physics of a jet source (Milne source terms, injection in conservative variables, Landau matching, a learned wake head) does not exist yet ([`PLAN_jet_source.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_jet_source.md)).

## What is not there yet

- **Exposure-bias mitigation.** Training is teacher-forced in every mode; no pushforward, unrolled training or scheduled sampling. The gap to the rollout is measured, not reduced.
- **A trained one-step operator for physics.** The recorded comparisons are all on the `trajectory` task ([Choosing a model](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/index.md)).
- **A one-step model inside X-SCAPE.** glacier-contrib's PyFnoHydro3d runs a trajectory-style model in one call ([GLACIER: 3+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno3d/)); a rollout model would need a rollout there.
