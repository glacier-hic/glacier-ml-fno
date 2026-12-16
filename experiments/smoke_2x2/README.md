# vz / τ-wrap smoke test (2×2 + seed repeat)

A first check of two suspected causes of the open residuals of the 3+1D FNO.
Background, measurements and the plan are in the running note "Glacier FNO
improvements".

- **H1, the η wrap of vz.** The Cartesian vz runs from −1 to +1 across the η grid, so
  the periodic η axis of the spectral layers sees a jump of 2 where the edges meet.
  Training on vz − tanh(η_s) (`normalization.vz_target: minus_tanh_eta`) removes it.
- **H5, the τ wrap.** In the plain `fno`, τ is a Fourier axis too. The trajectory
  target ends in zeros after freeze-out, so the first output steps sit next to a
  jump. `causal_fno4d_tau_eta` takes τ out of the Fourier domain.

## Runs

| run | model | vz target | seed | tests |
|---|---|---|---|---|
| B0 | `fno` | raw | 1234 | baseline |
| P1 | `fno` | vz − tanh(η_s) | 1234 | H1 |
| C0 | `causal_fno4d_tau_eta` | raw | 1234 | H5 |
| C1 | `causal_fno4d_tau_eta` | vz − tanh(η_s) | 1234 | H1 + H5 |
| B0s2 | `fno` | raw | 5678 | run-to-run noise |
| P1h | `fno` | vz − tanh(η_s) | 1234 | P1 with `h1_periodic: {eta: false, tau: false}` |
| C1h | `causal_fno4d_tau_eta` | vz − tanh(η_s) | 1234 | C1 with `h1_periodic: {eta: false, tau: false}` |
| P1hxy | `fno` | vz − tanh(η_s) | 1234 | P1 with `h1_periodic: false` (all four axes one-sided) |

Everything else is the same (`diff B0.yaml P1.yaml`): trajectory mode, `etau75_3d`,
hidden 16, n_modes [32, 32, 16, 16], 30 epochs, batch 1, lr 8e-3, H1 (Sobolev) training loss as in `train.py`.
P1h and C1h differ from P1 and C1 only in the H1 loss's differences at the η and τ
edges (one-sided instead of periodic), with the same seed, so each pair isolates the loss.

**Data:** the GLACIER Au+Au 0–10 % hydro test production on the OSDF
(`osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro`), 8 files × 5 events,
64 × 64 × 32 × 112. In file order, events 0–31 train and 32–39 are held out and
scored. Too few events to resolve a 1–5 % yield effect: this checks the pipeline and
gives a first look at the bias profiles.

## Running

From the repository root, in the activated environment:

```bash
N_EPOCHS=1 TAG=timing experiments/smoke_2x2/run_all.sh B0 C0   # time one epoch first
experiments/smoke_2x2/run_all.sh                              # all five, one after another
python experiments/smoke_2x2/summarize.py                     # the table again (all finished runs)
```

Each run writes to `workflow_torch/runs/smoke_2x2/<run>/` (git-ignored):

| path | content |
|---|---|
| `train.yaml`, `eval.yaml` | the configs as run |
| `provenance.txt` | git commit and status, torch, CUDA, GPU |
| `train.stdout`, `train.time` | training output; wall time and max RSS |
| `out/` | `training.log`, `metrics.json`, `training_curves.svg` |
| `checkpoints/` | `best_model_state_dict.pt`, `normalizer.npz` (with `vz_target`), `config.yaml`, `data_manifest.json`, `embedding_grid.json` (causal) |
| `eval/` | `metrics_eval.json`, dashboard plots |
| `eval/diag/` | `field_diagnostics.{json,npz,png}`: vz bias (odd and even in η), dS/dη and dE/dη per τ, transverse power of e, cells above e_fo |
| `DONE` | written last; a run with it is skipped on a rerun |

`save_last: false` keeps one state dict per run (about 1.2 GB for `fno`).
`results/summary.{json,md}` collects the key numbers of all runs.
