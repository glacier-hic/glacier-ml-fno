# workflow_fastdata

Generate 3+1D hydro evolutions in the FNO4d training format, with optional jet source terms.

```bash
python generate.py --config config.yaml                    # smoke run, a few seconds
python generate.py --config config_dAu.yaml --device mps   # the real training geometry
python generate.py --config config_dAu_jet.yaml            # ... with jet source terms
```

| config | system | grid × τ | what it is |
|---|---|---|---|
| `config.yaml` | d+Au | 32×32×16 × 30 | the fast default; runs out of the box |
| `config_dAu.yaml` | d+Au 200 GeV | 65×65×33 × 39 | matches `data/dAu_25ev_mb.h5`, no jet source |
| `config_dAu_jet.yaml` | d+Au 200 GeV | 65×65×33 × 39 | the same plus a back-to-back parton pair; the full jet-source schema is documented inline |
| `config_AuAu200.yaml` | Au+Au 200 GeV | 65×65×33 × 105 | RHIC Au+Au, lattice EoS, min-bias |
| `config_AuAu200_jet.yaml` | Au+Au 200 GeV | 65×65×33 × 105 | the same plus a back-to-back parton pair |

Au+Au lives to ~9.5 fm with the lattice EoS (against 4.1 fm with the conformal one), hence the
105 τ frames and the `hotqcd_smash` default — which fetches MUSIC's table on first use. Those
files do **not** concatenate with the 39-frame d+Au files; the multi-file check compares
`choose_ntau`.

Useful flags:

```
--set KEY=VALUE      dotted override, repeatable; the path must already exist
--dry-run            resolve, validate and print the plan; write nothing
--device mps|cuda|cpu    (mps implies float32)
--shard I/N          contiguous events; each shard is an independently valid file
--resume             continue an incomplete output file
--no-source          background-only run
--selftest           the solver and Glauber physics self-tests
```

Run outputs land in `./out/`, and a downloaded EoS table in `./eos/`; `.gitignore` covers both.

## Looking at the result

```bash
jupyter lab explore_fastdata.ipynb
```

Sliders for **event**, **η slice** and **τ frame**, a channel picker, and a toggle between the
evolution and the jet source it carries. The same plots are available from a script:

```python
from fast_data import viz
br = viz.EventBrowser("out/fastdata_AuAu200_jet.h5")
br.plot_slice(event=0, itau=25, ieta=16)
br.plot_evolution(event=0)
br.plot_initial_state(event=0)
```

The full reference — the YAML schema, the parton grammar, the output layout, and the caveats that
matter before trusting a number — is in [`README_FastData.md`](../README_FastData.md).
The design and the measurements behind it are in [`PLAN_fast_data.md`](../PLAN_fast_data.md).
