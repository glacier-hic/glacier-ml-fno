# workflow_fastdata

Generate 3+1D hydro evolutions in the FNO4d training format, with optional jet source terms.

```bash
python generate.py --config config.yaml                    # smoke run, a few seconds
python generate.py --config config_dAu.yaml --device mps   # the real training geometry
python generate.py --config config_dAu_jet.yaml            # ... with jet source terms
```

| config | grid | what it is |
|---|---|---|
| `config.yaml` | 32×32×16 | the fast default; runs out of the box |
| `config_dAu.yaml` | 65×65×33×39 | matches `data/dAu_25ev_mb.h5`, no jet source |
| `config_dAu_jet.yaml` | 65×65×33×39 | the same plus a back-to-back parton pair; the full jet-source schema is documented inline |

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

Run outputs land in `./out/`, which `.gitignore` already covers.

The full reference — the YAML schema, the parton grammar, the output layout, and the caveats that
matter before trusting a number — is in [`README_FastData.md`](../README_FastData.md).
The design and the measurements behind it are in [`PLAN_fast_data.md`](../PLAN_fast_data.md).
