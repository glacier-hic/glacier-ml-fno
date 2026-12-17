# notebooks

Viewers that read what the workflows wrote; they load no model and need no GPU or data files.

| notebook | what |
|---|---|
| `eval_viewer.ipynb` | Jupyter notebook over the same: set `RUNS` (the evaluation directories) in the first code cell; fixed figures from `EVENT`, `CHANNEL`, `PLANE`, `AT`, `SWEEP` (physical units), then widgets with sliders for η, τ, x, y; error map and worst cells; diagnostics. Start Jupyter in the repository or in `notebooks/` |
| `hadronic_comparison.ipynb` | the hadronic validation: MUSIC and FNO evolutions of the same test events through the same freeze-out and hadronization (glacier-contrib PyFnoHydro3d's hadron and smooth Cooper–Frye files): dN/dη, identified spectra, dN/dy, ⟨pT⟩, v2 and v3 (event plane and noise-free), event-plane angles, per-event scatter against MUSIC. Set `HADRONS` and `SOURCES` in the first code cell; needs `pyglacier` (the `js_fno` env). The guide is the website's *Hadronic validation* section |
| `eval_viewer.py` | marimo app over `evaluate.py`'s `predictions.h5` (`save_predictions: true`), `metrics_eval.json` and `diag/`: slices, contours, error maps and field diagnostics of one run or several side by side |

```bash
bash tools/install_marimo.sh            # once, or pip install -e "python[viewer]"
marimo run notebooks/eval_viewer.py -- --runs "workflow_torch/runs/A/eval workflow_torch/runs/B/eval"
```

The guide is <https://glacier-hic.github.io/glacier-ml-fno/train/viewer/>. The plots are
`glacierfno.eval_plots`, usable without the notebook.
