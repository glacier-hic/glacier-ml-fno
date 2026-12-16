# notebooks

Viewers that read what the workflows wrote; they load no model and need no GPU or data files.

| notebook | what |
|---|---|
| `eval_viewer.py` | marimo app over `evaluate.py`'s `predictions.h5` (`save_predictions: true`), `metrics_eval.json` and `diag/`: slices, contours, error maps and field diagnostics of one run or several side by side |

```bash
bash tools/install_marimo.sh            # once, or pip install -e "python[viewer]"
marimo run notebooks/eval_viewer.py -- --runs "workflow_torch/runs/A/eval workflow_torch/runs/B/eval"
```

The guide is <https://glacier-hic.github.io/glacier-ml-fno/train/viewer/>. The plots are
`glacierfno.eval_plots`, usable without the notebook.
