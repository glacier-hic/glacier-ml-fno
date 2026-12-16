"""Evaluation viewer: look at what evaluate.py scored, one run or several side by side.

Reads <eval odir>/predictions.h5 (evaluate.py with ``save_predictions: true``), the
metrics_eval.json and diag/ beside it. No model, no GPU, no data files needed.

    marimo edit notebooks/eval_viewer.py                    # edit and run
    marimo run  notebooks/eval_viewer.py -- --runs "workflow_torch/runs/smoke_2x2/P1/eval_view workflow_torch/runs/smoke_2x2/P1h/eval_view"
    marimo run  notebooks/eval_viewer.py --host 0.0.0.0 --port 2718 -- --runs "..."   # from another machine

The runs can also be given in the text box (one evaluation directory or predictions.h5 per
line, optionally ``label=path``) or in the environment variable GLACIER_EVAL_RUNS.
Runs shown together must be evaluated on the same events.
"""

import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full", app_title="glacier-ml-fno: evaluation viewer")


@app.cell
def _():
    import os
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from glacierfno import eval_plots
    from glacierfno.eval_store import AXES, EvalPredictions, worst_cells

    return AXES, EvalPredictions, Path, eval_plots, mo, np, os, plt, worst_cells


@app.cell
def _(mo, os):
    _arg = mo.cli_args().get("runs") or os.environ.get("GLACIER_EVAL_RUNS", "")
    default_runs = "\n".join(str(_arg).replace(",", " ").split())
    runs_form = mo.ui.text_area(
        value=default_runs,
        label="Evaluation directories (one per line; `label=path` to name one)",
        full_width=True,
        rows=3,
    ).form(submit_button_label="Open")
    mo.vstack([mo.md("# Evaluation viewer"), runs_form])
    return default_runs, runs_form


@app.cell
def _(EvalPredictions, Path, default_runs, mo, runs_form):
    # the runs from the command line open at once; the box replaces them when submitted
    _text = runs_form.value if runs_form.value is not None else default_runs
    sets, _errors = [], []
    for _line in _text.splitlines():
        _line = _line.strip()
        if not _line:
            continue
        _label, _, _path = _line.partition("=") if "=" in _line else (None, "", _line)
        try:
            sets.append(EvalPredictions.open(Path(_path).expanduser(), label=_label or None))
        except Exception as _e:  # show the problem, keep the others
            _errors.append(f"- `{_path}`: {_e}")
    _same = True
    if len(sets) > 1:
        from glacierfno.eval_store import same_events

        _same = same_events(sets)
    _lines = [f"- **{s.label}**: {s.n_scored} events scored, {s.n_events} stored "
              f"(rows {[int(i) for i in s.event_index]}), error summary "
              f"{'yes' if s.errors is not None else 'no'}" for s in sets]
    _msg = "\n".join(_lines) or "Give one or more evaluation directories above."
    if _errors:
        _msg += "\n\n**Could not open:**\n" + "\n".join(_errors)
    if not _same:
        _msg += ("\n\n**These runs do not hold the same events on the same grid;** "
                 "the comparisons below need that. Open one at a time.")
    mo.md(_msg)
    return (sets,)


@app.cell
def _(eval_plots, mo, sets):
    mo.stop(not sets)
    _rows = eval_plots.summary_rows(sets)
    mo.vstack([mo.md("## Scores"),
               mo.ui.table(_rows, selection=None, pagination=False) if _rows
               else mo.md("No metrics_eval.json or diagnostics next to these files.")])
    return


@app.cell
def _(mo, sets):
    mo.stop(not sets)
    mo.stop(not all(s.has_fields for s in sets),
            mo.md("## Slices and contours\n\nSome runs have no stored fields "
                  "(no predictions.h5): evaluate with `save_predictions: true`."))
    PLANES = {"x – y": ("x", "y"), "x – η": ("x", "eta"), "y – η": ("y", "eta"),
              "η – τ": ("eta", "tau"), "x – τ": ("x", "tau")}
    _ref = sets[0]
    event = mo.ui.slider(0, _ref.n_events - 1, value=0, label="event", show_value=True)
    channel = mo.ui.dropdown(_ref.channel_names, value=_ref.channel_names[0], label="channel")
    plane = mo.ui.dropdown(list(PLANES), value="x – y", label="plane")
    show_diff = mo.ui.checkbox(value=True, label="show prediction − truth")
    return PLANES, channel, event, plane, show_diff


@app.cell
def _(AXES, PLANES, eval_plots, mo, np, plane, sets):
    _ref = sets[0]
    _free = PLANES[plane.value]
    sweep_axis, _vals = eval_plots.default_sweep(_ref, _free)
    _fixed = [a for a in AXES if a not in _free and a != sweep_axis]
    _names = {"x": "x (fm)", "y": "y (fm)", "eta": "η", "tau": "τ (fm/c)"}
    fixed = {a: mo.ui.slider(steps=[round(float(v), 4) for v in _ref.coords[a]],
                             value=_ref.default_cut(a),
                             label=_names[a], show_value=True)
             for a in _fixed}
    sweep = mo.ui.text(value=", ".join(f"{v:.2f}" for v in _vals),
                       label=f"{_names[sweep_axis]} of the columns")
    fracs = mo.ui.text(value="0.1, 0.3, 0.6, 0.9", label="contour CDF fractions (ε)")
    mo.vstack([mo.md("## Slices and contours"),
               mo.hstack([event, channel, plane], justify="start"),
               mo.hstack([sweep, *fixed.values(), fracs], justify="start")])
    return fixed, fracs, sweep, sweep_axis


@app.cell
def _(PLANES, channel, event, eval_plots, fixed, fracs, mo, plane, plt, sets,
      show_diff, sweep, sweep_axis):
    def _floats(text):
        return [float(t) for t in text.replace(",", " ").split()]

    try:
        _sv = _floats(sweep.value)
        _fr = _floats(fracs.value)
    except ValueError:
        mo.stop(True, mo.md("Give the column values and the fractions as numbers."))
    _at = {a: w.value for a, w in fixed.items()}
    _kw = dict(event=event.value, channel=channel.value, plane=PLANES[plane.value],
               at=_at, sweep=(sweep_axis, _sv))
    _f1 = eval_plots.plot_planes(sets, show_diff=show_diff.value, **_kw)
    _f2 = eval_plots.plot_contours(sets, fracs=_fr, **_kw)
    # eta profiles at the column values when the columns are tau, else three default tau
    _taus = _sv if sweep_axis == "tau" else eval_plots.sweep_values(sets[0], "tau")
    _f3 = eval_plots.plot_eta_profile(sets, channel=channel.value, taus=_taus)
    _out = mo.ui.tabs({"Slices": mo.vstack([show_diff, mo.as_html(_f1)]),
                       "Contours": mo.as_html(_f2),
                       "η profile (mean over stored events)": mo.as_html(_f3)})
    for _f in (_f1, _f2, _f3):
        plt.close(_f)
    _out
    return


@app.cell
def _(mo, sets):
    mo.stop(not sets)
    err_channel = mo.ui.dropdown(sets[0].channel_names, value=sets[0].channel_names[0],
                                 label="channel")
    err_keep = mo.ui.dropdown({"η – τ": ("eta", "tau"), "x – y": ("x", "y"),
                               "x – η": ("x", "eta"), "x – τ": ("x", "tau")},
                              value="η – τ", label="map over")
    err_stat = mo.ui.dropdown(["max", "mean"], value="max", label="statistic")
    err_log = mo.ui.checkbox(value=False, label="log scale")
    err_go = mo.ui.run_button(label="Compute (reads every event)")
    mo.vstack([mo.md("## Where the errors are\n\nFrom the error summary of all scored "
                     "events (η – τ and x – y); other planes from the stored events."),
               mo.hstack([err_channel, err_keep, err_stat, err_log, err_go],
                         justify="start")])
    return err_channel, err_go, err_keep, err_log, err_stat


@app.cell
def _(err_channel, err_go, err_keep, err_log, err_stat, eval_plots, mo, plt, sets,
      worst_cells):
    mo.stop(not err_go.value, mo.md("Press *Compute* for the error map, the worst cells "
                                    "and the events ranked by their error."))
    from glacierfno.eval_store import event_table
    _f = eval_plots.plot_error_map(sets, channel=err_channel.value, keep=err_keep.value,
                                   stat=err_stat.value, log=err_log.value)
    _tables = []
    for _s in sets:
        _rows = worst_cells(_s, channel=err_channel.value, k=10)
        _keep = ("event", "error", "pred", "true", "x", "y", "eta", "tau",
                 "edge_x", "edge_y", "edge_eta", "edge_tau")
        _rows = [{k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in _keep}
                 for r in _rows]
        _ev = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
               for r in event_table(_s, err_channel.value)[:10]]
        _tables.append(mo.vstack([mo.md(f"**{_s.label}**: 10 worst cells of {_s.n_scored} "
                                        f"scored events (edge_* = cells to the nearest edge)"),
                                  mo.ui.table(_rows, selection=None, pagination=False),
                                  mo.md(f"**{_s.label}**: events by largest error "
                                        f"(`stored`: viewable above, by its `event`)"),
                                  mo.ui.table(_ev, selection=None, pagination=False)]))
    _out = mo.vstack([mo.as_html(_f), *_tables])
    plt.close(_f)
    _out
    return


@app.cell
def _(eval_plots, mo, plt, sets):
    mo.stop(not sets)
    if not any(s.diag is not None for s in sets):
        _out = mo.md("## Field diagnostics\n\nNone found: evaluate with "
                     "`field_diagnostics: {enabled: true}`.")
    else:
        _f1 = eval_plots.plot_diag(sets)
        _f2 = eval_plots.plot_vz_bias(sets, part="odd")
        _f3 = eval_plots.plot_vz_bias(sets, part="even")
        _out = mo.vstack([mo.md("## Field diagnostics"),
                          mo.ui.tabs({"Ratios over τ": mo.as_html(_f1),
                                      "vz bias, odd": mo.as_html(_f2),
                                      "vz bias, even": mo.as_html(_f3)})])
        for _f in (_f1, _f2, _f3):
            plt.close(_f)
    _out
    return


if __name__ == "__main__":
    app.run()
