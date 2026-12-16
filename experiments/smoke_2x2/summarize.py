"""Collect the smoke-test runs into results/summary.json and a Markdown table.

    python experiments/smoke_2x2/summarize.py [--tag TAG] [RUN ...]

Without RUN: every finished run (a DONE marker) of the configs in this directory, so a
batch of new runs adds to the table instead of replacing it. With --tag, the runs
<run>_TAG, into results/summary_TAG.*.

Reads workflow_torch/runs/smoke_2x2/<run>[_TAG]/: out/metrics.json (training
curves), out/training.log (peak memory), train.time (wall time, max RSS),
eval/metrics_eval.json and eval/diag/field_diagnostics.json (--eval-dir for another
evaluation folder, e.g. eval_view).
"""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / 'workflow_torch' / 'runs' / 'smoke_2x2'


def _json(p):
    return json.loads(p.read_text()) if p.exists() else None


def _grep(p, pattern, cast=float):
    if not p.exists():
        return None
    m = re.findall(pattern, p.read_text())
    return cast(m[-1]) if m else None


def collect(name, eval_dir='eval'):
    rd = RUNS / name
    if not (rd / eval_dir).is_dir():
        eval_dir = 'eval'                       # a run without that folder: its own eval/
    row = {'run': name}
    hist = _json(rd / 'out' / 'metrics.json')
    if hist:
        tr, ev = hist.get('train', {}), hist.get('eval', {})
        # metrics.json records only the epochs logged at eval_interval, so the run
        # length is n_epochs from the run's own train.yaml, not a count of entries.
        cfg = rd / 'train.yaml'
        if cfg.exists():
            import yaml
            row['epochs'] = yaml.safe_load(cfg.read_text()).get('n_epochs')
        if tr.get('time'):
            row['s_per_epoch'] = sum(tr['time']) / len(tr['time'])
        if tr.get('avg_loss'):
            row['final_train_loss'] = tr['avg_loss'][-1]
        l2 = [k for k in ev if k.endswith('_l2')]
        if l2:
            row['best_val_l2'] = min(ev[l2[0]])
    log = rd / 'out' / 'training.log'
    row['peak_cuda_GB'] = _grep(log, r'peak CUDA memory:\s+([\d.]+) GB')
    t = rd / 'train.time'
    if t.exists():
        m = re.search(r'Elapsed \(wall clock\) time.*: ([\d:.]+)', t.read_text())
        if m:
            parts = [float(x) for x in m.group(1).split(':')]
            row['wall_s'] = sum(v * 60 ** i for i, v in enumerate(reversed(parts)))
        row['max_rss_GB'] = _grep(t, r'Maximum resident set size \(kbytes\): (\d+)')
        if row['max_rss_GB'] is not None:
            row['max_rss_GB'] /= 1024 ** 2
    me = _json(rd / eval_dir / 'metrics_eval.json')
    if me:
        row['eval'] = {k: me[k] for k in ('RMSE', 'nRMSE', 'MaxError', 'active_frac') if k in me}
        row['eval_per_field'] = me.get('per_field')
    row['diag'] = _json(rd / eval_dir / 'diag' / 'field_diagnostics.json')
    row['eval_dir'] = eval_dir
    return row


def table(rows):
    cols = [('run', 'run', '{}'), ('epochs', 'epochs', '{}'), ('s_per_epoch', 's/epoch', '{:.0f}'),
            ('peak_cuda_GB', 'GPU GB', '{:.1f}'), ('best_val_l2', 'val L2', '{:.4f}'),
            ('diag.vz_bias_odd_rms', 'vz odd', '{:.4f}'), ('diag.vz_bias_even_rms', 'vz even', '{:.4f}'),
            ('diag.S0_ratio_first3', 'S0 first3', '{:.4f}'), ('diag.S_ratio_first3', 'S first3', '{:.4f}'),
            ('diag.S_ratio_mean', 'S mean', '{:.4f}'),
            ('diag.E_ratio_first3', 'E first3', '{:.4f}'), ('diag.fo_ratio_mean', 'fo cells', '{:.4f}'),
            ('diag.vr_rel_mid_mean', 'v_r mid', '{:+.3f}'), ('diag.peak_ratio_first3', 'peak e', '{:.3f}'),
            ('diag.e_edge_ratio_first3', 'e edge', '{:.3f}'), ('diag.vel_err_ew_vx', 'dvx ew', '{:.4f}'),
            ('diag.vel_err_ew_vz', 'dvz ew', '{:.4f}')]

    def get(r, key):
        v = r
        for k in key.split('.'):
            v = v.get(k) if isinstance(v, dict) else None
        return v

    out = ['| ' + ' | '.join(c[1] for c in cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        cells = []
        for key, _, fmt in cols:
            v = get(r, key)
            cells.append('' if v is None else fmt.format(v))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def finished_runs(tag=''):
    """The configs here (not eval.yaml) whose run directory has a DONE marker, in the
    order of the table: the baselines B*, then P*, then C*, then the rest by name."""
    sfx = f'_{tag}' if tag else ''
    names = [p.stem for p in HERE.glob('*.yaml') if p.stem != 'eval']
    names = [n for n in names if (RUNS / f'{n}{sfx}' / 'DONE').exists()]
    family = {'B': 0, 'P': 1, 'C': 2}
    return sorted(names, key=lambda n: (family.get(n[:1], 3), n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='')
    ap.add_argument('--eval-dir', default='eval',
                    help="the run's evaluation folder to read (default eval; e.g. eval_view)")
    ap.add_argument('runs', nargs='*', help='default: every finished run')
    a = ap.parse_args()
    names = [r + (f'_{a.tag}' if a.tag else '') for r in (a.runs or finished_runs(a.tag))]
    rows = [collect(n, a.eval_dir) for n in names if (RUNS / n).exists()]
    res = HERE / 'results'
    res.mkdir(exist_ok=True)
    stem = 'summary' + (f'_{a.tag}' if a.tag else '')
    (res / f'{stem}.json').write_text(json.dumps(rows, indent=2))
    md = table(rows)
    (res / f'{stem}.md').write_text(md + '\n')
    print(md)


if __name__ == '__main__':
    main()
