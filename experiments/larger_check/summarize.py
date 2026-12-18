"""Collect the larger-check runs into results/summary.{json,md}.

    python experiments/larger_check/summarize.py [--runs-root DIR] [--tag TAG]

Reads every finished run (a DONE marker) under the runs root (default $RUNS_ROOT, else
workflow_torch/runs/larger_check): out/metrics.json, out/training.log, train.time,
eval_test/ (the independent test set: the score) and eval_val/ (the validation events).

Two tables: one row per run, and one row per arm with the mean over its seeds and,
after +-, half the spread between them (the seed noise to compare differences against).
"""

import argparse
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1] / 'workflow_torch' / 'runs' / 'larger_check'
ARMS = ('B0', 'M', 'MP', 'MV', 'U', 'U400', 'U800', 'UG', 'UGT', 'UGN', 'U800_30_40')

# (key in the run row, column title, format); 'test.' and 'val.' read eval_test/eval_val
COLS = [
    ('s_per_epoch', 's/epoch', '{:.0f}'),
    ('peak_cuda_GB', 'GPU GB', '{:.1f}'),
    ('best_epoch', 'best ep', '{:.0f}'),
    ('best_val_l2', 'val L2', '{:.4f}'),
    ('test.nRMSE', 'test nRMSE', '{:.4f}'),
    ('test.nRMSE_e', 'nRMSE e', '{:.4f}'),
    ('test.nRMSE_vx', 'nRMSE vx', '{:.3f}'),
    ('test.nRMSE_vy', 'nRMSE vy', '{:.3f}'),
    ('test.nRMSE_vz', 'nRMSE vz', '{:.4f}'),
    ('test.MaxError_e', 'max err e', '{:.2f}'),
    ('test.vz_bias_odd_rms', 'vz odd', '{:.4f}'),
    ('test.S_ratio_first3', 'S first3', '{:.3f}'),
    ('test.E_ratio_first3', 'E first3', '{:.3f}'),
    ('test.vr_rel_mid_mean', 'v_r mid', '{:+.3f}'),
    ('test.peak_ratio_first3', 'peak e', '{:.3f}'),
    ('test.e_edge_ratio_first3', 'e edge', '{:.3f}'),
    ('test.vel_err_ew_vx', 'dvx ew', '{:.4f}'),
    ('test.vel_err_ew_vz', 'dvz ew', '{:.4f}'),
    ('test.n_events', 'test ev', '{:.0f}'),
]
DIAG_KEYS = ('vz_bias_odd_rms', 'vz_bias_even_rms', 'S_ratio_first3', 'S_ratio_mean',
             'E_ratio_first3', 'fo_ratio_mean', 'vr_rel_mid_mean', 'drift_rms_first3',
             'peak_ratio_first3', 'e_edge_ratio_first3', 'vel_err_ew_vx', 'vel_err_ew_vy',
             'vel_err_ew_vz')
FIELD_KEYS = {'ε': 'e', 'vx': 'vx', 'vy': 'vy', 'vz': 'vz'}


def _json(p):
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (ValueError, OSError):
        return None


def _grep(p, pattern):
    if not p.exists():
        return None
    m = re.findall(pattern, p.read_text())
    return float(m[-1]) if m else None


def _eval(d):
    """The flat numbers of one evaluation folder (or None)."""
    me = _json(d / 'metrics_eval.json')
    if not me:
        return None
    out = {k: me[k] for k in ('nRMSE', 'RMSE', 'MaxError', 'active_frac') if k in me}
    for metric, per in (me.get('per_field') or {}).items():
        for f, v in per.items():
            out[f'{metric}_{FIELD_KEYS.get(f, f)}'] = v
    ov = me.get('data_overlap') or {}
    out['n_events'] = ov.get('n_events')
    out['n_in_train'] = ov.get('n_in_train')
    diag = _json(d / 'diag' / 'field_diagnostics.json') or {}
    diag = diag.get('summary', diag)
    out.update({k: diag[k] for k in DIAG_KEYS if k in diag})
    return out


def collect(rd):
    row = {'run': rd.name, 'arm': rd.name.split('_s')[0]}
    hist = _json(rd / 'out' / 'metrics.json')
    if hist:
        tr, ev = hist.get('train', {}), hist.get('eval', {})
        if tr.get('time'):
            row['s_per_epoch'] = sum(tr['time']) / len(tr['time'])
        l2 = [k for k in ev if k.endswith('_l2')]
        if l2 and ev[l2[0]]:
            vals = ev[l2[0]]
            i = min(range(len(vals)), key=vals.__getitem__)
            row['best_val_l2'] = vals[i]
            row['best_epoch'] = (ev.get('epoch') or [None] * len(vals))[i]
    cfg = rd / 'train.yaml'
    if cfg.exists():
        import yaml
        c = yaml.safe_load(cfg.read_text())
        row['epochs'], row['seed'] = c.get('n_epochs'), c.get('seed')
    row['peak_cuda_GB'] = _grep(rd / 'out' / 'training.log', r'peak CUDA memory:\s+([\d.]+) GB')
    t = rd / 'train.time'
    if t.exists():
        m = re.search(r'Elapsed \(wall clock\) time.*: ([\d:.]+)', t.read_text())
        if m:
            parts = [float(x) for x in m.group(1).split(':')]
            row['wall_h'] = sum(v * 60 ** i for i, v in enumerate(reversed(parts))) / 3600
    row['test'] = _eval(rd / 'eval_test')
    row['val'] = _eval(rd / 'eval_val')
    return row


def _get(r, key):
    v = r
    for k in key.split('.'):
        v = v.get(k) if isinstance(v, dict) else None
    return v


def run_table(rows):
    out = ['| run | ' + ' | '.join(c[1] for c in COLS) + ' |', '|' + '---|' * (len(COLS) + 1)]
    for r in rows:
        cells = [r['run']]
        for key, _, fmt in COLS:
            v = _get(r, key)
            cells.append('' if v is None else fmt.format(v))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def arm_rows(rows):
    arms = {}
    for r in rows:
        arms.setdefault(r['arm'], []).append(r)
    out = []
    for arm in sorted(arms, key=lambda a: (ARMS.index(a) if a in ARMS else 99, a)):
        rs = arms[arm]
        row = {'arm': arm, 'n_seeds': len(rs), 'mean': {}, 'half_spread': {}}
        for key, _, _ in COLS:
            vals = [v for v in (_get(r, key) for r in rs) if v is not None]
            if vals:
                row['mean'][key] = sum(vals) / len(vals)
                row['half_spread'][key] = (max(vals) - min(vals)) / 2
        out.append(row)
    return out


def arm_table(arms):
    out = ['| arm | seeds | ' + ' | '.join(c[1] for c in COLS) + ' |',
           '|' + '---|' * (len(COLS) + 2)]
    for a in arms:
        cells = [a['arm'], str(a['n_seeds'])]
        for key, _, fmt in COLS:
            m = a['mean'].get(key)
            if m is None:
                cells.append('')
            elif a['n_seeds'] > 1 and key != 'test.n_events':
                cells.append(f"{fmt.format(m)} ± {fmt.format(a['half_spread'][key]).lstrip('+')}")
            else:
                cells.append(fmt.format(m))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs-root', default=os.environ.get('RUNS_ROOT') or str(DEFAULT_ROOT))
    ap.add_argument('--tag', default='', help='read the runs <arm>_s<k>_TAG only')
    a = ap.parse_args()
    root = Path(a.runs_root)
    sfx = f'_{a.tag}' if a.tag else ''
    dirs = [d for d in sorted(root.glob('*_s*')) if (d / 'DONE').exists()
            and (d.name.endswith(sfx) if sfx else d.name.count('_') == 1)]
    rows = [collect(d) for d in dirs]
    rows.sort(key=lambda r: (ARMS.index(r['arm']) if r['arm'] in ARMS else 99, r['run']))
    arms = arm_rows(rows)
    res = HERE / 'results'
    res.mkdir(exist_ok=True)
    stem = 'summary' + sfx
    (res / f'{stem}.json').write_text(json.dumps({'runs': rows, 'arms': arms}, indent=2))
    md = (f'Runs from {root}; test = the independent test set (eval_test), '
          'mean ± half the spread over seeds.\n\n## Arms\n\n' + arm_table(arms)
          + '\n\n## Runs\n\n' + run_table(rows) + '\n')
    (res / f'{stem}.md').write_text(md)
    print(md)


if __name__ == '__main__':
    main()
