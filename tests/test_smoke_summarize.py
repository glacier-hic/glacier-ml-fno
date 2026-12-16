"""experiments/smoke_2x2/summarize.py: the table covers every finished run, not one batch."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'experiments' / 'smoke_2x2' / 'summarize.py'


@pytest.fixture
def summarize(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('smoke_summarize', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    here, runs = tmp_path / 'exp', tmp_path / 'runs'
    here.mkdir()
    for name in ('C1', 'P1h', 'B0', 'P1', 'B0s2', 'X9', 'eval'):
        (here / f'{name}.yaml').write_text('n_epochs: 1\n')
    monkeypatch.setattr(mod, 'HERE', here)
    monkeypatch.setattr(mod, 'RUNS', runs)
    return mod, runs


def _done(runs, name):
    (runs / name).mkdir(parents=True)
    (runs / name / 'DONE').write_text('x')


def test_finished_runs_in_table_order(summarize):
    mod, runs = summarize
    for n in ('C1', 'P1h', 'B0', 'P1', 'X9', 'eval', 'B0_timing'):
        _done(runs, n)
    (runs / 'B0s2').mkdir()                      # started, not finished
    assert mod.finished_runs() == ['B0', 'P1', 'P1h', 'C1', 'X9']
    assert mod.finished_runs('timing') == ['B0']
