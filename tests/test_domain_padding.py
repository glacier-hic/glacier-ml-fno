"""domain_padding for model_type fno (workflow_torch/_model.py)."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / 'workflow_torch') not in sys.path:
    sys.path.insert(0, str(ROOT / 'workflow_torch'))

from _model import build_model, parse_domain_padding  # noqa: E402

KW = dict(n_modes=[4, 4, 4, 4], hidden_channels=8, device=torch.device('cpu'),
          log=lambda *a, **k: None)


def test_parse_forms():
    assert parse_domain_padding(None) is None and parse_domain_padding(0) is None
    assert parse_domain_padding({}) is None
    assert parse_domain_padding(0.1) == [0.1] * 4
    assert parse_domain_padding({'eta': 0.25, 'tau': 0.125}) == [0, 0, 0.25, 0.125]
    assert parse_domain_padding([0, 0, 0.25, 0]) == [0, 0, 0.25, 0]
    for bad, err in (({'z': 0.1}, ValueError), ([0.1, 0.1], ValueError), (-0.1, ValueError),
                     (2.0, ValueError), (True, TypeError), ('0.1', TypeError)):
        with pytest.raises(err):
            parse_domain_padding(bad)


def test_padded_fno_same_shape_same_weights_other_output():
    torch.manual_seed(0)
    plain = build_model('fno', **KW)
    padded = build_model('fno', domain_padding={'eta': 0.25, 'tau': 0.25}, **KW)
    # no weights of its own: a checkpoint loads into either model
    assert plain.state_dict().keys() == padded.state_dict().keys()
    padded.load_state_dict(plain.state_dict())
    x = torch.randn(2, 4, 8, 8, 8, 12)
    with torch.no_grad():
        yp, yq = plain(x), padded(x)
    assert yq.shape == yp.shape == x.shape
    assert not torch.allclose(yp, yq)           # the padding changes what the layers see


def test_other_models_refuse_padding():
    with pytest.raises(ValueError, match='fno only'):
        build_model('causal_fno4d', domain_padding=0.1, causal_cfg={'n_layers': 2}, **KW)
    build_model('causal_fno4d', domain_padding=0, causal_cfg={'n_layers': 2}, **KW)  # 0 is fine
