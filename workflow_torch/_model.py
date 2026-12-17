"""The shared model builder of the workflow_torch scripts: re-exported from
:mod:`glacierfno.model_builder`, where it lives so that :class:`glacierfno.inference.FnoPredictor`
(and the contribs that load a run with it) build a model exactly as training did.
"""

from glacierfno.model_builder import (  # noqa: F401
    _AR_MODES, PADDING_AXES, _warn_causal_window, build_model, embedding_scales,
    parse_domain_padding, tau_grid_origin)
