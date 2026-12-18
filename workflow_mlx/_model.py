"""The shared model builder of the workflow_mlx scripts: re-exported from
:mod:`glacierfno.model_builder_mlx`, where it lives so that
:class:`glacierfno.inference.FnoPredictor`'s MLX backend builds a model exactly as the MLX
training does (the mirror of ``workflow_torch/_model.py``).
"""

from glacierfno.model_builder_mlx import (  # noqa: F401
    _AR_MODES, MODEL_TYPES, _warn_causal_window, build_model, tau_grid_origin)
