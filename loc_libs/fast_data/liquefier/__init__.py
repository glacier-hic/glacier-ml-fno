"""Pure-Python port of X-SCAPE's CausalLiquefier jet source.

No GSL, no X-SCAPE runtime: the kernel is the analytic Green's function of causal (telegraph)
diffusion, reimplemented from `src/liquefier/CausalLiquefier.cc` and `src/framework/LiquefierBase.cc`
in numpy, and validated against the C++ unit tests in `examples/unittests/causal_liquifier.cc`.

    params   parameter block and derived constants (c_diff, gamma_relax)
    kernel   the Green's function itself
    droplets droplet container, parton -> droplet, YAML placement
    deposit  grid weights and the Milne basis conversion
    source   CausalLiquefierSource, duck-typed to the FV solver's source hook
"""

from .params import LiquefierParams, XSCAPE_DEFAULTS

__all__ = ["LiquefierParams", "XSCAPE_DEFAULTS"]
