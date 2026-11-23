"""Default, locked batch-one BF16 implementation."""
from .graph import Candidate, GraphSuffix
from .kernels import make_fused
from .prefix import PrefixGraph

CONFIG = dict(tile=4, end_only=False, pack_qkv=False, wide_scatter=True,
              prefix_graph=True, joined=False)


def accelerated(core, coefficients, updates):
    backend = Candidate(core, coefficients, updates, layout=True, graph=False)
    backend.suffix = GraphSuffix(make_fused(
        core, coefficients, updates, fused=True, gather=True, rope_cache=True,
        tile=CONFIG['tile'], end_only=CONFIG['end_only'], wide_scatter=CONFIG['wide_scatter']))
    backend.prefix_run = PrefixGraph(core)
    return backend
