"""Private helpers shared by engine implementations (not engines; skipped by registry discovery).

* ``numeric`` — array validation, safe-expression ODE right-hand sides, downsampling.
* ``graphs`` — ``GraphInput`` to NetworkX/igraph conversion with size limits, graph visualisation.
* ``cascades`` — Motter-Lai load-redistribution cascade.

Engines import from here rather than from each other, so that no engine module depends on another.
"""

from ucip.engines._shared.cascades import motter_lai
from ucip.engines._shared.graphs import (
    MAX_EDGES,
    MAX_NODES,
    build_graph,
    edge_list,
    graph_viz,
    is_weighted,
    node_map,
    seed_igraph,
    to_igraph,
)
from ucip.engines._shared.numeric import (
    MAX_ELEMENTS,
    as_array,
    downsample,
    ode_jacobian,
    ode_rhs,
    ode_structure,
    r2_score,
)

__all__ = ["MAX_EDGES", "MAX_NODES", "build_graph", "edge_list", "graph_viz", "is_weighted", "motter_lai", "node_map",
           "seed_igraph", "to_igraph", "MAX_ELEMENTS", "as_array", "downsample", "ode_jacobian", "ode_rhs", "ode_structure",
           "r2_score"]
