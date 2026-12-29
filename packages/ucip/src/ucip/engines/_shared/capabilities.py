"""Roadmap M4 capability manifest and the graph-change anomaly capability matrix.

``CAPABILITIES`` maps each of the 24 required capabilities to the registered operation that implements it, a small
reference case and a failure case (both exercised by ``tests/engines/test_graph_capabilities.py``), its complexity
limit and runnable example inputs. ``ANOMALY_MATRIX`` lists, for every requested anomaly dimension, whether the
graph-change detector (``anomaly_detection.structural_change_report``) supports it, which operation covers it
elsewhere, or why it is unsupported. Topology alone never supports causal or functional interpretations.
"""

from __future__ import annotations

from typing import Any


def _path(n: int) -> dict[str, Any]:
    return {"edges": [[i, i + 1] for i in range(n - 1)]}


def _cycle(n: int) -> dict[str, Any]:
    return {"edges": [[i, (i + 1) % n] for i in range(n)]}


def _star(m: int) -> dict[str, Any]:
    return {"edges": [[0, i] for i in range(1, m + 1)]}


_BARBELL = {"edges": [[a, b] for a in range(5) for b in range(a + 1, 5)]
            + [[a, b] for a in range(5, 10) for b in range(a + 1, 10)] + [[4, 5]]}

CAPABILITIES: list[dict[str, Any]] = [
    # ---------------------------------------------------------------- structure
    {"family": "structure", "capability": "structural equivalence", "engine": "graph",
     "algorithm": "structural_equivalence", "contract": "StructEqInputs -> classes_nonadjacent/adjacent, similar pairs",
     "reference": "star K1,4: the four leaves form one class", "failure": "similarity above max_pairs is refused",
     "limit": "O(sum d^2) co-neighbour entries (max_pairs)", "example": {"graph": _star(4)}},
    {"family": "structure", "capability": "role profiles", "engine": "graph", "algorithm": "role_profiles",
     "contract": "RoleInputs -> per-node role, role summary, silhouette",
     "reference": "barbell: bridge nodes separate from clique interiors", "failure": "fewer than 4 nodes refused",
     "limit": "O(recursion * m) features + k-means, n <= 50000", "example": {"graph": _BARBELL, "n_roles": 2}},
    {"family": "structure", "capability": "higher-order motifs", "engine": "graph", "algorithm": "graphlet_counts",
     "contract": "GraphletInputs -> induced 3- and 4-node graphlet counts",
     "reference": "brute-force induced counts on random graphs; K4 has one 4-clique",
     "failure": "directed input refused; wedges above max_wedges refused",
     "limit": "O(sum d^2 + m d_max^2)", "example": {"graph": _cycle(6)}},
    {"family": "structure", "capability": "dependency and redundancy changes", "engine": "graph",
     "algorithm": "redundancy_change", "contract": "RedundancyChangeInputs -> new/removed cut vertices and bridges, "
     "node-disjoint path counts per pair",
     "reference": "cycle C6 -> path P6: two node-disjoint paths become one; 4 new cut vertices",
     "failure": "pair absent from a snapshot refused", "limit": "O(n + m) + max-flow per pair (<= 200)",
     "example": {"before": _cycle(6), "after": _path(6), "pairs": [[0, 3]]}},
    # ---------------------------------------------------------------- symmetry
    {"family": "symmetry", "capability": "bounded automorphisms", "engine": "graph", "algorithm": "automorphisms",
     "contract": "AutomorphismInputs -> exact orbits, |Aut| (or lower bound), completeness flag",
     "reference": "|Aut(C6)| = 12, |Aut(K1,4)| = 24, P5 has orbits {0,4},{1,3},{2}",
     "failure": "more than 300 nodes refused; enumeration cap gives a lower bound",
     "limit": "n <= 300; exponential worst case", "example": {"graph": _cycle(6)}},
    {"family": "symmetry", "capability": "color-preserving orbits", "engine": "graph", "algorithm": "automorphisms",
     "contract": "AutomorphismInputs.color_attribute -> orbits preserving the attribute",
     "reference": "C6 with alternating colours: |Aut| = 6", "failure": "unknown colour attribute refused",
     "limit": "n <= 300", "example": {"graph": {**_cycle(6), "node_attributes": {str(i): {"c": i % 2} for i in range(6)}},
                                    "color_attribute": "c"}},
    {"family": "symmetry", "capability": "approximate neighborhood equivalence", "engine": "graph",
     "algorithm": "color_refinement", "contract": "RefinementInputs -> 1-WL classes (approximate, not orbits)",
     "reference": "every regular graph is one class; refinement classes of C6 + 2K3 coincide although not isomorphic",
     "failure": "iteration cap reached -> stable=false warning", "limit": "O((n + m) log n) per iteration",
     "example": {"graph": _path(5)}},
    {"family": "symmetry", "capability": "invariant checks", "engine": "graph", "algorithm": "invariant_check",
     "contract": "InvariantInputs -> verdict (isomorphic / not_isomorphic / undetermined) and distinguishing invariant",
     "reference": "C6 vs 2K3 distinguished by the Laplacian spectrum although WL hashes agree",
     "failure": "directed vs undirected refused", "limit": "n <= 3000 (spectrum); exact test n <= exact_max_nodes",
     "example": {"graph_a": _cycle(6), "graph_b": {"edges": [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]]}}},
    # ---------------------------------------------------------------- spectra
    {"family": "spectra", "capability": "spectral drift", "engine": "graph", "algorithm": "spectral_drift",
     "contract": "DriftInputs -> W1 drift, degree-preserving null mean/sd, z, empirical p",
     "reference": "identical snapshots give drift 0; ring -> two cliques gives p <= 0.05",
     "failure": "fewer than two edges refused; zero null spread gives z = null with a warning",
     "limit": "O(n^3) per spectrum, n <= 3000, times n_null + 2", "example": {"before": _cycle(12), "after": _path(12),
                                                                           "n_null": 20}},
    {"family": "spectra", "capability": "graph filtering", "engine": "graph", "algorithm": "graph_filter",
     "contract": "FilterInputs -> filtered node signal, Dirichlet energy before/after",
     "reference": "heat filter preserves the mean; a constant signal is unchanged",
     "failure": "missing node values refused unless missing='zero'", "limit": "O(nnz * Krylov steps), n <= 50000",
     "example": {"graph": _path(5), "signal": {str(i): float(i == 2) for i in range(5)}}},
    {"family": "spectra", "capability": "eigenspace change", "engine": "graph", "algorithm": "eigenspace_change",
     "contract": "EigenspaceInputs -> principal angles, eigengap, Davis-Kahan bound",
     "reference": "a relabelled copy gives zero angles; angles stay within the Davis-Kahan bound",
     "failure": "different node sets refused; zero eigengap warns", "limit": "dense n <= 1500 else ARPACK",
     "example": {"before": _BARBELL, "after": {"edges": _BARBELL["edges"] + [[0, 9]]}, "k": 2}},
    {"family": "spectra", "capability": "localization", "engine": "graph", "algorithm": "eigenvector_localization",
     "contract": "LocalizationInputs -> IPR and participation ratio per leading eigenvector",
     "reference": "star K1,m leading vector IPR = 1/4 + 1/(4m); complete graph IPR = 1/n",
     "failure": "repeated eigenvalues flagged as basis-dependent in the note", "limit": "dense n <= 1500 else ARPACK",
     "example": {"graph": _star(8), "k": 1}},
    # ---------------------------------------------------------------- geometry
    {"family": "geometry", "capability": "curvature", "engine": "graph", "algorithm": "curvature",
     "contract": "CurvatureInputs -> edge curvature (Forman or Ollivier), summary",
     "reference": "Ollivier (alpha=0) on K_n = (n-2)/(n-1); on C6 = 0; Forman on C_n = 0",
     "failure": "directed input refused; degree above max_degree_ollivier refused",
     "limit": "Forman O(m d); Ollivier O(m LP(d^2)), n <= 2000", "example": {"graph": _cycle(6), "method": "ollivier"}},
    {"family": "geometry", "capability": "geometric embeddings", "engine": "graph", "algorithm": "graph_embedding",
     "contract": "existing EmbeddingInputs -> node coordinates (spectral / random-walk SVD)",
     "reference": "spectral embedding of a path is monotone along the path", "failure": "dimension >= n refused",
     "limit": "see graph_embedding", "example": {"graph": _path(10), "method": "spectral", "dimensions": 2}},
    {"family": "geometry", "capability": "manifold diagnostics", "engine": "graph", "algorithm": "manifold_diagnostics",
     "contract": "ManifoldInputs -> ball-growth dimension, sampled Gromov delta",
     "reference": "path ~ 1 and 2-D grid ~ 2 growth dimension; trees have delta 0",
     "failure": "component smaller than 10 nodes refused", "limit": "O(n_sources (n + m))",
     "example": {"graph": _path(40)}},
    {"family": "geometry", "capability": "permutation-equivariant features", "engine": "graph",
     "algorithm": "equivariant_features",
     "contract": "EquivariantInputs -> node features, invariant readouts, measured equivariance error",
     "reference": "a relabelled graph gives permuted features and identical readouts",
     "failure": "non-numeric attribute refused", "limit": "O(layers * nnz * features)",
     "example": {"graph": _path(6), "layers": 2}},
    # ---------------------------------------------------------------- emergence
    {"family": "emergence", "capability": "bifurcation tracking", "engine": "network_dynamics",
     "algorithm": "sync_bifurcation",
     "contract": "SyncBifurcationInputs -> forward/backward r(K), onset with bootstrap CI, hysteresis gap",
     "reference": "all-to-all Lorentzian: onset near Kc = 2 gamma, r matches sqrt(1 - Kc/K)",
     "failure": "sweep below the transition -> onset undefined with a warning",
     "limit": "len(K) * 2 * replicates simulations, n <= 2000",
     "example": {"n": 100, "coupling_values": [0.2, 0.6, 1.0, 1.4, 1.8], "replicates": 1,
                 "t_transient": 10, "t_measure": 10}},
    {"family": "emergence", "capability": "synchronization", "engine": "network_dynamics", "algorithm": "kuramoto",
     "contract": "existing KuramotoInputs -> r(t), steady r, frequency locking",
     "reference": "above Kc the steady r approaches the mean-field value", "failure": "wrong-length frequencies refused",
     "limit": "O(steps (n + m)), n <= 5000", "example": {"n": 50, "coupling": 2.0, "t_final": 20, "n_points": 50}},
    {"family": "emergence", "capability": "phase-transition indicators", "engine": "complexity_analysis",
     "algorithm": "early_warning",
     "contract": "existing EWSInputs -> rolling variance/autocorrelation with Kendall tau and surrogate p",
     "reference": "an AR(1) series with rising coefficient gives positive tau", "failure": "series too short refused",
     "limit": "O(n * window)", "example": None},
    {"family": "emergence", "capability": "self-organization statistics", "engine": "complexity_analysis",
     "algorithm": "emergence_metrics",
     "contract": "existing EmergenceInputs -> permutation/statistical complexity, integration, O-information",
     "reference": "white noise has near-maximal permutation entropy", "failure": "no series given refused",
     "limit": "see emergence_metrics", "example": None},
    # ---------------------------------------------------------------- model selection
    {"family": "model_selection", "capability": "algorithm recommendation", "engine": None,
     "algorithm": "ucip.runtime.selector.recommend",
     "contract": "profile + objective -> recommendations with reasons, rejected alternatives",
     "reference": "a graph profile recommends graph-engine algorithms that exist in the registry",
     "failure": "unknown objective yields no recommendation (explicit, not guessed)",
     "limit": "rule-based (v1); not learned from outcomes", "example": None},
    {"family": "model_selection", "capability": "held-out comparison", "engine": "graph",
     "algorithm": "link_prediction_comparison",
     "contract": "LinkCompareInputs -> AUC per method on one shared split, paired bootstrap CIs",
     "reference": "on a modular graph resource allocation beats preferential attachment",
     "failure": "too few edges after the hold-out refused", "limit": "O(methods * pairs * d)",
     "example": None},
    {"family": "model_selection", "capability": "resource-aware planning", "engine": None,
     "algorithm": "ucip.runtime.selector.plan",
     "contract": "candidates + budgets -> admitted / rejected with estimates and reasons",
     "reference": "a dense spectral request on 20000 nodes is rejected under a 512 MB budget, a sparse one admitted",
     "failure": "unknown algorithm rejected with a reason", "limit": "uses pre-execution estimates only",
     "example": None},
    {"family": "model_selection", "capability": "adaptive budget allocation", "engine": "experimentation",
     "algorithm": "successive_halving",
     "contract": "HalvingInputs -> best arm, per-round scores and kept arms, runs used vs full budget",
     "reference": "eight noisy quadratic arms: the minimum arm is selected with fewer runs than full evaluation",
     "failure": "schedule above max_total_runs refused; all-failed round refused",
     "limit": "arms * log_eta(max/min) rounds", "example": None},
]

SUPPORTED = "supported"
MAPPED = "mapped"
UNSUPPORTED = "unsupported"
TOPOLOGY_RULE = "Topology alone cannot establish this; it needs observed dynamics, interventions or domain knowledge."

ANOMALY_MATRIX: list[dict[str, Any]] = [
    {"dimension": "connectivity", "status": SUPPORTED, "statistic": "components and giant-component fraction"},
    {"dimension": "centrality", "status": SUPPORTED, "statistic": "1 - Spearman rank correlation of betweenness on common nodes (sampled above 500 nodes)"},
    {"dimension": "communities", "status": SUPPORTED, "statistic": "greedy-modularity Q"},
    {"dimension": "motifs", "status": SUPPORTED, "statistic": "global transitivity (triangle density)"},
    {"dimension": "symmetry", "status": SUPPORTED, "statistic": "number of colour-refinement classes per node"},
    {"dimension": "spectra", "status": SUPPORTED, "statistic": "W1 distance of normalised-Laplacian spectra"},
    {"dimension": "dependency", "status": SUPPORTED, "statistic": "articulation points per node"},
    {"dimension": "redundancy", "status": SUPPORTED, "statistic": "bridges per edge"},
    {"dimension": "resilience", "status": SUPPORTED,
     "statistic": "giant-component fraction after removing the top 5% degree nodes"},
    {"dimension": "geometry", "status": SUPPORTED, "statistic": "mean augmented Forman curvature"},
    {"dimension": "hierarchy", "status": SUPPORTED, "statistic": "degree assortativity"},
    {"dimension": "synchronization", "status": MAPPED, "operation": "network_dynamics.kuramoto / "
     "complexity_analysis.phase_synchronization", "reason": "needs phase or oscillator observations, not topology"},
    {"dimension": "flow", "status": MAPPED, "operation": "optimization max-flow / propagation engines",
     "reason": "needs capacities or observed flows"},
    {"dimension": "timing", "status": MAPPED, "operation": "network_dynamics.temporal_paths / temporal_centrality",
     "reason": "needs time-stamped edges"},
    {"dimension": "multilayer", "status": MAPPED, "operation": "network_dynamics.multilayer_analysis",
     "reason": "needs a multilayer network definition"},
    {"dimension": "topology", "status": MAPPED, "operation": "topological.graph_persistence",
     "reason": "persistent homology of a filtered graph"},
    {"dimension": "information", "status": MAPPED, "operation": "information_theory.transfer_entropy_network",
     "reason": "needs node time series"},
    {"dimension": "causal structure", "status": UNSUPPORTED, "reason": TOPOLOGY_RULE,
     "operation": "causal engine with explicit assumptions and data"},
    {"dimension": "function", "status": UNSUPPORTED, "reason": TOPOLOGY_RULE},
    {"dimension": "systemic coupling", "status": UNSUPPORTED, "reason": TOPOLOGY_RULE,
     "operation": "resilience.cascade_recovery / stress_test with a declared dependency model"},
]
