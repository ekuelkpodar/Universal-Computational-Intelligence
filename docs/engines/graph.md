# Engine 05 — Graph Engine (`graph`)

Static graph analytics: statistics, traversal, shortest paths, components, centralities (NetworkX and igraph backends with cross-checks), community detection with modularity, clustering, spectral analysis, embeddings, motifs, similarity, partitioning, link prediction with held-out AUC, seeded random graph generators, bipartite projection, hypergraph basics and weight/direction-preserving sparse adjacency.

## Problem solved

Static network analysis: describe a graph's structure, find paths and components, rank nodes, detect communities, compute spectra and embeddings, count motifs, compare graphs, partition them, predict missing links, generate random-graph null models, and handle bipartite, hypergraph and sparse-matrix representations. Helper functions (`build_graph`, `to_igraph`, `graph_viz`) are reused by the other network engines.

## Scientific & mathematical foundations

- **Paths**: BFS (unweighted), Dijkstra (non-negative weights), Bellman-Ford (negative weights with negative-cycle detection).
- **Centrality**: degree, betweenness (Brandes), closeness (Wasserman-Faust for disconnected graphs), eigenvector (Perron-Frobenius), PageRank (damped random walk), Katz.
- **Communities**: modularity Q = (1/2m) sum_ij [A_ij - k_i k_j / 2m] delta(c_i, c_j) optimised by Louvain / Leiden / greedy agglomeration; label propagation; partition quality (coverage, performance).
- **Spectral graph theory**: Laplacian L = D - A, normalised Laplacian, algebraic connectivity (Fiedler value), spectral partitioning by the Fiedler vector, spectral embeddings.
- **Embeddings**: Laplacian eigenmaps and node2vec-style biased random walks factorised via PPMI + truncated SVD (the matrix-factorisation view of skip-gram, Levy & Goldberg 2014).
- **Link prediction**: neighbourhood scores (Jaccard, Adamic-Adar, resource allocation, preferential attachment, common neighbours) evaluated by held-out edge AUC with bootstrap CIs.
- **Random graphs**: Erdős-Rényi, Barabási-Albert, Watts-Strogatz, stochastic block model, configuration model, random geometric graph.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `graph_stats` | networkx | — | implemented |
| `traversal` | networkx | — | implemented |
| `shortest_paths` | networkx | — | implemented |
| `components` | networkx | — | implemented |
| `centrality` | networkx \| igraph | — | implemented |
| `community_detection` | networkx \| igraph (leiden, louvain_igraph) | — | implemented |
| `clustering` | networkx | — | implemented |
| `spectral_analysis` | numpy.linalg.eigh | — | implemented |
| `graph_embedding` | numpy (Laplacian eigenmaps \| biased random walks + PPMI + truncated SVD) | — | implemented |
| `motifs` | networkx | — | implemented |
| `graph_similarity` | networkx + numpy | — | implemented |
| `partitioning` | networkx.kernighan_lin_bisection \| Fiedler vector | — | implemented |
| `link_prediction` | networkx | — | implemented |
| `random_graph` | networkx generators (seeded) | — | implemented |
| `bipartite_projection` | networkx.algorithms.bipartite | — | implemented |
| `hypergraph_analysis` | numpy + networkx | — | implemented |
| `sparse_adjacency` | scipy.sparse | — | implemented |

Algorithm summaries:

- `graph_stats` — Size, density, degree distribution, connectivity, clustering, assortativity and diameter.
- `traversal` — Breadth- or depth-first traversal order, tree edges and BFS depths from a source node.
- `shortest_paths` — Single-source / single-pair / bounded all-pairs shortest paths (BFS, Dijkstra, Bellman-Ford).
- `components` — Connected (undirected), strongly or weakly connected components with sizes and membership.
- `centrality` — Degree, betweenness, closeness, eigenvector, PageRank and Katz centralities with backend choice and cross-check.
- `community_detection` — Community detection (Louvain, label propagation, greedy modularity, Leiden) with modularity and partition quality.
- `clustering` — Local clustering coefficients, average clustering, transitivity and square clustering.
- `spectral_analysis` — Adjacency, Laplacian and normalised Laplacian spectra, algebraic connectivity, Fiedler vector, spectral gap.
- `graph_embedding` — Node embeddings via Laplacian eigenmaps or node2vec-style biased walks factorised as PPMI+SVD.
- `motifs` — Triangle counts (per node and total) and the directed triad census (16 MAN classes).
- `graph_similarity` — Edge Jaccard (label-aligned), node Jaccard, Laplacian/adjacency spectral distance and exact GED for tiny graphs.
- `partitioning` — Graph bisection by Kernighan-Lin or by the sign/median of the Fiedler vector; reports cut size and balance.
- `link_prediction` — Neighbourhood-based link prediction with held-out-edge AUC and precision evaluation.
- `random_graph` — Seeded random graph generators (ER, BA, WS, SBM, configuration, random geometric) with sanity checks.
- `bipartite_projection` — One-mode projection of a bipartite graph (unweighted, shared-neighbour count, Newman collaboration or Jaccard).
- `hypergraph_analysis` — Incidence matrix, node degrees, edge-size distribution, clique expansion and hyperedge line graph.
- `sparse_adjacency` — Convert to a COO/CSR adjacency (and optional Laplacian) preserving weights, direction and node order.

## Package integrations

NetworkX is the reference backend; python-igraph provides fast Leiden/Louvain and an optional centrality backend with a `cross_check` mode that reports maximum absolute differences between the two implementations. SciPy supplies sparse matrices and eigen-solvers.

Primary packages: networkx, scipy, numpy. Optional / not installed (adapters planned unless stated): igraph (python-igraph), networkit, graph-tool, XGI, gensim (skip-gram node2vec).

## Inputs

Graphs are `GraphInput` objects: `{"edges": [[u, v] | [u, v, w], ...], "nodes": [...], "directed": false}`. Hypergraphs use `HypergraphDefinition` (nodes, hyperedges, weights); graph similarity takes two graphs. Size limits: 50 000 nodes / 500 000 edges in general, smaller limits for O(n^2)-O(n^3) algorithms (all-pairs paths, dense spectra, graph edit distance).

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Node-level results are dictionaries keyed by node id (as strings), with `top_k` rankings; community results include the partition, modularity and per-community sizes; spectral results return eigenvalues and gap statistics; link prediction returns ranked candidate pairs and held-out AUC with a bootstrap interval. Network visualizations colour nodes by community or score.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Edge weights, when given, are non-negative costs for path algorithms and affinities for community/centrality algorithms (NetworkX convention).
- Edge weights are interpreted as distances for shortest paths and as strengths for centrality/community algorithms (documented per algorithm).

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `graph_stats`: O(n + m) plus O(n m) for diameter
- `traversal`: O(n + m)
- `shortest_paths`: Dijkstra O((n+m) log n); Bellman-Ford O(n m); all-pairs O(n (n+m) log n)
- `components`: O(n + m)
- `centrality`: betweenness O(n m); others O(m) per iteration
- `community_detection`: Louvain ~O(m log n)
- `clustering`: O(n d^2)
- `spectral_analysis`: O(n^3) (n <= 3000)
- `graph_embedding`: spectral O(n^3); node2vec_ppmi O(n * walks * length + n^2 d)
- `motifs`: triangles O(m^1.5); triad census O(n^2) worst case
- `graph_similarity`: Jaccard O(m); spectral O(n^3); GED exponential
- `partitioning`: KL O(n^2 log n) per pass; spectral O(n^3)
- `link_prediction`: O(#pairs * d)
- `random_graph`: O(n + m) (ER O(n^2) for dense p)
- `bipartite_projection`: O(sum over bottom nodes of deg^2)
- `hypergraph_analysis`: O(sum |e|^2)
- `sparse_adjacency`: O(n + m)

## Known limitations

- Exact algorithms (all-pairs paths, betweenness, dense spectra) are bounded by per-algorithm node limits.
- Graph edit distance is exponential and restricted to tiny graphs.
- node2vec_ppmi factorises the positive PMI matrix of biased walk co-occurrences instead of training skip-gram (Qiu et al. 2018 show equivalence in expectation).
- Multigraphs are collapsed to simple graphs by GraphInput.

## Example use cases

- Identify influential actors in a collaboration network
- Detect communities in a protein-interaction graph
- Generate null-model graphs for hypothesis testing
- Predict missing links in a knowledge network

Example request:

```json
{
  "engine_id": "graph",
  "algorithm_id": "centrality",
  "inputs": {
    "graph": {
      "edges": [
        [
          "a",
          "b"
        ],
        [
          "b",
          "c"
        ],
        [
          "c",
          "d"
        ],
        [
          "d",
          "e"
        ]
      ]
    }
  },
  "parameters": {
    "measures": [
      "degree",
      "betweenness",
      "closeness"
    ]
  },
  "seed": 0
}
```

## Validation benchmark

Path graph P5 betweenness/closeness/degree and a weighted 5-node graph Dijkstra/Bellman-Ford distances against hand-computed values; PageRank NetworkX vs igraph agreement.

`tests/engines/test_graph.py` (8 tests): path graph P5 centralities vs closed forms; weighted Dijkstra/Bellman-Ford distances; NetworkX vs igraph cross-check on Zachary's karate club; community detection quality and reproducibility; spectral and component analysis; link prediction, motifs and generators; similarity, partitioning, bipartite projection, hypergraph and sparse round-trip; invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 17 (table above).

Planned (not implemented):

- skip-gram (word2vec) node2vec training (gensim adapter)
- networkit / graph-tool backends for very large graphs
- higher-order motif census (4-node motifs)
