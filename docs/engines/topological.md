# Engine 31 — Topological Data Analysis Engine (`topological`)

## Problem solved
Describe the shape of data — connected components, loops and voids that persist across scales — for
point clouds, distance matrices, graphs and images, and build Mapper graphs as topological summaries.

## Scientific & mathematical foundations
- **Vietoris–Rips persistent homology** (ripser, Z/2 coefficients): a filtration of simplicial
  complexes by scale; each homology class has a birth and death scale (persistence diagram / barcode).
- **Betti numbers** at scale r: `β_k(r) = #{bars with birth ≤ r < death}`.
- **Persistence entropy**: Shannon entropy of normalized finite bar lengths (optionally divided by log #bars).
- **Diagram distances** (persim): bottleneck (L∞ optimal matching with the diagonal) and 1-Wasserstein.
- **Explicit VR complex** at radius r: vertices, edges (`d ≤ r`) and triangles (3-cliques); Euler
  characteristic `χ = V − E + T` of the 2-skeleton; `β₀ = V − rank ∂₁`, `β₁ = E − rank ∂₁ − rank ∂₂`
  from exact GF(2) boundary ranks.
- **Cubical H0**: sublevel-set filtration of a 2-D image, union–find with the elder rule (the younger
  component dies at the merge value).
- **Cubical H1** by Alexander duality: a hole of `{f ≤ t}` is a bounded component of `{f > t}` under the
  dual connectivity (4 ↔ 8). The H1 pairs are the H0 pairs of `−f`, padded with a `−∞` border so the outside
  stays the oldest component, with birth and death swapped and negated: `[b, d) ↦ [−d, −b)`.
- **Persistence landscapes** (Bubenik 2015): `λ_k(t)` is the k-th largest value of the tents
  `max(0, min(t − b, d − t))`, with L1, L2 and sup norms of each layer.
- **Persistence images** (Adams et al. 2017): each finite bar becomes a Gaussian at (birth, persistence)
  weighted linearly in persistence; pixel values are exact integrals (error functions), so the image mass
  equals the total weight when the grid covers the kernels.
- **Mapper**: lens `f: X → ℝ` (PCA, coordinate, kNN density, centred L2 norm, eccentricity), uniform
  overlapping interval cover, DBSCAN clustering in each preimage, nerve graph (nodes = clusters, edges =
  shared points).
- **Graph topology**: shortest-path metric of a (weighted) graph → Rips filtration of the path metric;
  at scale 1 on an unweighted graph this is the clique complex.

## Algorithms
| id | backend | status |
|---|---|---|
| `persistent_homology` | ripser | implemented (requires ripser) |
| `betti_curve` | numpy | implemented |
| `persistence_entropy` | numpy | implemented |
| `diagram_distance` | persim | implemented (requires persim) |
| `vietoris_rips_complex` | scipy + GF(2) ranks | implemented |
| `cubical_persistence` | numpy union–find (H0; H1 by Alexander duality) | implemented |
| `persistence_landscape` | numpy | implemented |
| `persistence_image` | numpy + scipy.special.erf | implemented |
| `mapper` | numpy + sklearn DBSCAN + networkx | implemented (requires sklearn) |
| `graph_persistence` | scipy.csgraph + ripser | implemented (requires ripser) |

## Package integrations
ripser, persim (optional extra `topological`), scikit-learn (Mapper clustering), networkx, scipy.
giotto-tda and kmapper are optional/planned. gudhi (alpha and witness complexes) is not added: its wheels
bundle CGAL modules under the GPL, so adopting it is a licensing decision for the deploying organisation.

## Inputs
`points` (rows) or a symmetric zero-diagonal `distance_matrix`; `maxdim ≤ 2` (≤ 3000 points, ≤ 400 for
maxdim 2); diagrams as lists of `[birth, death]` with `null` for infinite death; images as 2-D lists;
graph edges as `[u, v]` or `[u, v, weight]`.

## Output interpretation
`summaries[k]` lists the most persistent features, the total persistence and the ratio between the
first and second longest finite bars (a large ratio indicates one dominant feature). Infinite deaths
are encoded as `null`. Long bars indicate robust features of the sample at those scales — they do not
by themselves prove the topology of the underlying space; short bars are typically noise.

## Assumptions
Z/2 coefficients; the metric (Euclidean or given) is meaningful; Mapper results depend on lens,
resolution, overlap and clustering parameters chosen by the user.

## Computational complexity
Rips persistence is exponential in maxdim in the worst case (~O(n³) for H1 in practice); VR complex
O(n² + triangles) plus GF(2) elimination; cubical H0 O(N log N) for N pixels; Mapper O(intervals ×
clustering cost); bottleneck/Wasserstein O(n³).

## Known limitations
Cubical persistence covers 2-D images only (no volumes); the VR complex is the 2-skeleton (b₂ reported is an upper bound);
Mapper supports a 1-D lens with uniform cover only; no alpha/witness complexes or multiparameter
persistence.

## Example use cases
- Detect a cyclic process (e.g. cell cycle, limit cycle) as a dominant H1 feature.
- Compare the topology of two materials' pore structures with the bottleneck distance.
- Summarize a high-dimensional dataset with a Mapper graph.

```json
{"engine_id": "topological", "algorithm_id": "persistent_homology",
 "inputs": {"points": [[1, 0], [0.7, 0.7], [0, 1], [-0.7, 0.7], [-1, 0], [-0.7, -0.7], [0, -1], [0.7, -0.7]]},
 "parameters": {"maxdim": 1, "scale": 0.9}}
```

## Validation benchmark
Noisy circle (n = 200, radius 1, noise sd 0.05, seed 0): exactly one dominant H1 bar (lifetime > 1 and
> 5× the second), Betti (1, 1) at r = 0.5 and one infinite H0 bar; the VR complex of a unit square at
r = 1.1 has χ = 0, β = (1, 1); cubical H0 of an image with two basins yields the single finite pair
(2, 5); cubical Betti numbers satisfy `β₀ − β₁ = χ` at every threshold of random integer images for both
connectivities, with χ from Gray's 2×2 bit-quad counts (independent of the homology code); a ring around
a plateau gives the H1 bar (1, 4); a single-bar landscape is the tent with L1 = 1 and L2 = √(2/3); a
persistence image's mass equals its total weight; an 8-cycle graph has β = (1, 1) at scale 1; persim bottleneck matches the hand-computed 0.15
(`tests/engines/test_topological.py`).

## Implementation status
Status PARTIAL: everything above is implemented and tested. Planned: alpha/witness complexes (pending the
gudhi licensing decision), 3-D cubical persistence, multi-dimensional Mapper lenses,
giotto-tda adapter, zigzag/multiparameter persistence.
