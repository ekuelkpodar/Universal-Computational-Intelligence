"""Engine 31 — Topological Data Analysis Engine: persistent homology (ripser), Betti numbers,
persistence entropy, diagram distances (persim), Vietoris-Rips complexes with GF(2) homology,
cubical H0 persistence of images, Mapper graphs and graph-derived persistence."""

from __future__ import annotations

import itertools
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.sparse import csgraph, csr_matrix
from scipy.spatial.distance import pdist, squareform

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus
from ucip.engines._shared import as_array

MAX_POINTS = 3000
Diagram = list[tuple[float | None, float | None]]  # (birth, death); null death = infinity


def _diag_out(d: np.ndarray) -> list[list[float | None]]:
    return [[float(b), None if not np.isfinite(e) else float(e)] for b, e in d]


def _diag_in(d: Diagram, name: str) -> np.ndarray:
    a = np.array([[b if b is not None else np.nan, e if e is not None else np.inf] for b, e in d], dtype=float).reshape(-1, 2)
    if np.any(np.isnan(a)):
        raise InputValidationError(f"{name}: birth values must be numbers")
    if np.any(a[:, 1] < a[:, 0]):
        raise InputValidationError(f"{name}: death must be >= birth")
    return a


def persistence_entropy(d: np.ndarray, normalize: bool = True) -> float | None:
    life = d[:, 1] - d[:, 0]
    life = life[np.isfinite(life) & (life > 0)]
    if life.size == 0:
        return None
    pr = life / life.sum()
    h = float(-np.sum(pr * np.log(pr)))
    return h / np.log(life.size) if normalize and life.size > 1 else (0.0 if normalize else h)


def _betti_at(dgms: list[np.ndarray], r: float) -> list[int]:
    return [int(np.sum((d[:, 0] <= r) & (d[:, 1] > r))) for d in dgms]


def _summaries(dgms: list[np.ndarray], top_k: int) -> list[dict]:
    out = []
    for dim, d in enumerate(dgms):
        life = d[:, 1] - d[:, 0]
        fin = np.isfinite(life)
        order = np.argsort(-np.where(fin, life, np.inf))
        gaps = None
        if fin.sum() >= 2:
            s = np.sort(life[fin])[::-1]
            gaps = float(s[0] / s[1]) if s[1] > 0 else None
        out.append({"dimension": dim, "n_features": int(d.shape[0]), "n_infinite": int((~fin).sum()),
                    "max_finite_lifetime": float(life[fin].max()) if fin.any() else None,
                    "total_persistence": float(life[fin].sum()), "persistence_entropy_normalized": persistence_entropy(d),
                    "top_features": [{"birth": float(d[i, 0]), "death": None if not fin[i] else float(d[i, 1]),
                                      "lifetime": None if not fin[i] else float(life[i])} for i in order[:top_k]],
                    "dominance_ratio_1st_2nd": gaps})
    return out


def _diagram_viz(dgms: list[np.ndarray], title: str) -> list[dict]:
    fin = [d[np.isfinite(d[:, 1])] for d in dgms]
    mx = max([float(d.max()) for d in fin if d.size] + [1.0])
    data = [{"type": "scatter", "mode": "markers", "name": f"H{k}", "x": d[:, 0].tolist(), "y": d[:, 1].tolist()}
            for k, d in enumerate(fin)]
    data.append({"type": "scatter", "mode": "lines", "name": "diagonal", "x": [0, mx], "y": [0, mx], "line": {"dash": "dash"}})
    diag = {"kind": "plotly", "title": title, "figure": {"data": data, "layout": {"title": {"text": title},
            "xaxis": {"title": {"text": "birth"}}, "yaxis": {"title": {"text": "death"}}}}}
    bars, y = [], 0
    for k, d in enumerate(dgms):
        life = d[:, 1] - d[:, 0]
        for i in np.argsort(-np.where(np.isfinite(life), life, np.inf))[:50]:
            death = d[i, 1] if np.isfinite(d[i, 1]) else mx * 1.05
            bars.append({"type": "scatter", "mode": "lines", "x": [float(d[i, 0]), float(death)], "y": [y, y],
                         "name": f"H{k}", "legendgroup": f"H{k}", "showlegend": False})
            y += 1
    barcode = {"kind": "plotly", "title": "Barcode (top 50 bars per dimension)",
               "figure": {"data": bars, "layout": {"title": {"text": "Barcode"}, "xaxis": {"title": {"text": "scale"}}}}}
    return [diag, barcode]


def _gf2_rank(columns: list[int]) -> int:
    """Rank over GF(2) of vectors encoded as Python int bitmasks (pivot on lowest set bit)."""
    pivots: dict[int, int] = {}
    rank = 0
    for v in columns:
        while v:
            low = v & -v
            if low in pivots:
                v ^= pivots[low]
            else:
                pivots[low] = v
                rank += 1
                break
    return rank


_N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_N8 = _N4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def _sublevel_h0(img: np.ndarray, nb: list[tuple[int, int]], min_persistence: float, ctx) -> list[tuple[float, float]]:
    """Finite H0 pairs of the sublevel-set filtration of a 2-D array (union-find, elder rule)."""
    h, w = img.shape
    flat = img.ravel()
    order = np.argsort(flat, kind="stable")
    parent = -np.ones(h * w, dtype=np.int64)
    birth = np.empty(h * w)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    pairs = []
    for step, idx in enumerate(order):
        if step % 200_000 == 0:
            ctx.check_cancelled()
        parent[idx] = idx
        birth[idx] = flat[idx]
        r, c = divmod(int(idx), w)
        for dr, dc in nb:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w:
                j = rr * w + cc
                if parent[j] < 0:
                    continue
                a, b = find(idx), find(j)
                if a == b:
                    continue
                young, old = (a, b) if birth[a] > birth[b] or (birth[a] == birth[b] and a > b) else (b, a)
                if flat[idx] - birth[young] > min_persistence:
                    pairs.append((float(birth[young]), float(flat[idx])))
                parent[young] = old
    return pairs


def cubical_h1(img: np.ndarray, connectivity: int, min_persistence: float, ctx) -> list[tuple[float, float]]:
    """H1 pairs of the sublevel-set filtration by Alexander duality: a hole of {f <= t} is a bounded component of
    {f > t} under the dual connectivity, so the pairs are the H0 pairs of -f (padded with a -inf border that stays
    the oldest component) with birth and death swapped and negated."""
    g = np.pad(-img, 1, constant_values=-np.inf)
    dual = _N8 if connectivity == 4 else _N4
    return sorted(((-d, -b) for b, d in _sublevel_h0(g, dual, min_persistence, ctx) if np.isfinite(b)),
                  key=lambda t: -(t[1] - t[0]))


def landscape(d: np.ndarray, grid: np.ndarray, k: int) -> np.ndarray:
    """Persistence landscape layers lambda_1..lambda_k on ``grid`` (Bubenik 2015): the j-th largest tent value."""
    if d.size == 0:
        return np.zeros((k, grid.size))
    tents = np.maximum(0.0, np.minimum(grid[None, :] - d[:, :1], d[:, 1:] - grid[None, :]))
    tents = -np.sort(-tents, axis=0)
    out = np.zeros((k, grid.size))
    m = min(k, tents.shape[0])
    out[:m] = tents[:m]
    return out


class PHInputs(Inputs):
    points: list[list[float]] | None = Field(None, description="point cloud (rows)")
    distance_matrix: list[list[float]] | None = Field(None, description="alternatively a symmetric distance matrix")
    maxdim: int = Field(1, ge=0, le=2)
    threshold: float | None = Field(None, gt=0, description="maximum filtration value (default: full)")
    scale: float | None = Field(None, ge=0, description="also report Betti numbers at this scale")
    top_k: int = Field(5, ge=1, le=100)


class BettiInputs(Inputs):
    diagrams: list[Diagram] = Field(..., description="diagrams per dimension [[birth, death|null], ...]")
    scales: list[float] = Field(..., min_length=1, max_length=1000)


class EntropyInputs(Inputs):
    diagrams: list[Diagram]
    normalize: bool = True


class DistanceInputs(Inputs):
    diagram_a: Diagram
    diagram_b: Diagram
    metric: Literal["bottleneck", "wasserstein", "both"] = "both"


class VRInputs(Inputs):
    points: list[list[float]]
    radius: float = Field(..., gt=0, description="edge if distance <= radius")
    compute_homology: bool = True


class CubicalInputs(Inputs):
    image: list[list[float]] = Field(..., description="2-D grayscale image; sublevel-set filtration")
    connectivity: Literal[4, 8] = 4
    min_persistence: float = Field(0.0, ge=0)


class LandscapeInputs(Inputs):
    diagram: Diagram = Field(..., max_length=100_000, description="one homology dimension, [[birth, death|null], ...]")
    n_layers: int = Field(5, ge=1, le=100)
    t_min: float | None = None
    t_max: float | None = None
    n_points: int = Field(200, ge=2, le=20_000)
    infinite_death: float | None = Field(None, description="replace infinite deaths by this value (default: drop them)")


class ImageInputs(Inputs):
    diagram: Diagram = Field(..., max_length=100_000)
    sigma: float = Field(..., gt=0, description="Gaussian kernel standard deviation (birth-persistence plane)")
    resolution: int = Field(20, ge=2, le=200)
    birth_range: tuple[float, float] | None = None
    persistence_range: tuple[float, float] | None = None
    weight: Literal["linear", "constant"] = Field("linear", description="linear: w = persistence / max persistence")


class MapperInputs(Inputs):
    points: list[list[float]]
    lens: Literal["pca", "coordinate", "density", "l2norm", "eccentricity"] = "pca"
    coordinate: int = Field(0, ge=0, description="column used when lens='coordinate'")
    n_intervals: int = Field(10, ge=2, le=100)
    overlap: float = Field(0.3, ge=0, lt=0.9)
    eps: float | None = Field(None, gt=0, description="DBSCAN eps (default: 2 x median 5-NN distance)")
    min_samples: int = Field(3, ge=1, le=100)


class GraphPHInputs(Inputs):
    edges: list[tuple[int | str, int | str] | tuple[int | str, int | str, float]] = Field(..., min_length=1, max_length=200_000)
    maxdim: int = Field(1, ge=0, le=2)
    top_k: int = Field(5, ge=1, le=100)


class TopologicalEngine(Engine):
    id = "topological"
    number = 31
    name = "Topological Data Analysis Engine"
    description = ("Persistent homology of point clouds, distance matrices and graphs (ripser), Betti curves, persistence "
                   "entropy, bottleneck/Wasserstein diagram distances (persim), explicit Vietoris-Rips complexes with Euler "
                   "characteristic and GF(2) Betti numbers, sublevel-set H0 persistence of images, and the Mapper algorithm.")
    subsystem = "complexity-and-information"
    domains = ["materials", "neuroscience", "biology", "cosmology", "machine-learning", "networks", "imaging"]
    primary_packages = ["ripser", "persim", "numpy", "scipy", "networkx"]
    optional_packages = ["gudhi", "giotto-tda", "kmapper", "scikit-learn"]
    data_modalities = ["point-clouds", "distance-matrices", "images", "graphs"]
    assumptions = ["Homology is computed with Z/2 coefficients.",
                   "Topological features are summaries of the sampled data at the chosen scales; small, short-lived features are "
                   "usually noise."]
    limitations = [f"Point clouds up to {MAX_POINTS} points (maxdim 2 limited to 400 points).",
                   "Cubical persistence is for 2-D images only (H0 and H1); no 3-D volumes.",
                   "No alpha or witness complexes: gudhi, which provides them, bundles GPL-licensed CGAL code, so adding it "
                   "is a licensing decision for the deploying organisation.",
                   "Mapper uses a 1-D lens with a uniform interval cover."]
    planned = ["3-D cubical persistence", "alpha / witness complexes (gudhi, pending a licensing decision)",
               "multi-dimensional Mapper lenses", "giotto-tda pipeline adapter", "zigzag / multiparameter persistence"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Noisy circle (n=200, radius 1, noise 0.05): exactly one dominant H1 feature with lifetime > 1 and > 5x the second; "
                 "VR complex of a square at r=1.1 has Euler characteristic 0 and Betti (1, 1); cubical H0 of an image with two basins "
                 "gives one finite pair with the correct birth/death; cubical H0/H1 Betti numbers satisfy beta0 - beta1 = chi "
                 "against Gray's bit-quad Euler characteristic at every threshold of random images (both connectivities); "
                 "landscape of one bar is the tent with the closed-form L2 norm; persistence-image mass equals the "
                 "total weight.")

    def _dm(self, p: PHInputs):
        if (p.points is None) == (p.distance_matrix is None):
            raise InputValidationError("give exactly one of points or distance_matrix")
        if p.points is not None:
            X = as_array(p.points, "points", 2)
            n = X.shape[0]
            return X, False, n
        D = as_array(p.distance_matrix, "distance_matrix", 2)
        if D.shape[0] != D.shape[1] or not np.allclose(D, D.T) or np.any(np.diag(D) != 0) or D.min() < 0:
            raise InputValidationError("distance_matrix must be square, symmetric, non-negative with zero diagonal")
        return D, True, D.shape[0]

    @algorithm("persistent_homology", inputs=PHInputs, capabilities=["persistent_homology", "persistence_diagrams", "barcodes",
               "betti_numbers", "persistence_entropy"], backend="ripser (Vietoris-Rips, Z/2)", requires=["ripser"],
               complexity="worst case exponential in maxdim; ~O(n^3) for H1 in practice")
    def persistent_homology(self, p: PHInputs, ctx) -> Out:
        """Vietoris-Rips persistent homology with diagrams, summaries, entropy and optional Betti numbers at a scale."""
        from ripser import ripser

        data, is_dm, n = self._dm(p)
        if n > MAX_POINTS or (p.maxdim == 2 and n > 400):
            raise InputValidationError(f"too many points ({n}) for maxdim={p.maxdim}")
        kw = {"maxdim": p.maxdim, "distance_matrix": is_dm}
        if p.threshold is not None:
            kw["thresh"] = p.threshold
        r = ripser(data, **kw)
        dgms = [np.asarray(d, dtype=float).reshape(-1, 2) for d in r["dgms"]]
        res = {"n_points": n, "maxdim": p.maxdim, "diagrams": [_diag_out(d) for d in dgms], "summaries": _summaries(dgms, p.top_k),
               "threshold": p.threshold, "infinite_death_encoding": "null"}
        if p.scale is not None:
            res["betti_at_scale"] = {"scale": p.scale, "betti": _betti_at(dgms, p.scale)}
        out = Out(res)
        out.visualizations.extend(_diagram_viz(dgms, "Persistence diagram"))
        out.warnings.append("Long-lived features indicate robust topology of the sample at those scales; they do not by themselves "
                            "prove the topology of the underlying space.")
        return out

    @algorithm("betti_curve", inputs=BettiInputs, capabilities=["betti_numbers"], backend="numpy", complexity="O(features * scales)")
    def betti_curve(self, p: BettiInputs, ctx) -> Out:
        """Betti numbers beta_k(r) = #{bars with birth <= r < death} at each requested scale."""
        dgms = [_diag_in(d, f"diagrams[{k}]") for k, d in enumerate(p.diagrams)]
        curves = {f"beta_{k}": [_betti_at([d], r)[0] for r in p.scales] for k, d in enumerate(dgms)}
        out = Out({"scales": p.scales, "betti": curves})
        out.visualizations.append(viz.line("Betti curves", p.scales, curves, "scale", "Betti number", mode="lines+markers"))
        return out

    @algorithm("persistence_entropy", inputs=EntropyInputs, capabilities=["persistence_entropy"], backend="numpy")
    def persistence_entropy_alg(self, p: EntropyInputs, ctx) -> Out:
        """Shannon entropy of the normalized finite bar lengths per homology dimension."""
        dgms = [_diag_in(d, f"diagrams[{k}]") for k, d in enumerate(p.diagrams)]
        return Out({"entropy": [persistence_entropy(d, p.normalize) for d in dgms], "normalized": p.normalize,
                    "note": "infinite bars are excluded"})

    @algorithm("diagram_distance", inputs=DistanceInputs, capabilities=["bottleneck_distance", "wasserstein_distance"],
               backend="persim", requires=["persim"], complexity="O(n^3) (Hungarian matching)")
    def diagram_distance(self, p: DistanceInputs, ctx) -> Out:
        """Bottleneck and/or 1-Wasserstein distance between two persistence diagrams (finite points)."""
        import persim

        a, b = _diag_in(p.diagram_a, "diagram_a"), _diag_in(p.diagram_b, "diagram_b")
        n_inf = (int(np.sum(~np.isfinite(a[:, 1]))), int(np.sum(~np.isfinite(b[:, 1]))))
        a, b = a[np.isfinite(a[:, 1])], b[np.isfinite(b[:, 1])]
        if a.shape[0] + b.shape[0] > 4000:
            raise InputValidationError("diagrams too large (> 4000 finite points in total)")
        res: dict = {"n_points": [a.shape[0], b.shape[0]], "infinite_points_dropped": list(n_inf)}
        if p.metric in ("bottleneck", "both"):
            res["bottleneck"] = float(persim.bottleneck(a, b)) if a.size or b.size else 0.0
        if p.metric in ("wasserstein", "both"):
            res["wasserstein"] = float(persim.wasserstein(a, b)) if a.size or b.size else 0.0
        out = Out(res)
        if n_inf[0] != n_inf[1]:
            out.warnings.append("Diagrams have different numbers of infinite bars; the true distance between them is infinite.")
        return out

    @algorithm("vietoris_rips_complex", inputs=VRInputs, capabilities=["simplicial_complexes", "euler_characteristic", "betti_numbers"],
               backend="scipy.spatial + exact GF(2) boundary ranks", complexity="O(n^2 + triangles); rank O(E T) worst case")
    def vietoris_rips_complex(self, p: VRInputs, ctx) -> Out:
        """Explicit Vietoris-Rips 2-skeleton at radius r with Euler characteristic and Betti_0, Betti_1 over GF(2)."""
        X = as_array(p.points, "points", 2)
        n = X.shape[0]
        if n > 500:
            raise InputValidationError("vietoris_rips_complex limited to 500 points")
        D = squareform(pdist(X))
        iu = np.argwhere(np.triu(D <= p.radius, 1))
        if len(iu) > 50_000:
            raise InputValidationError(f"{len(iu)} edges at this radius (> 50000); reduce radius")
        adj = [set() for _ in range(n)]
        for i, j in iu:
            adj[i].add(int(j))
            adj[j].add(int(i))
        tris = []
        for i, j in iu:
            for k in adj[i] & adj[j]:
                if k > j:
                    tris.append((int(i), int(j), int(k)))
            if len(tris) > 200_000:
                raise InputValidationError("more than 200000 triangles at this radius; reduce radius")
        V, E, T = n, len(iu), len(tris)
        res = {"radius": p.radius, "n_vertices": V, "n_edges": E, "n_triangles": T, "euler_characteristic": V - E + T,
               "euler_note": "Euler characteristic of the 2-skeleton (vertices - edges + triangles)",
               "edges": iu[:5000].tolist(), "triangles": tris[:5000], "truncated": E > 5000 or T > 5000}
        out = Out(res)
        if p.compute_homology:
            eidx = {(int(i), int(j)): k for k, (i, j) in enumerate(iu)}
            r1 = _gf2_rank([(1 << int(i)) | (1 << int(j)) for i, j in iu])
            r2 = _gf2_rank([(1 << eidx[(i, j)]) | (1 << eidx[(i, k)]) | (1 << eidx[(j, k)]) for i, j, k in tris])
            b0, b1 = V - r1, E - r1 - r2
            res["betti"] = {"b0": b0, "b1": b1, "b2_of_2_skeleton": T - r2,
                            "note": "b0 and b1 are exact for the VR complex; b2 of the 2-skeleton ignores 3-simplices (upper bound)"}
            ncc = csgraph.connected_components(csr_matrix((np.ones(E), (iu[:, 0], iu[:, 1])), shape=(n, n)), directed=False)[0] if E else n
            out.check("b0_equals_connected_components", b0 == ncc, {"b0": b0, "components": int(ncc)})
        nodes = [{"id": int(i), "label": str(i)} for i in range(min(n, 2000))]
        out.visualizations.append(viz.network(f"VR 1-skeleton (r = {p.radius})", nodes, [{"source": int(i), "target": int(j)} for i, j in iu[:10000]]))
        return out

    @algorithm("cubical_persistence", inputs=CubicalInputs, capabilities=["cubical_persistence", "image_topology"],
               backend="numpy union-find (H0, elder rule; H1 by Alexander duality)", complexity="O(N log N) for N pixels",
               assumptions=["Lower-star (sublevel-set) filtration of pixel values"])
    def cubical_persistence(self, p: CubicalInputs, ctx) -> Out:
        """H0 and H1 persistence of the sublevel-set filtration of a 2-D image (components and holes of {f <= t})."""
        img = as_array(p.image, "image", 2)
        h, w = img.shape
        if h * w > 4_000_000:
            raise InputValidationError("image larger than 4e6 pixels")
        flat = img.ravel()
        pairs = _sublevel_h0(img, _N8 if p.connectivity == 8 else _N4, p.min_persistence, ctx)
        h1 = cubical_h1(img, p.connectivity, p.min_persistence, ctx)
        pairs.sort(key=lambda t: -(t[1] - t[0]))
        d = np.array(pairs + [(float(flat.min()), np.inf)]).reshape(-1, 2)
        out = Out({"diagram_H0": _diag_out(d), "n_finite_pairs": len(pairs), "global_minimum": float(flat.min()),
                   "persistence_entropy_normalized": persistence_entropy(d), "connectivity": p.connectivity,
                   "diagram_H1": _diag_out(np.array(h1).reshape(-1, 2)), "n_H1_pairs": len(h1),
                   "H1_method": "Alexander duality: H0 of the superlevel filtration of the complement, dual connectivity"})
        out.visualizations.extend(_diagram_viz([d, np.array(h1).reshape(-1, 2)], "Cubical persistence diagram")[:1])
        return out

    @algorithm("persistence_landscape", inputs=LandscapeInputs, capabilities=["persistence_landscapes",
               "topological_features", "vectorization"], backend="numpy", complexity="O(n_bars * n_points * log n_bars)",
               references=["Bubenik 2015, J. Mach. Learn. Res. 16 (Statistical topological data analysis using persistence "
                           "landscapes)"])
    def persistence_landscape(self, p: LandscapeInputs, ctx) -> Out:
        """Persistence landscape layers on a uniform grid, with their L1, L2 and sup norms."""
        d = _diag_in(p.diagram, "diagram")
        inf = ~np.isfinite(d[:, 1])
        if inf.any():
            if p.infinite_death is None:
                d = d[~inf]
            else:
                if np.any(d[inf, 0] > p.infinite_death):
                    raise InputValidationError("infinite_death must be >= the births of infinite bars")
                d = d.copy()
                d[inf, 1] = p.infinite_death
        lo = p.t_min if p.t_min is not None else (float(d[:, 0].min()) if d.size else 0.0)
        hi = p.t_max if p.t_max is not None else (float(d[:, 1].max()) if d.size else 1.0)
        if hi <= lo:
            raise InputValidationError("t_max must exceed t_min")
        grid = np.linspace(lo, hi, p.n_points)
        lam = landscape(d, grid, p.n_layers)
        norms = {"L1": [float(np.trapezoid(lay, grid)) for lay in lam],
                 "L2": [float(np.sqrt(np.trapezoid(lay ** 2, grid))) for lay in lam],
                 "sup": [float(lay.max()) for lay in lam]}
        out = Out({"t": grid, "layers": lam, "norms": norms, "n_bars": int(d.shape[0]),
                   "dropped_infinite_bars": int(inf.sum()) if p.infinite_death is None else 0})
        out.check("layers_ordered", bool(np.all(np.diff(lam, axis=0) <= 1e-12)), None)
        out.visualizations.append(viz.line("Persistence landscape", grid.tolist(),
                                           {f"lambda_{k + 1}": lam[k].tolist() for k in range(min(5, p.n_layers))},
                                           "t", "lambda"))
        return out

    @algorithm("persistence_image", inputs=ImageInputs, capabilities=["persistence_images", "topological_features",
               "vectorization"], backend="numpy + scipy.special.erf (exact pixel integrals)",
               complexity="O(n_bars * resolution)",
               references=["Adams et al. 2017, J. Mach. Learn. Res. 18 (Persistence images: a stable vector "
                           "representation of persistent homology)"])
    def persistence_image(self, p: ImageInputs, ctx) -> Out:
        """Persistence image: weighted Gaussians in (birth, persistence) coordinates integrated exactly over each pixel."""
        from scipy.special import erf

        d = _diag_in(p.diagram, "diagram")
        d = d[np.isfinite(d[:, 1])]
        b, pers = d[:, 0], d[:, 1] - d[:, 0]
        if p.weight == "linear":
            w = pers / pers.max() if pers.size and pers.max() > 0 else np.zeros_like(pers)
        else:
            w = np.ones_like(pers)
        pad = 3 * p.sigma
        br = p.birth_range or ((float(b.min()) - pad, float(b.max()) + pad) if b.size else (0.0, 1.0))
        pr = p.persistence_range or (0.0, (float(pers.max()) + pad) if pers.size else 1.0)
        if br[1] <= br[0] or pr[1] <= pr[0]:
            raise InputValidationError("ranges must be increasing")
        xe = np.linspace(*br, p.resolution + 1)
        ye = np.linspace(*pr, p.resolution + 1)
        s2 = p.sigma * np.sqrt(2)
        cx = 0.5 * (erf((xe[None, 1:] - b[:, None]) / s2) - erf((xe[None, :-1] - b[:, None]) / s2))
        cy = 0.5 * (erf((ye[None, 1:] - pers[:, None]) / s2) - erf((ye[None, :-1] - pers[:, None]) / s2))
        img = np.einsum("i,ij,ik->kj", w, cx, cy)  # rows: persistence, columns: birth
        out = Out({"image": img, "birth_edges": xe, "persistence_edges": ye, "total_mass": float(img.sum()),
                   "total_weight": float(w.sum()), "n_bars": int(d.shape[0])})
        out.check("mass_within_weight", bool(img.sum() <= w.sum() + 1e-9), {"mass": img.sum(), "weight": w.sum()})
        out.visualizations.append(viz.heatmap("Persistence image", img.tolist(), x=(0.5 * (xe[1:] + xe[:-1])).tolist(),
                                              y=(0.5 * (ye[1:] + ye[:-1])).tolist()))
        return out

    @algorithm("mapper", inputs=MapperInputs, capabilities=["mapper", "topological_summaries", "graph_construction"],
               backend="numpy cover + sklearn DBSCAN per cover element + nerve", requires=["sklearn"],
               complexity="O(intervals * clustering cost)",
               assumptions=["The lens and cover resolution are user choices; the Mapper graph depends on them"])
    def mapper(self, p: MapperInputs, ctx) -> Out:
        """Mapper graph: lens -> overlapping interval cover -> DBSCAN clusters -> nerve graph."""
        from sklearn.cluster import DBSCAN

        X = as_array(p.points, "points", 2)
        n = X.shape[0]
        if n > 20_000 or n < 5:
            raise InputValidationError("Mapper needs between 5 and 20000 points")
        Xc = X - X.mean(0)
        if p.lens == "pca":
            f = Xc @ np.linalg.svd(Xc, full_matrices=False)[2][0]
        elif p.lens == "coordinate":
            if p.coordinate >= X.shape[1]:
                raise InputValidationError("coordinate index out of range")
            f = X[:, p.coordinate]
        elif p.lens == "l2norm":
            f = np.linalg.norm(Xc, axis=1)
        else:
            from scipy.spatial import cKDTree

            k = min(10, n - 1)
            dk = cKDTree(X).query(X, k=k + 1)[0][:, 1:]
            f = -dk.mean(1) if p.lens == "density" else None
            if p.lens == "eccentricity":
                f = np.sqrt(np.mean(squareform(pdist(X)) ** 2, axis=1)) if n <= 5000 else np.linalg.norm(Xc, axis=1)
        eps = p.eps
        if eps is None:
            from scipy.spatial import cKDTree

            eps = 2 * float(np.median(cKDTree(X).query(X, k=min(6, n))[0][:, -1]))
        lo, hi = float(f.min()), float(f.max())
        length = (hi - lo) / (p.n_intervals - (p.n_intervals - 1) * p.overlap) if hi > lo else 1.0
        stride = length * (1 - p.overlap)
        nodes, members = [], []
        for i in range(p.n_intervals):
            a = lo + i * stride
            b = a + length
            idx = np.where((f >= a - 1e-12) & (f <= b + 1e-12))[0]
            if idx.size == 0:
                continue
            labels = DBSCAN(eps=eps, min_samples=min(p.min_samples, idx.size)).fit_predict(X[idx]) if idx.size > 1 else np.array([0])
            for lab in sorted(set(labels.tolist()) - {-1}):
                m = idx[labels == lab]
                nodes.append({"id": f"i{i}_c{lab}", "interval": i, "interval_range": [a, b], "size": int(m.size),
                              "lens_mean": float(f[m].mean())})
                members.append(set(m.tolist()))
        edges = []
        for u, v in itertools.combinations(range(len(nodes)), 2):
            ov = len(members[u] & members[v])
            if ov:
                edges.append({"source": nodes[u]["id"], "target": nodes[v]["id"], "weight": ov})
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(nd["id"] for nd in nodes)
        G.add_edges_from((e["source"], e["target"]) for e in edges)
        covered = set().union(*members) if members else set()
        res = {"nodes": nodes, "edges": edges, "n_nodes": len(nodes), "n_edges": len(edges),
               "n_connected_components": nx.number_connected_components(G) if nodes else 0,
               "n_cycles_graph": len(edges) - len(nodes) + (nx.number_connected_components(G) if nodes else 0),
               "lens": p.lens, "eps": eps, "coverage_fraction": len(covered) / n,
               "membership": {nd["id"]: sorted(m)[:1000] for nd, m in zip(nodes, members, strict=True)}}
        out = Out(res)
        if res["coverage_fraction"] < 0.9:
            out.warnings.append(f"Only {res['coverage_fraction']:.0%} of points belong to a cluster (rest are DBSCAN noise); consider a larger eps.")
        out.visualizations.append(viz.network("Mapper graph", [{"id": nd["id"], "label": nd["id"], "value": nd["size"], "group": nd["interval"]}
                                                               for nd in nodes], edges))
        return out

    @algorithm("graph_persistence", inputs=GraphPHInputs, capabilities=["graph_topology", "clique_complex", "persistent_homology"],
               backend="scipy shortest paths + ripser (sparse distance matrix)", requires=["ripser"],
               complexity="O(V E log V) shortest paths + ripser")
    def graph_persistence(self, p: GraphPHInputs, ctx) -> Out:
        """Persistent homology of a graph via its shortest-path metric (Rips filtration of the path metric)."""
        from ripser import ripser

        labels: dict = {}
        rows, cols, w = [], [], []
        for e in p.edges:
            u, v = e[0], e[1]
            wt = float(e[2]) if len(e) == 3 else 1.0
            if wt <= 0 or not np.isfinite(wt):
                raise InputValidationError("edge weights must be positive and finite")
            for q in (u, v):
                labels.setdefault(q, len(labels))
            rows.append(labels[u])
            cols.append(labels[v])
            w.append(wt)
        n = len(labels)
        if n > MAX_POINTS or (p.maxdim == 2 and n > 400):
            raise InputValidationError(f"graph too large ({n} nodes) for maxdim={p.maxdim}")
        A = csr_matrix((w, (rows, cols)), shape=(n, n))
        D = csgraph.shortest_path(A, directed=False)
        ncomp = csgraph.connected_components(A, directed=False)[0]
        Df = np.where(np.isfinite(D), D, 0.0)
        mask = np.isfinite(D) & ~np.eye(n, dtype=bool)
        S = csr_matrix((Df[mask], np.nonzero(mask)), shape=(n, n))
        r = ripser(S, distance_matrix=True, maxdim=p.maxdim)
        dgms = [np.asarray(d, dtype=float).reshape(-1, 2) for d in r["dgms"]]
        out = Out({"n_nodes": n, "n_edges": len(p.edges), "n_connected_components": int(ncomp), "node_index": {str(k): v for k, v in labels.items()},
                   "diagrams": [_diag_out(d) for d in dgms], "summaries": _summaries(dgms, p.top_k),
                   "betti_at_scale_1": _betti_at(dgms, 1.0) if len(set(w)) == 1 and w[0] == 1.0 else None})
        out.check("h0_infinite_bars_equal_components", int(np.sum(~np.isfinite(dgms[0][:, 1]))) == ncomp,
                  {"components": int(ncomp)}, severity="warning")
        out.visualizations.extend(_diagram_viz(dgms, "Graph persistence diagram"))
        return out
