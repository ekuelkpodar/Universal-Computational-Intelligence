"""Acceptance tests for topological data analysis: known Betti numbers, stability under perturbation and
approximation error under subsampling."""

import numpy as np
import pytest
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

E = "topological"


def _circle(n, rng, r=1.0, center=(0.0, 0.0), noise=0.0):
    th = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([r * np.cos(th) + center[0], r * np.sin(th) + center[1]]) + rng.normal(0, noise, (n, 2))


def _finite(dgm):
    return np.array([[b, d] for b, d in dgm if d is not None], float).reshape(-1, 2)


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="Betti numbers of S^1 (1,1), two disjoint circles (2,2), S^2 (1,0,1); H0 death times "
                                  "equal the minimum-spanning-tree edge lengths (scipy) for Vietoris-Rips")
def test_known_betti_numbers_and_h0_equals_mst(run):
    rng = np.random.default_rng(0)
    X = _circle(120, rng, noise=0.02)
    o = run(E, "persistent_homology", points=X.tolist(), maxdim=1, scale=0.6).outputs
    assert o["betti_at_scale"]["betti"] == [1, 1]
    # H0 of a Rips filtration: one infinite bar, finite deaths = MST edge lengths (Kruskal / single linkage)
    mst = np.sort(minimum_spanning_tree(squareform(pdist(X))).data)
    h0 = o["diagrams"][0]
    assert sum(d is None for _, d in h0) == 1
    assert np.allclose(np.sort(_finite(h0)[:, 1]), mst, atol=1e-6)  # ripser stores float32 filtration values
    two = np.vstack([_circle(80, rng, noise=0.02), _circle(80, rng, center=(5.0, 0.0), noise=0.02)])
    t = run(E, "persistent_homology", points=two.tolist(), maxdim=1, scale=0.8).outputs
    assert t["betti_at_scale"]["betti"] == [2, 2]
    assert t["summaries"][1]["top_features"][1]["lifetime"] > 1.0  # both loops are long-lived
    S = rng.normal(size=(150, 3))
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    s = run(E, "persistent_homology", points=S.tolist(), maxdim=2).outputs
    h2 = s["summaries"][2]["top_features"][0]
    mid = 0.5 * (h2["birth"] + h2["death"])
    curve = run(E, "betti_curve", diagrams=s["diagrams"], scales=[mid]).outputs["betti"]
    assert [curve["beta_0"][0], curve["beta_1"][0], curve["beta_2"][0]] == [1, 0, 1]
    assert h2["lifetime"] > 0.5 and s["summaries"][2]["n_features"] >= 1


@pytest.mark.acceptance(engine=E, kind="metamorphic",
                        reference="stability theorem d_B(Dgm X, Dgm Y) <= ||D_X - D_Y||_inf (<= 2 x max point displacement); "
                                  "diagrams invariant under rigid motions")
def test_stability_under_perturbations(run):
    rng = np.random.default_rng(1)
    X = _circle(100, rng, noise=0.03)
    base = run(E, "persistent_homology", points=X.tolist(), maxdim=1).outputs["diagrams"]
    c, s = np.cos(0.7), np.sin(0.7)
    moved = X @ np.array([[c, -s], [s, c]]).T + np.array([3.0, -2.0])
    rig = run(E, "persistent_homology", points=moved.tolist(), maxdim=1).outputs["diagrams"]
    for k in (0, 1):
        dist = run(E, "diagram_distance", diagram_a=base[k], diagram_b=rig[k]).outputs
        assert dist["bottleneck"] < 1e-5
    for eps in (0.01, 0.05, 0.1):
        Y = X + rng.uniform(-eps, eps, X.shape)
        bound = np.abs(squareform(pdist(X)) - squareform(pdist(Y))).max()
        assert bound <= 2 * np.sqrt(2) * eps + 1e-12
        pert = run(E, "persistent_homology", points=Y.tolist(), maxdim=1).outputs["diagrams"]
        for k in (0, 1):
            d = run(E, "diagram_distance", diagram_a=base[k], diagram_b=pert[k]).outputs
            assert d["bottleneck"] <= bound + 1e-6, (eps, k)  # float32 filtration values in ripser


@pytest.mark.acceptance(engine=E, kind="metamorphic",
                        reference="subsample approximation d_B(Dgm X, Dgm S) <= 2 d_H(X, S) (Hausdorff distance via "
                                  "scipy cKDTree); the dominant H1 bar survives subsampling")
def test_subsampling_approximation_error(run):
    rng = np.random.default_rng(2)
    X = _circle(300, rng, noise=0.02)
    full = run(E, "persistent_homology", points=X.tolist(), maxdim=1).outputs
    full_life = full["summaries"][1]["max_finite_lifetime"]
    assert full_life > 1.5
    errors = []
    for m in (20, 40, 80, 160):
        idx = rng.choice(len(X), m, replace=False)
        S = X[idx]
        d_h = float(cKDTree(S).query(X)[0].max())  # S subset of X: d_H = max_x min_s |x - s|
        sub = run(E, "persistent_homology", points=S.tolist(), maxdim=1).outputs
        db = run(E, "diagram_distance", diagram_a=full["diagrams"][1], diagram_b=sub["diagrams"][1]).outputs["bottleneck"]
        assert db <= 2 * d_h + 1e-6, m
        # d_B <= delta moves the dominant bar by <= delta in birth and death, so its lifetime drops by <= 2 delta
        assert sub["summaries"][1]["max_finite_lifetime"] >= full_life - 4 * d_h - 1e-6
        errors.append((d_h, db))
    assert errors[-1][0] < errors[0][0]  # denser subsample, tighter bound


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="single point and duplicates give the trivial diagram; threshold truncation reports "
                                  "unfinished bars as infinite; size cap for maxdim 2; mismatched infinite bars warned")
def test_degenerate_point_clouds_and_truncation(run):
    one = run(E, "persistent_homology", points=[[0.0, 0.0]], maxdim=1).outputs
    assert one["diagrams"] == [[[0.0, None]], []]
    dup = run(E, "persistent_homology", points=[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], maxdim=1).outputs
    assert dup["diagrams"][0] == [[0.0, 1.0], [0.0, None]] and dup["diagrams"][1] == []
    th = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    C = np.column_stack([np.cos(th), np.sin(th)])
    gap = 2 * np.sin(np.pi / 60)  # neighbour spacing: the loop is born here and dies at sqrt(3) (inscribed triangle)
    tr = run(E, "persistent_homology", points=C.tolist(), maxdim=1, threshold=0.5).outputs
    assert tr["threshold"] == 0.5 and len(tr["diagrams"][1]) == 1
    b, d = tr["diagrams"][1][0]
    assert b == pytest.approx(gap, abs=1e-6) and d is None  # the loop has not died by the threshold
    full = run(E, "persistent_homology", points=C.tolist(), maxdim=1).outputs["diagrams"][1]
    assert len(full) == 1 and full[0][1] == pytest.approx(np.sqrt(3), abs=1e-6)
    big = run(E, "persistent_homology", expect_success=False, points=np.zeros((401, 2)).tolist(), maxdim=2)
    assert "too many points (401) for maxdim=2" in big.errors[0]
    w = run(E, "diagram_distance", diagram_a=[[0, None], [0, 1]], diagram_b=[[0, 1]])
    assert w.outputs["infinite_points_dropped"] == [1, 0] and any("infinite" in m for m in w.warnings)
