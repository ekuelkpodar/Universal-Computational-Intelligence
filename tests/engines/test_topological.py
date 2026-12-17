import numpy as np
import pytest

rng = np.random.default_rng(0)
th = rng.uniform(0, 2 * np.pi, 200)
CIRCLE = np.column_stack([np.cos(th), np.sin(th)]) + rng.normal(0, 0.05, (200, 2))


def test_noisy_circle_has_one_dominant_h1(run):
    r = run("topological", "persistent_homology", points=CIRCLE.tolist(), maxdim=1, scale=0.5)
    h1 = r.outputs["summaries"][1]
    assert h1["max_finite_lifetime"] > 1.0
    assert h1["dominance_ratio_1st_2nd"] > 5
    assert r.outputs["betti_at_scale"]["betti"] == [1, 1]
    assert r.outputs["summaries"][0]["n_infinite"] == 1
    assert len(r.visualizations) == 2


def test_distance_matrix_input_and_betti_curve(run):
    D = np.linalg.norm(CIRCLE[:, None] - CIRCLE[None], axis=-1)
    r = run("topological", "persistent_homology", distance_matrix=D.tolist(), maxdim=1).outputs
    pts = run("topological", "persistent_homology", points=CIRCLE.tolist(), maxdim=1).outputs
    assert abs(r["summaries"][1]["max_finite_lifetime"] - pts["summaries"][1]["max_finite_lifetime"]) < 1e-6
    bc = run("topological", "betti_curve", diagrams=[[[0, None], [0, 1.0]], [[0.5, 2.0]]], scales=[0.25, 0.75, 1.5, 3]).outputs
    assert bc["betti"]["beta_0"] == [2, 2, 1, 1] and bc["betti"]["beta_1"] == [0, 1, 1, 0]
    pe = run("topological", "persistence_entropy", diagrams=[[[0, 1], [0, 1]]]).outputs
    assert abs(pe["entropy"][0] - 1.0) < 1e-12


def test_diagram_distances(run):
    a = [[0.0, 1.0], [0.2, 0.5]]
    b = [[0.0, 1.1]]
    o = run("topological", "diagram_distance", diagram_a=a, diagram_b=b).outputs
    assert abs(o["bottleneck"] - 0.15) < 1e-9  # unmatched (0.2, 0.5) -> diagonal at distance 0.15
    assert o["wasserstein"] >= o["bottleneck"]


def test_vietoris_rips_square_and_cubical(run):
    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
    o = run("topological", "vietoris_rips_complex", points=sq, radius=1.1).outputs
    assert o["euler_characteristic"] == 0 and o["betti"]["b0"] == 1 and o["betti"]["b1"] == 1
    filled = run("topological", "vietoris_rips_complex", points=sq, radius=1.5).outputs
    # complete graph K4: 2-skeleton is the hollow tetrahedron (chi = 2, b2 = 1)
    assert filled["betti"]["b1"] == 0 and filled["euler_characteristic"] == 2 and filled["betti"]["b2_of_2_skeleton"] == 1
    img = [[0, 5, 5, 5], [5, 5, 5, 5], [5, 5, 5, 2], [5, 5, 9, 5]]
    c = run("topological", "cubical_persistence", image=img).outputs
    finite = [d for d in c["diagram_H0"] if d[1] is not None]
    assert finite == [[2.0, 5.0]] and c["global_minimum"] == 0


def test_mapper_and_graph_persistence(run):
    m = run("topological", "mapper", points=CIRCLE.tolist(), lens="coordinate", coordinate=0, n_intervals=8, overlap=0.3, eps=0.3).outputs
    assert m["n_connected_components"] == 1 and m["n_cycles_graph"] == 1
    ring = [[i, (i + 1) % 8] for i in range(8)]
    g = run("topological", "graph_persistence", edges=ring).outputs
    assert g["betti_at_scale_1"] == [1, 1]
    tri = run("topological", "graph_persistence", edges=[[0, 1], [1, 2], [2, 0], [5, 6]]).outputs
    assert tri["n_connected_components"] == 2 and tri["betti_at_scale_1"] == [2, 0]


def test_invalid_inputs(run):
    bad = run("topological", "persistent_homology", expect_success=False, points=CIRCLE.tolist(), distance_matrix=[[0]])
    assert bad.status.value == "failed"
    bad2 = run("topological", "persistent_homology", expect_success=False, distance_matrix=[[0, 1], [2, 0]])
    assert "symmetric" in bad2.errors[0]


def _euler_bitquad(fg: np.ndarray, connectivity: int) -> int:
    """Euler characteristic of a binary image from 2x2 bit-quad counts (Gray 1971), independent of any homology code."""
    a = np.pad(fg.astype(int), 1)
    q = a[:-1, :-1] + a[:-1, 1:] + a[1:, :-1] + a[1:, 1:]
    diag = ((a[:-1, :-1] == a[1:, 1:]) & (a[:-1, 1:] == a[1:, :-1]) & (a[:-1, :-1] != a[:-1, 1:]))
    n1, n3, nd = int((q == 1).sum()), int((q == 3).sum()), int(diag.sum())
    return (n1 - n3 + 2 * nd) // 4 if connectivity == 4 else (n1 - n3 - 2 * nd) // 4


def _alive(diagram, t):
    return sum(1 for b, d in diagram if b <= t and (d is None or t < d))


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("seed", range(5))
def test_cubical_h0_h1_satisfy_euler_poincare(run, seed, connectivity):
    img = np.random.default_rng(seed).integers(0, 12, size=(9, 11)).astype(float)
    o = run("topological", "cubical_persistence", image=img.tolist(), connectivity=connectivity).outputs
    for t in np.unique(img):
        chi = _euler_bitquad(img <= t, connectivity)
        assert _alive(o["diagram_H0"], t) - _alive(o["diagram_H1"], t) == chi, (t, chi)


def test_cubical_ring_hole(run):
    img = np.full((7, 7), 5.0)
    img[1:6, 1:6] = 1.0      # a ring of value 1 ...
    img[2:5, 2:5] = 4.0      # ... around a plateau of 4 with a pit of 3 in the middle
    img[3, 3] = 3.0
    o = run("topological", "cubical_persistence", image=img.tolist()).outputs
    assert o["diagram_H1"] == [[1.0, 4.0]]  # the hole opens when the ring appears and closes when the plateau fills


def test_landscape_closed_forms(run):
    o = run("topological", "persistence_landscape", diagram=[[0, 2], [1, 3], [5, None]], n_layers=3, t_min=0, t_max=3,
            n_points=3001).outputs
    t, lam = np.array(o["t"]), np.array(o["layers"])
    assert np.allclose(lam[0], np.maximum(np.maximum(0, np.minimum(t, 2 - t)), np.maximum(0, np.minimum(t - 1, 3 - t))))
    assert lam[1].max() == pytest.approx(0.5, abs=1e-3) and np.allclose(lam[2], 0)  # bars overlap on [1, 2]
    assert o["dropped_infinite_bars"] == 1
    one = run("topological", "persistence_landscape", diagram=[[0, 2]], n_layers=1, n_points=4001).outputs
    assert one["norms"]["L2"][0] == pytest.approx(np.sqrt(2 / 3), rel=1e-5)  # integral of the unit-height tent squared
    assert one["norms"]["L1"][0] == pytest.approx(1.0, rel=1e-6)


def test_persistence_image_mass_and_weights(run):
    dg = [[0.0, 1.0], [0.5, 2.5], [1.0, 1.2]]
    o = run("topological", "persistence_image", diagram=dg, sigma=0.05, resolution=40, birth_range=[-1, 2],
            persistence_range=[-1, 3]).outputs
    assert o["total_mass"] == pytest.approx(o["total_weight"], rel=1e-9)
    assert o["total_weight"] == pytest.approx(1 / 2 + 1 + 0.2 / 2)
    img = np.array(o["image"])
    r, c = np.unravel_index(img.argmax(), img.shape)
    pe, be = np.array(o["persistence_edges"]), np.array(o["birth_edges"])
    assert pe[r] <= 2.0 <= pe[r + 1] and be[c] <= 0.5 <= be[c + 1]  # the most persistent bar dominates
