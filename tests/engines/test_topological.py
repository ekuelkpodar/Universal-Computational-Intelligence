import numpy as np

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
