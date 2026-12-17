import networkx as nx
import numpy as np
from ucip.engines.multiscale import parse_unit

E = "multiscale"


def test_benchmark_mass_conservation_coarse_graining(run):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (5000, 2))
    m = rng.uniform(0.5, 2, 5000)
    for method in ("ngp", "cic"):
        o = run(E, "coarse_grain_particles", positions=X.tolist(), masses=m.tolist(), bounds=[[0, 1], [0, 1]],
                bins=[16, 16], method=method).outputs
        assert o["relative_mass_error"] < 1e-13
        assert abs(sum(map(sum, o["density"])) * o["cell_volume"] - m.sum()) < 1e-9
    o = run(E, "coarse_grain_particles", positions=X[:, :1].tolist(), bounds=[[0, 1]], bins=[10], method="cic").outputs
    assert abs(o["center_of_mass_field"][0] - o["center_of_mass_particles"][0]) < 1e-2  # CIC preserves first moment in the interior


def test_benchmark_random_walk_diffusion(run):
    a = run(E, "random_walk_diffusion", seed=3, n_walkers=5000, n_steps=400, dt=0.01, step_std=0.1)
    o = a.outputs
    assert abs(o["D_estimate"] - 0.5) < 0.05 and abs(o["z_score"]) < 4
    assert o["density_l1_vs_heat_kernel"] < 0.1 and a.validation.state.value == "passed"
    b = run(E, "random_walk_diffusion", seed=3, n_walkers=5000, n_steps=400, dt=0.01, step_std=0.1).outputs
    assert b["D_estimate"] == o["D_estimate"]
    o3 = run(E, "random_walk_diffusion", seed=1, n_walkers=2000, n_steps=200, dimensions=3).outputs
    assert abs(o3["D_estimate"] - 0.5) < 0.05


def test_hierarchical_aggregation_conserves(run):
    rng = np.random.default_rng(1)
    ents = [{"id": f"c{i}", "mass": float(rng.uniform(1, 10)), "temperature": float(rng.uniform(280, 320))} for i in range(200)]
    micro_to_meso = {f"c{i}": f"tissue{i % 10}" for i in range(200)}
    meso_to_macro = {f"tissue{j}": f"organ{j % 2}" for j in range(10)}
    o = run(E, "hierarchical_aggregation", entities=ents, levels=[micro_to_meso, meso_to_macro],
            rules=[{"quantity": "mass", "unit": "kg", "kind": "extensive"},
                   {"quantity": "temperature", "unit": "K", "kind": "intensive", "weight": "mass"}],
            assumptions=["cells are disjoint", "heat capacity uniform so mass-weighted mean temperature is meaningful"]).outputs
    assert all(c["passed"] for c in o["conservation_checks"])
    macro = o["levels"][-1]["units"]
    assert abs(sum(u["mass"] for u in macro) - sum(e["mass"] for e in ents)) < 1e-9
    r = run(E, "hierarchical_aggregation", expect_success=False, entities=ents, levels=[micro_to_meso],
            rules=[{"quantity": "temperature", "unit": "K", "kind": "intensive"}], assumptions=["x"])
    assert "weight" in r.errors[0]
    r = run(E, "hierarchical_aggregation", expect_success=False, entities=ents, levels=[micro_to_meso],
            rules=[{"quantity": "mass", "unit": "kg", "kind": "extensive"}], assumptions=[])
    assert r.status.value == "failed"  # explicit assumptions are mandatory


def test_wavelet_parseval_and_aggregation(run):
    rng = np.random.default_rng(2)
    x = rng.normal(size=1024) + np.sin(np.arange(1024) / 10)
    o = run(E, "wavelet_mra", signal=x.tolist(), wavelet="db4").outputs
    assert o["parseval_applicable"] and o["relative_energy_error"] < 1e-12 and o["reconstruction_max_error"] < 1e-10
    assert abs(sum(b["energy_fraction"] for b in o["bands"]) - 1) < 1e-12
    h = run(E, "scale_aggregation", series=rng.normal(size=20000).tolist()).outputs
    assert abs(h["hurst_aggregated_variance"] - 0.5) < 0.06
    s = run(E, "scale_aggregation", series=rng.normal(size=4096).tolist(), method="sum")
    assert s.validation.state.value == "passed"


def test_network_renormalization_preserves_weight(run):
    g = nx.planted_partition_graph(4, 25, 0.5, 0.02, seed=1)
    edges = [[u, v, 1.0 + (u + v) % 3] for u, v in g.edges()]
    o = run(E, "network_coarse_grain", edges=edges, levels=2).outputs
    f = o["renormalization_flow"][0]
    assert f["n_supernodes"] == 4 and f["relative_weight_error"] == 0.0
    assert abs(f["total_weight"] - sum(e[2] for e in edges)) < 1e-12
    mr = run(E, "multiresolution_communities", edges=edges, resolutions=[0.5, 1.0, 1.5], repeats=3).outputs
    assert any(r["n_communities"] == 4 for r in mr["resolutions"])
    assert all(0 <= r["seed_stability_nmi"] <= 1 for r in mr["resolutions"])


def test_hmm_logistic(run):
    o = run(E, "heterogeneous_multiscale", seed=0, K=500, micro_replicates=100, ensemble_size=100).outputs
    assert o["max_error_hmm_vs_ode_over_K"] < 0.05 and o["max_error_micro_vs_ode_over_K"] < 0.05
    assert abs(o["ode"][-1] - 500) < 1


def test_units_and_coupling(run):
    assert parse_unit("km/h")[0] == 1000 / 3600 and parse_unit("N")[1] == parse_unit("kg*m/s^2")[1]
    o = run(E, "unit_check", expressions=[{"expression": "F = m*a", "variables": {"F": "N", "m": "kg", "a": "m/s^2"}},
                                          {"expression": "x + v", "variables": {"x": "m", "v": "m/s"}}],
            conversions=[[36, "km/h", "m/s"]]).outputs
    assert o["expressions"][0]["homogeneous"] and not o["expressions"][1]["homogeneous"]
    assert abs(o["conversions"][0]["result"] - 10) < 1e-12
    models = [{"name": "micro", "inputs": {"T": "K"}, "parameters": {"k0": 2.0},
               "outputs": {"rate": {"unit": "1/s", "expression": "k0*T/300"}}},
              {"name": "macro", "inputs": {"r": "1/h"}, "outputs": {"half_life": {"unit": "h", "expression": "0.6931471805599453/r"}}}]
    c = run(E, "model_coupling", models=models, couplings=[{"source": "micro.rate", "target": "macro.r"}],
            external_inputs={"micro.T": 300.0}, assumptions=["quasi-steady micro kinetics"]).outputs
    assert c["schedule"] == ["micro", "macro"] and abs(c["unit_conversion_factors"]["macro.r"] - 3600) < 1e-9
    assert abs(c["outputs"]["macro.half_life"] - np.log(2) / 7200) < 1e-15
    bad = [{**models[0]}, {"name": "macro", "inputs": {"r": "m"}, "outputs": {"y": {"unit": "m", "expression": "r"}}}]
    r = run(E, "model_coupling", expect_success=False, models=bad, couplings=[{"source": "micro.rate", "target": "macro.r"}],
            external_inputs={"micro.T": 300.0}, assumptions=["a"])
    assert "incompatible units" in r.errors[0]


def test_scale_dependent_parameters(run):
    rng = np.random.default_rng(4)
    theta, dt, n = 0.5, 0.1, 50000
    x = np.zeros(n)
    a = np.exp(-theta * dt)
    for k in range(1, n):
        x[k] = a * x[k - 1] + np.sqrt(1 - a**2) * rng.normal()
    o = run(E, "scale_dependent_parameters", series=x.tolist(), dt=dt, scales=[1, 2, 4]).outputs
    assert abs(o["table"][0]["ou_rate"] - theta) < 0.1
    # block-averaging an OU process is not OU: the implied rate is nearly scale invariant only at small scales
    assert o["table"][0]["lag1_autocorrelation"] > o["table"][-1]["lag1_autocorrelation"]


def test_invalid_inputs(run):
    r = run(E, "unit_check", expect_success=False, units=["furlong"])
    assert r.status.value == "failed"
    r = run(E, "coarse_grain_particles", expect_success=False, positions=[[0.1, 0.2]], bounds=[[0, 1]], bins=[4])
    assert "dimension" in r.errors[0]
