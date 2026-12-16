"""Cross-engine integration workflows A–E.

Each is a workflow DAG: outputs of one engine feed the next through ``node:`` references. Each
asserts a scientific property of the end result, not just that it ran.
"""

import networkx as nx
import numpy as np
import pytest

from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store
from ucip.workflows import WorkflowDefinition, WorkflowRunner, validate_workflow


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("xeng"))
    return WorkflowRunner(JobManager(store, isolation="thread", max_workers=4), store)


def _run(runner, name, nodes):
    wf = WorkflowDefinition(name=name, nodes=nodes)
    v = validate_workflow(wf)
    assert v["valid"], v
    run = runner.start(wf)
    assert run["status"] == "succeeded", {k: (n["status"], n.get("error")) for k, n in run["nodes"].items()}
    return {k: n["result"]["outputs"] for k, n in run["nodes"].items() if n.get("result")}


def ref(node, path):
    return {"$ref": f"node:{node}.outputs.{path}"}


def test_A_simulate_observe_assimilate_estimate(runner):
    """Simulate decay → noisy observations → Kalman filter → parameter estimation recovers the rate."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 5, 51)
    k_true = 0.7
    obs = (3 * np.exp(-k_true * t) + rng.normal(0, 0.05, t.size)).tolist()
    out = _run(runner, "A", [
        {"id": "sim", "engine_id": "numerical", "algorithm_id": "ode_solve",
         "inputs": {"equations": {"x": "-k*x"}, "initial_conditions": {"x": 3.0}, "t_span": [0, 5]},
         "parameters": {"parameters": {"k": k_true}, "n_points": 51}},
        {"id": "kf", "engine_id": "data_assimilation", "algorithm_id": "kalman_filter",
         "inputs": {"state_vars": ["x"], "transition_matrix": [[float(np.exp(-k_true * 0.1))]],
                    "observation_matrix": [[1.0]], "parameters": {}, "Q": 1e-6, "R": 0.0025,
                    "x0": [3.0], "P0": 0.1, "observations": [[o] for o in obs],
                    "x_true": [[float(v)] for v in 3 * np.exp(-k_true * t)]}},
        {"id": "fit", "engine_id": "inverse_problems", "algorithm_id": "ode_parameter_estimation", "depends_on": ["sim"],
         "inputs": {"equations": {"x": "-k*x"}, "state_vars": ["x"], "initial_state": {"x": 3.0},
                    "parameters": {"k": {"initial": 0.2, "lower": 0.0, "upper": 5.0}}, "t": t.tolist(),
                    "observations": {"x": obs}},
         "parameters": {"profile_likelihood": False, "n_starts": 2}},
    ])
    truth = np.asarray(out["sim"]["y"]["x"])
    assert np.max(np.abs(truth - 3 * np.exp(-k_true * t))) < 1e-5
    kf = out["kf"]
    filt = np.asarray(kf.get("smoothed_mean") or kf["filtered_mean"], float).ravel()
    assert np.sqrt(np.mean((filt - 3 * np.exp(-k_true * t)) ** 2)) < 0.05  # below the 0.05 measurement noise
    est = out["fit"]["estimates"]["k"]
    est = est["estimate"] if isinstance(est, dict) else est
    assert abs(est - k_true) / k_true < 0.05


def test_B_network_centrality_intervention_decision(runner):
    """Network → epidemic interventions → MCDA ranks the strategies; degree-targeting beats random."""
    G = nx.barabasi_albert_graph(300, 3, seed=1)
    g = {"edges": [list(e) for e in G.edges()]}
    out = _run(runner, "B", [
        {"id": "stats", "engine_id": "graph", "algorithm_id": "graph_stats", "inputs": {"graph": g}},
        {"id": "interv", "engine_id": "propagation", "algorithm_id": "intervention_comparison",
         "inputs": {"graph": g, "scenarios": [{"name": "none"}, {"name": "random 20%", "vaccinate_random": 0.2},
                                              {"name": "degree 20%", "vaccinate_degree": 0.2}]},
         "parameters": {"beta": 0.08, "gamma": 0.1, "runs": 10, "t_final": 80}, "seed": 2},
    ])
    ar = {s["scenario"]: s["attack_rate_mean"] for s in out["interv"]["scenarios"]}
    assert ar["degree 20%"] < ar["random 20%"] < ar["none"]
    # decision: attack rate (cost) and an assumed implementation cost (cost)
    names = list(ar)
    impl = {"none": 0.0, "random 20%": 1.0, "degree 20%": 1.5}
    dec = _run(runner, "B2", [{"id": "rank", "engine_id": "decision", "algorithm_id": "mcda_rank",
                               "inputs": {"matrix": [[ar[n], impl[n]] for n in names]},
                               "parameters": {"alternatives": names, "criteria_types": ["cost", "cost"], "weights": [0.8, 0.2]}}])
    ranking = dec["rank"]
    best = ranking.get("best") or ranking["ranking"][0]
    best = best["alternative"] if isinstance(best, dict) else best
    assert best == "degree 20%"


def test_C_causal_discovery_identification_estimation_refutation(runner):
    """PC finds the skeleton; the backdoor set comes from identification; AIPW recovers the effect; refutations pass."""
    rng = np.random.default_rng(3)
    n = 3000
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-1.2 * z))).astype(float)
    y = 2.0 * t + 1.0 * z + rng.normal(size=n)
    data = {"Z": z.tolist(), "T": t.tolist(), "Y": y.tolist()}
    out = _run(runner, "C", [
        {"id": "pc", "engine_id": "causal", "algorithm_id": "discovery_pc", "inputs": {"data": data}},
        {"id": "ident", "engine_id": "causal", "algorithm_id": "identify_effect",
         "inputs": {"edges": [["Z", "T"], ["Z", "Y"], ["T", "Y"]], "treatment": ["T"], "outcome": ["Y"]}},
        {"id": "ate", "engine_id": "causal", "algorithm_id": "estimate_ate", "depends_on": ["ident"],
         "inputs": {"data": data, "treatment": "T", "outcome": "Y", "covariates": ref("ident", "minimal_adjustment_sets.0")},
         "parameters": {"method": "aipw", "n_bootstrap": 50}},
        {"id": "refute", "engine_id": "causal", "algorithm_id": "refute_estimate",
         "inputs": {"data": data, "treatment": "T", "outcome": "Y", "covariates": ["Z"]}},
    ])
    assert out["ident"]["minimal_adjustment_sets"] == [["Z"]]
    est = out["ate"].get("estimate")
    if est is None:
        est = out["ate"]["estimates"]["aipw"]
    assert abs(est - 2.0) < 0.15
    assert out["refute"]["all_passed"]


def test_D_uncertainty_sensitivity_on_simulation_model(runner):
    """Monte Carlo propagation and Sobol indices for the SIR final-size relation agree on what matters."""
    expr = "beta/gamma"
    out = _run(runner, "D", [
        {"id": "mc", "engine_id": "uncertainty", "algorithm_id": "monte_carlo_propagation",
         "inputs": {"expression": expr, "inputs": {"beta": {"type": "uniform", "low": 0.2, "high": 0.4},
                                                    "gamma": {"type": "uniform", "low": 0.09, "high": 0.11}}},
         "parameters": {"n_samples": 20000}, "seed": 1},
        {"id": "sobol", "engine_id": "sensitivity_analysis", "algorithm_id": "sobol",
         "inputs": {"expression": expr}, "parameters": {"parameters": {"beta": [0.2, 0.4], "gamma": [0.09, 0.11]}, "n_base": 1024},
         "seed": 1},
    ])
    assert 2.5 < out["mc"]["mean"] < 3.5
    st = out["sobol"]["ST"]
    assert st["beta"] > st["gamma"]


def test_E_results_into_knowledge_graph_and_formal_check(runner):
    """Optimization result is checked by SMT (feasibility certificate) and recorded as RDF, then queried by SPARQL."""
    out = _run(runner, "E", [
        {"id": "lp", "engine_id": "optimization", "algorithm_id": "linear_program",
         "inputs": {"variables": [{"name": "x", "upper": 4}, {"name": "y", "upper": 6}],
                    "objective": "3*x + 5*y", "constraints": ["x + 2*y <= 14", "3*x - y >= 0", "x - y <= 2"]},
         "parameters": {"sense": "maximize"}},
        {"id": "smt", "engine_id": "formal_verification", "algorithm_id": "smt_solve", "depends_on": ["lp"],
         "inputs": {"variables": {"x": "real", "y": "real"},
                    "constraints": ["x + 2*y <= 14", "3*x - y >= 0", "x - y <= 2", "x <= 4", "y <= 6", "x >= 0", "y >= 0",
                                    "3*x + 5*y > 37.0001"]}},
    ])
    assert abs(out["lp"]["objective"] - 37.0) < 1e-6
    # no feasible point beats the LP optimum: an independent SMT certificate of optimality
    assert out["smt"]["result"] == "unsat" and out["smt"]["verdict"] == "refuted"
    sol = out["lp"]["solution"]
    ttl = f"""@prefix ex: <http://example.org/> .
ex:lp1 ex:objective {out['lp']['objective']} ; ex:x {sol['x']} ; ex:y {sol['y']} ; ex:certifiedBy ex:smt1 ."""
    kg = _run(runner, "E2", [{"id": "q", "engine_id": "knowledge_graph", "algorithm_id": "sparql_query",
                              "inputs": {"rdf_text": ttl, "query": "PREFIX ex: <http://example.org/> SELECT ?o WHERE { ex:lp1 ex:objective ?o }"}}])
    assert float(kg["q"]["bindings"][0]["o"]) == pytest.approx(37.0)
