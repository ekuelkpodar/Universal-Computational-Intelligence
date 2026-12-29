"""Acceptance tests for the propagation engine: cascade-size distributions on a small directed graph against exact
enumeration of live-edge worlds (independent cascade and linear threshold), and paired (common-random-number)
intervention comparisons.

Monte Carlo tolerance: with R runs an estimated probability p_hat has standard error sqrt(p (1 - p) / R) with p the
exact value; each comparison allows 4 standard errors (plus 1/R for p near 0), a false-alarm rate of about 6e-5.
"""

import itertools

import numpy as np
import pytest

# directed graph with a cycle (1 -> 3 -> 4 -> 1) and two routes into node 3
EDGES = [(0, 1, 0.6), (0, 2, 0.5), (1, 3, 0.4), (2, 3, 0.7), (3, 4, 0.5), (4, 1, 0.3), (2, 5, 0.8), (5, 4, 0.2)]
N = 6
SEEDS = [0]


def _reach(adj: dict, seeds) -> set:
    seen, stack = set(seeds), list(seeds)
    while stack:
        v = stack.pop()
        for u in adj.get(v, ()):
            if u not in seen:
                seen.add(u)
                stack.append(u)
    return seen


def _exact_ic():
    """Independent cascade = reachability in a random live-edge graph (each edge live with its probability)."""
    dist, marg = np.zeros(N + 1), np.zeros(N)
    for live in itertools.product([0, 1], repeat=len(EDGES)):
        pr = np.prod([w if x else 1 - w for (_, _, w), x in zip(EDGES, live, strict=True)])
        adj = {}
        for (u, v, _), x in zip(EDGES, live, strict=True):
            if x:
                adj.setdefault(u, []).append(v)
        act = _reach(adj, SEEDS)
        dist[len(act)] += pr
        for v in act:
            marg[v] += pr
    return dist, marg


def _exact_lt():
    """Linear threshold with uniform thresholds and weights 1/in-degree = each node with in-edges keeps exactly one
    incoming edge chosen uniformly (Kempe, Kleinberg & Tardos 2003, Claim 2.6); reachability from the seeds."""
    ins = {v: [src for src, dst, _ in EDGES if dst == v] for v in range(N)}
    choosers = [v for v in range(N) if ins[v]]
    dist, marg = np.zeros(N + 1), np.zeros(N)
    for pick in itertools.product(*[ins[v] for v in choosers]):
        pr = np.prod([1 / len(ins[v]) for v in choosers])
        adj = {}
        for v, u in zip(choosers, pick, strict=True):
            adj.setdefault(u, []).append(v)
        act = _reach(adj, SEEDS)
        dist[len(act)] += pr
        for v in act:
            marg[v] += pr
    return dist, marg


def _compare(o, dist, marg, R):
    sizes = np.asarray(o["spread_distribution"])
    emp = np.bincount(sizes.astype(int), minlength=N + 1) / R
    tol = 4 * np.sqrt(dist * (1 - dist) / R) + 1.0 / R
    assert np.all(np.abs(emp - dist) <= tol), (emp, dist)
    mean = float(np.arange(N + 1) @ dist)
    sd = np.sqrt(float((np.arange(N + 1) - mean) ** 2 @ dist))
    assert abs(o["expected_spread"] - mean) <= 4 * sd / np.sqrt(R), (o["expected_spread"], mean)
    act = np.array([o["activation_probability"][str(v)] for v in range(N)])
    assert np.all(np.abs(act - marg) <= 4 * np.sqrt(marg * (1 - marg) / R) + 1.0 / R), (act, marg)
    return emp


@pytest.mark.acceptance(engine="propagation", kind="reference",
                        reference="exact cascade-size distribution and activation marginals by enumerating all 2^8 "
                                  "live-edge worlds (IC) and all in-edge choices (LT, Kempe et al. 2003 Claim 2.6)")
def test_cascade_size_distributions_match_exact_enumeration(run, record_property):
    R = 4000
    graph = {"edges": [[u, v, w] for u, v, w in EDGES], "directed": True}
    ic = run("propagation", "independent_cascade", seed=3, graph=graph, seeds=SEEDS, use_weights=True, runs=R).outputs
    d_ic, m_ic = _exact_ic()
    emp_ic = _compare(ic, d_ic, m_ic, R)
    lt = run("propagation", "linear_threshold", seed=4, graph=graph, seeds=SEEDS, runs=R).outputs
    d_lt, m_lt = _exact_lt()
    emp_lt = _compare(lt, d_lt, m_lt, R)
    record_property("cascade_size_distribution", {"ic_exact": d_ic.round(4).tolist(), "ic_mc": emp_ic.round(4).tolist(),
                                                  "lt_exact": d_lt.round(4).tolist(), "lt_mc": emp_lt.round(4).tolist()})
    assert abs(d_ic.sum() - 1) < 1e-12 and abs(d_lt.sum() - 1) < 1e-12
    assert d_ic[1] > 0 and d_lt[N] > 0  # both tails of the distribution are exercised


@pytest.mark.acceptance(engine="propagation", kind="metamorphic",
                        reference="common random numbers: a duplicated scenario reproduces the baseline exactly; a "
                                  "real intervention's paired-difference CI is narrower than the unpaired one")
def test_paired_intervention_seeds(run):
    import networkx as nx

    G = nx.watts_strogatz_graph(200, 6, 0.1, seed=2)
    g = {"edges": [list(e) for e in G.edges()]}
    sc = [{"name": "baseline"}, {"name": "baseline copy"},
          {"name": "halve transmission", "transmission_reduction_time": 0.0, "transmission_factor": 0.5}]
    r = run("propagation", "intervention_comparison", seed=8, graph=g, beta=0.15, gamma=0.1, runs=40, t_final=60,
            n_initial=2, scenarios=sc)
    rows = {s["scenario"]: s for s in r.outputs["scenarios"]}
    base, copy, half = rows["baseline"], rows["baseline copy"], rows["halve transmission"]
    assert copy["attack_rate_mean"] == base["attack_rate_mean"]
    assert copy["paired_difference_vs_first"]["mean"] == 0.0
    assert copy["paired_difference_vs_first"]["ci95"] == [0.0, 0.0]
    np.testing.assert_array_equal(r.outputs["mean_prevalence"]["baseline copy"], r.outputs["mean_prevalence"]["baseline"])
    pd = half["paired_difference_vs_first"]
    assert pd["mean"] == pytest.approx(base["attack_rate_mean"] - half["attack_rate_mean"], abs=1e-12)
    paired_half = (pd["ci95"][1] - pd["ci95"][0]) / 2
    unpaired_half = np.hypot((base["attack_rate_ci95"][1] - base["attack_rate_ci95"][0]) / 2,
                             (half["attack_rate_ci95"][1] - half["attack_rate_ci95"][0]) / 2)
    assert pd["ci95"][0] > 0  # halving transmission reduces the attack rate, significantly
    assert paired_half < unpaired_half, (paired_half, unpaired_half)


@pytest.mark.acceptance(engine="propagation", kind="edge",
                        reference="probability 0 leaves exactly the seeds active; invalid probabilities, unknown "
                                  "seeds and too many random seeds are refused")
def test_cascade_boundaries_and_refusals(run):
    graph = {"edges": [[u, v, w] for u, v, w in EDGES], "directed": True}
    zero = run("propagation", "independent_cascade", graph=graph, seeds=[0, 2], probability=0.0, runs=50).outputs
    assert zero["expected_spread"] == 2 and zero["spread_std"] == 0 and zero["mean_cascade_depth"] == 0
    assert zero["activation_probability"]["0"] == 1.0 and zero["activation_probability"]["4"] == 0.0
    one = run("propagation", "independent_cascade", graph=graph, seeds=[0], probability=1.0, runs=5).outputs
    assert one["expected_spread"] == N  # every node is reachable from 0
    bad_w = run("propagation", "independent_cascade", expect_success=False,
                graph={"edges": [[0, 1, 1.5]], "directed": True}, seeds=[0], use_weights=True)
    assert bad_w.status.value == "failed" and "probabilities in [0, 1]" in bad_w.errors[0]
    unknown = run("propagation", "linear_threshold", expect_success=False, graph=graph, seeds=[99])
    assert unknown.status.value == "failed" and "not in graph" in unknown.errors[0]
    many = run("propagation", "independent_cascade", expect_success=False, graph=graph, n_seeds=10)
    assert many.status.value == "failed" and "exceeds number of nodes" in many.errors[0]
