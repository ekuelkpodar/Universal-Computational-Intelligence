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
    # per-run outcome distribution: consistent with the mean, ordered quantiles, identical under identical seeds
    for row in (base, half):
        a = np.asarray(row["attack_rates"])
        assert len(a) == 40 and a.mean() == pytest.approx(row["attack_rate_mean"], abs=1e-12)
        q = row["attack_rate_quantiles"]
        assert q["p05"] <= q["p25"] <= q["p50"] <= q["p75"] <= q["p95"] and q["p50"] == pytest.approx(np.median(a))
        assert row["major_outbreak_probability"] == pytest.approx(np.mean(a > 0.05))
    assert copy["attack_rates"] == base["attack_rates"]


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


def _exact_discrete_sir_final_size(edges, n, beta, gamma, dt, start, max_steps=5000, tol=1e-14):
    """Exact final-size distribution of the synchronous discrete-time SIR (the engine's scheme) by propagating the
    probability of every state in {S, I, R}^n: per step each S node is infected with probability
    1 - exp(-beta dt (# infectious neighbours)) and each I node recovers with 1 - exp(-gamma dt), independently."""
    import itertools as it
    from collections import defaultdict

    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    p_rec = 1 - np.exp(-gamma * dt)
    state = tuple(1 if i in start else 0 for i in range(n))  # 0 S, 1 I, 2 R
    dist = {state: 1.0}
    final = defaultdict(float)
    for _ in range(max_steps):
        nxt = defaultdict(float)
        for s, pr in dist.items():
            if 1 not in s:
                final[sum(x != 0 for x in s)] += pr
                continue
            movers = [i for i in range(n) if s[i] in (0, 1)]
            probs = []
            for i in movers:
                if s[i] == 0:
                    probs.append(1 - np.exp(-beta * dt * sum(s[j] == 1 for j in nb[i])))
                else:
                    probs.append(p_rec)
            for flips in it.product((0, 1), repeat=len(movers)):
                q = pr
                t = list(s)
                for i, f, pi in zip(movers, flips, probs, strict=True):
                    q *= pi if f else 1 - pi
                    if f:
                        t[i] += 1
                if q:
                    nxt[tuple(t)] += q
        dist = nxt
        if sum(dist.values()) < tol:
            break
    for s, pr in dist.items():  # remaining mass (below tol)
        final[sum(x != 0 for x in s)] += pr
    return {k / n: v for k, v in final.items()}


@pytest.mark.acceptance(engine="propagation", kind="reference",
                        reference="exact final-size distribution of the synchronous discrete-time network SIR, by "
                                  "propagating the probability of all 3^5 states on a 5-node graph (triangle plus a "
                                  "two-node tail); 2000 engine runs fit it by a chi-square test")
def test_discrete_network_sir_matches_exact_enumeration(run, record_property):
    from scipy import stats as st

    edges = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]
    beta, gamma, dt = 0.6, 0.5, 0.5
    exact = _exact_discrete_sir_final_size(edges, 5, beta, gamma, dt, {0})
    assert sum(exact.values()) == pytest.approx(1.0, abs=1e-12)
    attack = []
    for seed in range(4):
        o = run("propagation", "network_epidemic", seed=seed, graph={"edges": [list(e) for e in edges]}, model="SIR",
                scheme="discrete", beta=beta, gamma=gamma, dt=dt, t_final=400, initial_infected=[0], runs=500).outputs
        attack += list(o["attack_rates"])
    sizes = sorted(exact)
    obs = np.array([sum(abs(a - k) < 1e-9 for a in attack) for k in sizes], float)
    assert obs.sum() == len(attack) == 2000
    expected = np.array([exact[k] for k in sizes]) * len(attack)
    chi2 = float(((obs - expected) ** 2 / expected).sum())
    pval = float(st.chi2.sf(chi2, len(sizes) - 1))
    record_property("final_size", {"exact": {k: exact[k] for k in sizes}, "observed": dict(zip(sizes, obs / 2000,
                                                                                               strict=True)),
                                   "chi2": chi2, "p": pval})
    assert pval > 1e-3, (chi2, pval, exact, obs)
