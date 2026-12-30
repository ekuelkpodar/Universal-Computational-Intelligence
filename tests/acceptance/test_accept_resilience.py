"""Acceptance tests for the resilience engine.

Brief: compare restoration ordering with exact small-instance schedules under identical resource bounds.
The engine offers greedy / degree / betweenness / random orders (no exact scheduler), so the exact optimum is
computed here by enumerating every order and every strategy is bounded by it.
"""

import itertools
import math

import networkx as nx
import numpy as np
import pytest

E = "resilience"


def _edges(G):
    return [list(e) for e in G.edges()]


def _perf_giant(G, restored, damaged):
    H = G.subgraph([v for v in G if v not in damaged or v in restored])
    return max((len(c) for c in nx.connected_components(H)), default=0) / G.number_of_nodes()


def _perf_demand(G, restored, damaged, sources, demands):
    H = G.subgraph([v for v in G if v not in damaged or v in restored])
    reach = set()
    for s in sources:
        if s in H:
            reach |= nx.node_connected_component(H, s)
    return sum(d for k, d in demands.items() if k in reach) / sum(demands.values())


def _curve(order, crews, perf):
    restored = set()
    P = [perf(restored)]
    for i in range(0, len(order), crews):
        restored |= set(order[i: i + crews])
        P.append(perf(restored))
    return np.array(P)


def _exact(damaged, crews, perf):
    """Exhaustive search over all |D|! orders with the same crew bound (batches of `crews` per step)."""
    areas = {o: _curve(list(o), crews, perf).mean() for o in itertools.permutations(damaged)}
    return max(areas.values()), np.array(list(areas.values()))


def _instance_giant():
    # Two dense clusters, a pendant chain and a hub; damaged nodes include the bridges between them.
    G = nx.disjoint_union(nx.complete_graph(6), nx.complete_graph(5))
    G.add_edges_from([(5, 11), (11, 12), (12, 6), (0, 13), (13, 14), (14, 15), (15, 16), (2, 17), (17, 6)])
    return G, [11, 12, 13, 14, 17, 3, 8]


@pytest.mark.acceptance(engine="resilience", kind="reference",
                        reference="exhaustive enumeration of all 7! restoration orders (crews=1) and batch schedules "
                                  "(crews=2,3) on a 18-node graph: every reported curve equals an independent networkx "
                                  "recomputation, no strategy beats the exact optimum, and the random baseline matches "
                                  "the exact mean over all orders")
@pytest.mark.parametrize("crews", [1, 2, 3])
def test_restoration_bounded_by_exact_schedule(run, crews):
    G, dmg = _instance_giant()
    perf = lambda r: _perf_giant(G, r, set(dmg))  # noqa: E731
    opt, all_areas = _exact(dmg, crews, perf)
    n_runs = 200
    out = run(E, "restoration_ordering", graph={"edges": _edges(G)}, damaged=dmg, crews=crews,
              strategies=["greedy", "degree", "betweenness", "random"], n_random_runs=n_runs, seed=3).outputs
    assert out["baseline_performance"] == pytest.approx(1.0)
    assert out["initial_performance"] == pytest.approx(perf(set()))
    for name in ("greedy", "degree", "betweenness"):
        s = out["strategies"][name]
        assert sorted(s["order"]) == sorted(dmg)
        np.testing.assert_allclose(s["curve"], _curve(s["order"], crews, perf), atol=1e-12)
        assert len(s["curve"]) == math.ceil(len(dmg) / crews) + 1
        assert s["area"] <= opt + 1e-12, name
    # Greedy marginal gain is a heuristic; on this instance it must at least beat the average order.
    assert out["strategies"]["greedy"]["area"] >= all_areas.mean()
    # Random baseline: mean of n_runs uniformly random orders. Its sd is sigma/sqrt(n_runs) with sigma the exact sd
    # over all orders; 4 sd gives a false-failure probability < 1e-4.
    tol = 4 * all_areas.std() / math.sqrt(n_runs)
    assert out["strategies"]["random"]["area"] == pytest.approx(all_areas.mean(), abs=tol)


def _feeder():
    # source 0 -> 1 -> {2, 3}; 2 -> {4, 5}; 3 -> 6 -> 7; demand mostly behind the 3 -> 6 -> 7 branch.
    G = nx.Graph([(0, 1), (1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (6, 7)])
    demands = {4: 5.0, 5: 1.0, 6: 2.0, 7: 8.0, 2: 0.5, 3: 0.5}
    dmg = [1, 2, 3, 4, 6, 7]
    perf = lambda r: _perf_demand(G, r, set(dmg), [0], demands)  # noqa: E731
    return G, demands, dmg, perf


def _feeder_run(run, strategies):
    G, demands, dmg, _ = _feeder()
    return run(E, "restoration_ordering", graph={"edges": _edges(G)}, damaged=dmg, sources=[0],
               demands={str(k): v for k, v in demands.items()}, strategies=strategies).outputs


@pytest.mark.acceptance(engine="resilience", kind="reference",
                        reference="served-demand performance on a radial feeder tree: exhaustive enumeration of all 6! "
                                  "orders gives the exact optimum; reported curves equal an independent recomputation "
                                  "and no strategy exceeds the optimum")
def test_demand_restoration_against_exact_optimum(run):
    _, _, dmg, perf = _feeder()
    opt, all_areas = _exact(dmg, 1, perf)
    out = _feeder_run(run, ["greedy", "degree"])
    assert out["performance_definition"] == "served demand fraction"
    assert out["initial_performance"] == pytest.approx(0.0)
    for name in ("greedy", "degree"):
        s = out["strategies"][name]
        np.testing.assert_allclose(s["curve"], _curve(s["order"], 1, perf), atol=1e-12)
        assert s["curve"][-1] == pytest.approx(1.0)
        assert s["area"] <= opt + 1e-12
    assert out["strategies"]["greedy"]["area"] > all_areas.mean()


@pytest.mark.acceptance(engine="resilience", kind="reference",
                        reference="exact optimum by enumeration of all 6! orders on the feeder tree (best order "
                                  "1,3,6,7,2,4; area 0.3571); an exact small-instance scheduler must attain it")
def test_demand_restoration_attains_exact_optimum(run):
    _, _, dmg, perf = _feeder()
    opt, _ = _exact(dmg, 1, perf)
    out = _feeder_run(run, ["greedy", "degree", "betweenness", "exact"])
    st = out["strategies"]
    assert st["exact"]["area"] == pytest.approx(opt, abs=1e-12)
    np.testing.assert_allclose(st["exact"]["curve"], _curve(st["exact"]["order"], 1, perf), atol=1e-12)
    # greedy stays a heuristic and reports how far it is from the optimum (3.5% below on this feeder)
    assert st["greedy"]["optimality_gap"] == pytest.approx(opt - st["greedy"]["area"], abs=1e-12)
    assert st["greedy"]["optimality_gap"] > 0.01 and all(v["optimality_gap"] >= -1e-12 for k, v in st.items() if k != "exact")


@pytest.mark.acceptance(engine="resilience", kind="reference",
                        reference="exact schedule = exhaustive enumeration of all 7! orders (crews=1) and batch "
                                  "schedules (crews=2,3) on the 18-node instance; refused above 12 damaged nodes")
@pytest.mark.parametrize("crews", [1, 2, 3])
def test_exact_schedule_matches_enumeration(run, crews):
    G, dmg = _instance_giant()
    perf = lambda r: _perf_giant(G, r, set(dmg))  # noqa: E731
    opt, _ = _exact(dmg, crews, perf)
    s = run(E, "restoration_ordering", graph={"edges": _edges(G)}, damaged=dmg, crews=crews,
            strategies=["exact"]).outputs["strategies"]["exact"]
    assert s["area"] == pytest.approx(opt, abs=1e-12) and sorted(s["order"]) == sorted(dmg)
    np.testing.assert_allclose(s["curve"], _curve(s["order"], crews, perf), atol=1e-12)
    big = nx.path_graph(30)
    r = run(E, "restoration_ordering", expect_success=False, graph={"edges": _edges(big)}, damaged=list(range(13)),
            strategies=["exact"])
    assert r.status.value == "failed" and any("at most 12 damaged nodes" in e for e in r.errors)


@pytest.mark.acceptance(engine="resilience", kind="metamorphic",
                        reference="relabelling every node by a fixed permutation maps greedy/degree orders through the "
                                  "permutation and leaves every recovery curve unchanged")
def test_restoration_invariant_under_relabelling(run):
    G, dmg = _instance_giant()
    perm = {v: f"n{(7 * v + 3) % 101}" for v in G}
    H = nx.relabel_nodes(G, perm)
    kw = dict(strategies=["greedy", "degree"], crews=2)
    a = run(E, "restoration_ordering", graph={"edges": _edges(G)}, damaged=dmg, **kw).outputs["strategies"]
    b = run(E, "restoration_ordering", graph={"edges": _edges(H)}, damaged=[perm[v] for v in dmg], **kw).outputs["strategies"]
    for s in ("greedy", "degree"):
        np.testing.assert_allclose(a[s]["curve"], b[s]["curve"], atol=1e-12)
        assert [perm[v] for v in a[s]["order"]] == b[s]["order"]


@pytest.mark.acceptance(engine="resilience", kind="edge",
                        reference="crews >= |damaged| collapses every schedule to one step (all strategies equal); "
                                  "duplicate damaged ids are merged; unknown nodes and >300 damaged nodes are rejected")
def test_restoration_degenerate_bounds(run):
    G, dmg = _instance_giant()
    out = run(E, "restoration_ordering", graph={"edges": _edges(G)}, damaged=dmg + [11, 3], crews=len(dmg),
              strategies=["greedy", "degree", "random"], n_random_runs=5).outputs
    assert out["damaged"] == dmg  # duplicates removed, order kept
    init = _perf_giant(G, set(), set(dmg))
    for s in out["strategies"].values():
        np.testing.assert_allclose(s["curve"], [init, 1.0], atol=1e-12)
        assert s["area"] == pytest.approx((init + 1.0) / 2)
    assert out["strategies"]["greedy"]["improvement_over_random"] == pytest.approx(0.0, abs=1e-12)

    bad = run(E, "restoration_ordering", expect_success=False, graph={"edges": _edges(G)}, damaged=[999])
    assert bad.status.value == "failed" and any("not in graph" in e for e in bad.errors)
    big = nx.path_graph(400)
    too_many = run(E, "restoration_ordering", expect_success=False, graph={"edges": _edges(big)},
                   damaged=list(range(301)), strategies=["degree"])
    assert too_many.status.value == "failed" and any("at most 300" in e for e in too_many.errors)
