"""Acceptance tests for formal_verification: counterexample traces replayed independently on small state machines,
shortest-depth checked by brute-force BFS, and preservation of 'unknown' / timeout outcomes."""

from collections import deque

import networkx as nx
import numpy as np
import pytest

E = "formal_verification"

# 4x4 toroidal two-counter machine with a swap move: (x+1 mod 4, y) | (x, y+1 mod 4) | (y, x)
TRANS = ("(x' = ite(x = 3, 0, x + 1) and y' = y) or (x' = x and y' = ite(y = 3, 0, y + 1)) "
         "or (x' = y and y' = x)")


def _succ(s):
    x, y = s
    return {((x + 1) % 4, y), (x, (y + 1) % 4), (y, x)}


def _bfs_depth(start, target):
    dist, q = {start: 0}, deque([start])
    while q:
        s = q.popleft()
        if s == target:
            return dist[s]
        for n in _succ(s):
            if n not in dist:
                dist[n] = dist[s] + 1
                q.append(n)
    return None


@pytest.mark.acceptance(engine="formal_verification", kind="reference",
                        reference="BMC / k-induction counterexamples replayed with an independent Python successor "
                                  "function; violation depth equals brute-force BFS shortest distance")
@pytest.mark.parametrize("bad", [(2, 3), (3, 0), (1, 1), (0, 3)])
def test_bmc_counterexample_replay_on_small_state_machine(run, bad):
    prop = f"!(x = {bad[0]} and y = {bad[1]})"
    depth = _bfs_depth((0, 0), bad)
    for alg, kw in (("bmc", {"bound": 10}), ("k_induction", {"max_k": 10})):
        o = run(E, alg, variables={"x": "int", "y": "int"}, init="x = 0 and y = 0", trans=TRANS, property=prop, **kw).outputs
        assert o["verdict"] == "refuted" and o["evidence_type"] == "formal_proof"
        tr = [(s["x"], s["y"]) for s in o["counterexample"]]
        assert tr[0] == (0, 0)  # satisfies init
        for a, b in zip(tr, tr[1:], strict=False):
            assert b in _succ(a), (alg, a, b)  # every step is a legal transition
        assert tr[-1] == bad and bad not in tr[:-1]  # violates only at the end
        assert o["violation_depth"] == len(tr) - 1 == depth  # shortest counterexample


@pytest.mark.acceptance(engine="formal_verification", kind="reference",
                        reference="explicit-state BFS counterexample replayed edge by edge on a random digraph; length "
                                  "and reachable set equal networkx shortest paths / descendants")
def test_fsm_counterexample_replay_against_networkx(run):
    G = nx.gnp_random_graph(40, 0.06, seed=4, directed=True)
    reach = nx.descendants(G, 0) | {0}
    far = max(reach, key=lambda v: (nx.shortest_path_length(G, 0, v), v))
    states = [f"s{i}" for i in G.nodes]
    o = run(E, "fsm_reachability", states=states, initial=["s0"], transitions=[(f"s{a}", f"s{b}") for a, b in G.edges],
            bad_states=[f"s{far}"]).outputs
    assert o["verdict"] == "refuted"
    path = [int(s["state"][1:]) for s in o["counterexample"]]
    assert path[0] == 0 and path[-1] == far
    assert all(G.has_edge(a, b) for a, b in zip(path, path[1:], strict=False))
    assert len(path) - 1 == nx.shortest_path_length(G, 0, far)
    assert o["reachable_states"] == len(reach)
    assert set(o["unreachable"]) == {f"s{v}" for v in set(G.nodes) - reach}


@pytest.mark.acceptance(engine="formal_verification", kind="edge",
                        reference="'unknown' preserved: BMC below the violation depth, a true but non-k-inductive "
                                  "invariant (CTI checked unreachable by enumeration), and solver timeouts on nonlinear "
                                  "integer arithmetic are never reported as proved or refuted")
def test_unknown_and_timeout_outcomes_preserved(run):
    counter = dict(variables={"x": "int"}, init="x = 0", trans="x' = ite(x = 7, 0, x + 1)")
    # violation of x != 5 first happens at depth 5; a bound of 4 must not claim anything
    o = run(E, "bmc", bound=4, property="x != 5", **counter)
    assert o.outputs["verdict"] == "unknown" and o.outputs["evidence_type"] == "bounded_check"
    assert o.outputs["counterexample"] is None and any("not a proof" in w for w in o.warnings)
    # x != -1 holds on the reachable set {0..7} but is not k-inductive for any k: the unreachable chain
    # -k-1, ..., -2 -> -1 satisfies the property for k steps and then violates it
    ki = run(E, "k_induction", max_k=4, property="x != -1", **counter)
    assert ki.outputs["verdict"] == "unknown" and ki.outputs["evidence_type"] == "bounded_check"
    cti = ki.outputs["counterexample_to_induction"]
    reachable = set(range(8))
    assert cti and cti[-1]["x"] == -1 and not {s["x"] for s in cti} <= reachable  # spurious, not a real trace

    # x^3 + y^3 = z^3 over positive integers (Fermat n = 3): z3's nonlinear integer reasoning times out
    sat = run(E, "smt_solve", variables={"x": "int", "y": "int", "z": "int"},
              constraints=["x > 0", "y > 0", "z > 0", "x*x*x + y*y*y = z*z*z"], timeout_ms=300)
    assert sat.outputs["verdict"] == "unknown" and sat.outputs["result"] == "unknown" and "model" not in sat.outputs
    assert any("unknown" in w for w in sat.warnings)
    pr = run(E, "prove", variables={"x": "int", "y": "int", "z": "int"}, assumptions=["x > 0", "y > 0", "z > 0"],
             property="x*x*x + y*y*y != z*z*z", timeout_ms=300)
    assert pr.outputs["verdict"] == "unknown" and pr.outputs["result"] == "unknown"
    assert pr.outputs.get("counterexample") is None


@pytest.mark.acceptance(engine="formal_verification", kind="metamorphic",
                        reference="renaming states and reordering transitions leaves the FSM verdict, reachable count "
                                  "and counterexample length unchanged")
def test_fsm_relabeling_invariance(run):
    G = nx.gnp_random_graph(30, 0.08, seed=9, directed=True)
    edges = list(G.edges)
    perm = np.random.default_rng(0).permutation(30)
    bad = max(nx.descendants(G, 0))

    def go(name, order):
        return run(E, "fsm_reachability", states=[name(i) for i in range(30)], initial=[name(0)],
                   transitions=[(name(edges[i][0]), name(edges[i][1])) for i in order], bad_states=[name(bad)]).outputs

    a = go(lambda i: f"s{i}", range(len(edges)))
    b = go(lambda i: f"q{perm[i]}", np.random.default_rng(1).permutation(len(edges)))
    assert a["verdict"] == b["verdict"] == "refuted"
    assert a["reachable_states"] == b["reachable_states"]
    assert len(a["counterexample"]) == len(b["counterexample"])
