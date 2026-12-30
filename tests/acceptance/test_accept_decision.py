"""Acceptance tests for the decision engine: small MDP policies against exhaustive enumeration, and regret of
policies optimised under misspecified transition probabilities."""

import itertools

import numpy as np
import pytest


def _random_mdp(rng, A=2, S=3):
    P = rng.dirichlet(np.ones(S), size=(A, S))
    R = rng.uniform(-1, 1, (A, S))
    return P, R


def _policy_value(P, R, pol, gamma):
    S = P.shape[1]
    Pp = P[pol, np.arange(S)]
    Rp = R[pol, np.arange(S)]
    return np.linalg.solve(np.eye(S) - gamma * Pp, Rp)


def _engine_policy(out, S):
    acts = out["actions"]
    return np.array([acts.index(out["optimal_policy"][f"s{i}"]) for i in range(S)])


@pytest.mark.acceptance(engine="decision", kind="reference",
                        reference="exhaustive enumeration of all A^S deterministic stationary policies, each evaluated "
                                  "by solving (I - gamma P_pi) V = R_pi; optimal V* is the elementwise maximum")
def test_mdp_optimum_matches_exhaustive_policy_enumeration(run):
    rng = np.random.default_rng(7)
    for _ in range(5):
        A, S, gamma = 3, 4, 0.9
        P, R = _random_mdp(rng, A, S)
        vals = {pol: _policy_value(P, R, np.array(pol), gamma) for pol in itertools.product(range(A), repeat=S)}
        V_best = np.max(np.stack(list(vals.values())), 0)
        for method in ("value_iteration", "policy_iteration"):
            r = run("decision", "mdp", transitions=P.tolist(), rewards=R.tolist(), gamma=gamma, method=method)
            o = r.outputs
            np.testing.assert_allclose(o["optimal_values"], V_best, atol=1e-8)
            pol = _engine_policy(o, S)
            # The returned policy is itself optimal (attains V* in every state), not just the value.
            np.testing.assert_allclose(vals[tuple(pol)], V_best, atol=1e-8)


@pytest.mark.acceptance(engine="decision", kind="metamorphic",
                        reference="regret of the policy optimised on P' = (1-eps) P + eps Q, evaluated on the true P: "
                                  "regret >= 0, = 0 at eps = 0, and <= 2 gamma eps_1 R_max / (1-gamma)^2 "
                                  "(simulation lemma, eps_1 = max row L1 distance)")
def test_regret_under_misspecified_transitions(run, record_property):
    rng = np.random.default_rng(13)
    gamma = 0.9
    A, S = 2, 4
    P, R = _random_mdp(rng, A, S)
    Q = rng.dirichlet(np.ones(S), size=(A, S))
    V_star = np.array(run("decision", "mdp", transitions=P.tolist(), rewards=R.tolist(), gamma=gamma).outputs["optimal_values"])
    regrets = {}
    for eps in (0.0, 0.05, 0.2, 0.5, 1.0):
        Pm = (1 - eps) * P + eps * Q
        o = run("decision", "mdp", transitions=Pm.tolist(), rewards=R.tolist(), gamma=gamma).outputs
        pol = _engine_policy(o, S)
        V_true = _policy_value(P, R, pol, gamma)
        regret = V_star - V_true
        assert np.all(regret >= -1e-9)
        eps1 = float(np.abs(Pm - P).sum(2).max())
        bound = 2 * gamma * eps1 * np.abs(R).max() / (1 - gamma) ** 2
        assert regret.max() <= bound + 1e-9
        # The engine's value under the misspecified model is its own (possibly optimistic) estimate; its error
        # against the true value of the same policy obeys the one-policy simulation bound gamma eps_1 Rmax/(1-g)^2.
        assert np.max(np.abs(np.array(o["optimal_values"]) - V_true)) <= bound / 2 + 1e-9
        regrets[eps] = float(regret.max())
    record_property("max_regret_by_eps", regrets)
    assert regrets[0.0] == pytest.approx(0.0, abs=1e-9)
    # For this fixed instance the fully misspecified model (eps = 1) flips at least one decision: regret is real.
    assert regrets[1.0] > 1e-3

    # Affine reward invariance: a R + b (a > 0) keeps the optimal policy and maps V* -> a V* + b / (1 - gamma).
    o1 = run("decision", "mdp", transitions=P.tolist(), rewards=R.tolist(), gamma=gamma).outputs
    o2 = run("decision", "mdp", transitions=P.tolist(), rewards=(3 * R + 2).tolist(), gamma=gamma).outputs
    assert o1["optimal_policy"] == o2["optimal_policy"]
    np.testing.assert_allclose(o2["optimal_values"], 3 * np.array(o1["optimal_values"]) + 2 / (1 - gamma), atol=1e-8)


@pytest.mark.acceptance(engine="decision", kind="edge",
                        reference="gamma = 0 reduces to the greedy one-step policy V = max_a R; non-stochastic rows and "
                                  "shape mismatches are rejected with clear errors")
def test_mdp_degenerate_and_invalid_inputs(run):
    rng = np.random.default_rng(1)
    P, R = _random_mdp(rng, 3, 3)
    o = run("decision", "mdp", transitions=P.tolist(), rewards=R.tolist(), gamma=0.0).outputs
    np.testing.assert_allclose(o["optimal_values"], R.max(0), atol=1e-12)
    assert list(_engine_policy(o, 3)) == list(R.argmax(0))

    bad = P.copy()
    bad[0, 0] = [0.5, 0.4, 0.0]
    r = run("decision", "mdp", expect_success=False, transitions=bad.tolist(), rewards=R.tolist())
    assert r.status.value == "failed" and any("probability distribution" in e for e in r.errors)
    r = run("decision", "mdp", expect_success=False, transitions=P.tolist(), rewards=R[:, :2].tolist())
    assert r.status.value == "failed" and any("A x S" in e for e in r.errors)
    r = run("decision", "mdp", expect_success=False, transitions=P.tolist(), rewards=R.tolist(), gamma=1.0)
    assert r.status.value == "failed"


def _envelope(lines):
    """Upper envelope on [0, 1] of value lines v(b) = c + m b (b = P(state 0)), by the convex hull trick: exact."""
    lines = sorted(set(lines))
    best = {}
    for m, c in lines:  # equal slopes: keep the highest
        best[m] = max(c, best.get(m, -np.inf))
    st = []
    for m, c in sorted(best.items()):
        while len(st) >= 2:
            (m1, c1), (m2, c2) = st[-2], st[-1]
            # drop st[-1] if the new line overtakes st[-2] no later than st[-1] does
            if (c1 - c) * (m2 - m1) <= (c1 - c2) * (m - m1):
                st.pop()
            else:
                break
        st.append((m, c))
    keep = []
    for i, (m, c) in enumerate(st):
        lo = -np.inf if i == 0 else (st[i - 1][1] - c) / (m - st[i - 1][0])
        hi = np.inf if i == len(st) - 1 else (c - st[i + 1][1]) / (st[i + 1][0] - m)
        # keep a line only where it is maximal on a sub-interval of [0, 1] of positive width (1e-9 absorbs
        # round-off duplicates, which would otherwise multiply through the cross-sums)
        if min(hi, 1.0) - max(lo, 0.0) > 1e-9:
            keep.append((m, c))
    return keep


def _prune(vecs):
    """Alpha vectors (n, 2) -> the rows on the exact upper envelope over beliefs in [0, 1]."""
    lines = [(round(float(v[0] - v[1]), 9), round(float(v[1]), 9)) for v in vecs]
    keep = set(_envelope(lines))
    rows, seen = [], set()
    for k, ln in enumerate(lines):
        if ln in keep and ln not in seen:
            seen.add(ln)
            rows.append(k)
    return np.asarray(rows, int)


def _exact_two_state_pomdp(T, Obs, R, gamma, tol=1e-10):
    """Exact infinite-horizon value iteration for a 2-state POMDP. Alpha vectors (alpha_0, alpha_1) are lines in the
    belief b = P(s0); each backup is the full cross-sum over observations, pruned incrementally to the exact upper
    envelope (no grid, no sampling). Stops when the sup-norm Bellman change, evaluated at every breakpoint of both
    value functions, is below tol. Returns (V(b) -> (value, action), number of alpha vectors)."""
    T, Obs, R = (np.asarray(x, float) for x in (T, Obs, R))
    A, Z = T.shape[0], Obs.shape[2]
    G, act = np.zeros((1, 2)), np.zeros(1, int)
    pts = np.linspace(0, 1, 3)

    def val(Gm, b):
        return np.max(np.outer(b, Gm[:, 0]) + np.outer(1 - b, Gm[:, 1]), axis=1)

    for _ in range(20000):
        cands, cact = [], []
        for a in range(A):
            # g[z][k] = gamma * sum_s' T[a, s, s'] Obs[a, s', z] G[k, s']
            acc = None
            for z in range(Z):
                gz = gamma * (G * Obs[a, :, z]) @ T[a].T
                acc = gz if acc is None else (acc[:, None, :] + gz[None, :, :]).reshape(-1, 2)
                acc = acc[_prune(acc)]
            cands.append(R[a] + acc)
            cact.append(np.full(len(acc), a))
        C, Ca = np.vstack(cands), np.concatenate(cact)
        k = _prune(C)
        Gn, An = C[k], Ca[k]
        o = np.argsort(Gn[:, 0] - Gn[:, 1])  # envelope lines by slope: consecutive ones meet at the breakpoints
        m, c = (Gn[o, 0] - Gn[o, 1]), Gn[o, 1]
        bp = (c[:-1] - c[1:]) / (m[1:] - m[:-1]) if len(m) > 1 else np.array([])
        new_pts = np.unique(np.concatenate([[0.0, 1.0], np.clip(bp, 0, 1)]))
        pts_all = np.unique(np.concatenate([pts, new_pts]))
        diff = float(np.max(np.abs(val(Gn, pts_all) - val(G, pts_all))))
        G, act, pts = Gn, An, new_pts
        if diff < tol:
            break

    def V(b):
        vs = G[:, 0] * b + G[:, 1] * (1 - b)
        i = int(np.argmax(vs))
        return float(vs[i]), int(act[i])

    return V, len(G)


TIGER = dict(transitions=[[[1, 0], [0, 1]], [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]],
             observations=[[[0.85, 0.15], [0.15, 0.85]], [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]],
             rewards=[[-1, -1], [-100, 10], [10, -100]])


@pytest.mark.acceptance(engine="decision", kind="reference",
                        reference="exact value iteration for 2-state POMDPs (full cross-sum backups pruned to the "
                                  "exact upper envelope of alpha lines, converged to 1e-11): PBVI <= V* <= QMDP at "
                                  "every query belief, on the tiger problem and on random 2-state POMDPs")
def test_pomdp_bounds_bracket_the_exact_value(run, record_property):
    qs = [[0.5, 0.5], [0.7, 0.3], [0.9, 0.1], [0.97, 0.03], [0.2, 0.8]]
    V, n_alpha = _exact_two_state_pomdp(TIGER["transitions"], TIGER["observations"], TIGER["rewards"], 0.95)
    exact = [V(q[0]) for q in qs]
    assert exact[0][1] == 0 and exact[3][1] == 2  # listen when uncertain, open the right door when sure it is left
    pb = run("decision", "pomdp", gamma=0.95, belief_resolution=20, horizon=2000, query_beliefs=qs, **TIGER).outputs
    qm = run("decision", "pomdp", gamma=0.95, method="qmdp", query_beliefs=qs, **TIGER).outputs
    gaps = []
    for (v, _), lo, hi in zip(exact, pb["policy_at_queries"], qm["policy_at_queries"], strict=True):
        assert lo["value_estimate"] <= v + 1e-6 <= hi["value_estimate"] + 2e-6, (v, lo, hi)
        gaps.append(v - lo["value_estimate"])
    record_property("tiger", {"exact": [e[0] for e in exact], "pbvi_gap": gaps, "exact_alpha_vectors": n_alpha})
    assert max(gaps) < 1e-4  # measured 1.8e-7 with a 21-point grid; the bracket above is the general requirement

    rng = np.random.default_rng(8)
    for _ in range(4):
        A, Z = 2, 2
        T = rng.dirichlet(np.ones(2), size=(A, 2))
        Ob = rng.dirichlet(np.ones(Z), size=(A, 2))
        R = rng.uniform(-1, 1, size=(A, 2))
        Vr, _ = _exact_two_state_pomdp(T, Ob, R, 0.9)
        kw = dict(transitions=T.tolist(), observations=Ob.tolist(), rewards=R.tolist(), gamma=0.9, query_beliefs=qs)
        lo = run("decision", "pomdp", belief_resolution=10, **kw).outputs["policy_at_queries"]
        hi = run("decision", "pomdp", method="qmdp", **kw).outputs["policy_at_queries"]
        for q, a, b in zip(qs, lo, hi, strict=True):
            v = Vr(q[0])[0]
            assert a["value_estimate"] <= v + 1e-6 and v <= b["value_estimate"] + 1e-6, (q, a, v, b)
