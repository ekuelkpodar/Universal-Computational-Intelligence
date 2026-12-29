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
