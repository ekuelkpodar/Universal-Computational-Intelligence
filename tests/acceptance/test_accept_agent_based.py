"""Acceptance tests for the agent-based engine: synchronous vs asynchronous scheduling over fixed seed sets."""

import numpy as np
import pytest

SEEDS = list(range(6))


def _cycle_weights(n: int, self_weight: float) -> np.ndarray:
    """Row-normalised (A + self_weight I) for the cycle C_n, the engine's documented DeGroot convention."""
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1.0
    W = A + self_weight * np.eye(n)
    return W / W.sum(1, keepdims=True)


@pytest.mark.acceptance(engine="agent_based", kind="reference",
                        reference="DeGroot on a regular cycle: synchronous x_t = W^t x0 (numpy matrix power), consensus = mean(x0) "
                                  "because W is doubly stochastic; asynchronous update is not mean preserving")
def test_degroot_sync_matches_matrix_power_and_async_is_scheduler_sensitive(run):
    n = 10
    x0 = np.linspace(0.0, 1.0, n) ** 2
    edges = [[i, (i + 1) % n] for i in range(n)]
    W = _cycle_weights(n, 1.0)
    sync_final, async_final = [], []
    for s in SEEDS:
        r = run("agent_based", "opinion_dynamics", seed=s, model="degroot", graph={"edges": edges},
                initial_opinions=x0.tolist(), steps=500, scheduling="synchronous", tolerance=1e-12)
        o = r.outputs
        ref = np.linalg.matrix_power(W, o["iterations"]) @ x0
        np.testing.assert_allclose(np.asarray(o["final_opinions"], float), ref, atol=1e-10)
        # A 2-regular graph with uniform self weight gives a symmetric, doubly stochastic W: the stationary left
        # eigenvector is uniform, so the consensus value is the plain mean of x0, independent of the seed.
        assert o["consensus"]
        assert o["consensus_prediction"] == pytest.approx(x0.mean(), abs=1e-12)
        sync_final.append(float(np.mean(o["final_opinions"])))

        ra = run("agent_based", "opinion_dynamics", seed=s, model="degroot", graph={"edges": edges},
                 initial_opinions=x0.tolist(), steps=500, scheduling="asynchronous", tolerance=1e-12)
        oa = ra.outputs
        assert oa["consensus"]
        fa = np.asarray(oa["final_opinions"], float)
        # Convex averaging keeps every opinion inside the hull of the initial opinions under any scheduler.
        assert fa.min() >= x0.min() - 1e-12 and fa.max() <= x0.max() + 1e-12
        # The engine must not claim the synchronous eigenvector prediction for the asynchronous scheduler.
        assert "consensus_prediction" not in oa
        async_final.append(float(fa.mean()))
    sync_final, async_final = np.array(sync_final), np.array(async_final)
    # Synchronous: seed independent (the dynamics is deterministic given x0).
    assert np.ptp(sync_final) < 1e-12
    # Asynchronous: random sequential order changes the consensus value; quantify the scheduler sensitivity.
    sensitivity = np.abs(async_final - x0.mean())
    assert np.ptp(async_final) > 1e-3, "random-sequential DeGroot should depend on the update order"
    assert sensitivity.max() <= x0.max() - x0.min()


@pytest.mark.acceptance(engine="agent_based", kind="metamorphic",
                        reference="paired (common seed) Schelling runs: identical initial grid, population conserved and "
                                  "segregation increases under both schedulers; paired scheduler effect is quantified")
def test_schelling_sync_vs_async_paired_seed_set(run, record_property):
    diffs, gains = [], []
    for s in SEEDS:
        rs = run("agent_based", "schelling", seed=s, size=20, steps=20, threshold=0.5, scheduling="synchronous")
        ra = run("agent_based", "schelling", seed=s, size=20, steps=20, threshold=0.5, scheduling="asynchronous")
        # Same seed -> same initial grid: the comparison is a paired design isolating the scheduler.
        assert np.array_equal(np.asarray(rs.outputs["initial_grid"]), np.asarray(ra.outputs["initial_grid"]))
        for r in (rs, ra):
            checks = {c["name"]: c["passed"] for c in r.validation.checks}
            assert checks["population_conserved"]
            g0, g1 = np.asarray(r.outputs["initial_grid"]), np.asarray(r.outputs["final_grid"])
            assert [(g0 == k).sum() for k in (0, 1, 2)] == [(g1 == k).sum() for k in (0, 1, 2)]
            # With threshold 0.5 on a random 50/50 mix (initial similar fraction ~0.5) relocation must raise
            # the similar-neighbour fraction substantially.
            assert r.outputs["final_segregation"] > r.outputs["initial_segregation"] + 0.1
        diffs.append(ra.outputs["final_segregation"] - rs.outputs["final_segregation"])
        gains.append(rs.outputs["final_segregation"] - rs.outputs["initial_segregation"])
    diffs = np.array(diffs)
    mean_diff, sd = float(diffs.mean()), float(diffs.std(ddof=1))
    record_property("schelling_scheduler_effect_mean", mean_diff)
    record_property("schelling_scheduler_effect_sd", sd)
    # Sensitivity is reported relative to the segregation gain; scheduler choice must not reverse the qualitative
    # outcome (both schedulers' gains are > 0.1 above), so the paired effect is smaller than the mean gain.
    assert np.isfinite(mean_diff) and abs(mean_diff) < float(np.mean(gains))


@pytest.mark.acceptance(engine="agent_based", kind="edge",
                        reference="absorbing states are fixed points under every scheduler; documented size limit errors")
def test_scheduler_edge_cases(run):
    for sch in ("synchronous", "asynchronous"):
        # All cooperators: imitate-the-best has nothing to imitate, so cooperation stays at 1 every generation.
        r = run("agent_based", "spatial_prisoners_dilemma", size=10, initial_cooperators=1.0, steps=5, scheduling=sch)
        assert r.outputs["cooperator_fraction"] == [1.0] * 6
        # threshold 0: every agent is satisfied, so no step runs and nothing moves.
        r = run("agent_based", "schelling", size=10, threshold=0.0, scheduling=sch)
        assert r.outputs["steps_run"] == 0 and r.outputs["moves"] == 0 and r.outputs["converged"] is True
    bad = run("agent_based", "spatial_prisoners_dilemma", expect_success=False, size=101, steps=1, scheduling="asynchronous")
    assert bad.status.value == "failed"
    assert any("asynchronous scheduling limited to size <= 100" in e for e in bad.errors)
    ok = run("agent_based", "spatial_prisoners_dilemma", size=101, steps=1, scheduling="synchronous")
    assert ok.status.value == "succeeded"
