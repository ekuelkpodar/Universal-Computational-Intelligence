"""Acceptance tests for the probability engine's MCMC samplers on a multimodal target.

Target: the equal mixture 0.5 N(-a, 1) + 0.5 N(a, 1) (unnormalised log density log(exp(-(x-a)^2/2) + exp(-(x+a)^2/2))),
with exact moments E[x] = 0, E[x^2] = 1 + a^2, Var(x^2) = 4 a^2 + 2 and P(x > 0) = 1/2.

Summaries are compared with the truth only after the mixing diagnostics (split-R-hat < 1.01, ESS > 400) pass, and the
Monte Carlo tolerance is 4 posterior standard errors computed from the reported ESS. Several runs started in different
modes are compared through a pooled split-R-hat computed here, independently of the engine.
"""

import numpy as np
import pytest


def _target(a: float) -> str:
    return f"log(exp(-(x-{a})^2/2) + exp(-(x+{a})^2/2))"


def _checks(res) -> dict:
    return {c["name"]: c["passed"] for c in res.validation.checks}


def _chains(res, n_chains: int) -> list[np.ndarray]:
    """Recover per-chain (thinned) draws: samples = chains concatenated, then evenly downsampled to <= 5000."""
    kept = res.outputs["n_samples"]
    s = np.asarray(res.outputs["samples"]["x"])
    idx = np.linspace(0, kept - 1, len(s)).astype(int) if len(s) < kept else np.arange(kept)
    owner = idx // (kept // n_chains)
    return [s[owner == c] for c in range(n_chains)]


def _split_rhat(chains: list[np.ndarray]) -> float:
    """Gelman-Rubin split-R-hat (BDA3 eq. 11.4), written independently of the engine."""
    n = min(len(c) for c in chains) // 2
    halves = [h for c in chains for h in (c[:n], c[n:2 * n])]
    means = np.array([h.mean() for h in halves])
    W = np.mean([h.var(ddof=1) for h in halves])
    B = n * means.var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def _mh(run, a, x0, seed):
    return run("probability", "metropolis_hastings", seed=seed, parameters=["x"], log_likelihood=_target(a),
               initial={"x": x0}, n_steps=6000, burn_in=1000, n_chains=4)


@pytest.mark.acceptance(engine="probability", kind="reference",
                        reference="exact mixture moments E[x]=0, E[x^2]=1+a^2, P(x>0)=1/2 for a=5; tolerance 4 "
                                  "s.e. from the reported ESS, only after split-R-hat and ESS checks pass")
def test_mixing_sampler_recovers_bimodal_moments(run):
    a = 5.0
    var_true, var_x2 = 1 + a**2, 4 * a**2 + 2
    runs = []
    for x0, seed in ((-a, 11), (a, 12)):  # start in each mode
        r = _mh(run, a, x0, seed)
        c = _checks(r)
        assert c["split_rhat_below_1.01"] and c["ess_above_400"], r.validation.checks  # diagnostics first
        s = r.outputs["parameters"]["x"]
        ess = s["ess"]
        assert abs(s["mean"]) <= 4 * np.sqrt(var_true / ess), (x0, s)
        # x^2 does not depend on which mode a draw is in, so it decorrelates at least as fast as x: ESS(x) is a
        # conservative effective size for the second moment.
        m2 = s["std"] ** 2 + s["mean"] ** 2
        assert abs(m2 - var_true) <= 4 * np.sqrt(var_x2 / ess), (x0, s)
        frac_pos = float(np.mean(np.asarray(r.outputs["samples"]["x"]) > 0))
        assert abs(frac_pos - 0.5) <= 4 * np.sqrt(0.25 / ess), (x0, frac_pos)
        assert s["ci"][0] < -a + 1 and s["ci"][1] > a - 1  # the 95% interval spans both modes
        runs.append(r)
    pooled = _split_rhat(_chains(runs[0], 4) + _chains(runs[1], 4))
    assert pooled < 1.01, pooled  # eight chains from two different starts agree


@pytest.mark.acceptance(engine="probability", kind="metamorphic",
                        reference="runs started in opposite modes of a well-separated mixture (a=12) must agree if "
                                  "the sampler mixes; pooled split-R-hat computed in the test exposes that they do not")
def test_runs_from_different_modes_disagree_when_not_mixing(run):
    a = 12.0
    rs = [_mh(run, a, x0, seed) for x0, seed in ((-a, 21), (a, 22))]
    for r in rs:  # each run on its own looks converged ...
        assert r.outputs["parameters"]["x"]["split_rhat"] < 1.05
    m = [r.outputs["parameters"]["x"]["mean"] for r in rs]
    se = [r.outputs["parameters"]["x"]["std"] / np.sqrt(r.outputs["parameters"]["x"]["ess"]) for r in rs]
    # ... but the two runs disagree by far more than their combined 4-s.e. Monte Carlo error
    assert abs(m[0] - m[1]) > 4 * np.hypot(*se) and abs(m[0] - m[1]) > a, (m, se)
    pooled = _split_rhat(_chains(rs[0], 4) + _chains(rs[1], 4))
    assert pooled > 1.5, pooled


@pytest.mark.acceptance(engine="probability", kind="edge",
                        reference="the affine-invariant ensemble cannot cross the a=5 gap; its R-hat/ESS checks must "
                                  "fail; invalid chain settings must be refused")
def test_nonmixing_ensemble_is_flagged_and_invalid_settings_refused(run):
    r = run("probability", "mcmc_emcee", seed=1, parameters=["x"], log_likelihood=_target(5.0), initial={"x": 5.0},
            n_steps=3000, burn_in=1000, n_walkers=16)
    c = _checks(r)
    assert c["split_rhat_below_1.01"] is False and c["ess_above_400"] is False
    assert r.validation.state.value == "warning"
    assert r.outputs["parameters"]["x"]["ess"] < 100  # the summary must not be read as 32000 independent draws
    bad = run("probability", "metropolis_hastings", expect_success=False, parameters=["x"], log_likelihood=_target(1.0),
              initial={"x": 0.0}, n_steps=500, burn_in=500)
    assert bad.status.value == "failed" and "burn_in" in bad.errors[0]
    out = run("probability", "metropolis_hastings", expect_success=False, parameters=["x"],
              log_likelihood=_target(1.0), initial={"x": 5.0}, bounds={"x": [-1.0, 1.0]})
    assert out.status.value == "failed" and "not finite at the initial point" in out.errors[0]


@pytest.mark.acceptance(engine="probability", kind="edge",
                        reference="a single run on the a=12 mixture (true mean 0) must not pass its own mixing "
                                  "checks while its posterior mean sits in one mode")
def test_single_run_flags_unvisited_mode(run):
    r = _mh(run, 12.0, 12.0, 21)
    s = r.outputs["parameters"]["x"]
    mean_ok = abs(s["mean"]) <= 4 * np.sqrt((1 + 12.0**2) / s["ess"])
    assert mean_ok or r.validation.state.value != "passed"


@pytest.mark.acceptance(engine="probability", kind="edge",
                        reference="mode probe: the a=12 mixture started in one mode is flagged for 10 seeds; a normal "
                                  "target and the well-mixed a=1 mixture are never flagged; with the probe disabled the "
                                  "draws and summaries are identical")
def test_mode_probe_flags_stuck_chains_only_and_leaves_draws_unchanged(run, monkeypatch):
    for seed in range(10):
        r = _mh(run, 12.0, 12.0, seed)
        assert _checks(r)["no_unvisited_mode_found"] is False, seed
        assert any(abs(m["location"][0] + 12.0) < 1e-3 for m in r.outputs["unvisited_modes"]), seed
        assert r.validation.state.value == "warning"
    for target, x0 in (("-(x - 3)^2 / 2", 3.0), (_target(1.0), 0.0)):
        for seed in range(5):
            r = run("probability", "metropolis_hastings", seed=seed, parameters=["x"], log_likelihood=target,
                    initial={"x": x0}, n_steps=6000, burn_in=1000, n_chains=4)
            assert _checks(r)["no_unvisited_mode_found"] is True and r.outputs["unvisited_modes"] == [], (target, seed)
    import ucip.engines.probability as prob

    with_probe = _mh(run, 12.0, 12.0, 3).outputs
    monkeypatch.setattr(prob, "_probe_unvisited_modes", lambda out, *a, **k: None)
    without = _mh(run, 12.0, 12.0, 3).outputs
    assert with_probe["parameters"] == without["parameters"]
    assert np.array_equal(with_probe["samples"]["x"], without["samples"]["x"])
    assert with_probe["log_density_evaluations"] == without["log_density_evaluations"]


@pytest.mark.acceptance(engine="probability", kind="failure",
                        reference="equal-weight mixture of N(-6, 0.5^2) and N(6, 0.5^2): half the mass in each mode. "
                                  "Chains jittered around one start sit in one mode and split-R-hat passes (it cannot see "
                                  "the other mode); chains started in both modes visit both and R-hat reports the slow "
                                  "mixing")
def test_overdispersed_chain_starts_expose_unmixed_modes(run):
    lp = "log(exp(-0.5*((mu-6)/0.5)**2) + exp(-0.5*((mu+6)/0.5)**2))"
    base = {"parameters": ["mu"], "log_likelihood": "0", "log_prior": lp, "initial": {"mu": 6.0}, "n_steps": 6000,
            "burn_in": 1500, "n_chains": 4, "proposal_scale": {"mu": 0.5}}
    same = run("probability", "metropolis_hastings", **base)
    s = np.asarray(same.outputs["samples"]["mu"])
    checks = {c["name"]: c["passed"] for c in same.validation.checks}
    assert same.outputs["chain_starts"]["kind"] == "jittered" and np.mean(s > 0) == 1.0
    assert checks["split_rhat_below_1.01"] is True  # R-hat is blind to a mode no chain started in
    assert checks["no_unvisited_mode_found"] is False
    assert any("same point" in a for a in same.assumptions)
    starts = [{"mu": -6.0}, {"mu": 6.0}, {"mu": -6.0}, {"mu": 6.0}]
    spread = run("probability", "metropolis_hastings", chain_initial=starts, **base)
    s = np.asarray(spread.outputs["samples"]["mu"])
    checks = {c["name"]: c["passed"] for c in spread.validation.checks}
    assert spread.outputs["chain_starts"] == {"kind": "explicit", "points": starts}
    assert 0.1 < np.mean(s > 0) < 0.9  # both modes are sampled
    assert spread.outputs["parameters"]["mu"]["split_rhat"] > 1.05 and checks["split_rhat_below_1.01"] is False
    od = run("probability", "metropolis_hastings", initial_spread=6.0, **base)
    assert od.outputs["chain_starts"]["kind"] == "overdispersed"
    assert len({round(c["mu"], 6) for c in od.outputs["chain_starts"]["points"]}) == 4
    bad = run("probability", "metropolis_hastings", expect_success=False, chain_initial=starts[:3], **base)
    assert "one starting point per chain" in bad.errors[0]
