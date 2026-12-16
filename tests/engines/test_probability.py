import numpy as np
from scipy import stats

# Normal mean, known sigma = 1, prior N(0, 10^2) -> analytic posterior
_rng = np.random.default_rng(42)
Y = _rng.normal(2.0, 1.0, 50)
PREC = 1 / 100 + 50
POST_MEAN = Y.sum() / PREC
POST_SD = np.sqrt(1 / PREC)
MODEL = dict(parameters=["mu"], log_likelihood="-0.5*(y - mu)^2", data={"y": Y.tolist()},
             log_prior="-0.5*mu^2/100", initial={"mu": 0.5})


def test_beta_binomial_exact(run):
    r = run("probability", "conjugate_inference", model="beta_binomial", data=[1] * 7 + [0] * 3, prior={"alpha": 2, "beta": 2})
    o = r.outputs
    assert o["posterior"] == {"alpha": 9.0, "beta": 5.0}
    assert abs(o["posterior_mean"] - 9 / 14) < 1e-12
    lo, hi = stats.beta(9, 5).interval(0.95)
    assert np.allclose(o["credible_interval"], [lo, hi])
    assert o["hpd_interval"][1] - o["hpd_interval"][0] <= hi - lo + 1e-9
    assert r.uncertainty[0].kind == "credible_interval"


def test_normal_conjugate_and_mcmc_agree_with_analytic(run):
    c = run("probability", "conjugate_inference", model="normal_known_variance", data=Y.tolist(),
            prior={"mu0": 0, "tau0": 10, "sigma": 1}).outputs
    assert abs(c["posterior_mean"] - POST_MEAN) < 1e-12 and abs(c["posterior_sd"] - POST_SD) < 1e-12
    e = run("probability", "mcmc_emcee", n_steps=2000, burn_in=500, n_walkers=16, **MODEL)
    pe = e.outputs["parameters"]["mu"]
    assert abs(pe["mean"] - POST_MEAN) < 0.03 and abs(pe["std"] - POST_SD) / POST_SD < 0.1
    assert pe["split_rhat"] < 1.05 and 0.2 < e.outputs["acceptance_fraction"] < 0.9
    m = run("probability", "metropolis_hastings", n_steps=4000, burn_in=1000, **MODEL)
    pm = m.outputs["parameters"]["mu"]
    assert abs(pm["mean"] - POST_MEAN) < 0.03 and abs(pm["std"] - POST_SD) / POST_SD < 0.15
    assert pm["split_rhat"] < 1.05 and pm["ess"] > 300


def test_mcmc_two_parameters_with_bounds(run):
    r = run("probability", "metropolis_hastings", parameters=["mu", "sigma"],
            log_likelihood="-log(sigma) - 0.5*((y - mu)/sigma)^2", data={"y": Y.tolist()},
            bounds={"sigma": [1e-6, 100]}, initial={"mu": 1.0, "sigma": 2.0}, n_steps=4000, burn_in=1500)
    o = r.outputs["parameters"]
    assert abs(o["mu"]["mean"] - Y.mean()) < 0.1 and abs(o["sigma"]["mean"] - Y.std()) < 0.2


def test_distribution_and_ppc(run):
    o = run("probability", "distribution", distribution="gamma", params={"a": 2, "scale": 3}).outputs
    assert abs(o["mean"] - 6) < 1e-12 and abs(o["variance"] - 18) < 1e-12
    q = run("probability", "distribution", distribution="norm", operation="ppf", x=[0.975]).outputs
    assert abs(q["values"][0] - 1.959963984540054) < 1e-12
    s1 = run("probability", "distribution", distribution="poisson", params={"mu": 3}, operation="sample", n_samples=50, seed=7).outputs
    s2 = run("probability", "distribution", distribution="poisson", params={"mu": 3}, operation="sample", n_samples=50, seed=7).outputs
    assert s1["samples"] == s2["samples"]
    ppc = run("probability", "posterior_predictive_check", model="gamma_poisson", data=[0] * 30 + [10] * 10,
              prior={"shape": 1, "rate": 0.01}, statistic="n_zeros").outputs
    assert ppc["posterior_predictive_p_value"] < 0.01  # zero-inflated data badly fit by Poisson


def test_monte_carlo_and_importance_sampling(run):
    mc = run("probability", "monte_carlo_integration", expression="x^2 + y^2", bounds={"x": [0, 1], "y": [0, 1]},
             n_samples=200_000).outputs
    assert abs(mc["estimate"] - 2 / 3) < 4 * mc["standard_error"] + 1e-4
    q = run("probability", "monte_carlo_integration", expression="x^2 + y^2", bounds={"x": [0, 1], "y": [0, 1]},
            n_samples=65536, method="sobol_qmc").outputs
    assert abs(q["estimate"] - 2 / 3) < 1e-3
    is_ = run("probability", "importance_sampling", expression="exp(-x^2/2)", variables=["x"], proposal_mean=[0],
              proposal_std=[1.5], n_samples=100_000).outputs
    assert abs(is_["estimate"] - np.sqrt(2 * np.pi)) < 4 * is_["standard_error"] + 1e-3


def test_bayesian_network_sprinkler(run):
    nodes = {
        "rain": {"states": ["no", "yes"], "cpt": [[0.8, 0.2]]},
        "sprinkler": {"states": ["off", "on"], "parents": ["rain"], "cpt": [[0.6, 0.4], [0.99, 0.01]]},
        "wet": {"states": ["dry", "wet"], "parents": ["sprinkler", "rain"],
                "cpt": [[1.0, 0.0], [0.2, 0.8], [0.1, 0.9], [0.01, 0.99]]},
    }
    o = run("probability", "bayesian_network", nodes=nodes, query=["rain"], evidence={"wet": "wet"}).outputs
    # classic textbook value P(rain | wet) = 0.3577
    assert abs(o["marginals"]["rain"]["yes"] - 0.35768767563227616) < 1e-6
    bad = run("probability", "bayesian_network", expect_success=False, nodes={"a": {"states": ["x", "y"], "cpt": [[0.5, 0.6]]}},
              query=["a"])
    assert bad.status.value == "failed"


def test_invalid_distribution_and_unsafe_density(run):
    assert run("probability", "distribution", expect_success=False, distribution="os.system").status.value == "failed"
    bad = run("probability", "metropolis_hastings", expect_success=False, parameters=["mu"],
              log_likelihood="__import__('os')", initial={"mu": 0})
    assert bad.status.value == "failed"
