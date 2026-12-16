# Engine 04 — Probability Engine (`probability`)

## Problem solved
Probability calculations and Bayesian computation: evaluate and sample distributions, update
conjugate priors in closed form, sample arbitrary posteriors written as safe expressions with MCMC and
convergence diagnostics, estimate integrals by Monte Carlo, check models with posterior predictive
p-values and do exact inference in small discrete Bayesian networks.

## Scientific & mathematical foundations
- **Distributions**: scipy.stats frozen distributions (whitelisted names) with pdf/pmf, cdf, sf, ppf,
  moments, entropy, central intervals and seeded sampling.
- **Conjugate models**: Beta–Bernoulli/Binomial `Beta(α+s, β+n−s)`; Normal mean with known σ
  (precision-weighted update); Gamma–Poisson `Gamma(a+Σx, b+n)`. Equal-tailed and HPD credible
  intervals; posterior predictive (Bernoulli, Normal, Negative Binomial).
- **MCMC**: target `log p(θ|y) = Σᵢ ℓ(θ; yᵢ) + log π(θ)` with support bounds. emcee's affine-invariant
  ensemble sampler, and a NumPy random-walk Metropolis with multiple chains, covariance adaptation
  during burn-in (target acceptance 0.234). Diagnostics: split-R̂ (Gelman et al.), multi-chain ESS
  (Geyer initial positive sequence), emcee integrated autocorrelation time τ, acceptance fraction.
- **Monte Carlo integration**: plain MC with CLT standard error, or randomized QMC (16 scrambled Sobol
  replicates) with replicate-based SE. **Importance sampling** of `∫f(x)dx` with Gaussian or Student-t
  proposals, SE and Kish ESS of the weights.
- **Posterior predictive check**: replicate data from the posterior predictive and compare a test
  statistic (Bayesian p-value).
- **Bayesian networks**: joint `P(x) = Π P(xᵢ | pa(xᵢ))`, exact marginals `P(Q | e)` by enumeration in
  log space.

## Algorithms
| id | backend | status |
|---|---|---|
| `distribution` | scipy.stats | implemented |
| `conjugate_inference` | closed form | implemented |
| `posterior_predictive_check` | numpy simulation | implemented |
| `mcmc_emcee` | emcee | implemented (requires emcee) |
| `metropolis_hastings` | numpy | implemented |
| `monte_carlo_integration` | numpy / scipy.stats.qmc | implemented |
| `importance_sampling` | numpy | implemented |
| `bayesian_network` | numpy enumeration | implemented |

## Package integrations
scipy.stats, emcee (optional extra `probability`). PyMC, NumPyro, ArviZ and pgmpy are planned adapters.

## Inputs
MCMC: `parameters` (names), `log_likelihood` (per-observation expression using parameter and data
names, summed over rows), `data` (columns), `log_prior` (expression, default flat), `bounds`,
`initial`, `n_steps`, `burn_in`. Bayesian networks: `nodes` with `states`, `parents` and `cpt` rows in
`itertools.product` order of the parents' states.

## Output interpretation
MCMC `parameters.<name>` gives posterior mean, sd, median, credible interval, `ess`, `split_rhat`
(and `autocorr_time` for emcee). Validation checks warn when R̂ ≥ 1.01, ESS ≤ 400 or the chain is
shorter than 50τ. Credible intervals are `kind="credible_interval"`; predictive intervals are
`prediction_interval`.

## Assumptions
Proper posteriors; MCMC chains reach stationarity after burn-in; conjugate likelihood families are
correct; importance weights have finite variance; BN CPTs fully specified on a DAG.

## Computational complexity
MCMC O(steps × walkers/chains × n_obs); MC/IS O(N d); BN enumeration O(Π state counts) (≤ 2·10⁶).

## Known limitations
No gradient-based samplers (HMC/NUTS), no variational inference, BN inference limited to small
networks, log-densities restricted to the safe expression language.

## Example use cases
- Posterior for a conversion rate with a Beta prior and a 95% HPD interval.
- Posterior of a decay rate given measurements via MCMC with diagnostics.
- Probability of a disease given a positive test in a small diagnostic network.

```json
{"engine_id": "probability", "algorithm_id": "mcmc_emcee", "seed": 1,
 "inputs": {"parameters": ["mu"], "log_likelihood": "-0.5*(y - mu)^2", "data": {"y": [1.9, 2.3, 2.1, 1.7]},
            "log_prior": "-0.5*mu^2/100", "initial": {"mu": 0.5}},
 "parameters": {"n_steps": 3000, "burn_in": 1000, "n_walkers": 32}}
```

## Validation benchmark
Beta(2,2) + 7/10 successes → Beta(9,5) exactly; for a normal mean with σ = 1 and prior N(0,10²), both
emcee and Metropolis–Hastings reproduce the analytic posterior mean (±0.03) and sd (±10–15%) with
split-R̂ < 1.05; MC/QMC integrals of `x² + y²` on the unit square equal 2/3; IS recovers √(2π); the
sprinkler network gives P(rain | wet) = 0.3577 (`tests/engines/test_probability.py`).

**External:** both samplers are scored against the six NIST StRD MCMC datasets (normal model, prior 1/σ,
9 to 14 constant leading digits), whose posterior means, SDs and 2.5/50/97.5% quantiles are certified. With
default proposals every certified value is recovered within about 0.1 posterior SD (`docs/EXTERNAL_VALIDATION.md`).
The comparison found that ESS and split-R̂ were wrong for draws with many constant leading digits (summation
rounding in the chain means); the diagnostics now centre the draws first. emcee's starting ball is relative
(1e-3 × |initial|), so on such data centre the data or check the trace.

## Implementation status
Implemented: all algorithms above. Planned: PyMC (HMC/NUTS) and NumPyro adapters, variational inference,
BN structure learning, approximate inference for large networks.
