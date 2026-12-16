# %% [markdown]
# # 18 · Pattern-oriented modeling with approximate Bayesian computation
# Several observed patterns jointly constrain the parameters of a logistic growth model.

# %%
from _client import client

u = client()
r = u.run("autonomous_research", "pattern_oriented_modeling",
          equations={"N": "r*N*(1 - N/K)"}, initial_conditions={"N": 5.0}, t_span=[0, 15],
          priors={"r": {"low": 0.1, "high": 2.0}, "K": {"low": 50, "high": 150}},
          patterns=[{"name": "plateau", "variable": "N", "statistic": "final", "observed": 99.9, "tolerance": 3},
                    {"name": "half-way", "variable": "N", "statistic": "value_at", "at_time": 3.68, "observed": 50, "tolerance": 5},
                    {"name": "mean", "variable": "N", "statistic": "mean", "observed": 75.4, "tolerance": 3}],
          parameters={"n_samples": 1500, "accept_quantile": 0.03}, seed=1)
o = r.outputs
print("per-pattern acceptance:", o["per_pattern_acceptance"])
print("ABC posterior:", o["abc_posterior"])
assert o["abc_posterior"]["K"]["q025"] <= 100 <= o["abc_posterior"]["K"]["q975"]
