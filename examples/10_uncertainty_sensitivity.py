# %% [markdown]
# # 10 · Uncertainty propagation and global sensitivity analysis
# The Ishigami function has analytic Sobol indices: S1 ≈ (0.314, 0.442, 0), ST3 ≈ 0.244.

# %%
from _client import client

u = client()
mc = u.run("uncertainty", "monte_carlo_propagation", expression="2*pi*sqrt(L/g)",
           inputs={"L": {"type": "normal", "mean": 1.0, "std": 0.01}, "g": {"type": "normal", "mean": 9.81, "std": 0.02}},
           parameters={"n_samples": 50000}, seed=1)
print({k: mc.outputs[k] for k in mc.outputs if k in ("mean", "std", "interval")})

# %%
ishigami = "sin(x1) + 7*sin(x2)^2 + 0.1*x3^4*sin(x1)"
# The algorithm's own input is named `parameters`, so it goes inside the request-level `parameters` dict.
bounds = {name: [-3.14159265, 3.14159265] for name in ("x1", "x2", "x3")}
s = u.run("sensitivity_analysis", "sobol", expression=ishigami, n_base=2048, parameters={"parameters": bounds}, seed=0)
print({k: s.outputs[k] for k in ("S1", "ST") if k in s.outputs})
S1 = s.outputs["S1"]
assert abs(S1["x1"] - 0.314) < 0.05 and abs(S1["x2"] - 0.442) < 0.05
