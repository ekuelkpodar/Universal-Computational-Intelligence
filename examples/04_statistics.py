# %% [markdown]
# # 04 · Statistics: tests, effect sizes, multiple testing, regression with diagnostics

# %%
import numpy as np

from _client import client

u = client()
rng = np.random.default_rng(0)
a, b = rng.normal(10, 2, 60), rng.normal(11, 2, 60)
t = u.run("statistical", "hypothesis_test", test="welch", x=a.tolist(), y=b.tolist())
print({k: t.outputs[k] for k in t.outputs if k in ("statistic", "p_value", "effect_size", "assumption_checks")})

# %%
p = rng.uniform(size=20).tolist() + [1e-4, 5e-4, 2e-3]
m = u.run("statistical", "multiple_testing", p_values=p, method="bh")
print("rejected:", m.outputs["n_rejected"])

# %%
x1, x2 = rng.normal(size=200), rng.normal(size=200)
y = 1.5 + 2.0 * x1 - 0.7 * x2 + rng.normal(0, 0.5, 200)
reg = u.run("statistical", "regression", X={"x1": x1.tolist(), "x2": x2.tolist()}, y=y.tolist())
for k, v in reg.outputs["coefficients"].items():
    print(k, round(v["estimate"], 3), [round(c, 3) for c in v["ci"]])
assert reg.outputs["coefficients"]["x1"]["ci"][0] < 2.0 < reg.outputs["coefficients"]["x1"]["ci"][1]
