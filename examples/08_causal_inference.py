# %% [markdown]
# # 08 · Causal inference: identification is separate from estimation
# A synthetic confounded dataset (Z → T, Z → Y, T → Y, true effect 2.0).

# %%
import numpy as np

from _client import client

u = client()
ident = u.run("causal", "identify_effect", edges=[["Z", "T"], ["Z", "Y"], ["T", "Y"]], treatment=["T"], outcome=["Y"])
print("backdoor identifiable:", ident.outputs["backdoor_identifiable"], "adjust for:", ident.outputs["minimal_adjustment_sets"])
assert ident.outputs["minimal_adjustment_sets"] == [["Z"]]

# %%
rng = np.random.default_rng(0)
n = 2000
z = rng.normal(size=n)
t = (rng.uniform(size=n) < 1 / (1 + np.exp(-1.5 * z))).astype(int)
y = 2.0 * t + 1.5 * z + rng.normal(size=n)
data = {"Z": z.tolist(), "T": t.tolist(), "Y": y.tolist()}
naive = y[t == 1].mean() - y[t == 0].mean()
est = u.run("causal", "estimate_ate", data=data, treatment="T", outcome="Y", parameters={"covariates": ["Z"], "n_bootstrap": 100})
print("naive difference:", round(naive, 3))
print(est.outputs.get("estimates") or est.outputs)
assert all(abs(v - 2.0) < 0.25 for v in est.outputs["estimates"].values())

# %%
ref = u.run("causal", "refute_estimate", data=data, treatment="T", outcome="Y", parameters={"covariates": ["Z"]})
print("all refutation tests passed:", ref.outputs["all_passed"])
for t in ref.outputs["tests"]:
    print(" ", t)
