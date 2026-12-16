# %% [markdown]
# # 01 · Quick start
# Discover engines, run an algorithm, inspect validation and provenance, and reproduce the result.

# %%
import json

from _client import client

u = client()
engines = u.engines()
print(f"{len(engines)} engines registered")
print(sorted(e["id"] for e in engines)[:10], "...")

# %% [markdown]
# Integrate exp(-x²) over [-3, 3]. The exact value is √π·erf(3).

# %%
import math

res = u.run("numerical", "quad", expression="exp(-x^2)", lower=-3, upper=3)
print(res)
exact = math.sqrt(math.pi) * math.erf(3)
print("value", res.outputs["value"], "error vs exact", abs(res.outputs["value"] - exact))
assert abs(res.outputs["value"] - exact) < 1e-10

# %% [markdown]
# Every result carries validation checks and a W3C-PROV-compatible provenance record.

# %%
print(json.dumps(res.job["result"]["validation"], indent=1)[:600])
print(json.dumps(res.job["result"]["provenance"], indent=1)[:600])

# %% [markdown]
# Reproduce: re-execute without cache and compare output hashes.

# %%
rep = u.reproduce(res.job["id"])
print(rep)
assert rep["identical_outputs"]
