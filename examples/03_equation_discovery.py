# %% [markdown]
# # 03 · Governing-equation discovery
# Run the 10-stage discovery pipeline on a (synthetic) predator–prey dataset. Candidate models are compared
# against baselines on held-out data. Hypotheses are registered with evidence, and none is ever marked proven.

# %%
from pathlib import Path

import pandas as pd

from _client import client

u = client()
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
df = pd.read_csv(here.parent / "domains" / "biology" / "datasets" / "predator_prey.csv")
ds = u.upload(df, name="predator_prey")
inv = u.investigate("What governs the predator-prey dynamics?", dataset_id=ds["id"])
print(inv["status"])

# %%
for row in inv["stages"]["comparison"]["summary"]["ranking"]:
    print(row)

# %%
best = [c for c in inv["candidates"] if c.get("status") == "provisionally_supported"]
for c in best:
    print(c["name"], c["equations"])
assert best, "expected the Lotka-Volterra structure to be provisionally supported"

# %%
print(inv["report_markdown"][:3000])
