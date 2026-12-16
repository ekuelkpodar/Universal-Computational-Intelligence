# %% [markdown]
# # 11 · Agent-based modeling: Schelling segregation
# Mild individual preferences (threshold 0.4) produce strong aggregate segregation, a classic emergent pattern.

# %%
from _client import client

u = client()
r = u.run("agent_based", "schelling", parameters={"size": 30, "density": 0.9, "threshold": 0.4, "steps": 40}, seed=7)
print({k: v for k, v in r.outputs.items() if not isinstance(v, (list, dict))})
