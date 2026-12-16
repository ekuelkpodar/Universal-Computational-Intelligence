# %% [markdown]
# # 05 · Network science: structure, centrality, communities
# Uses the synthetic planted-partition network from the social-systems domain.

# %%
from pathlib import Path

import pandas as pd

from _client import client

u = client()
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
edges = pd.read_csv(here.parent / "domains" / "social_systems" / "datasets" / "synthetic_social_edges.csv").values.tolist()
g = {"edges": edges}
print(u.run("graph", "graph_stats", graph=g).outputs)

# %%
c = u.run("graph", "centrality", graph=g, parameters={"measures": ["degree", "betweenness", "pagerank"], "top_k": 5})
print(c.outputs.get("top") or list(c.outputs)[:5])

# %%
com = u.run("graph", "community_detection", graph=g, parameters={"method": "louvain"})
print("communities:", com.outputs.get("n_communities"), "modularity:", com.outputs.get("modularity"))
assert com.outputs["n_communities"] >= 3
