# %% [markdown]
# # 06 · Epidemics: mean-field ODE versus a stochastic epidemic on a contact network

# %%
from _client import client

u = client()
ode = u.run("propagation", "compartmental_ode", parameters={"model": "SIR", "beta": 0.3, "gamma": 0.1,
                                                            "population": 10000, "initial_infected": 10, "t_final": 160})
print({k: ode.outputs[k] for k in ode.outputs if k in ("R0", "peak_infected", "peak_time", "final_size")})

# %%
import networkx as nx

G = nx.watts_strogatz_graph(400, 6, 0.1, seed=1)
net = u.run("propagation", "network_epidemic", graph={"edges": [[int(a), int(b)] for a, b in G.edges()]},
            parameters={"model": "SIR", "beta": 0.08, "gamma": 0.1, "runs": 40, "t_final": 120}, seed=3)
print({k: net.outputs[k] for k in net.outputs if "attack" in k or "outbreak" in k})
