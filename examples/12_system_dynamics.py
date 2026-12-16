# %% [markdown]
# # 12 · System dynamics: Bass diffusion and logistic growth templates

# %%
from _client import client

u = client()
bass = u.run("system_dynamics", "template", template="bass")
print(sorted(bass.outputs)[:12])
log = u.run("system_dynamics", "template", template="logistic")
print({k: v for k, v in log.outputs.items() if "error" in k})
