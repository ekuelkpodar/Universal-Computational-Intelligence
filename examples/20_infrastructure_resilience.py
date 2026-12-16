# %% [markdown]
# # 20 · Critical-infrastructure resilience (defensive, synthetic, simulation-only)
# Runs the bundled domain workflow: asset criticality plus a load-redistribution cascade under a tolerance sweep.

# %%
from _client import client
from ucip.domains.registry import DomainRegistry

u = client()
dom = DomainRegistry().get("critical_infrastructure")
print(dom.disclaimers)
wf = dom.workflows[0].workflow
saved = u.save_workflow(wf)
run = u.run_workflow(saved["id"])
print(run["status"])
cas = run["nodes"]["cascade"]["result"]["outputs"]
print({k: v for k, v in cas.items() if not isinstance(v, (list, dict))})
print("tolerance sweep:", cas["sweep"])
