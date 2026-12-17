# %% [markdown]
# # 17 · Workflows: a DAG with node references, a parameter sweep, a condition, and exact replay

# %%
from _client import client
from ucip.sdk import WorkflowBuilder

u = client()
wf = (WorkflowBuilder("SIR sweep")
      .node("sir", "propagation", "compartmental_ode", parameters={"model": "SIR", "gamma": 0.1, "population": 1000,
                                                                     "initial_infected": 5, "t_final": 200},
            sweep={"beta": [0.15, 0.2, 0.3, 0.4]})
      .node("integral", "numerical", "quad", expression="x^2", lower=0, upper=1))
saved = u.save_workflow(wf)
print(saved["validation"])
run = u.run_workflow(saved["id"])
print(run["status"])
assert run["status"] == "succeeded"
for r in run["nodes"]["sir"]["result"]["outputs"]["runs"]:
    print(r["parameters"], "peak:", round(r["outputs"]["peak_infected"], 1))
