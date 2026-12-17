# %% [markdown]
# # 07 · Optimization: LP dispatch, network flow, multi-objective Pareto front

# %%
from _client import client

u = client()
lp = u.run("optimization", "linear_program",
           variables=[{"name": "coal", "lower": 100, "upper": 500}, {"name": "gas", "upper": 400}, {"name": "wind", "upper": 250}],
           objective="30*coal + 55*gas + 2*wind", constraints=["coal + gas + wind == 1000"])
print(lp.outputs["status"], lp.outputs["objective"], lp.outputs["solution"])
assert abs(lp.outputs["objective"] - (2 * 250 + 30 * 500 + 55 * 250)) < 1e-6

# %%
mo = u.run("optimization", "multiobjective",
           variables=[{"name": "x", "lower": 0, "upper": 2}],
           objectives=["x^2", "(x - 2)^2"], parameters={"generations": 60}, seed=1)
print("Pareto points:", len(mo.outputs.get("pareto_front", [])))
