# %% [markdown]
# # 14 · Formal verification: SMT, bounded model checking, k-induction
# A 4-bit signed counter wraps around after 8 steps; BMC finds the counterexample, and k-induction proves a correct invariant.

# %%
from _client import client

u = client()
sat = u.run("formal_verification", "smt_solve", variables={"x": "int", "y": "int"}, constraints=["x + y == 10", "x - y == 2"])
print(sat.outputs.get("status"), sat.outputs.get("model"))

# %%
bmc = u.run("formal_verification", "bmc", variables={"x": "int"}, init="x = 0", trans="x' = ite(x = 7, -8, x + 1)",
            property="x >= 0", bound=20)
print(bmc.outputs["verdict"], "at depth", bmc.outputs["violation_depth"])
assert bmc.outputs["verdict"] == "refuted"

# %%
ki = u.run("formal_verification", "k_induction", variables={"x": "int"}, init="x = 0", trans="x' = ite(x = 7, 0, x + 1)",
           property="x >= 0 and x <= 7", max_k=5)
print(ki.outputs["verdict"], ki.outputs["evidence_type"])
assert ki.outputs["verdict"] == "proved"
