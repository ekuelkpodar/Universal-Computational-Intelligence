# %% [markdown]
# # 19 · Bounded autonomous research with approval checkpoints
# The orchestrator pauses for plan approval, runs investigations as engine jobs, challenges its own conclusions
# (skeptic role), re-executes key jobs, and writes a report from recorded outputs only.

# %%
from pathlib import Path

import pandas as pd

from _client import client

u = client()
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ds = u.upload(pd.read_csv(here.parent / "domains" / "biology" / "datasets" / "predator_prey.csv"), name="pp")
proj = u.research("What mechanism drives the predator-prey oscillations?", dataset_ids=[ds["id"]], domain="biology",
                  approval_checkpoints=["plan"], budget={"max_jobs": 200, "max_seconds": 900})
print(proj["status"], proj["pending_approval"])

# %% [markdown]
# A human reviews the plan, then approves it. (Here this is done programmatically. In the workbench it is a button.)

# %%
if hasattr(u._b, "p"):  # local backend
    u._b.p.research.approve(proj["id"], {"plan": True}, actor="example-user")
    proj = u._b.p.research.run(proj["id"])
print(proj["status"])
print(proj.get("report_markdown", "")[:2500])
