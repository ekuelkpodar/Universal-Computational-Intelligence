# %% [markdown]
# # 21 Flagship study: structural change as early warning (synthetic)
#
# Can structural change warn of simulated service loss earlier than traffic or degree thresholds at the same
# false-alarm budget? Everything is synthetic and offline. Thresholds are calibrated on held-out families, seeds
# and windows, then frozen before the test split is scored. A simple baseline is allowed to win.

# %%
import json
import tempfile
from pathlib import Path

from ucip.studies.structural_change import StudyConfig, run_study, verify

out = Path(tempfile.mkdtemp()) / "structural_change"
res = run_study(StudyConfig(), out_dir=out)
print(res["verdict"])
print(json.dumps(res["paired_vs_best_baseline"], indent=2))

# %% [markdown]
# Detector table on the test split (recall, precision, false alarms per day, median lead time in days).

# %%
for name, d in res["detectors"].items():
    print(f"{name:24s} recall={d['recall']} precision={d['precision']} fa/day={d['false_alarms_per_day']:.3f} "
          f"lead={d['median_lead_days']}")

# %% [markdown]
# The protocol is fixed before evaluation, splits are disjoint, controls show no loss, and a clean replay
# regenerates the same results digest.

# %%
assert all(res["split_check"].values())
assert res["events"]["test_controls_with_loss"] == 0
for d in res["detectors"].values():  # calibrated budget is met on the calibration split
    assert d["calibration_false_alarms_per_day"] <= res["config"]["false_alarm_budget_per_day"] + 1e-12
assert verify(out)["reproduced"]
print((out / "REPORT.md").read_text()[:1500])

# %% [markdown]
# The same study runs as a workflow node (`resilience.structural_change_study`), see
# `examples/workflows/structural_change_study.json`.
