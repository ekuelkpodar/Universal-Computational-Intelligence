# %% [markdown]
# # 09 · Forecasting with honest evaluation
# Baselines first, then rolling-origin evaluation and conformal prediction intervals on synthetic hourly load.

# %%
from pathlib import Path

import pandas as pd

from _client import client

u = client()
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
y = pd.read_csv(here.parent / "domains" / "energy" / "datasets" / "synthetic_hourly_load.csv")["load_mw"].tolist()[-24 * 14:]
b = u.run("forecasting", "baselines", y=y, parameters={"horizon": 24, "season_length": 24})
print(sorted(b.outputs))

# %%
ev = u.run("forecasting", "rolling_origin_evaluation", y=y,
           parameters={"models": ["seasonal_naive", "ets"], "horizon": 24, "season_length": 24, "n_origins": 4, "step": 24})
print("ranking by MASE:", ev.outputs["ranking_by_MASE"], "| beats best baseline:", ev.outputs["beats_best_baseline"])

# %%
cf = u.run("forecasting", "conformal_forecast", y=y, parameters={"horizon": 24, "season_length": 24, "model": "seasonal_naive"})
print({k: cf.outputs[k] for k in ("model", "level", "interval_method", "n_calibration", "conformal_halfwidth")})
