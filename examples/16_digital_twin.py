# %% [markdown]
# # 16 · Digital twin: synthetic sensor stream, EKF state estimation, fault detection

# %%
from _client import client

u = client()
TWIN = {
    "name": "mass-spring-damper", "version": "1.0.0", "state_variables": ["x", "v"],
    "parameters": {"k": 4.0, "c": 0.4, "m": 1.0}, "inputs": {"u": "sin(0.5*t)"},
    "equations": {"x": "v", "v": "(-k*x - c*v + u)/m"}, "initial_state": {"x": 1.0, "v": 0.0},
    "sensors": [{"name": "pos", "expression": "x", "noise_std": 0.1}], "process_noise_std": {"v": 0.05},
    "health": [{"name": "amplitude", "expression": "abs(x)", "max": 2.0, "severity": "critical"}],
}
s = u.run("digital_twin", "generate_sensor_stream", twin=TWIN, t_final=20, sample_dt=0.05,
          parameters={"faults": [{"type": "sensor_bias", "target": "pos", "magnitude": 0.8, "t_start": 15}]}, seed=0).outputs
n = sum(1 for t in s["t"] if t < 15)
est = u.run("digital_twin", "assimilate", twin=TWIN, t=s["t"][:n], measurements={"pos": s["measurements"]["pos"][:n]},
            parameters={"truth": {k: v[:n] for k, v in s["true_states"].items()}}).outputs
print("state RMSE", est["state_rmse"], "sensor RMSE", est["sensor_rmse_vs_truth"])
assert est["state_rmse"]["x"] < est["sensor_rmse_vs_truth"]["pos"]
