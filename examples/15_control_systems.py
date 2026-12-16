# %% [markdown]
# # 15 · Control systems (simulation only)
# PID on a second-order plant, and LQR for a double integrator. Nothing here connects to real equipment.

# %%
from _client import client

u = client()
pid = u.run("control_systems", "pid_simulation", plant={"num": [1.0], "den": [1.0, 3.0, 2.0]},
            parameters={"kp": 8.0, "ki": 4.0, "kd": 0.5, "t_final": 10})
print({k: v for k, v in pid.outputs.items() if not isinstance(v, (list, dict))})

# %%
lqr = u.run("control_systems", "lqr", A=[[0, 1], [0, 0]], B=[[0], [1]], Q=[[1, 0], [0, 1]], R=[[1]])
print("gain K =", lqr.outputs.get("K"), "closed-loop poles:", lqr.outputs.get("closed_loop_poles"))
