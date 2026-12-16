# %% [markdown]
# # 02 · Differential equations and convergence
# A harmonic oscillator against its analytic solution, the 1-D heat equation, and a convergence study.

# %%
import numpy as np

from _client import client

u = client()
w = 2.0
r = u.run("numerical", "ode_solve", equations={"x": "v", "v": "-w^2*x"}, initial_conditions={"x": 1.0, "v": 0.0},
          t_span=[0, 10], parameters={"parameters": {"w": w}, "method": "DOP853", "rtol": 1e-10, "atol": 1e-12})
t, x = np.array(r.outputs["t"]), np.array(r.outputs["y"]["x"])
err = np.max(np.abs(x - np.cos(w * t)))
print("max |x - cos(wt)| =", err)
assert err < 1e-7

# %%
h = u.run("numerical", "heat_equation_1d", diffusivity=0.1, length=1.0, t_final=0.5,
          initial="sin(pi*x)", analytic="exp(-pi^2*0.1*t)*sin(pi*x)")
print({k: v for k, v in h.outputs.items() if k in ("max_abs_error_vs_analytic", "scheme", "dt", "nt")})
assert h.ok

# %%
# RK4 on y' = -y: the observed order of the global error should be about 4.
c = u.run("numerical", "convergence_study", equations={"y": "-y"}, initial_conditions={"y": 1.0}, t_span=[0, 2],
          scheme="rk4")
print("observed order:", c.outputs["observed_order"], "theoretical:", c.outputs["theoretical_order"])
assert abs(c.outputs["observed_order"] - 4) < 0.3
