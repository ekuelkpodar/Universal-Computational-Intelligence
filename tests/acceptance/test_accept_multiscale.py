"""Acceptance tests for multiscale methods: conservation audits across coupled scales, repeated at finer
synchronization (macro) steps and finer grids."""

import numpy as np
import pytest

E = "multiscale"


def _logistic(t, r, K, n0):
    return K / (1 + (K / n0 - 1) * np.exp(-r * t))


def _heun_exact_drift(dt, t_final, r, K, n0):
    """The HMM macro integrator (Heun) driven by the exact macro drift r n (1 - n/K): the noise-free reference."""
    f = lambda n: r * n * (1 - n / K)  # noqa: E731
    n, out = float(n0), [float(n0)]
    for _ in range(int(np.ceil(t_final / dt))):
        p = n + dt * f(n)
        n = n + 0.5 * dt * (f(n) + f(p))
        out.append(n)
    return np.array(out)


@pytest.mark.acceptance(engine=E, kind="metamorphic",
                        reference="HMM repeated at macro_dt 1.0 / 0.5 / 0.25: tracks a Heun integration with the exact "
                                  "logistic drift within the estimator noise, error vs the closed-form logistic decreases "
                                  "under refinement; macro ODE vs closed form")
def test_hmm_refinement_of_synchronization_step(run):
    r_, K, n0, T = 1.0, 5000, 500, 10.0
    reps, burst = 1000, 0.05
    errs = {}
    for dt in (1.0, 0.5, 0.25):
        o = run(E, "heterogeneous_multiscale", seed=3, r=r_, K=K, n0=n0, t_final=T, macro_dt=dt, micro_burst=burst,
                micro_replicates=reps, ensemble_size=20).outputs
        t = np.array(o["t"])
        exact = _logistic(t, r_, K, n0)
        assert np.abs(np.array(o["ode"]) - exact).max() / K < 1e-8  # macro model solved to ODE tolerance
        heun = _heun_exact_drift(dt, T, r_, K, n0)
        hmm = np.array(o["hmm"])
        # Drift-estimator noise: Var[n(b) - n] ~ (birth + death rate) b <= 2 r K b per replicate, so the drift estimate
        # has sd <= sqrt(2 r K / (R b)) = 14.1; accumulated over T/dt Heun steps the trajectory noise is
        # <= 14.1 sqrt(T dt) / sqrt(2) (two estimates per step), i.e. 0.0063 K at dt = 1. Tolerance: 3 x this bound,
        # plus the bias of the finite micro burst b: E[n(b)] - n = b f + (b^2/2) f' f + ..., a drift bias
        # <= b r^2 K / 8 = 0.006 K per unit time, accumulated over the ~4 time units of the transient (< 0.025 K).
        noise = 3 * np.sqrt(2 * r_ * K / (reps * burst)) * np.sqrt(T * dt / 2) / K
        assert np.abs(hmm - heun).max() / K < noise + 0.025, dt
        errs[dt] = np.abs(hmm - exact).max() / K
        assert errs[dt] == pytest.approx(o["max_error_hmm_vs_ode_over_K"], rel=1e-6)
    # Heun is second order: its deterministic error (0.035 K at dt = 1) shrinks ~4x per halving (3.8x from dt = 1,
    # outside the asymptotic range), so refining the synchronization step must reduce the HMM error as well
    heun_err = {}
    for dt in errs:
        h = _heun_exact_drift(dt, T, r_, K, n0)
        heun_err[dt] = np.abs(h - _logistic(np.arange(h.size) * dt, r_, K, n0)).max() / K
    assert heun_err[1.0] > 3 * heun_err[0.5] > 9 * heun_err[0.25] > 0
    assert errs[0.25] < errs[0.5] < errs[1.0] and errs[0.25] < errs[1.0] / 4


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="three-level hierarchy audited against independent numpy group sums and mass-weighted "
                                  "means; two-step aggregation equals one-step aggregation through the composed mapping")
def test_conservation_across_hierarchical_scales(run):
    rng = np.random.default_rng(8)
    n = 300
    mass = rng.uniform(0.1, 5.0, n)
    temp = rng.uniform(250, 350, n)
    ents = [{"id": f"c{i}", "mass": float(mass[i]), "T": float(temp[i])} for i in range(n)]
    meso_of = rng.integers(0, 12, n)
    micro_to_meso = {f"c{i}": f"m{meso_of[i]}" for i in range(n)}
    meso_to_macro = {f"m{j}": f"M{j % 3}" for j in range(12)}
    rules = [{"quantity": "mass", "unit": "kg", "kind": "extensive"},
             {"quantity": "T", "unit": "K", "kind": "intensive", "weight": "mass"}]
    assumptions = ["disjoint cells", "uniform specific heat"]
    two = run(E, "hierarchical_aggregation", entities=ents, levels=[micro_to_meso, meso_to_macro], rules=rules,
              assumptions=assumptions)
    composed = {k: meso_to_macro[v] for k, v in micro_to_meso.items()}
    one = run(E, "hierarchical_aggregation", entities=ents, levels=[composed], rules=rules, assumptions=assumptions,
              level_names=["micro", "macro"]).outputs
    assert two.validation.state.value == "passed"
    assert all(c["passed"] and c["relative_error"] < 1e-12 for c in two.outputs["conservation_checks"])
    macro_two = {u["id"]: u for u in two.outputs["levels"][-1]["units"]}
    macro_one = {u["id"]: u for u in one["levels"][-1]["units"]}
    macro_of = np.array([meso_of[i] % 3 for i in range(n)])
    for g in range(3):
        sel = macro_of == g
        ref_mass, ref_T = mass[sel].sum(), np.sum(mass[sel] * temp[sel]) / mass[sel].sum()
        for u in (macro_two[f"M{g}"], macro_one[f"M{g}"]):
            assert u["mass"] == pytest.approx(ref_mass, rel=1e-12)
            assert u["T"] == pytest.approx(ref_T, rel=1e-12)
    meso = {u["id"]: u for u in two.outputs["levels"][0]["units"]}
    for j in np.unique(meso_of):
        assert meso[f"m{j}"]["mass"] == pytest.approx(mass[meso_of == j].sum(), rel=1e-12)
    assert two.outputs["micro_totals"]["mass"] == pytest.approx(mass.sum(), rel=1e-14)


@pytest.mark.acceptance(engine=E, kind="metamorphic",
                        reference="grid refinement of particle-to-field coupling: NGP coarse grid equals 2x2 block sums of "
                                  "the fine grid; mass and (CIC, interior particles) centre of mass conserved at every "
                                  "resolution")
def test_particle_field_conservation_under_grid_refinement(run):
    rng = np.random.default_rng(9)
    X = rng.uniform(0.1, 0.9, (3000, 2))  # interior: CIC weights are never clipped at the boundary
    m = rng.uniform(0.5, 2.0, 3000)
    com = (m @ X) / m.sum()
    grids = {}
    for bins in (8, 16, 32):
        for method in ("ngp", "cic"):
            o = run(E, "coarse_grain_particles", positions=X.tolist(), masses=m.tolist(), bounds=[[0, 1], [0, 1]],
                    bins=[bins, bins], method=method).outputs
            cm = np.array(o["cell_mass"])
            assert cm.sum() == pytest.approx(m.sum(), rel=1e-13)
            assert np.array(o["density"]).sum() * o["cell_volume"] == pytest.approx(m.sum(), rel=1e-12)
            if method == "cic":  # linear (CIC) deposition preserves the first moment exactly
                assert np.allclose(o["center_of_mass_field"], com, atol=1e-12)
            else:
                grids[bins] = cm
                # NGP centre of mass is within half a cell of the particle centre of mass
                assert np.all(np.abs(np.array(o["center_of_mass_field"]) - com) <= 0.5 / bins)
    for coarse, fine in ((8, 16), (16, 32)):
        f = grids[fine]
        blocks = f.reshape(coarse, 2, coarse, 2).sum(axis=(1, 3))
        assert np.allclose(blocks, grids[coarse], rtol=0, atol=1e-12)


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="out-of-bounds particles excluded with a warning and the audit restricted to the "
                                  "retained mass; unmapped entities and invalid synchronization steps rejected")
def test_scale_coupling_edge_cases(run):
    X = [[0.5, 0.5], [0.2, 0.7], [1.5, 0.5], [-0.1, 0.2]]
    r = run(E, "coarse_grain_particles", positions=X, masses=[1.0, 2.0, 4.0, 8.0], bounds=[[0, 1], [0, 1]], bins=[4, 4])
    o = r.outputs
    assert o["particles_outside_bounds"] == 2 and o["total_mass_particles"] == pytest.approx(3.0)
    assert o["total_mass_field"] == pytest.approx(3.0) and any("outside the bounds" in w for w in r.warnings)
    assert {c["name"]: c["passed"] for c in r.validation.checks}["mass_conserved"] is True
    ents = [{"id": "a", "mass": 1.0}, {"id": "b", "mass": 2.0}]
    bad = run(E, "hierarchical_aggregation", expect_success=False, entities=ents, levels=[{"a": "A"}],
              rules=[{"quantity": "mass", "unit": "kg", "kind": "extensive"}], assumptions=["x"])
    assert "no parent for ['b']" in bad.errors[0]
    dup = run(E, "hierarchical_aggregation", expect_success=False, entities=[ents[0], ents[0]], levels=[{"a": "A"}],
              rules=[{"quantity": "mass", "unit": "kg", "kind": "extensive"}], assumptions=["x"])
    assert "duplicate entity ids" in dup.errors[0]
    h = run(E, "heterogeneous_multiscale", expect_success=False, macro_dt=0.01, micro_burst=0.05)
    assert "micro_burst <= macro_dt" in h.errors[0]
    h = run(E, "heterogeneous_multiscale", expect_success=False, micro_burst=0.05, tau=0.04)
    assert "tau <= micro_burst/2" in h.errors[0]


def _linear_loop(a, tol, max_iterations=10_000):
    """A.y = a * x + 1 fed back as x: the coupled fixed point is y* = 1 / (1 - a); Gauss-Seidel contracts by |a|."""
    return {"models": [{"name": "A", "inputs": {"x": "1"}, "outputs": {"y": {"unit": "1", "expression": "a*x + c"}},
                        "parameters": {"a": a, "c": 1.0}},
                       {"name": "B", "inputs": {"y": "1"}, "outputs": {"x": {"unit": "1", "expression": "y"}}}],
            "couplings": [{"source": "A.y", "target": "B.y"}, {"source": "B.x", "target": "A.x"}],
            "assumptions": ["instantaneous algebraic coupling"], "tol": tol, "max_iterations": max_iterations}


@pytest.mark.acceptance(engine="multiscale", kind="convergence",
                        reference="closed-form fixed point y* = 1/(1-a) of the loop y = a y + 1; Gauss-Seidel error "
                                  "after a step of size d is q/(1-q) d with q = |a|, so a step test alone leaves an "
                                  "error ~99 tol at a = 0.99; refining tol by 10^3 must shrink the actual error by ~10^3")
def test_model_coupling_fixed_point_under_tolerance_refinement(run):
    for a in (0.5, 0.9, 0.99, -0.9):
        errs = []
        for tol in (1e-4, 1e-7, 1e-10):
            o = run("multiscale", "model_coupling", **_linear_loop(a, tol)).outputs
            exact = 1 / (1 - a)
            err = abs(o["outputs"]["A.y"] - exact) / max(1.0, exact)
            fp = o["fixed_point"]
            assert o["converged"] and fp["contraction_estimate"] == pytest.approx(abs(a), rel=1e-3)
            assert err <= 1.01 * tol, (a, tol, err)  # the true error, not only the last step, is within tol
            assert err <= 1.01 * fp["error_bound"]
            errs.append(err)
        assert errs[0] / errs[1] > 300 and errs[1] / errs[2] > 300  # first-order in tol: ~10^3 per refinement
    r = run("multiscale", "model_coupling", **_linear_loop(1.5, 1e-8, max_iterations=60))
    assert r.outputs["converged"] is False and r.outputs["fixed_point"]["contraction_estimate"] == pytest.approx(1.5)
    assert r.outputs["fixed_point"]["error_bound"] is None
    assert any("not contracting" in w for w in r.warnings)
    assert {c["name"]: c["passed"] for c in r.validation.checks}["fixed_point_converged"] is False
