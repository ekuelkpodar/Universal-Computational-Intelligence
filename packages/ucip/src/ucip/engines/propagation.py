"""Engine 07 — Propagation & Contagion Engine (public-health and systemic-risk framing).

Mean-field compartmental epidemics with analytic checks, stochastic network epidemics (discrete-time and
Gillespie), information cascades (independent cascade, linear threshold, complex contagion), rumour models,
Hawkes processes, load-redistribution and interdependent-network cascades, Eisenberg-Noe clearing and DebtRank,
behavioural adoption, diffusion over temporal and multilayer networks, and intervention scenario comparison.
"""

from __future__ import annotations

from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field
from scipy import integrate, optimize, sparse, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.core.systems import GraphInput, MultilayerNetwork, TemporalNetwork
from ucip.engines._common import as_array, downsample
from ucip.engines.graph import build_graph, graph_viz, is_weighted

S_, E_, I_, R_ = 0, 1, 2, 3
MAX_SIM_NODES = 20_000


# ============================================================================ shared simulators
def _adjacency(G: nx.Graph, nodes: list) -> sparse.csr_matrix:
    """A[i, j] = weight of the edge j -> i (so A @ x sums over in-neighbours)."""
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", dtype=float, format="csr")
    return sparse.csr_matrix(A.T)


def _initial_state(n: int, rng, initial: list[int] | None, n_initial: int, immune: np.ndarray | None,
                   start_state: int = I_) -> np.ndarray:
    st = np.zeros(n, dtype=np.int8)
    if immune is not None:
        st[immune] = R_
    if initial is not None:
        idx = np.asarray(initial, dtype=int)
    else:
        pool = np.flatnonzero(st == S_)
        if len(pool) == 0:
            return st
        idx = rng.choice(pool, size=min(n_initial, len(pool)), replace=False)
    idx = idx[st[idx] == S_]
    st[idx] = start_state
    return st


def simulate_discrete(A: sparse.csr_matrix, model: str, beta: float, gamma: float, sigma: float, dt: float, steps: int,
                      st: np.ndarray, rng, quarantine: dict | None = None, beta_schedule: tuple[float, float] | None = None):
    """Synchronous discrete-time stochastic SIR/SIS/SEIR; per-contact infection probability 1 - exp(-beta w dt)."""
    n = len(st)
    st = st.copy()
    counts = np.zeros((steps + 1, 4), dtype=np.int64)
    counts[0] = np.bincount(st, minlength=4)
    isolated = np.zeros(n, bool)
    p_rec = 1 - np.exp(-gamma * dt)
    p_inc = 1 - np.exp(-sigma * dt)
    cum_inf = int(np.sum(st == I_) + np.sum(st == E_))
    for k in range(1, steps + 1):
        t = k * dt
        b = beta
        if beta_schedule is not None and t >= beta_schedule[0]:
            b = beta * beta_schedule[1]
        if quarantine is not None and not quarantine.get("done") and t >= quarantine["time"]:
            cand = np.flatnonzero((st == I_) | (st == E_))
            m = int(round(quarantine["compliance"] * len(cand)))
            if m:
                isolated[rng.choice(cand, m, replace=False)] = True
            quarantine["done"] = True
            quarantine["isolated"] = int(isolated.sum())
        infectious = ((st == I_) & ~isolated).astype(float)
        pressure = A @ infectious
        u = rng.uniform(size=n)
        new_inf = (st == S_) & ~isolated & (u < 1 - np.exp(-b * dt * pressure))
        u2 = rng.uniform(size=n)
        rec = (st == I_) & (u2 < p_rec)
        inc = (st == E_) & (u2 < p_inc)
        st[rec] = S_ if model == "SIS" else R_
        st[inc] = I_
        st[new_inf] = E_ if model == "SEIR" else I_
        cum_inf += int(new_inf.sum())
        counts[k] = np.bincount(st, minlength=4)
        if model != "SIS" and counts[k, I_] + counts[k, E_] == 0:
            counts[k + 1:] = counts[k]
            break
        if model == "SIS" and counts[k, I_] == 0:
            counts[k + 1:] = counts[k]
            break
    return counts, st, cum_inf


class _Pool:
    def __init__(self) -> None:
        self.items: list[int] = []
        self.pos: dict[int, int] = {}

    def add(self, x: int) -> None:
        if x not in self.pos:
            self.pos[x] = len(self.items)
            self.items.append(x)

    def remove(self, x: int) -> None:
        i = self.pos.pop(x)
        last = self.items.pop()
        if i < len(self.items):
            self.items[i] = last
            self.pos[last] = i

    def __len__(self) -> int:
        return len(self.items)


def simulate_gillespie(nbrs: list[np.ndarray], model: str, beta: float, gamma: float, sigma: float, t_max: float,
                       st: np.ndarray, rng, max_events: int = 5_000_000):
    """Exact continuous-time SIR/SIS/SEIR on an unweighted network (thinning over infected-node degree)."""
    st = st.copy()
    deg = np.array([len(x) for x in nbrs])
    kmax = max(1, int(deg.max()) if len(deg) else 1)
    I, E = _Pool(), _Pool()  # noqa: E741
    for i in np.flatnonzero(st == I_):
        I.add(int(i))
    for i in np.flatnonzero(st == E_):
        E.add(int(i))
    sum_k = float(deg[st == I_].sum())
    t = 0.0
    times = [0.0]
    rec = [np.bincount(st, minlength=4).copy()]
    c = rec[0].copy()
    cum_inf = int(len(I) + len(E))
    for _ in range(max_events):
        rate_inf = beta * sum_k
        rate_rec = gamma * len(I)
        rate_inc = sigma * len(E)
        total = rate_inf + rate_rec + rate_inc
        if total <= 0:
            break
        t += rng.exponential(1 / total)
        if t > t_max:
            break
        x = rng.uniform() * total
        if x < rate_inf:
            # pick infected node proportional to degree (rejection), then a random neighbour
            while True:
                i = I.items[int(rng.integers(len(I)))]
                if rng.uniform() * kmax < deg[i]:
                    break
            j = int(nbrs[i][int(rng.integers(deg[i]))])
            if st[j] != S_:
                continue  # null event (thinning)
            c[S_] -= 1
            cum_inf += 1
            if model == "SEIR":
                st[j] = E_
                E.add(j)
                c[E_] += 1
            else:
                st[j] = I_
                I.add(j)
                sum_k += deg[j]
                c[I_] += 1
        elif x < rate_inf + rate_rec:
            i = I.items[int(rng.integers(len(I)))]
            I.remove(i)
            sum_k -= deg[i]
            c[I_] -= 1
            if model == "SIS":
                st[i] = S_
                c[S_] += 1
            else:
                st[i] = R_
                c[R_] += 1
        else:
            i = E.items[int(rng.integers(len(E)))]
            E.remove(i)
            st[i] = I_
            I.add(i)
            sum_k += deg[i]
            c[E_] -= 1
            c[I_] += 1
        times.append(t)
        rec.append(c.copy())
    return np.array(times), np.array(rec), st, cum_inf


def _on_grid(times: np.ndarray, rec: np.ndarray, grid: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(times, grid, side="right") - 1
    return rec[np.clip(idx, 0, len(rec) - 1)]


def sir_final_size(r0: float, s0_frac: float, r_init_frac: float = 0.0) -> float:
    """Final susceptible fraction: unique root in (0, s0) of s = s0 exp(-R0 (1 - s - r_init)) (SIR/SEIR, closed population)."""
    if r0 <= 0 or s0_frac <= 0:
        return s0_frac

    def f(s):
        return s - s0_frac * np.exp(-r0 * (1 - s - r_init_frac))

    hi = s0_frac * (1 - 1e-13)
    if f(hi) <= 0:  # no initial infection: nothing happens
        return s0_frac
    return float(optimize.brentq(f, 0.0, hi, xtol=1e-15, rtol=1e-14))


def motter_lai(G: nx.Graph, alpha: float, removed: list, ctx=None, max_rounds: int = 100) -> dict[str, Any]:
    """Motter-Lai cascade: loads = betweenness, capacity = (1 + alpha) * initial load; overloaded nodes fail iteratively."""
    n0 = G.number_of_nodes()
    load0 = nx.betweenness_centrality(G, normalized=False)
    cap = {v: (1 + alpha) * load0[v] for v in G}
    H = G.copy()
    H.remove_nodes_from(removed)
    history = [{"round": 0, "failed": list(removed), "remaining": H.number_of_nodes()}]
    for rnd in range(1, max_rounds + 1):
        if ctx is not None:
            ctx.check_cancelled()
        load = nx.betweenness_centrality(H, normalized=False)
        failed = [v for v in H if load[v] > cap[v] + 1e-9]
        if not failed:
            break
        H.remove_nodes_from(failed)
        history.append({"round": rnd, "failed": failed, "remaining": H.number_of_nodes()})
    U = H.to_undirected() if H.is_directed() else H
    giant = max((len(c) for c in nx.connected_components(U)), default=0)
    G0 = G.to_undirected() if G.is_directed() else G
    giant0 = max(len(c) for c in nx.connected_components(G0))
    return {"history": history, "rounds": len(history) - 1, "surviving_nodes": H.number_of_nodes(),
            "giant_component_fraction": giant / n0, "relative_giant_component": giant / giant0,
            "failed_total": n0 - H.number_of_nodes(), "remaining_graph": H}


# ============================================================================ inputs
class CompartmentalInputs(Inputs):
    model: Literal["SI", "SIS", "SIR", "SEIR", "SIRS"] = "SIR"
    beta: float = Field(0.3, ge=0, description="transmission rate (frequency-dependent: beta S I / N)")
    gamma: float = Field(0.1, ge=0, description="recovery rate")
    sigma: float = Field(0.2, gt=0, description="incubation rate E->I (SEIR)")
    omega: float = Field(0.01, ge=0, description="waning immunity rate R->S (SIRS)")
    population: float = Field(1000.0, gt=0)
    initial_infected: float = Field(1.0, ge=0)
    initial_exposed: float = Field(0.0, ge=0)
    initial_recovered: float = Field(0.0, ge=0)
    t_final: float = Field(200.0, gt=0, le=1e6)
    n_points: int = Field(1000, ge=10, le=100_000)


class NetworkEpidemicInputs(Inputs):
    graph: GraphInput
    model: Literal["SIR", "SIS", "SEIR"] = "SIR"
    scheme: Literal["discrete", "gillespie"] = "discrete"
    beta: float = Field(0.1, ge=0, description="per-contact (per-edge) transmission rate")
    gamma: float = Field(0.1, ge=0)
    sigma: float = Field(0.2, gt=0)
    dt: float = Field(0.1, gt=0, le=10, description="time step (discrete scheme)")
    t_final: float = Field(100.0, gt=0, le=1e5)
    initial_infected: list[Any] | None = None
    n_initial: int = Field(1, ge=1)
    runs: int = Field(50, ge=1, le=500)
    n_grid: int = Field(200, ge=10, le=5000)
    major_outbreak_threshold: float = Field(0.05, gt=0, lt=1, description="attack-rate threshold separating minor outbreaks")


class CascadeInputs(Inputs):
    graph: GraphInput
    seeds: list[Any] | None = None
    n_seeds: int = Field(1, ge=1)
    probability: float = Field(0.1, ge=0, le=1, description="IC edge activation probability (ignored if use_weights)")
    use_weights: bool = Field(False, description="IC: edge weights are activation probabilities; LT: weights are influence")
    runs: int = Field(200, ge=1, le=5000)


class ComplexContagionInputs(Inputs):
    graph: GraphInput
    threshold: float = Field(0.18, ge=0, le=1, description="fractional threshold (Watts) or absolute count if absolute=True")
    absolute: bool = False
    seeds: list[Any] | None = None
    seed_fraction: float = Field(0.01, gt=0, le=1)
    runs: int = Field(20, ge=1, le=500)
    max_steps: int = Field(1000, ge=1, le=100_000)


class RumorInputs(Inputs):
    model: Literal["maki_thompson", "daley_kendall"] = "maki_thompson"
    population: int = Field(1000, ge=3, le=200_000)
    graph: GraphInput | None = Field(None, description="optional contact network; default well-mixed")
    initial_spreaders: int = Field(1, ge=1)
    contact_rate: float = Field(1.0, gt=0)
    runs: int = Field(50, ge=1, le=500)


class HawkesInputs(Inputs):
    events: list[float] | None = Field(None, description="event times to fit; omit to simulate")
    horizon: float | None = Field(None, gt=0, description="observation window [0, T]")
    mu: float = Field(0.5, gt=0)
    alpha: float = Field(0.8, ge=0, description="jump of intensity per event")
    beta: float = Field(1.6, gt=0, description="exponential decay rate")
    fit_after_simulation: bool = True
    max_events: int = Field(50_000, ge=10, le=500_000)


class LoadCascadeInputs(Inputs):
    graph: GraphInput
    tolerance: float = Field(0.2, ge=0, description="alpha: capacity = (1 + alpha) * initial load")
    initial_failure: Literal["max_load", "random", "given"] = "max_load"
    failed_nodes: list[Any] | None = None
    alpha_sweep: list[float] | None = Field(None, max_length=30)


class InterdependentInputs(Inputs):
    graph_a: GraphInput
    graph_b: GraphInput
    dependency: list[tuple[Any, Any]] | None = Field(None, description="[[a, b], ...] one-to-one; default identity on labels")
    p_values: list[float] = Field(default_factory=lambda: [round(x, 3) for x in np.linspace(0.3, 1.0, 15)], max_length=100)
    runs: int = Field(5, ge=1, le=200)


class FinancialInputs(Inputs):
    liabilities: list[list[float]] = Field(..., description="L[i][j] = nominal amount bank i owes bank j")
    external_assets: list[float]
    external_liabilities: list[float] | None = Field(None, description="debts to non-banks (senior-equal pari passu)")
    asset_shock: list[float] | None = Field(None, description="fractional loss applied to external assets")
    debtrank: bool = True
    debtrank_shocked: list[int] | None = Field(None, description="indices of initially distressed banks (default: defaulted banks)")
    max_iter: int = Field(10_000, ge=10, le=1_000_000)
    tol: float = 1e-12


class BehavioralInputs(Inputs):
    graph: GraphInput
    innovation: float = Field(0.01, ge=0, le=1, description="Bass p: spontaneous adoption probability per unit time")
    imitation: float = Field(0.4, ge=0, description="Bass q: social influence x fraction of adopting neighbours")
    abandonment: float = Field(0.0, ge=0, le=1)
    dt: float = Field(0.1, gt=0, le=1)
    t_final: float = Field(30.0, gt=0, le=10_000)
    runs: int = Field(20, ge=1, le=500)


class TemporalSIInputs(Inputs):
    temporal: TemporalNetwork
    transmission_probability: float = Field(1.0, ge=0, le=1)
    seeds: list[Any] | None = None
    runs: int = Field(50, ge=1, le=500)
    shuffled_null: bool = Field(True, description="also run on a time-shuffled null model")


class MultilayerEpidemicInputs(Inputs):
    network: MultilayerNetwork
    beta: dict[str, float] = Field(..., description="per-layer per-contact transmission rate")
    gamma: float = Field(0.1, ge=0)
    model: Literal["SIR", "SIS"] = "SIR"
    dt: float = Field(0.1, gt=0)
    t_final: float = Field(100.0, gt=0, le=1e5)
    n_initial: int = Field(1, ge=1)
    runs: int = Field(30, ge=1, le=500)


class Scenario(BaseModel):
    name: str
    vaccinate_random: float = Field(0.0, ge=0, le=1)
    vaccinate_degree: float = Field(0.0, ge=0, le=1, description="fraction of highest-degree nodes immunised")
    remove_edges: float = Field(0.0, ge=0, le=1, description="fraction of edges removed at random (contact reduction)")
    quarantine_time: float | None = Field(None, ge=0)
    quarantine_compliance: float = Field(0.8, ge=0, le=1)
    transmission_reduction_time: float | None = Field(None, ge=0)
    transmission_factor: float = Field(1.0, ge=0, le=1)


class InterventionInputs(Inputs):
    graph: GraphInput
    model: Literal["SIR", "SEIR"] = "SIR"
    beta: float = Field(0.1, ge=0)
    gamma: float = Field(0.1, ge=0)
    sigma: float = Field(0.2, gt=0)
    dt: float = Field(0.1, gt=0)
    t_final: float = Field(100.0, gt=0, le=1e5)
    n_initial: int = Field(3, ge=1)
    runs: int = Field(40, ge=1, le=500)
    scenarios: list[Scenario] = Field(..., min_length=1, max_length=20)


# ============================================================================ engine
class PropagationEngine(Engine):
    id = "propagation"
    number = 7
    name = "Propagation & Contagion Engine"
    description = ("Spreading processes for public-health preparedness and systemic-risk analysis: mean-field compartmental "
                   "models with analytic final-size checks, stochastic network epidemics (discrete-time and Gillespie), "
                   "information cascades, complex contagion, rumours, Hawkes self-excitation, load-redistribution and "
                   "interdependent-network cascades, interbank clearing (Eisenberg-Noe, DebtRank), behavioural adoption, "
                   "temporal and multilayer diffusion, and comparative intervention scenarios.")
    subsystem = "networks"
    domains = ["epidemiology", "public health", "information diffusion", "infrastructure", "finance", "social science"]
    primary_packages = ["numpy", "scipy", "networkx"]
    optional_packages = ["EoN", "NDlib", "tick (Hawkes)", "epydemic"]
    data_modalities = ["graphs", "temporal event streams", "multilayer networks", "matrices", "event times"]
    assumptions = ["Models are idealised mechanistic descriptions intended for scenario comparison, preparedness and teaching, "
                   "not calibrated forecasts unless fitted to data elsewhere."]
    limitations = [
        "Gillespie network simulation ignores edge weights (unweighted contacts); the discrete scheme uses weights as rate multipliers.",
        "Load cascades recompute exact betweenness each round (O(n m)); limited to small/medium graphs.",
        "Hawkes support is univariate with an exponential kernel.",
        "No age structure, vital dynamics or spatial metapopulation coupling in the mean-field models.",
    ]
    planned = ["metapopulation (mobility-coupled) models", "multivariate Hawkes / non-exponential kernels",
               "EoN / NDlib adapters", "influence maximisation (CELF)"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("SIR ODE: conservation S+I+R=N, peak I vs analytic formula and final size vs ln(S0/S_inf)=R0(1-S_inf/N); "
                 "stochastic SIR on a complete graph close to the mean-field final size.")

    # ------------------------------------------------------------------ mean-field
    @algorithm("compartmental_ode", inputs=CompartmentalInputs, capabilities=["compartmental_models", "SIR", "SEIR", "SIS",
               "SIRS", "basic_reproduction_number", "final_size"], backend="scipy.integrate.solve_ivp (LSODA)",
               complexity="O(steps)", assumptions=["Homogeneous mixing", "Frequency-dependent transmission beta S I / N",
                                                   "Exponentially distributed sojourn times", "Closed population"],
               references=["Kermack & McKendrick 1927", "Anderson & May 1991"])
    def compartmental_ode(self, p: CompartmentalInputs, ctx) -> Out:
        """Deterministic SI/SIS/SIR/SEIR/SIRS with R0, conservation, peak and final-size (SIR/SEIR) analytic checks."""
        N = p.population
        I0, E0, R0i = p.initial_infected, p.initial_exposed if p.model == "SEIR" else 0.0, p.initial_recovered
        if p.model in ("SI", "SIS"):
            R0i = 0.0
        S0 = N - I0 - E0 - R0i
        if S0 < 0:
            raise InputValidationError("initial compartments exceed the population")
        b, g, s, w = p.beta, p.gamma, p.sigma, p.omega

        def rhs(t, y):
            S, E, I, R = y  # noqa: E741
            inf = b * S * I / N
            if p.model == "SI":
                return [-inf, 0, inf, 0]
            if p.model == "SIS":
                return [-inf + g * I, 0, inf - g * I, 0]
            if p.model == "SIR":
                return [-inf, 0, inf - g * I, g * I]
            if p.model == "SEIR":
                return [-inf, inf - s * E, s * E - g * I, g * I]
            return [-inf + w * R, 0, inf - g * I, g * I - w * R]  # SIRS

        t = np.linspace(0, p.t_final, p.n_points)
        sol = integrate.solve_ivp(rhs, (0, p.t_final), [S0, E0, I0, R0i], method="LSODA", t_eval=t, rtol=1e-10, atol=1e-10 * N)
        S, E, I, R = sol.y  # noqa: E741
        total = S + E + I + R
        r0 = b / g if g > 0 else float("inf")
        cons_err = float(np.max(np.abs(total - N)))
        k = int(np.argmax(I))
        res: dict[str, Any] = {"model": p.model, "t": sol.t, "S": S, "I": I, "R": R, "R0": r0,
                               "effective_R_initial": r0 * S0 / N if np.isfinite(r0) else None,
                               "peak_infected": float(I[k]), "peak_time": float(sol.t[k]),
                               "conservation_max_abs_error": cons_err,
                               "herd_immunity_threshold": max(0.0, 1 - 1 / r0) if np.isfinite(r0) and r0 > 0 else None}
        if p.model == "SEIR":
            res["E"] = E
        out = Out(res)
        out.check("solver_success", sol.success, sol.message)
        out.check("conservation_S_E_I_R_equals_N", cons_err < 1e-6 * N, cons_err)
        out.check("non_negative_compartments", bool(np.all(sol.y > -1e-6 * N)))
        if p.model in ("SIR", "SEIR") and g > 0:
            s_inf = sir_final_size(r0, S0 / N, R0i / N) * N
            res["final_size_analytic"] = {"S_inf": s_inf, "attack_rate": (S0 - s_inf) / N,
                                          "relation": "ln(S0/S_inf) = R0 (N - S_inf - R(0)) / N (valid for any I0, E0 when the epidemic has ended)"}
            ended = I[-1] + E[-1] < 1e-4 * N
            res["final_S_simulated"] = float(S[-1])
            out.check("epidemic_ended_by_t_final", ended, float(I[-1] + E[-1]), severity="warning")
            if ended:
                rel = abs(S[-1] - s_inf) / N
                res["final_size_relative_error"] = rel
                out.check("final_size_matches_analytic", rel < 1e-4, rel)
            if p.model == "SIR" and r0 * S0 / N > 1:
                imax = I0 + S0 - (N / r0) * (1 + np.log(r0 * S0 / N))
                res["peak_infected_analytic"] = float(imax)
                out.check("peak_matches_analytic", abs(I[k] - imax) < 1e-3 * N, {"simulated": float(I[k]), "analytic": float(imax)})
        if p.model == "SIS" and r0 > 1:
            res["endemic_equilibrium_I"] = N * (1 - 1 / r0)
            out.check("approaches_endemic_equilibrium", abs(I[-1] - N * (1 - 1 / r0)) < 0.01 * N, float(I[-1]), severity="warning")
        if p.model == "SIRS" and r0 > 1:
            ieq = N * (1 - 1 / r0) / (1 + g / w) if w > 0 else 0.0
            res["endemic_equilibrium_I"] = ieq
        series = {"S": S, "I": I, "R": R} if p.model != "SEIR" else {"S": S, "E": E, "I": I, "R": R}
        tt, *ys = downsample(sol.t, *series.values())
        out.visualizations.append(viz.line(f"{p.model} trajectories", tt, dict(zip(series, ys, strict=True)), "t", "individuals"))
        return out

    # ------------------------------------------------------------------ network epidemics
    @algorithm("network_epidemic", inputs=NetworkEpidemicInputs, capabilities=["network_epidemics", "stochastic_epidemics",
               "gillespie", "attack_rate_distribution"], backend="numpy/scipy.sparse (discrete) | exact SSA with thinning",
               deterministic=False, long_running=True, complexity="discrete O(steps * m * runs); Gillespie O(events * runs)",
               assumptions=["Per-contact Poisson transmission at rate beta", "Exponential recovery/incubation",
                            "Discrete scheme: synchronous updates, per-step probabilities 1 - exp(-rate dt)"],
               references=["Kiss, Miller & Simon 2017, Mathematics of Epidemics on Networks"])
    def network_epidemic(self, p: NetworkEpidemicInputs, ctx) -> Out:
        """Stochastic SIR/SIS/SEIR on a network over many seeded runs: mean timeline with percentile bands and attack rates."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        out = Out({})
        nodes = list(G.nodes())
        n = len(nodes)
        idx = {v: i for i, v in enumerate(nodes)}
        rng = ctx.rng()
        init = None
        if p.initial_infected is not None:
            miss = [v for v in p.initial_infected if v not in idx]
            if miss:
                raise InputValidationError(f"initial_infected not in graph: {miss[:5]}")
            init = [idx[v] for v in p.initial_infected]
        grid = np.linspace(0, p.t_final, p.n_grid)
        A = _adjacency(G, nodes)
        if p.scheme == "gillespie":
            if G.is_directed():
                raise InputValidationError("gillespie scheme supports undirected graphs only")
            if is_weighted(G):
                out.warnings.append("Gillespie scheme ignores edge weights.")
            nbrs = [np.array([idx[u] for u in G.neighbors(v)], dtype=int) for v in nodes]
        steps = int(np.ceil(p.t_final / p.dt))
        prev = np.zeros((p.runs, p.n_grid))
        comp = np.zeros((p.runs, p.n_grid, 4))
        attack = np.zeros(p.runs)
        for r in range(p.runs):
            ctx.check_cancelled()
            ctx.progress(r / p.runs, f"run {r + 1}/{p.runs}")
            st0 = _initial_state(n, rng, init, p.n_initial, None)
            if p.scheme == "discrete":
                counts, st, cum = simulate_discrete(A, p.model, p.beta, p.gamma, p.sigma, p.dt, steps, st0, rng)
                tgrid = np.arange(steps + 1) * p.dt
                c = _on_grid(tgrid, counts, grid)
            else:
                times, rec, st, cum = simulate_gillespie(nbrs, p.model, p.beta, p.gamma, p.sigma, p.t_final, st0, rng)
                c = _on_grid(times, rec, grid)
            comp[r] = c
            prev[r] = c[:, I_] / n
            attack[r] = (np.sum(st == R_) + np.sum(st == I_) + np.sum(st == E_)) / n if p.model != "SIS" else c[-1, I_] / n
        mean = prev.mean(0)
        lo, hi = np.percentile(prev, [5, 95], axis=0)
        major = attack > p.major_outbreak_threshold
        k = np.mean(A.sum(1))
        res = {"model": p.model, "scheme": p.scheme, "runs": p.runs, "t": grid, "prevalence_mean": mean,
               "prevalence_p05": lo, "prevalence_p95": hi,
               "mean_compartments": {c: comp[:, :, j].mean(0) / n for c, j in (("S", S_), ("E", E_), ("I", I_), ("R", R_))
                                     if not (c == "E" and p.model != "SEIR")},
               "attack_rates": attack, "attack_rate_mean": float(attack.mean()),
               "attack_rate_major_mean": float(attack[major].mean()) if major.any() else None,
               "major_outbreak_probability": float(major.mean()),
               "peak_prevalence_mean": float(prev.max(1).mean()), "peak_time_mean": float(grid[prev.argmax(1)].mean()),
               "mean_degree": float(k), "metric_note": "attack rate = fraction ever infected (SIR/SEIR); SIS: prevalence at t_final"}
        if p.gamma > 0:
            deg = np.asarray(A.sum(1)).ravel()
            T = p.beta / (p.beta + p.gamma)
            res["transmissibility_T"] = T
            if deg.mean() > 0:
                res["R0_network_estimate"] = T * float((deg**2).mean() - deg.mean()) / float(deg.mean())
                res["R0_note"] = "R0 ~ T (<k^2> - <k>)/<k> (configuration-model approximation; heterogeneous mean field)"
        out.outputs.update(res)
        se = attack.std(ddof=1) / np.sqrt(p.runs) if p.runs > 1 else 0.0
        out.uncertainty.append(UncertaintyEstimate(quantity="attack_rate_mean", estimate=float(attack.mean()),
                                                   lower=float(attack.mean() - 1.96 * se), upper=float(attack.mean() + 1.96 * se),
                                                   level=0.95, kind="confidence_interval", source="aleatoric",
                                                   method="normal approximation over runs",
                                                   interpretation="Monte Carlo uncertainty of the mean attack rate; bimodal outcomes (extinction vs outbreak) make the mean a poor summary alone."))
        out.check("compartments_conserved", bool(np.all(comp.sum(2) == n)))
        out.visualizations.append(viz.band("Prevalence (mean, 5-95%)", grid, mean, lo, hi, name="mean prevalence"))
        out.visualizations.append(viz.histogram("Attack-rate distribution", attack.tolist(), 30))
        return out

    # ------------------------------------------------------------------ cascades
    @algorithm("independent_cascade", inputs=CascadeInputs, capabilities=["information_cascades", "independent_cascade",
               "influence_spread"], backend="numpy Monte Carlo", deterministic=False, complexity="O(runs * m)",
               references=["Kempe, Kleinberg & Tardos 2003"])
    def independent_cascade(self, p: CascadeInputs, ctx) -> Out:
        """Independent cascade: each newly active node gets one chance to activate each inactive neighbour."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        rng = ctx.rng()
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        succ = [[(idx[u], (d.get("weight", p.probability) if p.use_weights else p.probability)) for u, d in G[v].items()] for v in nodes]
        if p.use_weights and any(not 0 <= w <= 1 for s in succ for _, w in s):
            raise InputValidationError("edge weights must be probabilities in [0, 1]")
        seeds = self._seeds(p.seeds, p.n_seeds, idx, n, rng)
        sizes, act = np.zeros(p.runs), np.zeros(n)
        steps = np.zeros(p.runs)
        for r in range(p.runs):
            if r % 50 == 0:
                ctx.check_cancelled()
            s = seeds if seeds is not None else rng.choice(n, p.n_seeds, replace=False)
            active = np.zeros(n, bool)
            active[s] = True
            frontier = list(s)
            k = 0
            while frontier:
                k += 1
                new = []
                for v in frontier:
                    for u, w in succ[v]:
                        if not active[u] and rng.uniform() < w:
                            active[u] = True
                            new.append(u)
                frontier = new
            sizes[r] = active.sum()
            act += active
            steps[r] = k - 1
        return self._cascade_out("Independent cascade", G, nodes, sizes, act / p.runs, steps, n)

    def _seeds(self, seeds, n_seeds, idx, n, rng):
        if seeds is None:
            if n_seeds > n:
                raise InputValidationError("n_seeds exceeds number of nodes")
            return None
        miss = [v for v in seeds if v not in idx]
        if miss:
            raise InputValidationError(f"seed nodes not in graph: {miss[:5]}")
        return np.array([idx[v] for v in seeds], dtype=int)

    def _cascade_out(self, title, G, nodes, sizes, prob, steps, n):
        se = sizes.std(ddof=1) / np.sqrt(len(sizes)) if len(sizes) > 1 else 0.0
        out = Out({"expected_spread": float(sizes.mean()), "spread_std": float(sizes.std()), "spread_fraction_mean": float(sizes.mean() / n),
                   "spread_distribution": sizes, "activation_probability": {str(v): float(prob[i]) for i, v in enumerate(nodes)},
                   "mean_cascade_depth": float(steps.mean())})
        out.uncertainty.append(UncertaintyEstimate(quantity="expected_spread", estimate=float(sizes.mean()), lower=float(sizes.mean() - 1.96 * se),
                                                   upper=float(sizes.mean() + 1.96 * se), level=0.95, kind="confidence_interval",
                                                   source="aleatoric", method="Monte Carlo normal approximation"))
        out.check("spread_at_least_seeds", bool(sizes.min() >= 1))
        out.visualizations.append(viz.histogram(f"{title}: cascade size", sizes.tolist(), 30))
        if n <= 1000:
            out.visualizations.append(graph_viz(f"{title}: activation probability", G, values=dict(zip(nodes, prob, strict=True))))
        return out

    @algorithm("linear_threshold", inputs=CascadeInputs, capabilities=["information_cascades", "linear_threshold"],
               backend="numpy Monte Carlo", deterministic=False, complexity="O(runs * steps * m)",
               assumptions=["Influence weights b_uv = 1/in-degree(v) unless use_weights (then normalised to sum <= 1)",
                            "Thresholds drawn uniformly on [0, 1] each run"], references=["Kempe, Kleinberg & Tardos 2003"])
    def linear_threshold(self, p: CascadeInputs, ctx) -> Out:
        """Linear threshold model with random uniform thresholds."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        rng = ctx.rng()
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        A = _adjacency(G, nodes)  # A[i, j]: influence of j on i
        if not p.use_weights:
            A.data[:] = 1.0
        rows = np.asarray(A.sum(1)).ravel()
        scale = np.where(rows > 1, rows, 1.0) if p.use_weights else np.where(rows > 0, rows, 1.0)
        A = sparse.diags(1 / scale) @ A
        seeds = self._seeds(p.seeds, p.n_seeds, idx, n, rng)
        sizes, act, steps = np.zeros(p.runs), np.zeros(n), np.zeros(p.runs)
        for r in range(p.runs):
            if r % 50 == 0:
                ctx.check_cancelled()
            theta = rng.uniform(size=n)
            active = np.zeros(n, bool)
            active[seeds if seeds is not None else rng.choice(n, p.n_seeds, replace=False)] = True
            k = 0
            while True:
                infl = A @ active.astype(float)
                new = ~active & (infl >= theta)
                if not new.any():
                    break
                active |= new
                k += 1
            sizes[r], steps[r] = active.sum(), k
            act += active
        return self._cascade_out("Linear threshold", G, nodes, sizes, act / p.runs, steps, n)

    @algorithm("complex_contagion", inputs=ComplexContagionInputs, capabilities=["complex_contagion", "threshold_model",
               "global_cascades"], backend="numpy", deterministic=False, complexity="O(runs * steps * m)",
               references=["Watts 2002, PNAS 99:5766", "Centola & Macy 2007"])
    def complex_contagion(self, p: ComplexContagionInputs, ctx) -> Out:
        """Watts fractional-threshold (or absolute-threshold) complex contagion from seed adopters."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        rng = ctx.rng()
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        A = _adjacency(G, nodes)
        A.data[:] = 1.0
        deg = np.asarray(A.sum(1)).ravel()
        seeds = None if p.seeds is None else self._seeds(p.seeds, 1, idx, n, rng)
        sizes, act, steps, curves = np.zeros(p.runs), np.zeros(n), np.zeros(p.runs), []
        for r in range(p.runs):
            ctx.check_cancelled()
            active = np.zeros(n, bool)
            active[seeds if seeds is not None else rng.choice(n, max(1, int(round(p.seed_fraction * n))), replace=False)] = True
            curve = [active.mean()]
            for k in range(p.max_steps):  # noqa: B007
                cnt = A @ active.astype(float)
                frac = np.divide(cnt, deg, out=np.zeros(n), where=deg > 0)
                new = ~active & ((cnt >= p.threshold) if p.absolute else ((frac >= p.threshold) & (deg > 0)))
                if not new.any():
                    break
                active |= new
                curve.append(active.mean())
            sizes[r], steps[r] = active.sum(), k
            act += active
            curves.append(curve)
        out = self._cascade_out("Complex contagion", G, nodes, sizes, act / p.runs, steps, n)
        frac = sizes / n
        out.outputs["global_cascade_probability"] = float(np.mean(frac > 0.5))
        out.outputs["threshold_type"] = "absolute count" if p.absolute else "fraction of neighbours"
        L = max(len(c) for c in curves)
        mc = np.mean([c + [c[-1]] * (L - len(c)) for c in curves], axis=0)
        out.visualizations.append(viz.line("Adoption over steps (mean)", list(range(L)), {"adopted fraction": mc}, "step", "fraction"))
        return out

    # ------------------------------------------------------------------ rumour
    @algorithm("rumor_model", inputs=RumorInputs, capabilities=["rumor_spreading", "daley_kendall", "maki_thompson"],
               backend="numpy event-driven Monte Carlo", deterministic=False, complexity="O(runs * N)",
               references=["Daley & Kendall 1965", "Maki & Thompson 1973", "Sudbury 1985 (ignorant fraction ~0.203)"])
    def rumor_model(self, p: RumorInputs, ctx) -> Out:
        """Daley-Kendall / Maki-Thompson ignorant-spreader-stifler dynamics (well-mixed or on a network)."""
        rng = ctx.rng()
        if p.graph is not None:
            G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
            G = G.to_undirected() if G.is_directed() else G
            nodes = list(G.nodes())
            idx = {v: i for i, v in enumerate(nodes)}
            nbrs = [np.array([idx[u] for u in G.neighbors(v)], dtype=int) for v in nodes]
            N = len(nodes)
        else:
            N, nbrs = p.population, None
        if p.initial_spreaders >= N:
            raise InputValidationError("initial_spreaders must be < population")
        ign_final, durations = np.zeros(p.runs), np.zeros(p.runs)
        traj = None
        for r in range(p.runs):
            ctx.check_cancelled()
            st = np.zeros(N, dtype=np.int8)  # 0 ignorant, 1 spreader, 2 stifler
            spreaders = _Pool()
            for i in rng.choice(N, p.initial_spreaders, replace=False):
                st[i] = 1
                spreaders.add(int(i))
            t = 0.0
            rec_t, rec_x = [0.0], [[N - p.initial_spreaders, p.initial_spreaders, 0]]
            cnt = np.array([N - p.initial_spreaders, p.initial_spreaders, 0])
            guard = 0
            while len(spreaders) and guard < 50 * N + 1000:
                guard += 1
                t += rng.exponential(1 / (p.contact_rate * len(spreaders)))
                i = spreaders.items[int(rng.integers(len(spreaders)))]
                if nbrs is None:
                    j = int(rng.integers(N - 1))
                    j = j + 1 if j >= i else j
                else:
                    if len(nbrs[i]) == 0:
                        spreaders.remove(i)
                        st[i] = 2
                        cnt += [0, -1, 1]
                        continue
                    j = int(nbrs[i][int(rng.integers(len(nbrs[i])))])
                if st[j] == 0:
                    st[j] = 1
                    spreaders.add(j)
                    cnt += [-1, 1, 0]
                elif p.model == "maki_thompson" or st[j] == 2:
                    st[i] = 2
                    spreaders.remove(i)
                    cnt += [0, -1, 1]
                elif rng.uniform() < 0.5:  # Daley-Kendall spreader-spreader: both become stiflers (pair rate s(s-1)/2)
                    st[i] = st[j] = 2
                    spreaders.remove(i)
                    spreaders.remove(j)
                    cnt += [0, -2, 2]
                if r == 0:
                    rec_t.append(t)
                    rec_x.append(cnt.tolist())
            ign_final[r] = np.sum(st == 0) / N
            durations[r] = t
            if r == 0:
                traj = (np.array(rec_t), np.array(rec_x) / N)
        out = Out({"model": p.model, "population": N, "ignorant_fraction_final": ign_final,
                   "ignorant_fraction_mean": float(ign_final.mean()), "duration_mean": float(durations.mean()),
                   "reached_fraction_mean": float(1 - ign_final.mean()),
                   "theory_well_mixed_large_N": 0.2032, "theory_note": "x_inf solves x = exp(-2(1 - x)) -> 0.2032 (both DK and MT)"})
        if p.graph is None and N >= 500 and p.initial_spreaders / N < 0.01:
            out.check("ignorant_fraction_near_0.203", abs(ign_final.mean() - 0.2032) < 0.05, float(ign_final.mean()), severity="warning")
        tt, *xs = downsample(traj[0], traj[1][:, 0], traj[1][:, 1], traj[1][:, 2])
        out.visualizations.append(viz.line("Rumour dynamics (run 1)", tt, {"ignorant": xs[0], "spreader": xs[1], "stifler": xs[2]},
                                           "t", "fraction"))
        return out

    # ------------------------------------------------------------------ hawkes
    @staticmethod
    def _hawkes_excitation(t: np.ndarray, b: float, block: int = 256) -> np.ndarray:
        """A_i = sum_{j<i} exp(-b (t_i - t_j)) computed blockwise (O(n * block), overflow-free)."""
        n = len(t)
        A = np.zeros(n)
        carry = 0.0  # A at the first index of the current block
        for i0 in range(0, n, block):
            tb = t[i0:i0 + block]
            D = tb[:, None] - tb[None, :]
            M = np.where(D > 0, np.exp(-b * np.clip(D, 0, None)), 0.0)
            np.fill_diagonal(M, 0.0)
            M = np.tril(M)
            A[i0:i0 + len(tb)] = carry * np.exp(-b * (tb - tb[0])) + M.sum(1)
            if i0 + block < n:
                nxt = t[i0 + block]
                carry = carry * np.exp(-b * (nxt - tb[0])) + np.exp(-b * (nxt - tb)).sum()
        return A

    @classmethod
    def _hawkes_loglik(cls, theta, t, T):
        mu, a, b = theta
        if mu <= 0 or a < 0 or b <= 0:
            return -np.inf
        lam = mu + a * cls._hawkes_excitation(t, b)
        return float(np.sum(np.log(lam)) - mu * T - (a / b) * np.sum(1 - np.exp(-b * (T - t))))

    @algorithm("hawkes_process", inputs=HawkesInputs, capabilities=["hawkes_process", "self_exciting_processes",
               "ogata_thinning", "maximum_likelihood"], backend="numpy + scipy.optimize (L-BFGS-B)", deterministic=False,
               complexity="simulation O(n); likelihood O(n) per evaluation",
               assumptions=["Univariate; intensity mu + sum alpha exp(-beta (t - t_i)); stationary if alpha/beta < 1"],
               references=["Ogata 1981", "Ozaki 1979", "Laub, Taimre & Pollett 2015"])
    def hawkes_process(self, p: HawkesInputs, ctx) -> Out:
        """Simulate an exponential-kernel Hawkes process (Ogata thinning) and/or fit it by maximum likelihood."""
        rng = ctx.rng()
        out = Out({})
        if p.events is None:
            if p.horizon is None:
                raise InputValidationError("horizon is required for simulation")
            T = p.horizon
            t, ev, exc = 0.0, [], 0.0  # exc = excitation at time t
            while len(ev) < p.max_events:
                lam_bar = p.mu + exc
                w = rng.exponential(1 / lam_bar)
                t += w
                if t > T:
                    break
                exc *= np.exp(-p.beta * w)
                if rng.uniform() * lam_bar <= p.mu + exc:
                    ev.append(t)
                    exc += p.alpha
            if len(ev) >= p.max_events:
                out.warnings.append("max_events reached; simulation truncated (process may be non-stationary)")
            events = np.array(ev)
            nbr = p.alpha / p.beta
            out.outputs.update({"simulated_events": events, "n_events": len(events), "horizon": T, "branching_ratio": nbr,
                                "theoretical_mean_rate": p.mu / (1 - nbr) if nbr < 1 else None,
                                "empirical_mean_rate": len(events) / T})
            if nbr < 1 and T * p.mu > 200:
                se = np.sqrt(p.mu / (1 - nbr) ** 3 / T)  # asymptotic variance of N(T)/T for a stationary Hawkes process
                out.check("rate_matches_theory", abs(len(events) / T - p.mu / (1 - nbr)) < 4 * se,
                          {"empirical": len(events) / T, "theory": p.mu / (1 - nbr), "se": se}, severity="warning")
            fit = p.fit_after_simulation
        else:
            events = np.sort(as_array(p.events, "events", 1))
            T = p.horizon if p.horizon is not None else float(events[-1])
            if events[0] < 0 or events[-1] > T:
                raise InputValidationError("events must lie in [0, horizon]")
            fit = True
        if fit:
            if len(events) < 10:
                raise InputValidationError("need at least 10 events to fit")
            nll = lambda x: -self._hawkes_loglik(np.exp(x), events, T)  # noqa: E731
            best = None
            rate = len(events) / T
            for m0, n0, b0 in [(0.5, 0.5, 1.0), (0.8, 0.2, 0.5), (0.3, 0.7, 2.0), (0.5, 0.5, 5.0)]:
                x0 = np.log([rate * m0, n0 * b0, b0])
                res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=[(-20, 10), (-20, 10), (-20, 10)])
                if best is None or res.fun < best.fun:
                    best = res
            mu, a, b = np.exp(best.x)
            theta = np.array([mu, a, b])
            h = 1e-4 * np.maximum(theta, 1e-6)
            H = np.zeros((3, 3))
            f0 = lambda th: -self._hawkes_loglik(th, events, T)  # noqa: E731
            for i in range(3):
                for j in range(3):
                    ei, ej = np.eye(3)[i] * h[i], np.eye(3)[j] * h[j]
                    H[i, j] = (f0(theta + ei + ej) - f0(theta + ei - ej) - f0(theta - ei + ej) + f0(theta - ei - ej)) / (4 * h[i] * h[j])
            try:
                cov = np.linalg.inv(H)
                se = np.sqrt(np.clip(np.diag(cov), 0, None))
            except np.linalg.LinAlgError:
                se = np.full(3, np.nan)
            # time-rescaling goodness of fit
            comp = np.zeros(len(events))
            A_ = 0.0
            prev = 0.0
            for i, ti in enumerate(events):
                # compensator increment between events
                comp[i] = mu * (ti - prev) + (a / b) * A_ * (1 - np.exp(-b * (ti - prev)))
                A_ = A_ * np.exp(-b * (ti - prev)) + 1
                prev = ti
            ks = stats.kstest(comp, "expon")
            fitres = {"mu": mu, "alpha": a, "beta": b, "branching_ratio": a / b, "std_errors": {"mu": se[0], "alpha": se[1], "beta": se[2]},
                      "log_likelihood": -best.fun, "converged": bool(best.success),
                      "aic": 2 * 3 + 2 * best.fun, "time_rescaling_ks": {"statistic": float(ks.statistic), "p_value": float(ks.pvalue)}}
            out.outputs["fit"] = fitres
            for nm, v, s in (("mu", mu, se[0]), ("alpha", a, se[1]), ("beta", b, se[2])):
                out.uncertainty.append(UncertaintyEstimate(quantity=nm, estimate=float(v), std=float(s), lower=float(v - 1.96 * s),
                                                           upper=float(v + 1.96 * s), level=0.95, kind="confidence_interval",
                                                           source="parameter", method="observed Fisher information (numerical Hessian)",
                                                           interpretation="Asymptotic Wald interval; may be poor for short series."))
            out.check("fit_converged", best.success, best.message, severity="warning")
            out.check("time_rescaling_ks_not_rejected", ks.pvalue > 0.01, float(ks.pvalue), severity="warning")
            out.check("stationary_fit", a / b < 1, a / b, severity="warning")
        if len(events):
            grid = np.linspace(0, T, 1000)
            par = (out.outputs["fit"]["mu"], out.outputs["fit"]["alpha"], out.outputs["fit"]["beta"]) if fit else (p.mu, p.alpha, p.beta)
            lam = np.full_like(grid, par[0])
            ev_sorted = events[-20000:]
            for chunk in np.array_split(ev_sorted, max(1, len(ev_sorted) // 2000)):
                d = grid[:, None] - chunk[None, :]
                lam += par[1] * np.where(d > 0, np.exp(-par[2] * np.clip(d, 0, None)), 0).sum(1)
            out.visualizations.append(viz.line("Conditional intensity", grid, {"lambda(t)": lam}, "t", "intensity"))
        return out

    # ------------------------------------------------------------------ load cascade
    @algorithm("load_cascade", inputs=LoadCascadeInputs, capabilities=["cascading_failures", "motter_lai"],
               backend="networkx betweenness", deterministic=False, complexity="O(rounds * n m)",
               assumptions=["Load = shortest-path betweenness; capacity proportional to initial load"],
               references=["Motter & Lai 2002, Phys. Rev. E 66, 065102"])
    def load_cascade(self, p: LoadCascadeInputs, ctx) -> Out:
        """Motter-Lai load-capacity cascade after an initial node failure, optionally swept over the tolerance parameter."""
        G = build_graph(p.graph, max_nodes=3000)
        rng = ctx.rng()
        if p.initial_failure == "given":
            if not p.failed_nodes or any(v not in G for v in p.failed_nodes):
                raise InputValidationError("failed_nodes must be given and exist in the graph")
            init = list(p.failed_nodes)
        elif p.initial_failure == "max_load":
            b = nx.betweenness_centrality(G, normalized=False)
            init = [max(b, key=b.get)]
        else:
            nodes = list(G.nodes())
            init = [nodes[int(rng.integers(len(nodes)))]]
        res = motter_lai(G, p.tolerance, init, ctx)
        H = res.pop("remaining_graph")
        out = Out({"initial_failure": init, **res})
        if p.alpha_sweep:
            gs = []
            for i, a in enumerate(p.alpha_sweep):
                ctx.progress(i / len(p.alpha_sweep), f"alpha={a}")
                r2 = motter_lai(G, a, init, ctx)
                gs.append(r2["relative_giant_component"])
            out.outputs["sweep"] = {"alpha": p.alpha_sweep, "relative_giant_component": gs}
            out.visualizations.append(viz.line("Cascade size vs tolerance", p.alpha_sweep, {"G = N'/N": gs}, "alpha", "G",
                                               mode="lines+markers"))
        out.check("monotone_failures", all(h["remaining"] <= hp["remaining"] for hp, h in zip(res["history"], res["history"][1:], strict=False)))
        if G.number_of_nodes() <= 1000:
            out.visualizations.append(graph_viz("Surviving nodes", G, groups={v: ("survived" if v in H else "failed") for v in G}))
        return out

    # ------------------------------------------------------------------ interdependent
    @algorithm("interdependent_cascade", inputs=InterdependentInputs, capabilities=["interdependent_networks",
               "mutual_giant_component", "percolation"], backend="networkx", deterministic=False,
               complexity="O(runs * |p| * iterations * (n + m))",
               references=["Buldyrev et al. 2010, Nature 464:1025"],
               assumptions=["One-to-one bidirectional dependency links", "Only giant-component nodes remain functional"])
    def interdependent_cascade(self, p: InterdependentInputs, ctx) -> Out:
        """Buldyrev-style cascade on two interdependent networks: mutual giant component vs fraction p of initially retained nodes."""
        A = build_graph(p.graph_a, max_nodes=MAX_SIM_NODES, name="graph_a")
        B = build_graph(p.graph_b, max_nodes=MAX_SIM_NODES, name="graph_b")
        A = A.to_undirected() if A.is_directed() else A
        B = B.to_undirected() if B.is_directed() else B
        if p.dependency is None:
            if set(A) != set(B):
                raise InputValidationError("identity dependency requires both graphs to have the same node set")
            dep = {v: v for v in A}
        else:
            dep = dict((a, b) for a, b in p.dependency)
            if len(set(dep.values())) != len(dep) or set(dep) != set(A) or set(dep.values()) != set(B):
                raise InputValidationError("dependency must be a one-to-one mapping between all nodes of A and B")
        inv = {b: a for a, b in dep.items()}
        rng = ctx.rng()
        nodesA = list(A.nodes())
        n = len(nodesA)

        def giant(G, alive):
            H = G.subgraph(alive)
            if H.number_of_nodes() == 0:
                return set()
            return set(max(nx.connected_components(H), key=len))

        curve, single = [], []
        for k, pv in enumerate(p.p_values):
            ctx.check_cancelled()
            ctx.progress(k / len(p.p_values), f"p={pv}")
            vals, sv = [], []
            for _ in range(p.runs):
                keep = set(np.array(nodesA, dtype=object)[rng.uniform(size=n) < pv].tolist())
                sv.append(len(giant(A, keep)) / n)
                aliveA = keep
                for _it in range(1000):
                    ga = giant(A, aliveA)
                    gb = giant(B, {dep[v] for v in ga})
                    new_a = {inv[v] for v in gb}
                    if new_a == aliveA:
                        break
                    aliveA = new_a
                vals.append(len(aliveA) / n)
            curve.append(float(np.mean(vals)))
            single.append(float(np.mean(sv)))
        kmean = 2 * A.number_of_edges() / n
        drop = np.diff(curve)
        pc_emp = float(p.p_values[int(np.argmax(drop)) + 1]) if len(curve) > 1 else None
        out = Out({"p": p.p_values, "mutual_giant_component": curve, "single_network_giant_component": single,
                   "empirical_pc_estimate": pc_emp, "mean_degree_a": kmean,
                   "pc_theory_er_same_degree": 2.4554 / kmean if kmean > 0 else None,
                   "theory_note": "p_c = 2.4554/<k> for two ER networks with equal mean degree (Buldyrev et al. 2010)"})
        out.check("interdependence_not_more_robust", all(c <= s + 1e-9 for c, s in zip(curve, single, strict=True)))
        out.visualizations.append(viz.line("Percolation of interdependent networks", p.p_values,
                                           {"mutual giant component": curve, "single network": single}, "p (retained fraction)", "P_inf",
                                           mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ financial
    @algorithm("financial_contagion", inputs=FinancialInputs, capabilities=["financial_contagion", "eisenberg_noe",
               "debtrank", "systemic_risk"], backend="numpy fixed point", complexity="O(iter * n^2)",
               assumptions=["Pro-rata (pari passu) repayment, limited liability, no bankruptcy costs (Eisenberg-Noe)",
                            "DebtRank: linear distress propagation, each node propagates once"],
               references=["Eisenberg & Noe 2001, Management Science 47:236", "Battiston et al. 2012, Sci. Rep. 2:541"])
    def financial_contagion(self, p: FinancialInputs, ctx) -> Out:
        """Eisenberg-Noe clearing vector (greatest fixed point) with defaults/equity, plus DebtRank systemic impact."""
        L = as_array(p.liabilities, "liabilities", 2)
        n = L.shape[0]
        if L.shape != (n, n) or n > 2000:
            raise InputValidationError("liabilities must be square (n <= 2000)")
        if np.any(L < 0) or np.any(np.diag(L) != 0):
            raise InputValidationError("liabilities must be non-negative with zero diagonal")
        e = as_array(p.external_assets, "external_assets", 1)
        if len(e) != n or np.any(e < 0):
            raise InputValidationError("external_assets must be n non-negative values")
        ext = np.zeros(n) if p.external_liabilities is None else as_array(p.external_liabilities, "external_liabilities", 1)
        if p.asset_shock is not None:
            sh = as_array(p.asset_shock, "asset_shock", 1)
            if len(sh) != n or np.any((sh < 0) | (sh > 1)):
                raise InputValidationError("asset_shock must be n fractions in [0, 1]")
            e = e * (1 - sh)
        pbar = L.sum(1) + ext
        Pi = np.divide(L, pbar[:, None], out=np.zeros_like(L), where=pbar[:, None] > 0)
        pvec = pbar.copy()
        it = 0
        for it in range(1, p.max_iter + 1):  # noqa: B007
            new = np.minimum(pbar, np.maximum(0.0, e + Pi.T @ pvec))
            if np.max(np.abs(new - pvec)) < p.tol:
                pvec = new
                break
            pvec = new
        default = pvec < pbar - 1e-9
        equity = e + Pi.T @ pvec - pvec
        recovery = np.divide(pvec, pbar, out=np.ones(n), where=pbar > 0)
        res: dict[str, Any] = {"clearing_payments": pvec, "nominal_obligations": pbar, "defaulted": np.flatnonzero(default),
                               "n_defaults": int(default.sum()), "recovery_rate": recovery, "equity": equity, "iterations": it,
                               "total_shortfall": float((pbar - pvec).sum())}
        out = Out(res)
        resid = np.max(np.abs(pvec - np.minimum(pbar, np.maximum(0.0, e + Pi.T @ pvec))))
        out.check("fixed_point_residual", resid < 1e-8, float(resid))
        out.check("converged", it < p.max_iter, it)
        if p.debtrank:
            E0 = e + L.sum(0) - pbar  # book equity before shocks: external + interbank assets - liabilities
            if p.asset_shock is not None:
                E_pre = as_array(p.external_assets, "external_assets", 1) + L.sum(0) - pbar
            else:
                E_pre = E0
            if np.any(E_pre <= 0):
                out.warnings.append("Some banks have non-positive pre-shock equity; their DebtRank impact weights are capped at 1.")
            W = np.minimum(1.0, np.divide(L.T, np.maximum(E_pre[:, None], 1e-300)))  # W[i, j]: loss of i if j defaults (exposure of i to j)
            v = L.sum(0) / max(L.sum(), 1e-300)
            if p.debtrank_shocked is not None:
                if any(not 0 <= i < n for i in p.debtrank_shocked):
                    raise InputValidationError("debtrank_shocked indices out of range")
                h0 = np.zeros(n)
                h0[np.asarray(p.debtrank_shocked, dtype=int)] = 1.0
                shock_kind = "given banks fully distressed"
            elif p.asset_shock is not None:
                h0 = np.clip((E_pre - E0) / np.maximum(E_pre, 1e-300), 0, 1)
                shock_kind = "relative equity loss from the external asset shock"
            else:
                h0 = default.astype(float)
                shock_kind = "Eisenberg-Noe defaulted banks fully distressed"
            h = h0.copy()
            state = np.where(h > 0, 1, 0)  # 0 undistressed, 1 distressed, 2 inactive
            for _ in range(n + 1):
                dist = state == 1
                if not dist.any():
                    break
                h_new = np.minimum(1.0, h + W[:, dist] @ h[dist])
                state[dist] = 2
                state[(h_new > 0) & (state == 0)] = 1
                h = h_new
            res["debtrank"] = {"R": float(h @ v - h0 @ v), "final_distress": h, "economic_value_weights": v,
                               "initial_shock": h0, "initial_shock_kind": shock_kind, "definition": "R = sum_i h_i(T) v_i - sum_i h_i(1) v_i"}
        out.visualizations.append(viz.bar("Recovery rate by bank", list(range(n)), recovery.tolist(), "p / pbar"))
        if n <= 300:
            Gn = nx.DiGraph()
            Gn.add_nodes_from(range(n))
            Gn.add_weighted_edges_from((i, j, L[i, j]) for i in range(n) for j in range(n) if L[i, j] > 0)
            out.visualizations.append(graph_viz("Interbank liabilities (i owes j)", Gn, groups={i: ("default" if default[i] else "solvent") for i in range(n)}))
        return out

    # ------------------------------------------------------------------ behavioural
    @algorithm("behavioral_contagion", inputs=BehavioralInputs, capabilities=["behavioral_contagion", "adoption_diffusion",
               "bass_model"], backend="numpy (discrete-time network Bass model)", deterministic=False,
               complexity="O(runs * steps * m)", references=["Bass 1969", "Delre et al. 2007"])
    def behavioral_contagion(self, p: BehavioralInputs, ctx) -> Out:
        """Network Bass adoption: hazard = p + q * (adopting fraction of neighbours), optional abandonment; vs mean-field Bass curve."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        nodes = list(G.nodes())
        n = len(nodes)
        A = _adjacency(G, nodes)
        A.data[:] = 1.0
        deg = np.asarray(A.sum(1)).ravel()
        rng = ctx.rng()
        steps = int(np.ceil(p.t_final / p.dt))
        curves = np.zeros((p.runs, steps + 1))
        for r in range(p.runs):
            ctx.check_cancelled()
            x = np.zeros(n, bool)
            for k in range(1, steps + 1):
                frac = np.divide(A @ x.astype(float), deg, out=np.zeros(n), where=deg > 0)
                hz = p.innovation + p.imitation * frac
                adopt = ~x & (rng.uniform(size=n) < 1 - np.exp(-hz * p.dt))
                drop = x & (rng.uniform(size=n) < 1 - np.exp(-p.abandonment * p.dt)) if p.abandonment > 0 else np.zeros(n, bool)
                x = (x | adopt) & ~drop
                curves[r, k] = x.mean()
        t = np.arange(steps + 1) * p.dt
        pp, q = p.innovation, p.imitation
        bass = (1 - np.exp(-(pp + q) * t)) / (1 + (q / pp) * np.exp(-(pp + q) * t)) if pp > 0 else np.zeros_like(t)
        mean = curves.mean(0)
        lo, hi = np.percentile(curves, [5, 95], axis=0)
        out = Out({"t": t, "adoption_mean": mean, "adoption_p05": lo, "adoption_p95": hi, "bass_mean_field": bass,
                   "max_abs_deviation_from_bass": float(np.max(np.abs(mean - bass))), "final_adoption_mean": float(mean[-1]),
                   "note": "deviations from the mean-field Bass curve quantify network clustering/locality effects"})
        out.visualizations.append(viz.band("Adoption (network, 5-95%)", t, mean, lo, hi, name="network mean",
                                           observed=(t[:: max(1, len(t) // 100)].tolist(), bass[:: max(1, len(t) // 100)].tolist())))
        return out

    # ------------------------------------------------------------------ temporal SI
    @algorithm("temporal_si", inputs=TemporalSIInputs, capabilities=["temporal_network_diffusion", "si_model"],
               backend="event-driven scan", deterministic=False, complexity="O(runs * E log E)",
               assumptions=["Instantaneous contacts; transmission with fixed probability per contact"])
    def temporal_si(self, p: TemporalSIInputs, ctx) -> Out:
        """SI spreading over a timestamped contact sequence, optionally contrasted with a time-shuffled null model."""
        tn = p.temporal
        if not tn.events or len(tn.events) > 500_000:
            raise InputValidationError("temporal network must have 1..500000 events")
        rng = ctx.rng()
        evs = sorted(((u, v, float(t)) for u, v, t in tn.events), key=lambda e: e[2])
        nodes = sorted(set(tn.nodes or []) | {e[0] for e in evs} | {e[1] for e in evs}, key=str)
        if p.seeds is not None and any(s not in nodes for s in p.seeds):
            raise InputValidationError("seed not in network")
        times = np.array([e[2] for e in evs])
        grid = np.linspace(times[0], times[-1], 200)

        def run_once(seq):
            inf = set(p.seeds) if p.seeds is not None else {nodes[int(rng.integers(len(nodes)))]}
            curve_t, curve_n = [seq[0][2]], [len(inf)]
            for u, v, t in seq:
                pairs = ((u, v),) if tn.directed else ((u, v), (v, u))
                for a, b in pairs:
                    if a in inf and b not in inf and rng.uniform() < p.transmission_probability:
                        inf.add(b)
                        curve_t.append(t)
                        curve_n.append(len(inf))
            idx = np.searchsorted(curve_t, grid, side="right") - 1
            return np.array(curve_n)[np.clip(idx, 0, None)] / len(nodes)

        real = np.array([run_once(evs) for _ in range(p.runs)])
        res: dict[str, Any] = {"t": grid, "prevalence_mean": real.mean(0), "final_prevalence_mean": float(real[:, -1].mean()),
                               "n_nodes": len(nodes)}
        out = Out(res)
        if p.shuffled_null:
            null = []
            for _ in range(p.runs):
                perm = rng.permutation(times)
                null.append(run_once(sorted(((u, v, float(t)) for (u, v, _), t in zip(evs, perm, strict=True)), key=lambda e: e[2])))
            null = np.array(null)
            res["null_shuffled_prevalence_mean"] = null.mean(0)
            res["null_final_prevalence_mean"] = float(null[:, -1].mean())
            res["temporal_order_effect"] = res["final_prevalence_mean"] - res["null_final_prevalence_mean"]
        series = {"observed order": res["prevalence_mean"]}
        if p.shuffled_null:
            series["time-shuffled null"] = res["null_shuffled_prevalence_mean"]
        out.visualizations.append(viz.line("SI on temporal network", grid, series, "t", "fraction infected"))
        out.check("prevalence_monotone", bool(np.all(np.diff(real, axis=1) >= 0)))
        return out

    # ------------------------------------------------------------------ multilayer
    @algorithm("multilayer_epidemic", inputs=MultilayerEpidemicInputs, capabilities=["multilayer_propagation", "multiplex_epidemics"],
               backend="numpy/scipy.sparse discrete-time", deterministic=False, complexity="O(runs * steps * sum_l m_l)",
               assumptions=["Multiplex: node states shared across layers; layers act as independent infection channels"])
    def multilayer_epidemic(self, p: MultilayerEpidemicInputs, ctx) -> Out:
        """SIR/SIS on a multiplex network with per-layer transmission rates and attribution of infections to layers."""
        layers = {k: v.to_networkx() for k, v in p.network.layers.items()}
        missing = set(layers) - set(p.beta)
        if missing:
            raise InputValidationError(f"beta missing for layers: {sorted(missing)}")
        nodes = sorted(set().union(*[set(G) for G in layers.values()]), key=str)
        n = len(nodes)
        if n > MAX_SIM_NODES:
            raise InputValidationError("too many nodes")
        mats = {}
        for k, G in layers.items():
            H = nx.Graph(G.to_undirected() if G.is_directed() else G)
            H.add_nodes_from(nodes)
            mats[k] = _adjacency(H, nodes)
        rng = ctx.rng()
        steps = int(np.ceil(p.t_final / p.dt))
        prev = np.zeros((p.runs, steps + 1))
        attrib = {k: 0.0 for k in layers}
        attack = np.zeros(p.runs)
        p_rec = 1 - np.exp(-p.gamma * p.dt)
        for r in range(p.runs):
            ctx.check_cancelled()
            st = _initial_state(n, rng, None, p.n_initial, None)
            prev[r, 0] = np.mean(st == I_)
            ever = st == I_
            for k in range(1, steps + 1):
                inf = (st == I_).astype(float)
                rates = {lk: p.beta[lk] * (M @ inf) for lk, M in mats.items()}
                tot = sum(rates.values())
                new = (st == S_) & (rng.uniform(size=n) < 1 - np.exp(-tot * p.dt))
                if new.any():
                    stack = np.array([rates[lk][new] for lk in mats])
                    cum = np.cumsum(stack, 0) / stack.sum(0)
                    pick = (rng.uniform(size=new.sum())[None, :] > cum).sum(0)
                    for li, lk in enumerate(mats):
                        attrib[lk] += float(np.sum(pick == li))
                rec = (st == I_) & (rng.uniform(size=n) < p_rec)
                st[rec] = S_ if p.model == "SIS" else R_
                st[new] = I_
                ever |= new
                prev[r, k] = np.mean(st == I_)
            attack[r] = ever.mean() if p.model == "SIR" else prev[r, -1]
        t = np.arange(steps + 1) * p.dt
        tot = sum(attrib.values())
        out = Out({"t": t, "prevalence_mean": prev.mean(0), "attack_rate_mean": float(attack.mean()), "attack_rates": attack,
                   "infections_by_layer_fraction": {k: (v / tot if tot else 0.0) for k, v in attrib.items()},
                   "layers": list(layers)})
        lo, hi = np.percentile(prev, [5, 95], axis=0)
        tt, m_, l_, h_ = downsample(t, prev.mean(0), lo, hi)
        out.visualizations.append(viz.band("Multiplex epidemic prevalence", tt, m_, l_, h_))
        out.visualizations.append(viz.bar("Infections attributed to layer", list(attrib), [attrib[k] / tot if tot else 0 for k in attrib], "fraction"))
        return out

    # ------------------------------------------------------------------ interventions
    @algorithm("intervention_comparison", inputs=InterventionInputs, capabilities=["intervention_analysis", "vaccination_strategies",
               "quarantine", "scenario_comparison"], backend="numpy/scipy.sparse discrete-time SIR/SEIR", deterministic=False,
               long_running=True, complexity="O(scenarios * runs * steps * m)",
               assumptions=["Common random seeds across scenarios (paired comparison)",
                            "Vaccination confers perfect immunity; quarantine removes all contacts of isolated nodes"])
    def intervention_comparison(self, p: InterventionInputs, ctx) -> Out:
        """Compare public-health intervention scenarios (random vs degree-targeted vaccination, contact reduction, quarantine)."""
        G0 = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        G0 = G0.to_undirected() if G0.is_directed() else G0
        nodes = list(G0.nodes())
        n = len(nodes)
        steps = int(np.ceil(p.t_final / p.dt))
        base_seed = int(ctx.rng().integers(0, 2**31 - 1))
        deg_order = np.argsort([-d for _, d in G0.degree(nodes)], kind="stable")
        rows, bands = [], {}
        for si, sc in enumerate(p.scenarios):
            ctx.check_cancelled()
            ctx.progress(si / len(p.scenarios), sc.name)
            attack, peak, peak_t, isolated = np.zeros(p.runs), np.zeros(p.runs), np.zeros(p.runs), []
            prev_all = np.zeros((p.runs, steps + 1))
            for r in range(p.runs):
                rng = np.random.default_rng([base_seed, r])  # common random numbers across scenarios
                G = G0
                if sc.remove_edges > 0:
                    edges = list(G0.edges())
                    keep = rng.uniform(size=len(edges)) >= sc.remove_edges
                    G = nx.Graph()
                    G.add_nodes_from(nodes)
                    G.add_edges_from(e for e, k in zip(edges, keep, strict=True) if k)
                A = _adjacency(G, nodes)
                immune = np.zeros(n, bool)
                if sc.vaccinate_degree > 0:
                    immune[deg_order[: int(round(sc.vaccinate_degree * n))]] = True
                if sc.vaccinate_random > 0:
                    immune[rng.choice(n, int(round(sc.vaccinate_random * n)), replace=False)] = True
                st0 = _initial_state(n, rng, None, p.n_initial, np.flatnonzero(immune),
                                     start_state=E_ if p.model == "SEIR" else I_)
                q = {"time": sc.quarantine_time, "compliance": sc.quarantine_compliance} if sc.quarantine_time is not None else None
                sched = (sc.transmission_reduction_time, sc.transmission_factor) if sc.transmission_reduction_time is not None else None
                counts, st, cum = simulate_discrete(A, p.model, p.beta, p.gamma, p.sigma, p.dt, steps, st0, rng, q, sched)
                prev_all[r] = counts[:, I_] / n
                attack[r] = cum / n
                peak[r] = prev_all[r].max()
                peak_t[r] = prev_all[r].argmax() * p.dt
                if q is not None:
                    isolated.append(q.get("isolated", 0))
            se = attack.std(ddof=1) / np.sqrt(p.runs) if p.runs > 1 else 0.0
            rows.append({"scenario": sc.name, "attack_rate_mean": float(attack.mean()), "attack_rate_ci95": [float(attack.mean() - 1.96 * se),
                         float(attack.mean() + 1.96 * se)], "peak_prevalence_mean": float(peak.mean()), "peak_time_mean": float(peak_t.mean()),
                         "nodes_immunised": int(round((sc.vaccinate_degree + sc.vaccinate_random) * n)),
                         "mean_isolated": float(np.mean(isolated)) if isolated else 0.0, "_attack": attack})
            bands[sc.name] = prev_all.mean(0)
        base = rows[0]
        for row in rows:
            a = row.pop("_attack")
            row["relative_reduction_vs_first"] = (1 - row["attack_rate_mean"] / base["attack_rate_mean"]) if base["attack_rate_mean"] > 0 else None
            row["_a"] = a
        b0 = rows[0].pop("_a")
        for row in rows[1:]:
            a = row.pop("_a")
            d = b0 - a
            row["paired_difference_vs_first"] = {"mean": float(d.mean()), "ci95": [float(d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                                                                              float(d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None]}
        t = np.arange(steps + 1) * p.dt
        out = Out({"scenarios": rows, "baseline": rows[0]["scenario"], "t": t, "mean_prevalence": bands,
                   "note": "Attack rate counts initial cases; paired differences use common random numbers (same seeds)."})
        out.check("attack_rates_in_unit_interval", all(0 <= r_["attack_rate_mean"] <= 1 for r_ in rows))
        out.visualizations.append(viz.bar("Mean attack rate by scenario", [r_["scenario"] for r_ in rows],
                                          [r_["attack_rate_mean"] for r_ in rows], "attack rate"))
        tt, *ys = downsample(t, *bands.values())
        out.visualizations.append(viz.line("Mean prevalence by scenario", tt, dict(zip(bands, ys, strict=True)), "t", "prevalence"))
        out.visualizations.append(viz.table("Scenario comparison", ["scenario", "attack rate", "peak prevalence", "peak time"],
                                            [[r_["scenario"], r_["attack_rate_mean"], r_["peak_prevalence_mean"], r_["peak_time_mean"]] for r_ in rows]))
        out.warnings.append("Scenario outputs are model-conditional comparisons for planning, not forecasts.")
        return out
