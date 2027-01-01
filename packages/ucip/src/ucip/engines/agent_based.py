"""Engine 09 — Agent-Based Modelling Engine.

Simulated *scientific* agents (individuals, particles, cells, voters, organisms) following explicit local rules —
not LLM software agents. Models: Schelling segregation (numpy and Mesa backends), Vicsek/Boids flocking, opinion
dynamics on networks (DeGroot, Deffuant, voter), individual-based predator-prey, cellular automata (elementary and
Life-like), Moran evolutionary dynamics (well-mixed and on graphs), Nowak-May spatial prisoner's dilemma, and a batch
experiment runner with replications.
"""

from __future__ import annotations

import itertools
from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import Field
from scipy import stats
from scipy.signal import convolve2d
from scipy.spatial import cKDTree

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.core.systems import GraphInput
from ucip.engines._shared import build_graph

AGENT_NOTE = "Simulated scientific agents following explicit local rules; these are NOT LLM/software agents."
MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    ci = stats.binomtest(k, n).proportion_ci(level, method="wilson")
    return float(ci.low), float(ci.high)


# ============================================================================ inputs
class SchellingInputs(Inputs):
    size: int = Field(40, ge=5, le=200, description="grid side length (torus)")
    density: float = Field(0.9, gt=0, lt=1, description="fraction of occupied cells")
    fraction_a: float = Field(0.5, gt=0, lt=1)
    threshold: float = Field(0.5, ge=0, le=1, description="minimum fraction of similar neighbours to be satisfied")
    steps: int = Field(50, ge=1, le=2000)
    scheduling: Literal["synchronous", "asynchronous"] = "synchronous"
    move_rule: Literal["random_empty", "random_satisfying"] = "random_empty"
    backend: Literal["numpy", "mesa"] = "numpy"
    block_size: int = Field(5, ge=2, le=50, description="block size for the dissimilarity index")


class FlockingInputs(Inputs):
    model: Literal["vicsek", "boids"] = "vicsek"
    n_agents: int = Field(300, ge=2, le=20_000)
    box_size: float = Field(10.0, gt=0)
    radius: float = Field(1.0, gt=0)
    speed: float = Field(0.03, gt=0)
    noise: float = Field(0.5, ge=0, le=2 * np.pi, description="Vicsek eta (angular noise width) / Boids noise std")
    noise_sweep: list[float] | None = Field(None, max_length=40)
    steps: int = Field(300, ge=1, le=10_000)
    separation_weight: float = 0.05
    alignment_weight: float = 0.05
    cohesion_weight: float = 0.005
    separation_radius: float = Field(0.3, gt=0)


class OpinionInputs(Inputs):
    model: Literal["degroot", "deffuant", "voter"] = "degroot"
    graph: GraphInput | None = None
    n: int = Field(100, ge=2, le=20_000, description="agents when no graph is given (complete graph for DeGroot/Deffuant; ER otherwise)")
    initial_opinions: list[float] | None = None
    self_weight: float = Field(1.0, ge=0, description="DeGroot self-loop weight")
    confidence: float = Field(0.2, gt=0, le=1, description="Deffuant epsilon")
    convergence_rate: float = Field(0.5, gt=0, le=0.5, description="Deffuant mu")
    n_states: int = Field(2, ge=2, le=50, description="voter model opinions")
    steps: int = Field(200, ge=1, le=1_000_000, description="DeGroot iterations / sweeps for Deffuant & voter")
    scheduling: Literal["synchronous", "asynchronous"] = "synchronous"
    tolerance: float = Field(1e-6, gt=0)


class PredatorPreyInputs(Inputs):
    size: int = Field(51, ge=5, le=300)
    initial_prey: int = Field(100, ge=0, le=20_000)
    initial_predators: int = Field(50, ge=0, le=20_000)
    prey_reproduction: float = Field(0.04, ge=0, le=1)
    predator_reproduction: float = Field(0.05, ge=0, le=1)
    predator_gain: float = Field(20.0, ge=0)
    prey_gain: float = Field(4.0, ge=0, description="energy prey gain from grass")
    grass_regrowth: int = Field(30, ge=1, le=1000)
    steps: int = Field(300, ge=1, le=5000)
    max_population: int = Field(20_000, ge=100, le=50_000)


class CAInputs(Inputs):
    kind: Literal["elementary", "life"] = "elementary"
    rule: int = Field(30, ge=0, le=255, description="Wolfram rule (elementary)")
    life_rule: str = Field("B3/S23", max_length=20, description="Life-like rule string")
    width: int = Field(101, ge=3, le=2000)
    height: int = Field(50, ge=3, le=500, description="grid height (life)")
    steps: int = Field(50, ge=1, le=5000)
    initial: Literal["single", "random", "cells", "pattern"] = "single"
    density: float = Field(0.5, ge=0, le=1)
    cells: list[tuple[int, int]] | None = Field(None, description="live cells (row, col) for life, or [0, col] for elementary")
    pattern: Literal["blinker", "block", "glider", "beehive", "toad", "beacon"] | None = None
    boundary: Literal["periodic", "fixed"] = "periodic"
    return_history: bool = True


class MoranInputs(Inputs):
    population: int = Field(20, ge=2, le=10_000)
    fitness: float = Field(1.5, gt=0, description="relative fitness r of the mutant")
    initial_mutants: int = Field(1, ge=1)
    runs: int = Field(2000, ge=1, le=200_000)
    graph: GraphInput | None = Field(None, description="optional population structure (birth-death on graph)")


class PDInputs(Inputs):
    size: int = Field(50, ge=5, le=300)
    temptation: float = Field(1.85, ge=0, description="b: payoff for defecting against a cooperator")
    initial_cooperators: float = Field(0.9, ge=0, le=1)
    steps: int = Field(100, ge=1, le=5000)
    scheduling: Literal["synchronous", "asynchronous"] = "synchronous"
    self_interaction: bool = True


class BatchInputs(Inputs):
    algorithm: Literal["schelling", "flocking", "opinion_dynamics", "predator_prey", "moran_process",
                       "spatial_prisoners_dilemma", "cellular_automaton"]
    base_parameters: dict[str, Any] = {}
    grid: dict[str, list[Any]] = Field(default_factory=dict, max_length=4)
    replications: int = Field(5, ge=1, le=500)
    metric: str = Field(..., description="dotted path to a scalar output, e.g. 'final_segregation'")
    max_runs: int = Field(500, ge=1, le=2000)


# ============================================================================ engine
class AgentBasedEngine(Engine):
    id = "agent_based"
    number = 9
    name = "Agent-Based Modelling Engine"
    description = ("Agent-based and individual-based simulation of scientific agents (people, animals, particles, cells, "
                   "voters) with explicit local rules: Schelling segregation, Vicsek/Boids flocking, opinion dynamics, "
                   "predator-prey, cellular automata, Moran evolutionary dynamics, spatial prisoner's dilemma and batch "
                   "experiments. " + AGENT_NOTE)
    subsystem = "simulation"
    domains = ["social science", "ecology", "evolutionary biology", "collective behaviour", "complex systems", "physics"]
    primary_packages = ["numpy", "scipy", "networkx"]
    optional_packages = ["mesa (Schelling backend)", "agentpy", "NetLogo (pyNetLogo)", "repast4py"]
    data_modalities = ["grids", "particle trajectories", "graphs", "time series"]
    assumptions = [AGENT_NOTE, "Periodic (torus) boundaries unless stated", "Discrete time steps"]
    limitations = [
        "Models are canonical/stylised; calibration to empirical data is out of scope here.",
        "Python-level loops bound asynchronous updates to moderate sizes (Field limits).",
        "Mesa backend is provided for Schelling only.",
    ]
    planned = ["Mesa backends for the remaining models", "GPU/vectorised large-scale ABMs", "pattern-oriented calibration (ABC)"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Seeded Schelling runs are reproducible and segregation increases from the random initial state; Moran "
                 "fixation probability matches (1-1/r)/(1-1/r^N); Game-of-Life blinker/block/glider periods; rule 90 Sierpinski counts.")

    # ------------------------------------------------------------------ schelling
    @staticmethod
    def _seg_metrics(grid: np.ndarray, block: int) -> dict[str, float]:
        occ = grid > 0
        same = np.zeros(grid.shape)
        tot = np.zeros(grid.shape)
        for dy, dx in MOORE:
            nb = np.roll(np.roll(grid, dy, 0), dx, 1)
            tot += nb > 0
            same += (nb == grid) & (nb > 0)
        frac = np.divide(same, tot, out=np.ones_like(same), where=tot > 0)
        has = occ & (tot > 0)
        L = grid.shape[0]
        nb_ = L // block
        A = (grid[: nb_ * block, : nb_ * block] == 1).reshape(nb_, block, nb_, block).sum((1, 3)).ravel()
        B = (grid[: nb_ * block, : nb_ * block] == 2).reshape(nb_, block, nb_, block).sum((1, 3)).ravel()
        D = 0.5 * np.sum(np.abs(A / max(A.sum(), 1) - B / max(B.sum(), 1)))
        return {"similar_neighbor_fraction": float(frac[has].mean()) if has.any() else 1.0, "dissimilarity_index": float(D),
                "_frac": frac, "_tot": tot}

    @algorithm("schelling", inputs=SchellingInputs, capabilities=["schelling_segregation", "agent_based_models", "spatial_abm"],
               backend="numpy | mesa", deterministic=False, complexity="O(steps * L^2)",
               assumptions=["Moore neighbourhood on a torus", "Agents with no occupied neighbours are satisfied"],
               references=["Schelling 1971, J. Math. Sociol. 1:143"])
    def schelling(self, p: SchellingInputs, ctx) -> Out:
        """Schelling segregation: unhappy agents relocate; reports segregation indices and unhappiness over time."""
        rng = ctx.rng()
        L = p.size
        if p.backend == "mesa":
            return self._schelling_mesa(p, ctx, rng)
        cells = L * L
        n_occ = int(round(p.density * cells))
        n_a = int(round(p.fraction_a * n_occ))
        flat = np.zeros(cells, dtype=np.int8)
        perm = rng.permutation(cells)
        flat[perm[:n_a]] = 1
        flat[perm[n_a:n_occ]] = 2
        grid = flat.reshape(L, L)
        hist_seg, hist_unhappy, hist_D = [], [], []
        initial_grid = grid.copy()

        def local_frac(g, y, x, kind):
            s = t = 0
            for dy, dx in MOORE:
                v = g[(y + dy) % L, (x + dx) % L]
                if v:
                    t += 1
                    s += v == kind
            return 1.0 if t == 0 else s / t

        def target(g, kind, empties):
            if p.move_rule == "random_satisfying":
                for _ in range(30):
                    c = empties[int(rng.integers(len(empties)))]
                    if local_frac(g, c // L, c % L, kind) >= p.threshold:
                        return c
            return empties[int(rng.integers(len(empties)))]

        moves_total = 0
        for step in range(p.steps + 1):
            m = self._seg_metrics(grid, p.block_size)
            unhappy = (grid > 0) & (m["_frac"] < p.threshold)
            hist_seg.append(m["similar_neighbor_fraction"])
            hist_D.append(m["dissimilarity_index"])
            hist_unhappy.append(float(unhappy.sum() / max(1, n_occ)))
            if step == p.steps or not unhappy.any():
                break
            ctx.check_cancelled()
            ctx.progress(step / p.steps, "schelling")
            empties = list(np.flatnonzero(grid.ravel() == 0))
            epos = {c: i for i, c in enumerate(empties)}
            g = grid.ravel()

            def move(src, empties=empties, epos=epos, g=g):
                kind = g[src]
                dst = target(grid, kind, empties)
                g[dst], g[src] = kind, 0
                i = epos.pop(dst)
                empties[i] = src
                epos[src] = i

            if p.scheduling == "synchronous":
                movers = rng.permutation(np.flatnonzero(unhappy.ravel()))
                for src in movers:
                    move(int(src))
                moves_total += len(movers)
            else:
                for _ in range(n_occ):
                    src = int(rng.integers(cells))
                    while g[src] == 0:  # rejection-sample a random agent
                        src = int(rng.integers(cells))
                    if local_frac(grid, src // L, src % L, g[src]) < p.threshold:
                        move(src)
                        moves_total += 1
        out = Out({"backend": "numpy", "steps_run": len(hist_seg) - 1, "similar_neighbor_fraction": hist_seg,
                   "dissimilarity_index": hist_D, "unhappy_fraction": hist_unhappy, "initial_segregation": hist_seg[0],
                   "final_segregation": hist_seg[-1], "final_unhappy_fraction": hist_unhappy[-1], "moves": moves_total,
                   "converged": hist_unhappy[-1] == 0.0, "final_grid": grid, "initial_grid": initial_grid,
                   "grid_legend": {"0": "empty", "1": "group A", "2": "group B"}, "agent_note": AGENT_NOTE})
        out.check("population_conserved", int((grid == 1).sum()) == n_a and int((grid == 2).sum()) == n_occ - n_a)
        out.check("segregation_increased", hist_seg[-1] >= hist_seg[0], {"initial": hist_seg[0], "final": hist_seg[-1]}, severity="warning")
        out.visualizations.append(viz.line("Schelling dynamics", list(range(len(hist_seg))),
                                           {"similar-neighbour fraction": hist_seg, "unhappy fraction": hist_unhappy,
                                            "dissimilarity index": hist_D}, "step", "value"))
        out.visualizations.append(viz.heatmap("Final grid", grid.tolist(), colorscale="Viridis"))
        return out

    def _schelling_mesa(self, p: SchellingInputs, ctx, rng) -> Out:
        import mesa
        from mesa.discrete_space import CellAgent, OrthogonalMooreGrid

        thr = p.threshold

        class SchellingAgent(CellAgent):
            def __init__(self, model, cell, kind):
                super().__init__(model)
                self.cell = cell
                self.kind = kind

            def step(self):
                nb = list(self.cell.neighborhood.agents)
                if nb and sum(a.kind == self.kind for a in nb) / len(nb) < thr:
                    self.cell = self.model.grid.select_random_empty_cell()
                    self.model.moves += 1

        class SchellingModel(mesa.Model):
            def __init__(self, seed):
                super().__init__(rng=seed)
                self.moves = 0
                self.grid = OrthogonalMooreGrid((p.size, p.size), torus=True, capacity=1, random=self.random)
                cells = list(self.grid.all_cells)
                self.random.shuffle(cells)
                n_occ = int(round(p.density * len(cells)))
                n_a = int(round(p.fraction_a * n_occ))
                for i, c in enumerate(cells[:n_occ]):
                    SchellingAgent(self, c, 1 if i < n_a else 2)

            def step(self):
                self.agents.shuffle_do("step")

            def array(self):
                g = np.zeros((p.size, p.size), dtype=np.int8)
                for a in self.agents:
                    g[a.cell.coordinate] = a.kind
                return g

        model = SchellingModel(int(rng.integers(0, 2**31 - 1)))
        seg, unh = [], []
        for step in range(p.steps + 1):
            g = model.array()
            m = self._seg_metrics(g, p.block_size)
            u = float(((g > 0) & (m["_frac"] < thr)).sum() / max(1, (g > 0).sum()))
            seg.append(m["similar_neighbor_fraction"])
            unh.append(u)
            if step == p.steps or u == 0:
                break
            ctx.check_cancelled()
            model.step()
        out = Out({"backend": "mesa", "mesa_version": mesa.__version__, "scheduling": "asynchronous (random activation)",
                   "steps_run": len(seg) - 1, "similar_neighbor_fraction": seg, "unhappy_fraction": unh,
                   "initial_segregation": seg[0], "final_segregation": seg[-1], "final_unhappy_fraction": unh[-1],
                   "moves": model.moves, "final_grid": model.array(), "agent_note": AGENT_NOTE})
        out.check("segregation_increased", seg[-1] >= seg[0], severity="warning")
        out.visualizations.append(viz.line("Schelling (Mesa)", list(range(len(seg))), {"similar-neighbour fraction": seg, "unhappy": unh},
                                           "step", "value"))
        return out

    # ------------------------------------------------------------------ flocking
    def _flock_run(self, p: FlockingInputs, noise: float, rng, keep_traj: bool):
        N, Lb = p.n_agents, p.box_size
        pos = rng.uniform(0, Lb, (N, 2))
        th = rng.uniform(-np.pi, np.pi, N)
        vel = p.speed * np.column_stack([np.cos(th), np.sin(th)])
        order = []
        for _ in range(p.steps):
            tree = cKDTree(pos, boxsize=Lb)
            pairs = tree.query_pairs(p.radius, output_type="ndarray")
            i, j = (pairs[:, 0], pairs[:, 1]) if len(pairs) else (np.array([], int), np.array([], int))
            if p.model == "vicsek":
                s, c = np.sin(th), np.cos(th)
                S, C = s.copy(), c.copy()
                np.add.at(S, i, s[j])
                np.add.at(S, j, s[i])
                np.add.at(C, i, c[j])
                np.add.at(C, j, c[i])
                th = np.arctan2(S, C) + noise * rng.uniform(-0.5, 0.5, N)
                vel = p.speed * np.column_stack([np.cos(th), np.sin(th)])
            else:
                d = pos[j] - pos[i]
                d -= Lb * np.round(d / Lb)
                cnt = np.zeros(N)
                np.add.at(cnt, i, 1)
                np.add.at(cnt, j, 1)
                vsum = np.zeros((N, 2))
                np.add.at(vsum, i, vel[j])
                np.add.at(vsum, j, vel[i])
                dsum = np.zeros((N, 2))
                np.add.at(dsum, i, d)
                np.add.at(dsum, j, -d)
                dist = np.linalg.norm(d, axis=1)
                close = dist < p.separation_radius
                rep = np.zeros((N, 2))
                w = np.where(close, 1 / np.maximum(dist, 1e-9) ** 2, 0)[:, None] * d
                np.add.at(rep, i, -w)
                np.add.at(rep, j, w)
                has = cnt > 0
                align = np.where(has[:, None], vsum / np.maximum(cnt, 1)[:, None] - vel, 0)
                coh = np.where(has[:, None], dsum / np.maximum(cnt, 1)[:, None], 0)
                vel = vel + p.alignment_weight * align + p.cohesion_weight * coh + p.separation_weight * rep * p.speed \
                    + noise * p.speed * 0.1 * rng.normal(size=(N, 2))
                sp = np.linalg.norm(vel, axis=1, keepdims=True)
                vel = vel / np.maximum(sp, 1e-12) * np.clip(sp, 0.5 * p.speed, 2 * p.speed)
                th = np.arctan2(vel[:, 1], vel[:, 0])
            pos = (pos + vel) % Lb
            u = vel / np.maximum(np.linalg.norm(vel, axis=1, keepdims=True), 1e-12)
            order.append(float(np.linalg.norm(u.mean(0))))
        return np.array(order), pos, th

    @algorithm("flocking", inputs=FlockingInputs, capabilities=["flocking", "vicsek_model", "boids", "collective_motion"],
               backend="numpy + scipy.spatial.cKDTree (periodic)", deterministic=False, complexity="O(steps * N log N)",
               references=["Vicsek et al. 1995, PRL 75:1226", "Reynolds 1987"])
    def flocking(self, p: FlockingInputs, ctx) -> Out:
        """Vicsek or Boids collective motion; polarisation order parameter vs time and (optionally) vs noise."""
        rng = ctx.rng()
        order, pos, th = self._flock_run(p, p.noise, rng, True)
        half = len(order) // 2
        res: dict[str, Any] = {"model": p.model, "order_parameter": order, "order_steady_mean": float(order[half:].mean()),
                               "order_steady_std": float(order[half:].std()), "density": p.n_agents / p.box_size**2,
                               "final_positions": pos, "final_headings": th, "random_baseline": 1 / np.sqrt(p.n_agents),
                               "agent_note": AGENT_NOTE}
        out = Out(res)
        if p.noise_sweep:
            va = []
            for k, eta in enumerate(p.noise_sweep):
                ctx.check_cancelled()
                ctx.progress(k / len(p.noise_sweep), f"noise={eta}")
                o, _, _ = self._flock_run(p, float(eta), rng, False)
                va.append(float(o[len(o) // 2:].mean()))
            res["sweep"] = {"noise": p.noise_sweep, "order_parameter": va}
            out.visualizations.append(viz.line("Order parameter vs noise", p.noise_sweep, {"v_a": va}, "noise", "order", mode="lines+markers"))
        out.check("order_in_unit_interval", bool(np.all((order >= 0) & (order <= 1 + 1e-9))))
        out.visualizations.append(viz.line("Polarisation", list(range(len(order))), {"v_a": order}, "step", "order parameter"))
        out.visualizations.append(viz.scatter("Final configuration", pos[:, 0], pos[:, 1], color=np.mod(th, 2 * np.pi), xlabel="x", ylabel="y"))
        return out

    # ------------------------------------------------------------------ opinions
    @algorithm("opinion_dynamics", inputs=OpinionInputs, capabilities=["opinion_dynamics", "degroot", "bounded_confidence",
               "voter_model", "network_agents"], backend="numpy/scipy.sparse", deterministic=False,
               complexity="DeGroot O(steps m); Deffuant/voter O(steps * n)",
               references=["DeGroot 1974", "Deffuant et al. 2000", "Holley & Liggett 1975"])
    def opinion_dynamics(self, p: OpinionInputs, ctx) -> Out:
        """Network opinion dynamics: DeGroot averaging (consensus prediction), Deffuant bounded confidence, voter model."""
        rng = ctx.rng()
        if p.graph is not None:
            G = build_graph(p.graph, max_nodes=20_000)
        elif p.model == "voter":
            G = nx.gnp_random_graph(p.n, min(1.0, 6 / p.n), seed=int(rng.integers(0, 2**31 - 1)))
        else:
            if p.n > 3000:
                raise InputValidationError("complete graph limited to 3000 agents; pass a sparse graph")
            G = nx.complete_graph(p.n)
        nodes = list(G.nodes())
        n = len(nodes)
        out = Out({"model": p.model, "n_agents": n, "agent_note": AGENT_NOTE})
        if p.initial_opinions is not None:
            x0 = np.asarray(p.initial_opinions, dtype=float)
            if len(x0) != n:
                raise InputValidationError(f"initial_opinions must have {n} values")
        elif p.model == "voter":
            x0 = rng.integers(0, p.n_states, n).astype(float)
        else:
            x0 = rng.uniform(0, 1, n)
        x = x0.copy()
        rec_every = max(1, p.steps // 200)
        traj_idx = rng.choice(n, min(n, 30), replace=False)
        traj, ts = [x[traj_idx].copy()], [0]
        if p.model == "degroot":
            import scipy.sparse as sps

            if p.scheduling == "asynchronous" and n > 2000:
                raise InputValidationError("asynchronous DeGroot limited to 2000 agents")
            A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", dtype=float, format="csr")
            W = sps.csr_matrix(A) + p.self_weight * sps.identity(n, format="csr")
            rs = np.asarray(W.sum(1)).ravel()
            if np.any(rs == 0):
                raise InputValidationError("agents with no neighbours and zero self-weight")
            W = sps.diags(1 / rs) @ W
            it = 0
            Wd = None
            for it in range(1, p.steps + 1):
                if p.scheduling == "synchronous":
                    xn = W @ x
                else:
                    xn = x.copy()
                    Wd = Wd if it > 1 else W.toarray()
                    for i in rng.integers(0, n, n):
                        xn[i] = Wd[i] @ xn
                delta = float(np.max(np.abs(xn - x)))
                x = xn
                if it % rec_every == 0:
                    traj.append(x[traj_idx].copy())
                    ts.append(it)
                if delta < p.tolerance:
                    break
            res = {"final_opinions": x, "iterations": it, "spread_final": float(x.max() - x.min()),
                   "weight_convention": "x_i <- sum_j W_ij x_j with W = row-normalised (A + self_weight I); edge i->j means i listens to j",
                   "consensus": bool(x.max() - x.min() < 1e-3)}
            if n <= 2000:
                ev, V = np.linalg.eig(W.T.toarray())
                k = int(np.argmin(np.abs(ev - 1)))
                pi = np.real(V[:, k])
                pi = pi / pi.sum()
                if p.scheduling == "synchronous":
                    res["consensus_prediction"] = float(pi @ x0)
                    res["influence_weights"] = {str(nodes[i]): float(pi[i]) for i in range(n)}
                    if res["consensus"]:
                        out.check("consensus_matches_left_eigenvector", abs(np.mean(x) - pi @ x0) < 1e-3,
                                  {"simulated": float(np.mean(x)), "predicted": float(pi @ x0)})
        elif p.model == "deffuant":
            U = G.to_undirected() if G.is_directed() else G
            idx = {v: i for i, v in enumerate(nodes)}
            E = np.array([[idx[u], idx[v]] for u, v in U.edges()], dtype=int)
            if len(E) == 0:
                raise InputValidationError("graph has no edges")
            per = len(E) if p.scheduling == "synchronous" else n
            for s in range(1, p.steps + 1):
                ctx.check_cancelled()
                pick = E[rng.integers(0, len(E), per)]
                flip = rng.uniform(size=per) < 0.5
                pick[flip] = pick[flip][:, ::-1]
                for i, j in pick:
                    d = x[j] - x[i]
                    if abs(d) < p.confidence:
                        x[i] += p.convergence_rate * d
                        x[j] -= p.convergence_rate * d
                if s % rec_every == 0:
                    traj.append(x[traj_idx].copy())
                    ts.append(s)
            xs = np.sort(x)
            gaps = np.diff(xs) > p.confidence / 2
            clusters = np.split(xs, np.flatnonzero(gaps) + 1)
            big = [c for c in clusters if len(c) >= max(2, 0.01 * n)]
            res = {"final_opinions": x, "n_clusters": len(clusters), "n_major_clusters": len(big),
                   "cluster_centers": [float(c.mean()) for c in clusters], "cluster_sizes": [len(c) for c in clusters],
                   "mean_field_cluster_estimate": float(np.floor(1 / (2 * p.confidence))),
                   "note": "complete-graph heuristic: ~floor(1/(2 eps)) major clusters"}
            out.check("opinion_mean_conserved", abs(x.mean() - x0.mean()) < 1e-9)
        else:
            idx = {v: i for i, v in enumerate(nodes)}
            nb = [np.array([idx[u] for u in G.neighbors(v)], dtype=int) for v in nodes]
            if any(len(a) == 0 for a in nb):
                out.warnings.append("isolated agents never change opinion")
            s = 0
            consensus_step = None
            for s in range(1, p.steps + 1):
                if s % 100 == 0:
                    ctx.check_cancelled()
                if p.scheduling == "synchronous":
                    choice = np.array([a[int(rng.integers(len(a)))] if len(a) else i for i, a in enumerate(nb)])
                    x = x[choice]
                else:
                    for i in rng.integers(0, n, n):
                        if len(nb[i]):
                            x[i] = x[nb[i][int(rng.integers(len(nb[i])))]]
                if s % rec_every == 0:
                    traj.append(x[traj_idx].copy())
                    ts.append(s)
                if np.all(x == x[0]):
                    consensus_step = s
                    break
            counts = np.bincount(x.astype(int), minlength=p.n_states)
            res = {"final_opinions": x.astype(int), "opinion_counts": counts, "consensus": consensus_step is not None,
                   "consensus_sweeps": consensus_step, "winning_opinion": int(x[0]) if consensus_step else None}
        out.outputs.update(res)
        T = np.array(traj)
        out.visualizations.append(viz.line("Opinion trajectories (sample)", ts, {f"agent {int(i)}": T[:, k] for k, i in enumerate(traj_idx[:15])},
                                           "step", "opinion"))
        out.visualizations.append(viz.histogram("Final opinions", np.asarray(res["final_opinions"], float).tolist(), 40))
        return out

    # ------------------------------------------------------------------ predator-prey
    @algorithm("predator_prey", inputs=PredatorPreyInputs, capabilities=["population_dynamics", "predator_prey",
               "individual_based_model"], backend="numpy", deterministic=False, complexity="O(steps * (prey + predators))",
               references=["Wilensky 1997, NetLogo Wolf Sheep Predation"],
               assumptions=["Random-walk movement on a torus; energy budgets; grass regrowth delay"])
    def predator_prey(self, p: PredatorPreyInputs, ctx) -> Out:
        """Individual-based predator-prey (wolf-sheep-grass) model on a grid with energy budgets and stochastic reproduction."""
        rng = ctx.rng()
        L = p.size
        grass = rng.integers(0, p.grass_regrowth, (L, L))  # 0 = grown
        grass[rng.uniform(size=(L, L)) < 0.5] = 0
        prey = rng.integers(0, L, (p.initial_prey, 2))
        prey_e = rng.uniform(0, 2 * p.prey_gain, p.initial_prey)
        pred = rng.integers(0, L, (p.initial_predators, 2))
        pred_e = rng.uniform(0, 2 * p.predator_gain, p.initial_predators)
        moves = np.array(MOORE)
        H = {"prey": [len(prey)], "predators": [len(pred)], "grass": [float((grass == 0).mean())]}
        capped = False
        for step in range(p.steps):
            if step % 20 == 0:
                ctx.check_cancelled()
                ctx.progress(step / p.steps, "predator-prey")
            if len(prey):
                prey = (prey + moves[rng.integers(0, 8, len(prey))]) % L
                prey_e -= 1
                order = rng.permutation(len(prey))
                cell = prey[order, 0] * L + prey[order, 1]
                _, first = np.unique(cell, return_index=True)
                eaters = order[first]
                ok = grass.ravel()[cell[first]] == 0
                eaters = eaters[ok]
                prey_e[eaters] += p.prey_gain
                g = grass.ravel()
                g[prey[eaters, 0] * L + prey[eaters, 1]] = p.grass_regrowth
            if len(pred):
                pred = (pred + moves[rng.integers(0, 8, len(pred))]) % L
                pred_e -= 1
                if len(prey):
                    cells: dict[int, list[int]] = {}
                    for i, c in enumerate((prey[:, 0] * L + prey[:, 1]).tolist()):
                        cells.setdefault(c, []).append(i)
                    dead = []
                    for w in rng.permutation(len(pred)):
                        c = int(pred[w, 0] * L + pred[w, 1])
                        lst = cells.get(c)
                        if lst:
                            dead.append(lst.pop(int(rng.integers(len(lst)))))
                            pred_e[w] += p.predator_gain
                    if dead:
                        keep = np.ones(len(prey), bool)
                        keep[dead] = False
                        prey, prey_e = prey[keep], prey_e[keep]
            alive = prey_e >= 0
            prey, prey_e = prey[alive], prey_e[alive]
            alive = pred_e >= 0
            pred, pred_e = pred[alive], pred_e[alive]
            br = rng.uniform(size=len(prey)) < p.prey_reproduction
            prey_e[br] /= 2
            prey, prey_e = np.vstack([prey, prey[br]]), np.concatenate([prey_e, prey_e[br]])
            br = rng.uniform(size=len(pred)) < p.predator_reproduction
            pred_e[br] /= 2
            pred, pred_e = np.vstack([pred, pred[br]]), np.concatenate([pred_e, pred_e[br]])
            grass = np.maximum(grass - 1, 0)
            H["prey"].append(len(prey))
            H["predators"].append(len(pred))
            H["grass"].append(float((grass == 0).mean()))
            if len(prey) > p.max_population or len(pred) > p.max_population:
                capped = True
                break
        out = Out({"time": list(range(len(H["prey"]))), "prey": H["prey"], "predators": H["predators"], "grass_fraction": H["grass"],
                   "prey_extinct": H["prey"][-1] == 0, "predators_extinct": H["predators"][-1] == 0,
                   "stopped_at_population_cap": capped, "agent_note": AGENT_NOTE})
        if capped:
            out.warnings.append("population exceeded max_population; simulation stopped early")
        if min(H["prey"]) > 0 and min(H["predators"]) > 0 and len(H["prey"]) > 20:
            a = np.asarray(H["prey"], float) - np.mean(H["prey"])
            b = np.asarray(H["predators"], float) - np.mean(H["predators"])
            lags = range(0, min(100, len(a) // 2))
            cc = [float(np.corrcoef(a[: len(a) - k], b[k:])[0, 1]) for k in lags]
            out.outputs["predator_lag_of_max_crosscorrelation"] = int(np.argmax(cc))
        out.check("non_negative_populations", min(H["prey"]) >= 0 and min(H["predators"]) >= 0)
        out.visualizations.append(viz.line("Populations", out.outputs["time"], {"prey": H["prey"], "predators": H["predators"]}, "step", "count"))
        out.visualizations.append(viz.line("Phase plane", H["prey"], {"predators": H["predators"]}, "prey", "predators"))
        return out

    # ------------------------------------------------------------------ cellular automata
    PATTERNS = {"blinker": [(0, 0), (0, 1), (0, 2)], "block": [(0, 0), (0, 1), (1, 0), (1, 1)],
                "glider": [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)], "beehive": [(0, 1), (0, 2), (1, 0), (1, 3), (2, 1), (2, 2)],
                "toad": [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)],
                "beacon": [(0, 0), (0, 1), (1, 0), (2, 3), (3, 2), (3, 3)]}

    @algorithm("cellular_automaton", inputs=CAInputs, capabilities=["cellular_automata", "elementary_ca", "game_of_life",
               "period_detection"], backend="numpy/scipy.signal", deterministic=False, complexity="O(steps * cells)",
               references=["Wolfram 1983", "Gardner 1970 (Conway's Game of Life)"])
    def cellular_automaton(self, p: CAInputs, ctx) -> Out:
        """Elementary (Wolfram rule 0-255) or Life-like 2-D cellular automata with period / still-life / spaceship detection."""
        rng = ctx.rng()
        if p.kind == "elementary":
            x = np.zeros(p.width, dtype=np.int8)
            if p.initial == "single":
                x[p.width // 2] = 1
            elif p.initial == "random":
                x = (rng.uniform(size=p.width) < p.density).astype(np.int8)
            elif p.initial == "cells":
                for _, c in p.cells or []:
                    x[c % p.width] = 1
            else:
                raise InputValidationError("patterns are available for life only")
            table = np.array([(p.rule >> k) & 1 for k in range(8)], dtype=np.int8)
            hist = [x.copy()]
            seen = {x.tobytes(): 0}
            period = None
            for t in range(1, p.steps + 1):
                if p.boundary == "periodic":
                    left, right = np.roll(x, 1), np.roll(x, -1)
                else:
                    left, right = np.concatenate([[0], x[:-1]]), np.concatenate([x[1:], [0]])
                x = table[4 * left + 2 * x + right]
                hist.append(x.copy())
                key = x.tobytes()
                if period is None and key in seen:
                    period = {"first_occurrence": seen[key], "period": t - seen[key]}
                seen.setdefault(key, t)
            H = np.array(hist)
            out = Out({"kind": "elementary", "rule": p.rule, "rule_table": {f"{k:03b}": int(table[k]) for k in range(7, -1, -1)},
                       "population": H.sum(1), "density_final": float(H[-1].mean()), "cycle": period,
                       "history": H if p.return_history else None})
            out.check("binary_states", bool(np.isin(H, (0, 1)).all()))
            out.visualizations.append(viz.heatmap(f"Rule {p.rule}", H[:500].tolist(), colorscale="Greys"))
            return out
        rule = p.life_rule.upper().replace(" ", "")
        try:
            b, s = rule.split("/")
            births = {int(c) for c in b.lstrip("B")}
            survive = {int(c) for c in s.lstrip("S")}
        except ValueError:
            raise InputValidationError("life_rule must look like 'B3/S23'") from None
        if not (births | survive) <= set(range(9)):
            raise InputValidationError("rule digits must be 0-8")
        Hh, W = p.height, p.width
        if W * Hh > 1_000_000:
            raise InputValidationError("grid too large")
        g = np.zeros((Hh, W), dtype=np.int8)
        if p.initial == "random":
            g = (rng.uniform(size=(Hh, W)) < p.density).astype(np.int8)
        elif p.initial == "single":
            g[Hh // 2, W // 2] = 1
        else:
            cells = self.PATTERNS[p.pattern] if p.initial == "pattern" and p.pattern else (p.cells or [])
            if p.initial == "pattern" and not p.pattern:
                raise InputValidationError("pattern name required")
            oy, ox = (Hh // 2 - 1, W // 2 - 1) if p.initial == "pattern" else (0, 0)
            for r, c in cells:
                g[(r + oy) % Hh, (c + ox) % W] = 1
        kern = np.ones((3, 3), dtype=np.int8)
        kern[1, 1] = 0
        bt = np.zeros(9, bool)
        bt[list(births)] = True
        st_ = np.zeros(9, bool)
        st_[list(survive)] = True

        def shape_key(a):
            ys, xs = np.nonzero(a)
            if not len(ys):
                return b"empty", (0, 0)
            y0, x0 = ys.min(), xs.min()
            return a[y0: ys.max() + 1, x0: xs.max() + 1].tobytes() + bytes(str(a[y0: ys.max() + 1, x0: xs.max() + 1].shape), "ascii"), (int(y0), int(x0))

        seen_exact = {g.tobytes(): 0}
        k0, o0 = shape_key(g)
        seen_shape = {k0: (0, o0)}
        pops = [int(g.sum())]
        hist = [g.copy()] if p.return_history else []
        cycle, spaceship = None, None
        for t in range(1, p.steps + 1):
            if t % 50 == 0:
                ctx.check_cancelled()
            nbr = convolve2d(g, kern, mode="same", boundary="wrap" if p.boundary == "periodic" else "fill")
            g = np.where(g == 1, st_[nbr], bt[nbr]).astype(np.int8)
            pops.append(int(g.sum()))
            if p.return_history and t <= 200:
                hist.append(g.copy())
            key = g.tobytes()
            if cycle is None and key in seen_exact:
                cycle = {"first_occurrence": seen_exact[key], "period": t - seen_exact[key]}
            seen_exact.setdefault(key, t)
            k, o = shape_key(g)
            if spaceship is None and k in seen_shape and k != b"empty":
                t0, o_prev = seen_shape[k]
                disp = (o[0] - o_prev[0], o[1] - o_prev[1])
                if disp != (0, 0):
                    spaceship = {"period": t - t0, "displacement": disp, "speed": float(max(map(abs, disp))) / (t - t0)}
            seen_shape.setdefault(k, (t, o))
        classification = "extinct" if pops[-1] == 0 else (
            "still life" if cycle and cycle["period"] == 1 else "oscillator" if cycle else "spaceship" if spaceship else "unclassified/chaotic")
        if spaceship and (not cycle or cycle["period"] > spaceship["period"]):
            classification = "spaceship"
        out = Out({"kind": "life", "rule": rule, "population": pops, "cycle": cycle, "spaceship": spaceship,
                   "classification": classification, "final_grid": g, "history": hist if p.return_history else None,
                   "history_note": "first 200 generations"})
        out.check("population_bounded", max(pops) <= Hh * W)
        out.visualizations.append(viz.line("Population", list(range(len(pops))), {"live cells": pops}, "generation", "count"))
        out.visualizations.append(viz.heatmap("Final grid", g.tolist(), colorscale="Greys"))
        return out

    # ------------------------------------------------------------------ moran
    @algorithm("moran_process", inputs=MoranInputs, capabilities=["evolutionary_dynamics", "moran_process", "fixation_probability"],
               backend="numpy (vectorised embedded chain | agent-level on graphs)", deterministic=False,
               complexity="well-mixed O(runs * N); graph O(runs * N^2 log N)",
               references=["Moran 1958", "Lieberman, Hauert & Nowak 2005, Nature 433:312"])
    def moran_process(self, p: MoranInputs, ctx) -> Out:
        """Moran birth-death process: fixation probability and time vs the analytic (1-1/r^i)/(1-1/r^N) formula."""
        rng = ctx.rng()
        r = p.fitness
        out = Out({"agent_note": AGENT_NOTE})
        if p.graph is None:
            N = p.population
            if p.initial_mutants >= N:
                raise InputValidationError("initial_mutants must be < population")
            i = np.full(p.runs, p.initial_mutants)
            active = np.ones(p.runs, bool)
            events = np.zeros(p.runs)
            up = r / (1 + r)
            it = 0
            while active.any():
                it += 1
                if it % 1000 == 0:
                    ctx.check_cancelled()
                a = np.flatnonzero(active)
                ia = i[a]
                pchange = (r + 1) * ia * (N - ia) / ((r * ia + N - ia) * N)
                events[a] += rng.geometric(pchange)  # birth-death events until the next change (incl. the change)
                i[a] = ia + np.where(rng.uniform(size=len(a)) < up, 1, -1)
                active[a] = (i[a] > 0) & (i[a] < N)
            fixed = i == N
            analytic = (1 - r ** -p.initial_mutants) / (1 - r ** -N) if r != 1 else p.initial_mutants / N
            structure = "well-mixed"
        else:
            G = build_graph(p.graph, max_nodes=1000)
            G = G.to_undirected() if G.is_directed() else G
            nodes = list(G.nodes())
            N = len(nodes)
            if p.initial_mutants >= N:
                raise InputValidationError("initial_mutants must be < population")
            idx = {v: k for k, v in enumerate(nodes)}
            nb = [np.array([idx[u] for u in G.neighbors(v)], dtype=int) for v in nodes]
            if any(len(a) == 0 for a in nb):
                raise InputValidationError("graph has isolated nodes")
            fixed = np.zeros(p.runs, bool)
            events = np.zeros(p.runs)
            for run_ in range(p.runs):
                if run_ % 20 == 0:
                    ctx.check_cancelled()
                    ctx.progress(run_ / p.runs, "moran on graph")
                m = np.zeros(N, bool)
                m[rng.choice(N, p.initial_mutants, replace=False)] = True
                k = int(m.sum())
                ev = 0
                while 0 < k < N and ev < 50 * N * N * 20:
                    ev += 1
                    tot = r * k + (N - k)
                    # choose reproducer proportional to fitness
                    if rng.uniform() * tot < r * k:
                        mut = np.flatnonzero(m)
                        b = mut[int(rng.integers(len(mut)))]
                    else:
                        res_ = np.flatnonzero(~m)
                        b = res_[int(rng.integers(len(res_)))]
                    d = nb[b][int(rng.integers(len(nb[b])))]
                    if m[d] != m[b]:
                        m[d] = m[b]
                        k += 1 if m[b] else -1
                fixed[run_] = k == N
                events[run_] = ev
            degs = np.array([len(a) for a in nb])
            regular = bool(np.all(degs == degs[0]))
            is_star = sorted(degs.tolist()) == [1] * (N - 1) + [N - 1]
            if regular:
                analytic = (1 - r ** -p.initial_mutants) / (1 - r ** -N) if r != 1 else p.initial_mutants / N
                structure = "regular graph (isothermal theorem: same as well-mixed)"
            elif is_star and p.initial_mutants == 1:
                analytic = (1 - r ** -2) / (1 - r ** (-2 * N)) if r != 1 else 1 / N
                structure = "star (large-N amplifier approximation (1-1/r^2)/(1-1/r^(2N)))"
            else:
                analytic = None
                structure = "general graph (no closed form)"
        k = int(fixed.sum())
        lo, hi = _wilson(k, p.runs)
        est = k / p.runs
        res = {"population": N, "fitness": r, "runs": p.runs, "fixations": k, "fixation_probability": est,
               "fixation_probability_ci95": [lo, hi], "analytic_fixation_probability": analytic, "structure": structure,
               "mean_fixation_time_generations": float(events[fixed].mean() / N) if k else None,
               "neutral_reference": p.initial_mutants / N}
        out.outputs.update(res)
        out.uncertainty.append(UncertaintyEstimate(quantity="fixation_probability", estimate=est, lower=lo, upper=hi, level=0.95,
                                                   kind="confidence_interval", source="aleatoric", method="Wilson score interval"))
        if analytic is not None:
            se = np.sqrt(max(analytic * (1 - analytic), 1e-12) / p.runs)
            out.check("matches_analytic", abs(est - analytic) < 4 * se + 1e-9, {"simulated": est, "analytic": analytic}, severity="warning")
        out.visualizations.append(viz.bar("Fixation probability", ["simulated", "analytic", "neutral"],
                                          [est, analytic if analytic is not None else float("nan"), p.initial_mutants / N], "probability"))
        return out

    # ------------------------------------------------------------------ prisoner's dilemma
    @algorithm("spatial_prisoners_dilemma", inputs=PDInputs, capabilities=["evolutionary_game_theory", "spatial_games",
               "cooperation"], backend="numpy/scipy.signal", deterministic=False, complexity="O(steps * L^2)",
               references=["Nowak & May 1992, Nature 359:826"],
               assumptions=["Payoffs R=1, T=b, S=P=0; Moore neighbourhood; imitate-the-best update"])
    def spatial_prisoners_dilemma(self, p: PDInputs, ctx) -> Out:
        """Nowak-May spatial prisoner's dilemma with synchronous or random-sequential imitate-the-best updating."""
        rng = ctx.rng()
        L = p.size
        if p.scheduling == "asynchronous" and L > 100:
            raise InputValidationError("asynchronous scheduling limited to size <= 100")
        s = (rng.uniform(size=(L, L)) < p.initial_cooperators).astype(np.int8)  # 1 = cooperate
        k9 = np.ones((3, 3), dtype=np.int16)
        if not p.self_interaction:
            k9[1, 1] = 0
        b = p.temptation

        def nc(a):
            return convolve2d(a, k9, mode="same", boundary="wrap")

        frac = [float(s.mean())]
        for t in range(p.steps):
            if t % 10 == 0:
                ctx.check_cancelled()
            if p.scheduling == "synchronous":
                c = nc(s)
                pay = np.where(s == 1, c, b * c).astype(float)
                best_pay, best_s = pay.copy(), s.copy()
                for dy, dx in MOORE:
                    pp = np.roll(np.roll(pay, dy, 0), dx, 1)
                    ss = np.roll(np.roll(s, dy, 0), dx, 1)
                    better = pp > best_pay
                    best_pay = np.where(better, pp, best_pay)
                    best_s = np.where(better, ss, best_s)
                s = best_s
            else:
                C = nc(s).astype(float)
                for _ in range(L * L):
                    y, x = int(rng.integers(L)), int(rng.integers(L))
                    best, bs = (C[y, x] if s[y, x] else b * C[y, x]), s[y, x]
                    for dy, dx in MOORE:
                        yy, xx = (y + dy) % L, (x + dx) % L
                        pv = C[yy, xx] if s[yy, xx] else b * C[yy, xx]
                        if pv > best:
                            best, bs = pv, s[yy, xx]
                    if bs != s[y, x]:
                        delta = 1 if bs == 1 else -1
                        s[y, x] = bs
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if dy == 0 and dx == 0 and not p.self_interaction:
                                    continue
                                C[(y + dy) % L, (x + dx) % L] += delta
            frac.append(float(s.mean()))
        out = Out({"cooperator_fraction": frac, "final_cooperator_fraction": frac[-1],
                   "mean_cooperator_fraction_last_half": float(np.mean(frac[len(frac) // 2:])), "final_grid": s,
                   "grid_legend": {"1": "cooperator", "0": "defector"}, "scheduling": p.scheduling, "agent_note": AGENT_NOTE,
                   "reference": "Nowak-May: for 1.8 < b < 2 (synchronous, self-interaction) cooperators persist at ~0.3 in a dynamic equilibrium"})
        out.visualizations.append(viz.line("Cooperation", list(range(len(frac))), {"cooperators": frac}, "generation", "fraction"))
        out.visualizations.append(viz.heatmap("Final strategies", s.tolist(), colorscale="RdBu"))
        return out

    # ------------------------------------------------------------------ batch runner
    @algorithm("batch_run", inputs=BatchInputs, capabilities=["experiment_batch_runner", "replications", "parameter_scans"],
               backend="engine-internal", deterministic=False, long_running=True, complexity="O(grid * replications * model cost)")
    def batch_run(self, p: BatchInputs, ctx) -> Out:
        """Run any model of this engine over a parameter grid with seeded replications; aggregates a scalar metric with CIs."""
        keys = list(p.grid)
        combos = list(itertools.product(*[p.grid[k] for k in keys])) or [()]
        total = len(combos) * p.replications
        if total > p.max_runs:
            raise InputValidationError(f"{total} runs exceed max_runs={p.max_runs}")
        if set(keys) & set(p.base_parameters):
            raise InputValidationError("grid keys must not also appear in base_parameters")
        empty = [k for k, v in p.grid.items() if len(v) == 0]
        if empty:
            raise InputValidationError(f"grid entries need at least one value: {empty}")
        root = np.random.SeedSequence(int(ctx.rng().integers(0, 2**63 - 1)))
        rows = []
        done = 0
        for combo in combos:
            payload = {**p.base_parameters, **dict(zip(keys, combo, strict=True))}
            model = self.validate_input(p.algorithm, payload)
            vals, seeds = [], []
            for child in root.spawn(p.replications):
                ctx.check_cancelled()
                ctx.progress(done / total, f"{p.algorithm} {done + 1}/{total}")
                seed = int(child.generate_state(1)[0])
                res = self.run(p.algorithm, model, ctx.child(seed))
                v: Any = res.outputs
                for part in p.metric.split("."):
                    if not isinstance(v, dict) or part not in v:
                        raise InputValidationError(f"metric '{p.metric}' not found in outputs of {p.algorithm}")
                    v = v[part]
                if isinstance(v, (list, tuple, np.ndarray)):
                    raise InputValidationError(f"metric '{p.metric}' is not a scalar")
                vals.append(float(v) if v is not None else float("nan"))
                seeds.append(seed)
                done += 1
            arr = np.array(vals)
            ok = arr[np.isfinite(arr)]
            m = float(ok.mean()) if len(ok) else float("nan")
            half = float(stats.t.ppf(0.975, len(ok) - 1) * ok.std(ddof=1) / np.sqrt(len(ok))) if len(ok) > 1 else float("nan")
            rows.append({**dict(zip(keys, combo, strict=True)), "mean": m, "std": float(ok.std(ddof=1)) if len(ok) > 1 else None,
                         "ci95": [m - half, m + half], "values": vals, "seeds": seeds})
        out = Out({"algorithm": p.algorithm, "metric": p.metric, "grid": p.grid, "replications": p.replications, "results": rows,
                   "agent_note": AGENT_NOTE})
        if len(keys) == 1:
            out.visualizations.append(viz.line(f"{p.metric} vs {keys[0]}", [r[keys[0]] for r in rows], {"mean": [r["mean"] for r in rows]},
                                               keys[0], p.metric, mode="lines+markers"))
        out.visualizations.append(viz.table("Batch results", keys + ["mean", "std"], [[r[k] for k in keys] + [r["mean"], r["std"]] for r in rows]))
        return out
