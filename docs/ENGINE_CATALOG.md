# Engine Catalog

_Generated from the live engine registry by `ucip catalog`. Do not edit by hand._

| # | Engine | Status | Algorithms (available/total) | Subsystem | Benchmark |
|---|---|---|---|---|---|
| 01 | [Mathematical Engine](engines/mathematical.md) (`mathematical`) | implemented | 8/8 | mathematical-foundations | Matrix decompositions (SVD, QR, LU, Cholesky, eigh) of a reference SPD matrix reconstruct A to < 1e-10 relative error; Hessian of a quadratic form equals the known matrix; pi evaluated to 100 digits. |
| 02 | [Numerical Engine](engines/numerical.md) (`numerical`) | partial | 9/9 | mathematical-foundations | Harmonic oscillator x'' = -w^2 x against x(t) = cos(w t); 1-D heat equation against exp(-pi^2 a t) sin(pi x); finite elements reach the theoretical L2/H1 orders (2/1 for P1, 3/2 for P2) on a manufactured solution. |
| 03 | [Statistical Engine](engines/statistical.md) (`statistical`) | implemented | 12/12 | statistics | OLS on synthetic data y = 1 + 2 x1 - 3 x2 + N(0, 0.5^2) (n=500, seed 0) recovers coefficients within their 95% CIs; Kaplan-Meier on a censoring-free sample equals the empirical survival function. External: all 58 NIST StRD univariate, ANOVA, linear and nonlinear datasets against certified values (docs/EXTERNAL_VALIDATION.md). |
| 04 | [Probability Engine](engines/probability.md) (`probability`) | implemented | 8/8 | statistics | Beta(2,2) prior + 7/10 successes gives Beta(9,5) exactly; MCMC (emcee and Metropolis-Hastings) for a normal mean with known variance and normal prior matches the analytic posterior mean/sd within MC error. External: the 6 NIST StRD MCMC datasets (docs/EXTERNAL_VALIDATION.md). |
| 05 | [Graph Engine](engines/graph.md) (`graph`) | implemented | 32/32 | networks | Path graph P5 betweenness/closeness/degree and a weighted 5-node graph Dijkstra/Bellman-Ford distances against hand-computed values; PageRank NetworkX vs igraph agreement. |
| 06 | [Network Dynamics Engine](engines/network_dynamics.md) (`network_dynamics`) | implemented | 12/12 | networks | Hand-verifiable toy temporal paths (time-respecting reachability differs from static reachability); identical evolution for identical seeds; Kuramoto r_inf vs sqrt(1 - Kc/K) for Lorentzian frequencies. |
| 07 | [Propagation & Contagion Engine](engines/propagation.md) (`propagation`) | implemented | 14/14 | networks | SIR ODE: conservation S+I+R=N, peak I vs analytic formula and final size vs ln(S0/S_inf)=R0(1-S_inf/N); stochastic SIR on a complete graph close to the mean-field final size. |
| 08 | [Simulation Engine](engines/simulation.md) (`simulation`) | implemented | 8/8 | simulation | M/M/1 with rho=0.7: simulated L and W within replication CIs of L=rho/(1-rho), W=1/(mu-lambda); periodic-dosing trough vs analytic steady state. |
| 09 | [Agent-Based Modelling Engine](engines/agent_based.md) (`agent_based`) | implemented | 8/8 | simulation | Seeded Schelling runs are reproducible and segregation increases from the random initial state; Moran fixation probability matches (1-1/r)/(1-1/r^N); Game-of-Life blinker/block/glider periods; rule 90 Sierpinski counts. |
| 10 | [System Dynamics Engine](engines/system_dynamics.md) (`system_dynamics`) | partial | 7/7 | simulation | Logistic growth template vs K/(1+((K-P0)/P0) e^{-rt}); third-order delay mean transit time; loop dominance switches at the analytic inflection time; XMILE and Vensim imports reproduce closed-form Euler results. |
| 11 | [Optimization Engine](engines/optimization.md) (`optimization`) | implemented | 15/15 | decision-and-optimization | LP max 3x+5y s.t. x<=4, 2y<=12, 3x+2y<=18 -> 36 at (2,6); OR-Tools 3x3 job-shop makespan 11; newsvendor SAA approaches the critical-fractile quantile; NSGA-II front of Schaffer N.1 on [0,2]. |
| 12 | [Decision Engine](engines/decision.md) (`decision`) | implemented | 10/10 | decision-and-optimization | Hand-computed TOPSIS example (closeness coefficients to 1e-6, cross-checked with pymcdm); AHP CR = 0 for a perfectly consistent matrix; MDP value iteration equals policy iteration; tiger POMDP listens at the uniform belief. |
| 13 | [Causal Inference Engine](engines/causal.md) (`causal`) | implemented | 14/14 | inference-and-reasoning | Synthetic SCM with confounder Z (true ATE = 2): naive difference is biased, adjustment/IPW/AIPW recover 2 within bootstrap CI; PC recovers the v-structure X -> Z <- Y. External: the NSW experimental benchmark (LaLonde 1986; Dehejia & Wahba 1999) for the ATT (docs/EXTERNAL_VALIDATION.md). |
| 14 | [Forecasting Engine](engines/forecasting.md) (`forecasting`) | implemented | 11/11 | statistics-and-learning | Seasonal synthetic series (trend + period-12 seasonality + noise): rolling-origin evaluation where SARIMA and ETS beat naive and seasonal-naive on MASE; GARCH(1,1) recovers simulated parameters. External: the M4 competition's published benchmark scores and forecasts (docs/EXTERNAL_VALIDATION.md). |
| 15 | [Temporal Analysis Engine](engines/temporal.md) (`temporal`) | implemented | 13/13 | data-and-signals | Known lag (y_t = x_{t-7} + noise) recovered by cross-correlation; injected mean shift detected by PELT. |
| 16 | [Spatial Analysis Engine](engines/spatial.md) (`spatial`) | implemented | 13/13 | data-and-signals | Unit squares offset by 0.5 intersect with area 0.25; WGS84 -> UTM -> WGS84 round trip < 1e-6 deg; Moran's I of a checkerboard with rook weights = -1; haversine vs the ellipsoidal geodesic (pyproj Geod, Karney's algorithm) within 0.5%. External: GeographicLib's geodesic and transverse Mercator test sets (docs/EXTERNAL_VALIDATION.md). |
| 17 | [Machine Learning Engine](engines/machine_learning.md) (`machine_learning`) | implemented | 6/6 | learning | make_classification(n=600, 8 features, 4 informative, seed 0): random forest test accuracy > 0.85; linear regression on y = 3 x0 - 2 x1 + 0.5 x2 + noise recovers coefficients within 0.05. |
| 18 | [Knowledge Graph Engine](engines/knowledge_graph.md) (`knowledge_graph`) | partial | 12/12 | knowledge-and-reasoning | Semantic query over inferred subclass closure (SPARQL finds instances of ucip:Hypothesis declared only via a subclass, after RDFS inference) and SHACL validation against UCIP_SHAPES_TTL detects a Hypothesis with an invalid status and Evidence linked to no hypothesis. |
| 19 | [Reasoning Engine](engines/reasoning.md) (`reasoning`) | partial | 8/8 | inference-and-reasoning | Socrates syllogism and transitive ancestor closure by forward chaining; modus ponens / linear-arithmetic entailment checks with z3; sprinkler Bayesian network posterior vs enumeration. |
| 20 | [Complexity Analysis Engine](engines/complexity_analysis.md) (`complexity_analysis`) | implemented | 15/15 | complex-systems | Logistic map: r=2.8 fixed point with lambda<0, r=3.2 period-2, r=4 lambda ~ ln 2; CSN power law on synthetic Pareto data. |
| 21 | [Resilience Engine](engines/resilience.md) (`resilience`) | implemented | 12/12 | complex-systems | Barabasi-Albert graph more fragile under adaptive degree attack than random failure (R_targeted << R_random); analytic series/parallel/k-out-of-n reliability and MTTF; ER site percolation threshold <k>^-1. |
| 22 | [Uncertainty Quantification Engine](engines/uncertainty.md) (`uncertainty`) | implemented | 8/8 | uncertainty-and-sensitivity | Y = 2 X1 + 3 X2 with X1~N(1,0.5^2), X2~N(2,0.2^2): MC and linear variance equal 1.36 analytically; Y = X1 X2 exact variance mu1^2 s2^2 + mu2^2 s1^2 + s1^2 s2^2 recovered by MC and PCE; PCE Sobol indices of a linear model equal a_i^2 s_i^2 / Var(Y). |
| 23 | [Digital Twin Engine](engines/digital_twin.md) (`digital_twin`) | partial | 11/11 | simulation-and-twins | Simulated mass-spring-damper sensor stream assimilated with the EKF: estimated position RMSE well below the sensor-noise RMSE; an injected sensor-bias fault is flagged by the NIS chi-square test; replay is deterministic (identical hash). The read-only connectors are tested against an in-process OPC UA server (asyncua) and a minimal local MQTT broker that records every packet the client sends (no PUBLISH). |
| 24 | [Visualization Engine](engines/visualization.md) (`visualization`) | partial | 19/19 | presentation | Rendered PNGs start with the PNG magic bytes and decode to the requested pixel size; SVGs are well-formed XML with an <svg> root; every builder's spec passes validate_spec; renders are byte-identical for the same spec and seed; the logistic-map bifurcation diagram has a single branch at x*=1-1/r below r=3 and two above it, and the Lorenz attractor's largest Lyapunov exponent ≈ 0.9. |
| 25 | [Experimentation Engine](engines/experimentation.md) (`experimentation`) | partial | 7/7 | research-automation | A full-factorial experiment on a known linear response y = 3 + 2A - 1.5B + 0.5AB recovers main effects 4 and -3 and interaction 1 exactly; re-running an experiment with the same seed yields identical result hashes; a 2^(4-1) design with D = ABC has resolution IV; Bayesian optimisation locates the minimum of a quadratic response. |
| 26 | [Symbolic Computing Engine](engines/symbolic_computing.md) (`symbolic_computing`) | implemented | 10/10 | mathematical-foundations | d/dx sin(x^2) = 2x cos(x^2); simplify(sin^2 x + cos^2 x) = 1; integral of exp(-x^2) over R = sqrt(pi); x^2 - 5x + 6 = 0 has roots {2, 3}; E = m c^2 is dimensionally consistent while E = m c is not. |
| 27 | [Information Theory Engine](engines/information_theory.md) (`information_theory`) | implemented | 8/8 | complexity-and-information | Fair coin entropy = 1 bit; MI of independent uniform variables ~ 0 (plug-in < 0.01 bits at n=20000); KSG MI of a bivariate Gaussian (rho=0.8) within 0.05 nats of -0.5 ln(1-rho^2); TE detects y_t = x_{t-1} coupling (p < 0.01) and not the reverse; PID of XOR is 1 bit synergy. |
| 28 | [Signal Processing Engine](engines/signal_processing.md) (`signal_processing`) | implemented | 12/12 | signals-and-dynamics | Sum of 50 Hz and 120 Hz sinusoids (fs = 1 kHz, 2 s, Gaussian noise sd 0.5): FFT and Welch PSD recover both frequencies within one frequency bin; a 4th-order Butterworth low-pass at 80 Hz removes the 120 Hz component (> 20 dB attenuation); cross-correlation recovers a known 25-sample delay. |
| 29 | [Control Systems Engine](engines/control_systems.md) (`control_systems`) | partial | 14/14 | dynamical-systems | PID on G(s) = 1/(s^2+2s+1): closed-loop poles in the LHP and steady-state error ≈ 0 with integral action; LQR on the double integrator matches the analytic gain K = [1, √3] and scipy's CARE solution; Routh-Hurwitz sign changes equal the number of RHP roots; ARX recovers known coefficients; H-infinity synthesis reaches the analytic optimum gamma = a + sqrt(a^2 + 2) of a scalar plant. External: exact solutions of SLICOT's CAREX/DAREX Riccati benchmarks (docs/EXTERNAL_VALIDATION.md). |
| 30 | [Game Theory Engine](engines/game_theory.md) (`game_theory`) | partial | 11/11 | decision-and-optimization | Matching pennies (1/2, 1/2) with value 0; prisoner's dilemma unique NE (D, D); battle of the sexes three equilibria; rock-paper-scissors uniform; Rubinstein split (1-d2)/(1-d1 d2). |
| 31 | [Topological Data Analysis Engine](engines/topological.md) (`topological`) | partial | 10/10 | complexity-and-information | Noisy circle (n=200, radius 1, noise 0.05): exactly one dominant H1 feature with lifetime > 1 and > 5x the second; VR complex of a square at r=1.1 has Euler characteristic 0 and Betti (1, 1); cubical H0 of an image with two basins gives one finite pair with the correct birth/death; cubical H0/H1 Betti numbers satisfy beta0 - beta1 = chi against Gray's bit-quad Euler characteristic at every threshold of random images (both connectivities); landscape of one bar is the tent with the closed-form L2 norm; persistence-image mass equals the total weight. |
| 32 | [Multiscale Engine](engines/multiscale.md) (`multiscale`) | partial | 11/11 | complex-systems | Aggregations conserve a known invariant: total particle mass after CIC/NGP coarse-graining, total edge weight after network renormalization, wavelet energy (Parseval) and hierarchical sums all to machine precision; the random-walk diffusion coefficient estimated from the MSD is within tolerance of σ²/(2Δt) and the walker density matches the heat kernel. |
| 33 | [Stochastic Processes Engine](engines/stochastic_processes.md) (`stochastic_processes`) | implemented | 12/12 | probability | Var[W_t] = sigma^2 t; OU stationary variance sigma^2/(2 theta); Poisson counts mean = variance = lambda T; A -> 0 SSA mean A0 e^{-kt}. |
| 34 | [Anomaly Detection Engine](engines/anomaly_detection.md) (`anomaly_detection`) | implemented | 11/11 | data-analytics | Injected point anomalies detected with high precision/recall; known change points recovered within a margin; drift detected for shifted distributions. |
| 35 | [Sensitivity Analysis Engine](engines/sensitivity_analysis.md) (`sensitivity_analysis`) | implemented | 4/4 | uncertainty-and-sensitivity | Ishigami function (a=7, b=0.1) on [-pi, pi]^3: Sobol S1 ~ (0.314, 0.442, 0.000) and ST ~ (0.558, 0.442, 0.244) within 0.05 at N=1024; S13 ~ 0.244; Morris ranks x3 non-influential on its own; local elasticities of y = a b^2 are (1, 2). External: exact Sobol' indices of the Ishigami and G-functions (docs/EXTERNAL_VALIDATION.md). |
| 36 | [Inverse Problems Engine](engines/inverse_problems.md) (`inverse_problems`) | implemented | 8/8 | modeling-and-inference | Logistic growth r=0.5, K=100 recovered from noisy data within 10%; exponential decay rate within 5%; Tikhonov error on a Gaussian-blur Fredholm problem orders of magnitude below the naive inverse. |
| 37 | [Data Assimilation Engine](engines/data_assimilation.md) (`data_assimilation`) | implemented | 9/9 | modeling-and-inference | Constant-velocity tracking: KF position RMSE below measurement RMSE with chi-square-consistent NEES; EnKF converges to the KF for large ensembles; 3D-Var equals the KF analysis for linear models; 4D-Var initial state equals the RTS smoother with Q = 0. |
| 38 | [Formal Verification Engine](engines/formal_verification.md) (`formal_verification`) | partial | 12/12 | knowledge-and-reasoning | x > 2 ∧ x < 1 is unsat; a satisfiable system returns a model; a 4-bit signed counter wrap-around violates x >= 0 and BMC returns the 8-step counterexample; k-induction proves a true modular-counter invariant; CTL AG/AF on a mutual-exclusion Kripke structure; DTMC gambler's-ruin reachability against the closed form; MDP Pmax/Pmin equal exhaustive enumeration of memoryless deterministic schedulers on random MDPs; cvc5 agrees with z3 on sat/unsat/prove instances. External: SATLIB's labelled SAT instances (docs/EXTERNAL_VALIDATION.md). |
| 39 | [Scientific Discovery Engine](engines/scientific_discovery.md) (`scientific_discovery`) | partial | 15/16 | scientific-discovery | Recover Lotka-Volterra (coefficients within 5% from clean data; correct support with 1% noise) and Lorenz (σ=10, ρ=28, β=8/3) support; pure-noise data yields no validated model; Buckingham Pi for the pendulum gives T·sqrt(g/L); harmonic-oscillator energy x²+v² is recovered as an invariant; weak SINDy finds the Lotka-Volterra support in >= 18 of 20 draws of 5% noise (pointwise finite differences: <= 10); PDE-FIND recovers Burgers (Cole-Hopf), two-soliton KdV and heat from exact solutions; Hankel DMD recovers the eigenvalues of a two-mode signal from one observable to 1e-8. |
| 40 | [Autonomous Research Engine](engines/autonomous_research.md) (`autonomous_research`) | partial | 3/3 | scientific-discovery | POM/ABC on logistic growth N' = r N (1 - N/K) with r=0.8, K=100: the true parameters lie inside the 95% ABC posterior intervals; Pareto ranking recovers the known non-dominated set. |

Total: 40 engines, 443 algorithms, 442 available in this environment.

## 01. Mathematical Engine (`mathematical`)

Core mathematics: dense linear algebra and matrix decompositions with reconstruction errors, tensor contraction, non-negative matrix factorization, polynomial algebra, exact symbolic gradients/Jacobians/Hessians evaluated numerically, arbitrary-precision evaluation and sparse matrix analysis.

- **Status:** implemented
- **Domains:** mathematics, physics, engineering, data-science, economics
- **Primary packages:** numpy, scipy, sympy, mpmath
- **Optional packages:** scikit-learn, jax, tensorly, opt_einsum
- **Data modalities:** matrices, tensors, polynomials, expressions, sparse-matrices

**Planned (not implemented):** JAX automatic differentiation backend; tensor decompositions (CP, Tucker via tensorly); complex-valued matrix input; GPU linear algebra (CuPy)

**Limitations:**
- Dense operations are limited to matrices of dimension <= 2000.
- Automatic differentiation is symbolic (SymPy) rather than tape-based; very large expressions may be slow.
- Tensor decompositions (CP/Tucker) are not provided.

## 02. Numerical Engine (`numerical`)

Numerical approximation and equation solving: ODE/BVP/PDE solvers, quadrature, roots, sparse and iterative linear solvers, convergence analysis.

- **Status:** partial
- **Domains:** physics, biology, engineering, chemistry, economics, climate
- **Primary packages:** numpy, scipy
- **Optional packages:** scikit-fem, numba, petsc4py, dolfinx, pyamg, diffrax, FiPy
- **Data modalities:** equations, arrays, matrices

**Planned (not implemented):** finite elements on general meshes, Neumann/Robin data and time-dependent problems; finite_volume (FiPy adapter); DAE solver; PETSc distributed solvers

**Limitations:**
- Finite elements: 2-D rectangles, P1/P2 triangles, steady diffusion-reaction with Dirichlet data (scikit-fem); no Neumann/Robin data, general meshes, time dependence or 3-D yet. Finite volumes need the optional FiPy adapter (not bundled).
- DAE solving is not implemented; stiff ODEs are supported via Radau/BDF/LSODA.

## 03. Statistical Engine (`statistical`)

Classical statistics: descriptive analysis/EDA, correlation, hypothesis tests with effect sizes and assumption checks, OLS/logistic/GLM regression with diagnostics, nonlinear least squares, Kaplan-Meier survival with log-rank test, power analysis, bootstrap confidence intervals, multiple-testing correction, distribution fitting and missing-data analysis.

- **Status:** implemented
- **Domains:** biology, medicine, social-science, economics, engineering, psychology, ecology
- **Primary packages:** numpy, scipy, statsmodels
- **Optional packages:** lifelines, pingouin
- **Data modalities:** tabular, samples, contingency-tables, time-to-event

**Planned (not implemented):** Cox proportional hazards (lifelines adapter); mixed-effects models; Little's MCAR test; multiple imputation; repeated-measures ANOVA / post-hoc tests

**Limitations:**
- Mixed-effects and multilevel models are not provided.
- Missing-data analysis is descriptive; Little's MCAR test and multiple imputation are not implemented.
- Survival analysis offers Kaplan-Meier and log-rank only (no Cox model).

## 04. Probability Engine (`probability`)

Probability and Bayesian computation: distribution operations, conjugate Bayesian updating with credible intervals and posterior predictive checks, MCMC for user-specified log-densities (emcee ensemble sampler and a NumPy Metropolis-Hastings fallback) with convergence diagnostics, Monte Carlo and importance-sampling integration, and exact inference in discrete Bayesian networks.

- **Status:** implemented
- **Domains:** statistics, physics, biology, epidemiology, finance, engineering, machine-learning
- **Primary packages:** numpy, scipy, emcee
- **Optional packages:** pymc, numpyro, arviz, pgmpy
- **Data modalities:** samples, expressions, probability-tables

**Planned (not implemented):** PyMC adapter (HMC/NUTS); NumPyro adapter; variational inference; Bayesian network structure learning; approximate BN inference (variable elimination / loopy BP) for large networks

**Limitations:**
- MCMC log-densities are written as safe expressions (no arbitrary Python model code).
- Bayesian-network inference is exact enumeration: joint state space limited to 2e6 configurations.
- No gradient-based samplers (HMC/NUTS).

## 05. Graph Engine (`graph`)

Static graph analytics: statistics, traversal, shortest paths, components, centralities (NetworkX and igraph backends with cross-checks), community detection with modularity, clustering, spectral analysis, embeddings, motifs, similarity, partitioning, link prediction with held-out AUC, seeded random graph generators, bipartite projection, hypergraph basics and weight/direction-preserving sparse adjacency.

- **Status:** implemented
- **Domains:** social networks, biology, infrastructure, transport, knowledge graphs, epidemiology
- **Primary packages:** networkx, scipy, numpy
- **Optional packages:** igraph (python-igraph), networkit, graph-tool, XGI, gensim (skip-gram node2vec)
- **Data modalities:** graphs, edge lists, hypergraphs, sparse matrices

**Planned (not implemented):** skip-gram (word2vec) node2vec training (gensim adapter); networkit / graph-tool backends for very large graphs; directed 4-node motif census (undirected 4-node graphlets: graphlet_counts)

**Limitations:**
- Exact algorithms (all-pairs paths, betweenness, dense spectra) are bounded by per-algorithm node limits.
- Graph edit distance is exponential and restricted to tiny graphs.
- node2vec_ppmi factorises the positive PMI matrix of biased walk co-occurrences instead of training skip-gram (Qiu et al. 2018 show equivalence in expectation).
- Multigraphs are collapsed to simple graphs by GraphInput.

## 06. Network Dynamics Engine (`network_dynamics`)

Time-varying and multi-relational networks: temporal snapshots, earliest-arrival time-respecting paths, temporal centralities, dynamic communities with Jaccard matching and life-cycle events, multiplex participation and interlayer correlations, simplicial statistics and homology, Kuramoto and Stuart-Landau synchronisation, adaptive voter co-evolution, event-driven growth and snapshot transitions.

- **Status:** implemented
- **Domains:** social networks, epidemiology, neuroscience, power grids, ecology, communication
- **Primary packages:** networkx, numpy, scipy
- **Optional packages:** teneto, pathpy, raphtory, XGI, multinetx
- **Data modalities:** temporal event streams, graph snapshots, multilayer networks, hypergraphs

**Planned (not implemented):** temporal motifs (Paranjape et al.); evolutionary clustering with temporal smoothing; multilayer community detection (generalised modularity); pathpy higher-order path models (adapter)

**Limitations:**
- Temporal closeness is O(n * events); bounded to 2000 nodes.
- Dynamic community tracking is a two-step (detect then match) approach; no evolutionary clustering smoothing.
- Betti numbers are computed over the reals by dense rank, so only small complexes are supported.
- Kuramoto critical coupling uses mean-field formulas (exact only for N -> infinity, all-to-all or annealed networks).

## 07. Propagation & Contagion Engine (`propagation`)

Spreading processes for public-health preparedness and systemic-risk analysis: mean-field compartmental models with analytic final-size checks, stochastic network epidemics (discrete-time and Gillespie), information cascades, complex contagion, rumours, Hawkes self-excitation, load-redistribution and interdependent-network cascades, interbank clearing (Eisenberg-Noe, DebtRank), behavioural adoption, temporal and multilayer diffusion, and comparative intervention scenarios.

- **Status:** implemented
- **Domains:** epidemiology, public health, information diffusion, infrastructure, finance, social science
- **Primary packages:** numpy, scipy, networkx
- **Optional packages:** EoN, NDlib, tick (Hawkes), epydemic
- **Data modalities:** graphs, temporal event streams, multilayer networks, matrices, event times

**Planned (not implemented):** metapopulation (mobility-coupled) models; multivariate Hawkes / non-exponential kernels; EoN / NDlib adapters; influence maximisation (CELF)

**Limitations:**
- Gillespie network simulation ignores edge weights (unweighted contacts); the discrete scheme uses weights as rate multipliers.
- Load cascades recompute exact betweenness each round (O(n m)); limited to small/medium graphs.
- Hawkes support is univariate with an exponential kernel.
- No age structure, vital dynamics or spatial metapopulation coupling in the mean-field models.

## 08. Simulation Engine (`simulation`)

General-purpose simulation: SimPy discrete-event queues with analytic Erlang-C comparison, replications and deterministic event-log replay; continuous simulation with event detection; Monte Carlo with random/LHS/Sobol sampling; random-parameter ensembles; parameter sweeps; hybrid discrete/continuous simulation; Jacobi/Gauss-Seidel co-simulation compared to the monolithic solution.

- **Status:** implemented
- **Domains:** operations research, engineering, pharmacology, logistics, systems biology, energy
- **Primary packages:** simpy, scipy, numpy
- **Optional packages:** joblib (parallel sweeps), salabim, PyFMI / FMPy (FMI co-simulation), ray
- **Data modalities:** event logs, time series, parameter tables, equations

**Planned (not implemented):** FMI/FMU co-simulation import (FMPy adapter); queueing networks (Jackson) and priority queues; distributed execution (Ray/Dask); higher-order co-simulation extrapolation

**Limitations:**
- Queue models are single-station FIFO c-server queues; networks of queues and priorities are not built in.
- Analytic queue comparison is available for M/M/c only (other service distributions are simulated only).
- Co-simulation uses zero-order-hold coupling (first-order accurate in the macro step); no FMI import.
- Parallel sweeps use joblib threads (GIL-bound for Python-level right-hand sides).

## 09. Agent-Based Modelling Engine (`agent_based`)

Agent-based and individual-based simulation of scientific agents (people, animals, particles, cells, voters) with explicit local rules: Schelling segregation, Vicsek/Boids flocking, opinion dynamics, predator-prey, cellular automata, Moran evolutionary dynamics, spatial prisoner's dilemma and batch experiments. Simulated scientific agents following explicit local rules; these are NOT LLM/software agents.

- **Status:** implemented
- **Domains:** social science, ecology, evolutionary biology, collective behaviour, complex systems, physics
- **Primary packages:** numpy, scipy, networkx
- **Optional packages:** mesa (Schelling backend), agentpy, NetLogo (pyNetLogo), repast4py
- **Data modalities:** grids, particle trajectories, graphs, time series

**Planned (not implemented):** Mesa backends for the remaining models; GPU/vectorised large-scale ABMs; pattern-oriented calibration (ABC)

**Limitations:**
- Models are canonical/stylised; calibration to empirical data is out of scope here.
- Python-level loops bound asynchronous updates to moderate sizes (Field limits).
- Mesa backend is provided for Schelling only.

## 10. System Dynamics Engine (`system_dynamics`)

Stock-and-flow modelling: declarative stocks/flows/auxiliaries with safe expressions, first/third-order material delays, Euler (Vensim-style), RK4 and adaptive RK45 simulation, causal-loop extraction with reinforcing/balancing polarity, loop dominance over time, scenario/policy comparison, templates, and XMILE and Vensim .mdl import.

- **Status:** partial
- **Domains:** management, policy, epidemiology, ecology, economics, supply chains, energy
- **Primary packages:** sympy, scipy, numpy, networkx
- **Optional packages:** BPTK-Py
- **Data modalities:** stock-flow model definitions, time series, XMILE XML, Vensim .mdl text

**Planned (not implemented):** Vensim SMOOTH/subscripts/macros; loop dominance for models with material delays; subscripted/array variables

**Limitations:**
- Algebraic loops (simultaneous auxiliaries) are rejected rather than solved iteratively.
- XMILE import covers stocks, flows, auxiliaries/constants, STEP/RAMP/PULSE, IF THEN ELSE with AND/OR/NOT, and continuous (clamped) graphical functions; arrays, modules, extrapolating/discrete graphical functions and DELAY/SMOOTH built-ins are not translated.
- Vensim .mdl import is a native subset (INTEG, constants, auxiliaries, lookups, IF THEN ELSE, DELAY1/DELAY3, STEP/RAMP/PULSE); subscripts, macros, SMOOTH and data functions are rejected. It has not been compared against Vensim output.
- causal_loop_analysis gives polarity at the initial state only; use loop_dominance for how loop influence shifts over a run.
- loop_dominance does not yet support material delays.

## 11. Optimization Engine (`optimization`)

Mathematical optimization from declarative, safely parsed models: LP/MILP (HiGHS), constraint programming (OR-Tools CP-SAT), convex programs (cvxpy, DCP-checked), nonlinear and global optimization, combinatorial problems (TSP, knapsack, assignment, job-shop), multiobjective Pareto analysis (NSGA-II, scalarizations, hypervolume), Bayesian optimization, genetic algorithms, robust (box-uncertainty) LP, stochastic sample-average approximation and network flows.

- **Status:** implemented
- **Domains:** operations-research, engineering, economics, logistics, energy, finance, science
- **Primary packages:** scipy, ortools, cvxpy, networkx, scikit-learn, numpy
- **Optional packages:** pyomo, pymoo, optuna, gurobipy
- **Data modalities:** equations, matrices, graphs, tabular

**Planned (not implemented):** Pyomo modelling adapter; pymoo algorithm suite adapter (NSGA-III, MOEA/D); optuna adapter; Bertsimas-Sim budgeted and ellipsoidal uncertainty sets; chance-constrained programming; two-stage stochastic programs with recourse in extensive form; vehicle routing with time windows; Gurobi backend

**Limitations:**
- Expression form is bounded by the safe-expression size limit (2000 characters per expression); large LPs should use the matrix form.
- Nonlinear local solvers return local optima; global methods are heuristic and give no optimality certificate.
- Convex modelling accepts a whitelist of DCP atoms (affine, square/power, sqrt, abs, exp, log, max/min, inv_pos); products of variables are rejected.
- TSP above 13 cities uses OR-Tools guided local search (heuristic, no optimality proof).
- Robust LP covers box (interval) uncertainty only.

## 12. Decision Engine (`decision`)

Decision analysis: multi-criteria ranking (weighted sum, TOPSIS, VIKOR, PROMETHEE II), AHP with consistency ratio, decision trees with expected value / utility rollback, criteria under uncertainty, risk measures (VaR, CVaR, exponential utility), MDP and small POMDP solvers, scenario analysis, cost-benefit analysis (NPV, BCR, IRR, budgeted portfolios) and weight sensitivity (tornado data, rank-reversal thresholds, rank acceptability).

- **Status:** implemented
- **Domains:** policy, public-health, engineering, business, environment, operations
- **Primary packages:** numpy, scipy, pymcdm
- **Optional packages:** pymdptoolbox, pomdp-py
- **Data modalities:** tabular, matrices, trees

**Planned (not implemented):** ELECTRE family; fuzzy AHP; multi-attribute utility elicitation; value of information (EVPI/EVSI) for general trees; large-scale POMDP (SARSOP) via pomdp-py

**Limitations:**
- MCDA rankings depend on normalisation and weights; TOPSIS and VIKOR can show rank reversal when alternatives are added or removed.
- POMDP solvers are restricted to tiny problems (<= 8 states); PBVI and QMDP are approximations.
- Decision-tree utilities support risk-neutral and exponential (constant absolute risk aversion) only.

## 13. Causal Inference Engine (`causal`)

Causal discovery (PC, GES, LiNGAM, Granger) producing candidate structures; graphical identification (backdoor/frontdoor/instrument checks, minimal adjustment sets via d-separation); effect estimation (regression adjustment, IPW, AIPW, CATE meta-learners, 2SLS, difference-in-differences, synthetic control, mediation), counterfactuals in structural causal models, refutation tests and sensitivity analysis (E-value, robustness value).

- **Status:** implemented
- **Domains:** epidemiology, economics, social-science, public-health, climate, biology, policy
- **Primary packages:** causal-learn, networkx, statsmodels, scikit-learn, numpy, scipy
- **Optional packages:** dowhy, econml, tigramite, lingam, pgmpy
- **Data modalities:** tabular, time-series, panel, graphs

**Planned (not implemented):** overlap trimming for estimate_ate; full do-calculus ID algorithm; FCI / latent-variable discovery; PCMCI time-series discovery (tigramite adapter); DoWhy / EconML adapters; double machine learning; staggered DiD estimators; regression discontinuity; event-study plots

**Limitations:**
- Discovery outputs are candidate structures (Markov equivalence classes at best), not proof of causation.
- Identification supports backdoor, frontdoor and instrument criteria, not the full do-calculus/ID algorithm.
- Estimators use linear outcome models and logistic propensity by default; misspecification biases regression adjustment and IPW (AIPW is doubly robust).
- Difference-in-differences implements the canonical 2x2 / TWFE design; staggered-adoption estimators (Callaway-Sant'Anna) are not implemented.
- estimate_ate has no overlap trimming (e.g. Crump et al. 2009) and no matching, weighting-by-balance (CBPS, entropy balancing) or machine-learning nuisance models; on the NSW survey comparison groups its ATT estimates spread widely (docs/EXTERNAL_VALIDATION.md).

## 14. Forecasting Engine (`forecasting`)

Statistical forecasting with prediction intervals: ARIMA/SARIMA and dynamic regression (SARIMAX), ETS / Holt-Winters, unobserved-components state-space models, STL decomposition, GARCH(1,1) volatility, VAR, hierarchical reconciliation (bottom-up, OLS), ensembles, leakage-free rolling-origin evaluation with MAE/RMSE/MAPE/sMAPE/MASE and interval coverage, and conformal interval calibration. Naive, seasonal-naive, drift and mean baselines are always reported.

- **Status:** implemented
- **Domains:** economics, energy, epidemiology, operations, climate, finance, demand-planning
- **Primary packages:** statsmodels, numpy, scipy, pandas
- **Optional packages:** arch, statsforecast, sktime, darts, prophet
- **Data modalities:** time-series

**Planned (not implemented):** seasonal ARIMA order search; automatic ETS model selection (AICc); Theta method; MinT (trace minimisation) reconciliation; multi-level/grouped hierarchies; statsforecast/sktime/darts adapters; Prophet adapter; EGARCH/GJR-GARCH via arch; TBATS / multiple seasonalities; global ML forecasters

**Limitations:**
- Model-based intervals assume correct specification and Gaussian errors; check empirical coverage.
- GARCH is a Gaussian/Student-t GARCH(1,1) only (the 'arch' package is optional and not used).
- Hierarchical reconciliation supports a two-level hierarchy (total = sum of bottom series).
- Automatic ARIMA order search is a small AIC grid, not a full stepwise auto.arima, and is non-seasonal unless seasonal_order is given: on M4's hourly series its sMAPE is about twice auto.arima's (docs/EXTERNAL_VALIDATION.md).
- No automatic ETS model selection (the model is fixed by trend/damped/seasonal) and no Theta method.

## 15. Temporal Analysis Engine (`temporal`)

Temporal data handling and pattern analysis: time-zone-aware timestamp parsing to UTC with irregular-sampling diagnostics, resampling with explicit missing-value policy, rolling windows, as-of temporal joins, lagged cross-correlation, event-interval statistics (burstiness, memory), feature extraction, change-point detection, dynamic time warping and sequence similarity, time-windowed graph statistics, matrix-profile motif discovery and periodicity detection.

- **Status:** implemented
- **Domains:** sensors, finance, epidemiology, operations, neuroscience, social-systems, climate
- **Primary packages:** pandas, numpy, scipy, ruptures, networkx, numba
- **Optional packages:** tsfresh, stumpy, sktime, tslearn
- **Data modalities:** time-series, event-streams, temporal-networks

**Planned (not implemented):** tsfresh full feature catalogue adapter; stumpy-based scalable matrix profile; multivariate DTW; temporal motifs in networks; Hawkes-process event models

**Limitations:**
- Motif discovery is an exact O(n^2) matrix profile bounded to n <= 5000.
- Feature extraction is a compact tsfresh-like subset (about 20 features), not the full tsfresh catalogue.
- Lag analysis assumes equally spaced, aligned series; resample first.

## 16. Spatial Analysis Engine (`spatial`)

Geospatial computation: shapely geometry operations from GeoJSON/WKT, pyproj CRS transformations with round-trip checks, great-circle and ellipsoidal geodesics, KD-tree/STRtree spatial indexing, point-in-polygon joins, spatial autocorrelation (Moran's I, Geary's C with permutation inference, Getis-Ord Gi*), interpolation (IDW, ordinary kriging with fitted variograms, griddata), DBSCAN clustering, geographic networks with accessibility, raster terrain/zonal/focal analysis, 2-D reaction-diffusion and space-time interaction tests (Knox, Mantel).

- **Status:** implemented
- **Domains:** geography, epidemiology, ecology, urban-planning, environment, transport, geology
- **Primary packages:** shapely, pyproj, scipy, numpy, scikit-learn, networkx
- **Optional packages:** geopandas, rasterio, libpysal, esda, pykrige, h3, osmnx
- **Data modalities:** vector-geometries, point-patterns, rasters, geographic-networks

**Planned (not implemented):** geopandas/rasterio file I/O adapters; libpysal/esda adapters; universal kriging / anisotropy; local Moran (LISA) maps; osmnx road-network accessibility; H3 hexagonal indexing; geographically weighted regression

**Limitations:**
- Spatial weights are dense matrices (<= 5000 locations).
- Raster analysis works on in-memory 2-D arrays with an affine geotransform; no file I/O (rasterio optional).
- Kriging is ordinary kriging with an isotropic variogram fitted by weighted least squares.
- Road-network routing (osmnx) and H3 indexing are not available.

## 17. Machine Learning Engine (`machine_learning`)

Supervised learning (linear, ridge, lasso, logistic, random forest, gradient boosting, SVM, kNN, MLP) with held-out and cross-validated metrics, clustering with internal validity indices, dimensionality reduction, cross-validated model comparison, bounded hyperparameter search, permutation importance and structured model cards.

- **Status:** implemented
- **Domains:** biology, medicine, materials, finance, engineering, social-science, climate
- **Primary packages:** scikit-learn, numpy
- **Optional packages:** torch, torch_geometric, xgboost, lightgbm, shap
- **Data modalities:** tabular, feature-matrices

**Planned (not implemented):** PyTorch deep learning adapter; graph neural networks (torch_geometric); SHAP explanations; time-series / grouped cross-validation; categorical feature encoding pipeline; conformal prediction intervals

**Limitations:**
- In-memory data only: at most 200000 rows and 2000 features.
- Hyperparameters are restricted to a per-model whitelist.
- No deep learning or graph neural networks (planned via torch adapters).
- Permutation importance measures predictive reliance, not causal effect.

## 18. Knowledge Graph Engine (`knowledge_graph`)

Semantic knowledge representation: RDF graphs (rdflib), read-only SPARQL, RDFS/OWL-RL inference (owlrl), SHACL validation (pyshacl), ontology extraction, property-graph pattern matching over NetworkX, entity resolution, heuristic text extraction, TransE link prediction, TF-IDF semantic search, k-hop graph retrieval with provenance and reified statement provenance. Ships the UCIP scientific ontology.

- **Status:** partial
- **Domains:** science-of-science, biomedicine, engineering, information-science, general
- **Primary packages:** rdflib, owlrl, pyshacl, networkx, scikit-learn, numpy
- **Optional packages:** neo4j, owlready2, pykeen, qdrant-client
- **Data modalities:** rdf, triples, property_graph, text, ontology

**Planned (not implemented):** neo4j driver adapter (Cypher against a live Neo4j database); owlready2 OWL-DL reasoning (HermiT/Pellet); pykeen embedding models (RotatE, ComplEx, ...); qdrant vector-database semantic search with dense embeddings; RDF-star statements; SPARQL CONSTRUCT/DESCRIBE

**Limitations:**
- Graphs are in-memory; inference limited to 20k input triples, graphs to 100k triples.
- The Cypher-like matcher supports a single path pattern of up to 6 nodes with label/type/property-equality constraints and a list of WHERE filters; no aggregation, OPTIONAL MATCH or variable-length paths.
- Entity/relation extraction is dictionary and trigger-word based (heuristic, no NLP model); outputs are candidates.
- TransE is a small numpy implementation (no GPU, no negative-sampling tricks beyond uniform corruption); it cannot model symmetric or 1-to-N relations well.
- Semantic search is lexical TF-IDF, not dense neural embeddings.
- Graph retrieval returns context subgraphs; it does not call any language model.

## 19. Reasoning Engine (`reasoning`)

Symbolic and probabilistic reasoning: propositional/linear-arithmetic entailment and constraint reasoning with z3, Datalog-style forward chaining with proof traces, abduction of minimal explanations, consistency checking with minimal unsat cores and MaxSAT repairs, exact Bayesian network inference (variable elimination), RDFS ontological closure (rdflib + owlrl) and conjectural Horn-rule induction. Every conclusion is labelled formally_derived, probabilistic or conjecture.

- **Status:** partial
- **Domains:** knowledge-representation, law-and-policy, biomedicine, engineering, science, verification
- **Primary packages:** z3-solver, rdflib, owlrl, numpy
- **Optional packages:** clingo, pgmpy, problog, pyshacl
- **Data modalities:** logic-formulas, rules, knowledge-graphs, probability-tables

**Planned (not implemented):** answer set programming (clingo adapter; clingo not installed); neuro-symbolic interface (schema only, not implemented); first-order quantifier support; stratified negation in Datalog; OWL 2 RL closure option; ProbLog / pgmpy adapters

**Limitations:**
- The formula language covers propositional logic and linear/nonlinear arithmetic over Int/Real (quantifier-free); full first-order quantifiers are not exposed.
- Datalog has no negation-as-failure or aggregates.
- Ontology reasoning is RDFS entailment (owlrl RDFS semantics), not full OWL 2 DL.
- Rule induction considers bodies of length <= 2 over binary predicates.

## 20. Complexity Analysis Engine (`complexity_analysis`)

Nonlinear time-series and complex-systems diagnostics: logistic-map bifurcations and Lyapunov exponents, Rosenstein Lyapunov estimation, correlation and box-counting dimensions, entropies, Hurst/DFA, RQA, Clauset-Shalizi-Newman power laws, scaling laws, early-warning indicators, surrogate tests, phase synchronisation, bifurcation continuation, attractor reconstruction, complexity/emergence proxies and a cautious multi-indicator assessment.

- **Status:** implemented
- **Domains:** physics, neuroscience, climate, ecology, finance, physiology, engineering
- **Primary packages:** numpy, scipy, nolds, antropy, sympy
- **Optional packages:** powerlaw, pyunicorn, PyRQA, EWSmethods, neurokit2
- **Data modalities:** time series, point sets, event sizes, maps and ODEs

**Planned (not implemented):** pseudo-arclength continuation; transfer entropy / causal emergence measures; multifractal DFA; cross-recurrence and joint RQA

**Limitations:**
- RQA uses a dense recurrence matrix (<= 4000 points).
- Rosenstein Lyapunov and correlation dimension are sensitive to embedding, noise and scaling-range selection.
- Power-law LR tests against lognormal use a continuity-corrected lognormal for discrete data.
- Bifurcation continuation is grid-based (no pseudo-arclength continuation / AUTO-style branch switching).

## 21. Resilience Engine (`resilience`)

Robustness and resilience of networked and engineered systems: random vs targeted attacks with the Schneider robustness index, Newman-Ziff percolation thresholds, Motter-Lai cascades with repair-crew recovery curves, redundancy (connectivity, k-cores, disjoint paths), reliability block diagrams, exact and Monte Carlo network reliability, lifetime/MTTF fitting with censoring, dependency criticality, scenario stress tests, restoration ordering and resilience-curve indicators.

- **Status:** implemented
- **Domains:** infrastructure, power grids, water networks, supply chains, telecommunications, reliability engineering
- **Primary packages:** networkx, numpy, scipy
- **Optional packages:** wntr, pandapower, reliability, lifelines, networkit
- **Data modalities:** graphs, reliability block diagrams, failure-time data, performance time series

**Planned (not implemented):** wntr hydraulic resilience adapter; pandapower N-1 contingency adapter; common-cause failure models; fault-tree analysis with minimal cut sets; interdependent restoration scheduling (MILP)

**Limitations:**
- No physics-based flow models (AC power flow, hydraulics); wntr/pandapower adapters are planned.
- Adaptive betweenness attacks are O(n m) per recomputation and limited to moderate graph sizes.
- Exact network reliability is exponential (factoring) and restricted to small graphs; larger graphs use Monte Carlo.

## 22. Uncertainty Quantification Engine (`uncertainty`)

Forward uncertainty quantification: Monte Carlo propagation with correlated inputs, first-order (delta-method) propagation with exact symbolic derivatives, the `uncertainties` package backend, regression-based polynomial chaos expansion with Sobol indices, bootstrap and ensemble intervals, aleatoric vs epistemic decomposition by nested sampling, and Monte Carlo reliability analysis.

- **Status:** implemented
- **Domains:** engineering, physics, climate, metrology, finance, biology, risk
- **Primary packages:** numpy, scipy, sympy, uncertainties
- **Optional packages:** chaospy, openturns, UQpy
- **Data modalities:** expressions, distributions, ensembles, samples

**Planned (not implemented):** FORM/SORM reliability methods; subset simulation / importance sampling for rare events; PCE for arbitrary marginals (Askey scheme, Nataf transform); Bayesian model calibration (inverse UQ); chaospy/OpenTURNS adapters

**Limitations:**
- Models are safe expressions; black-box simulators should be wrapped via the sensitivity engine's engine-model interface.
- Polynomial chaos supports independent normal and uniform inputs only.
- Reliability uses crude Monte Carlo; very small failure probabilities (< 1e-5) need many samples.

## 23. Digital Twin Engine (`digital_twin`)

Model-based digital twins: versioned twin definitions (safe-expression ODE dynamics, sensors with noise, health thresholds), synthetic sensor streams with fault injection, EKF state synchronization with sympy-derived Jacobians, deterministic historical replay, a stateless real-time estimation step, calibration, remaining-useful-life prediction, scenario analysis and innovation-based health monitoring.

- **Status:** partial
- **Domains:** engineering, manufacturing, energy, infrastructure, healthcare, environment
- **Primary packages:** numpy, scipy, sympy
- **Optional packages:** asyncua, paho-mqtt, fmpy, filterpy
- **Data modalities:** time_series, sensor_streams, equations

**Planned (not implemented):** OPC UA signed/encrypted sessions with server-held credentials; FMI/FMU co-simulation (fmpy); unscented / ensemble Kalman filters; joint state-parameter estimation; persistent twin registry with version history (uses runtime storage)

**Limitations:**
- EKF linearization can diverge for strongly nonlinear dynamics or poor initial estimates (no UKF/particle filter).
- Parameters are fixed during assimilation (joint state-parameter estimation requires augmenting the state).
- Live connectivity is read-only OPC UA (Read service, anonymous sessions) and MQTT (QoS 0 subscribe). There is no write path, no OPC UA subscriptions/history read, no authenticated or certificate-secured OPC UA sessions and no FMI/FMU co-simulation. Connectors need an administrator allow-list and a per-request approval.
- RUL prediction uses simple linear/exponential degradation models with bootstrap intervals.

## 24. Visualization Engine (`visualization`)

Builds validated, machine-readable visualization specs (Plotly figure JSON, network specs, tables, LaTeX) for statistical charts, time series, network/dynamic/multilayer graphs (server-side seeded layouts), correlation heatmaps, geographic maps, surfaces, phase portraits with nullclines and fixed points, bifurcation diagrams with Lyapunov exponents, chaotic attractors, Sankey flows, uncertainty bands and simulation animations; validates any spec against the UCIP schema; renders specs to static PNG/SVG with matplotlib.

- **Status:** partial
- **Domains:** all
- **Primary packages:** matplotlib, networkx, numpy, scipy, sympy
- **Optional packages:** plotly, kaleido, cartopy, pyvista, bokeh, datashader
- **Data modalities:** tables, time_series, networks, fields, geospatial, trajectories, ensembles

**Planned (not implemented):** plotly+kaleido exact static export; cartopy coastline basemaps for geographic maps; pyvista volume/isosurface rendering; datashader aggregation for millions of points; MP4/GIF export of animations; vega-lite spec output

**Limitations:**
- Static rendering uses matplotlib: 3-D surfaces render as filled contours, geographic maps have no coastline basemap, Sankey diagrams use a simple column layout, and animations render their first frame only.
- Interactive rendering is left to the web workbench (Plotly.js / Cytoscape); no server-side Plotly/kaleido export.
- No tiled/datashaded rendering for very large data (points are capped at 20 000 per trace).

## 25. Experimentation Engine (`experimentation`)

Designs (full/fractional factorial with alias structure, one-factor sweeps, Latin hypercube, Sobol, random) and executes reproducible computational experiments over any registered engine in-process; extracts metrics by dot-path, aggregates repetitions with t confidence intervals, estimates main and interaction effects with ANOVA, compares configurations with paired Wilcoxon tests (Holm-adjusted), verifies reproducibility by hashing outputs, runs random-search and Gaussian-process Bayesian hyperparameter optimisation and writes a Markdown report with environment information.

- **Status:** partial
- **Domains:** all
- **Primary packages:** numpy, scipy, statsmodels, scikit-learn, pandas
- **Optional packages:** mlflow, wandb, dvc, optuna
- **Data modalities:** experiment_definitions, run_tables, metrics

**Planned (not implemented):** MLflow / Weights & Biases / DVC run tracking adapters; Optuna TPE and Hyperband/ASHA (successive halving is implemented); D-optimal and central-composite designs; parallel child execution through the job runtime; persistent experiment registry linked to Evidence records

**Limitations:**
- Sequential execution only, capped at 500 child runs per request and a wall-clock budget.
- No external experiment tracking (MLflow / Weights & Biases / DVC adapters are planned).
- Bayesian optimisation supports numeric search dimensions only (categorical choices require random search).
- Wall-clock metrics (duration_s) are not reproducible and are excluded from reproducibility hashes.

## 26. Symbolic Computing Engine (`symbolic_computing`)

Computer algebra on safely parsed expressions: simplification and rewriting, differentiation, integration, equation and system solving, polynomial algebra, series, limits, symbolic matrices, substitution and dimensional-consistency checking, with LaTeX for every result.

- **Status:** implemented
- **Domains:** mathematics, physics, engineering, chemistry, education
- **Primary packages:** sympy
- **Optional packages:** symengine
- **Data modalities:** expressions, equations, symbolic-matrices

**Planned (not implemented):** symbolic ODE solving (dsolve); unit conversion via sympy.physics.units; Groebner bases; symengine backend

**Limitations:**
- Budgeted SymPy calls run in a forkserver child process killed on timeout; where processes are unavailable (or UCIP_SYMBOLIC_ISOLATION=thread) a daemon thread is used, which cannot be killed.
- Symbolic matrices are limited to 6x6.
- Dimensional analysis uses user-declared base-dimension exponents (no unit conversion).
- Differential-equation solving (dsolve) is not exposed.

## 27. Information Theory Engine (`information_theory`)

Shannon information measures on samples: entropies, (conditional) mutual information with plug-in, Miller-Madow and Kraskov kNN estimators, KL/JS divergence, information gain, transfer entropy with permutation significance, pairwise information-transfer networks with FDR control and Williams-Beer partial information decomposition.

- **Status:** implemented
- **Domains:** neuroscience, biology, climate, finance, machine-learning, complex-systems, communications
- **Primary packages:** numpy, scipy
- **Optional packages:** dit, IDTxl, pyinform, JIDT
- **Data modalities:** discrete-samples, time-series, probability-vectors, continuous-samples

**Planned (not implemented):** KSG (kNN) transfer entropy for continuous data; multivariate / conditional TE network inference (IDTxl); alternative PID measures (BROJA, I_ccs); NSB / Chao-Shen entropy estimators; dit adapter

**Limitations:**
- Plug-in estimators are biased for small samples relative to the number of states.
- Transfer entropy uses discrete plug-in estimation only (no KSG-based TE).
- PID uses the Williams-Beer I_min redundancy, which is known to overestimate redundancy in some cases.
- Transfer entropy measures predictive information flow, not causal influence.

## 28. Signal Processing Engine (`signal_processing`)

Spectral analysis (FFT, Welch/periodogram PSD, STFT spectrograms), IIR/FIR filter design with zero-phase filtering and frequency responses, discrete and continuous wavelet transforms with denoising, peak detection, cross-correlation lag estimation, analytic-signal envelope and instantaneous frequency, signal features and resampling. Sampling rate and units are preserved in every output.

- **Status:** implemented
- **Domains:** engineering, neuroscience, physics, geophysics, acoustics, biomedical, communications
- **Primary packages:** numpy, scipy, PyWavelets
- **Optional packages:** librosa, mne
- **Data modalities:** time-series, uniformly-sampled-signals

**Planned (not implemented):** Lomb-Scargle periodogram for uneven sampling; multichannel coherence / cross-spectral density; adaptive filters (LMS/RLS); empirical mode decomposition; multitaper spectra

**Limitations:**
- In-memory signals up to 2000000 samples; single-channel per request.
- Non-uniform sampling (Lomb-Scargle) and multichannel/array processing are not provided.

## 29. Control Systems Engine (`control_systems`)

Linear control analysis and design in simulation: transfer functions and state space, poles/zeros, stability and Routh-Hurwitz, step/impulse/forced responses, Bode/Nyquist with margins, controllability/observability, PID simulation and tuning, LQR/Kalman/LQG, constrained linear MPC (cvxpy), ARX and FOPDT identification and H-infinity/H2 norms. Simulation only: never connect these results directly to a real or safety-critical system.

- **Status:** partial
- **Domains:** engineering, robotics, process-control, aerospace, energy, biomedical
- **Primary packages:** control, scipy, numpy, cvxpy
- **Optional packages:** slycot, do-mpc, casadi, GEKKO, harold
- **Data modalities:** transfer_functions, state_space, time_series

**Planned (not implemented):** H-infinity synthesis for general plants (loop shifting) and mixed-sensitivity helpers; mu-analysis / structured singular value; adaptive control (MRAC, self-tuning regulators); nonlinear MPC (do-mpc/CasADi); gain scheduling; subspace identification (N4SID); time-delay systems beyond Padé approximation

**Limitations:**
- Simulation only; no hardware or real-time interfaces.
- Transfer-function algorithms are SISO; state-space algorithms support MIMO where noted.
- Time delays are not represented in LTI models (FOPDT dead time is identified but simulated only via Padé if needed).
- MPC is linear with quadratic cost; nonlinear MPC (do-mpc/CasADi) is not available.
- H-infinity synthesis covers the DGKF-normalised output-feedback problem (D11 = D22 = 0); loop shifting / scaling of general plants, mixed-sensitivity weighting helpers and mu-analysis are not implemented.
- Adaptive control (MRAC, gain scheduling) is not implemented.
- `lqr` refuses an indefinite Q (some H-infinity-type Riccati problems have one) and relies on SciPy's Schur-based solvers plus Newton refinement; it does not use slycot's SB02OD/SB02MD, and fails where SciPy finds no finite solution (CAREX 2.6 at 1e9). On ill-conditioned equations the error follows the conditioning (down to 7.8 digits on DAREX 2.5 at 1e8).

## 30. Game Theory Engine (`game_theory`)

Strategic interaction analysis: Nash equilibria of bimatrix games (support/vertex enumeration, Lemke-Howson via nashpy), zero-sum minimax by LP, dominance elimination and pure equilibria, n-player pure equilibria, iterated prisoner's dilemma tournaments, replicator dynamics with ESS tests, Moran fixation probabilities, subgame-perfect equilibria by backward induction, Shapley value and core, Nash/Rubinstein bargaining, and fictitious-play / best-response learning dynamics.

- **Status:** partial
- **Domains:** economics, political-science, biology, security, multi-agent-systems, ecology
- **Primary packages:** nashpy, numpy, scipy
- **Optional packages:** axelrod, openspiel, gambit
- **Data modalities:** payoff-matrices, game-trees, coalitional-games

**Planned (not implemented):** nucleolus; coalition formation / stable partitions; imperfect-information extensive games (OpenSpiel adapter); correlated equilibria; axelrod library adapter; Bayesian games

**Limitations:**
- Support/vertex enumeration are exponential and limited to small games; they assume non-degenerate games for completeness.
- Extensive-form analysis covers perfect information only.
- Shapley value is exact up to 12 players (2^n coalitions).

## 31. Topological Data Analysis Engine (`topological`)

Persistent homology of point clouds, distance matrices and graphs (ripser), Betti curves, persistence entropy, bottleneck/Wasserstein diagram distances (persim), explicit Vietoris-Rips complexes with Euler characteristic and GF(2) Betti numbers, sublevel-set H0 persistence of images, and the Mapper algorithm.

- **Status:** partial
- **Domains:** materials, neuroscience, biology, cosmology, machine-learning, networks, imaging
- **Primary packages:** ripser, persim, numpy, scipy, networkx
- **Optional packages:** gudhi, giotto-tda, kmapper, scikit-learn
- **Data modalities:** point-clouds, distance-matrices, images, graphs

**Planned (not implemented):** 3-D cubical persistence; alpha / witness complexes (gudhi, pending a licensing decision); multi-dimensional Mapper lenses; giotto-tda pipeline adapter; zigzag / multiparameter persistence

**Limitations:**
- Point clouds up to 3000 points (maxdim 2 limited to 400 points).
- Cubical persistence is for 2-D images only (H0 and H1); no 3-D volumes.
- No alpha or witness complexes: gudhi, which provides them, bundles GPL-licensed CGAL code, so adding it is a licensing decision for the deploying organisation.
- Mapper uses a 1-D lens with a uniform interval cover.

## 32. Multiscale Engine (`multiscale`)

Cross-scale analysis with explicit assumptions: hierarchical micro→meso→macro aggregation with unit checks and verified conservation, particle-to-field coarse-graining, wavelet multiresolution analysis (Parseval check), time-series scale aggregation and variance scaling, network renormalization into supernodes, random-walk→diffusion mapping, a heterogeneous multiscale method (stochastic logistic agents ↔ logistic ODE), unit-validated model coupling, scale-dependent parameter estimation and multi-resolution community analysis.

- **Status:** partial
- **Domains:** physics, materials, biology, ecology, climate, networks, engineering
- **Primary packages:** numpy, scipy, pywavelets, networkx, sympy, scikit-learn
- **Optional packages:** openmm, ase, MDAnalysis, dolfinx, pint
- **Data modalities:** particles, fields, time_series, networks, hierarchies, units

**Planned (not implemented):** OpenMM / ASE molecular simulation adapters; MDAnalysis trajectory coarse-graining; dolfinx continuum solvers for macro scale; dynamic co-simulation of coupled models (time-stepping, waveform relaxation); pint-based unit registry; equation-free projective integration

**Limitations:**
- No molecular dynamics, DFT or finite-element backends (OpenMM/ASE/MDAnalysis/dolfinx adapters are planned).
- The heterogeneous multiscale method is a toy (birth-death agents ↔ logistic ODE) demonstrating the HMM pattern.
- Unit registry is a small built-in table (no affine units such as °C; no pint integration).
- Model coupling executes algebraic (steady-state) interface relations only, by topological order or fixed-point iteration; dynamic co-simulation with time-stepping is not implemented.

## 33. Stochastic Processes Engine (`stochastic_processes`)

Markov chains (DTMC/CTMC: classes, stationary laws, absorption, hitting times, transient expm), Brownian and geometric Brownian motion, random walks (lattice and graph), homogeneous and non-homogeneous Poisson processes, renewal processes, Ornstein-Uhlenbeck (exact discretisation and estimation), general SDEs (Euler-Maruyama/Milstein with strong-order check), birth-death processes, Gillespie SSA, Markovian queues via CTMC and discrete HMMs (forward-backward, Viterbi, Baum-Welch).

- **Status:** implemented
- **Domains:** physics, finance, biology, chemistry, operations research, epidemiology, signal processing
- **Primary packages:** numpy, scipy, sympy, networkx
- **Optional packages:** hmmlearn, sdeint, gillespy2, pomegranate
- **Data modalities:** transition matrices, rate tables, reaction networks, symbolic drift/diffusion, symbol sequences

**Planned (not implemented):** multi-dimensional SDEs and Stratonovich calculus; tau-leaping and next-reaction method; Gaussian-emission HMMs; fractional Brownian motion; Levy and compound Poisson processes; phase-type distributions

**Limitations:**
- Dense matrices for Markov chains (<= 2000 states for DTMC, <= 500 for transient CTMC)
- Scalar SDEs only (multi-dimensional SDE systems planned)
- Gillespie direct method only (tau-leaping planned)
- HMMs with discrete emissions only

## 34. Anomaly Detection Engine (`anomaly_detection`)

Point, contextual, collective, temporal, graph and distributional anomalies: robust z/MAD/IQR/Grubbs/generalised ESD, Isolation Forest, LOF, one-class SVM, MCD, PCA reconstruction, PyOD ECOD/COPOD/kNN, rank ensembles, STL and seasonal-hybrid ESD, matrix-profile discords, OddBall egonets, EWMA/CUSUM streaming, ruptures change points with regime statistics, and KS/PSI/MMD drift tests.

- **Status:** implemented
- **Domains:** operations monitoring, fraud, cybersecurity, industrial sensors, finance, healthcare, networks
- **Primary packages:** numpy, scipy, scikit-learn, pyod, statsmodels, ruptures, networkx
- **Optional packages:** river, stumpy, torch (autoencoders), alibi-detect, merlion
- **Data modalities:** univariate series, tabular features, graphs, data streams, reference/current samples

**Planned (not implemented):** river online detectors (Half-Space Trees); autoencoder / LSTM reconstruction detectors; stumpy matrix profile backend; multivariate time-series anomalies (VAR residuals); explainability via SHAP for tree detectors

**Limitations:**
- Deep autoencoder detectors are planned (torch not installed); PCA reconstruction is the linear analogue.
- Streaming detectors are implemented in batch-simulated online form (river adapter planned).
- Matrix-profile discord search is quadratic (bounded by n^2 m <= 5e9).

## 35. Sensitivity Analysis Engine (`sensitivity_analysis`)

Global and local sensitivity analysis: variance-based Sobol indices (first, total, second order with bootstrap confidence intervals), Morris elementary-effects screening, FAST, and derivative-based local elasticities, for safe-expression models or for models defined by any other UCIP engine algorithm.

- **Status:** implemented
- **Domains:** engineering, environmental-modelling, epidemiology, economics, systems-biology, climate
- **Primary packages:** SALib, numpy
- **Optional packages:** openturns
- **Data modalities:** expressions, engine-models, parameter-ranges

**Planned (not implemented):** non-uniform / correlated input distributions (Shapley effects); delta moment-independent measure; PAWN and DGSM indices; parallel evaluation of engine models via the runtime job queue; given-data (sampling-free) sensitivity estimators

**Limitations:**
- At most 20000 model evaluations for expressions and 2000 for engine models.
- Only uniform independent inputs (no correlated inputs or non-uniform marginals).
- Engine models are evaluated sequentially in-process.

## 36. Inverse Problems Engine (`inverse_problems`)

Recovers causes from effects: ODE parameter identification with covariance, Fisher-information identifiability and profile likelihoods; Tikhonov (L-curve, GCV, discrepancy) and truncated-SVD regularization; sparse reconstruction (LASSO, ISTA/FISTA, OMP); Bayesian inversion (closed-form linear-Gaussian, emcee MCMC for ODE parameters); 1-D deconvolution and diffusion source localization with explicit non-uniqueness reporting.

- **Status:** implemented
- **Domains:** systems-biology, pharmacokinetics, geophysics, imaging, environmental-science, engineering
- **Primary packages:** scipy, numpy, emcee, scikit-learn, sympy
- **Optional packages:** pylops, hippylib, deepxde
- **Data modalities:** time-series, matrices, signals, sensor-networks

**Planned (not implemented):** PDE-constrained inversion (hIPPYlib); physics-informed neural networks (DeepXDE); matrix-free operators (PyLops); total-variation regularization; global structural identifiability (DAISY/SIAN-style); multi-dimensional source estimation

**Limitations:**
- Dense linear algebra only (<= 3000 unknowns); no matrix-free operators (pylops planned).
- ODE identifiability diagnostics are local (at the estimate); global structural identifiability (differential algebra) is not analyzed.
- Diffusion source estimation is 1-D with an instantaneous point release at t = 0.
- Sequential hidden-state estimation is delegated to the data_assimilation engine.

## 37. Data Assimilation Engine (`data_assimilation`)

Sequential and variational state estimation: Kalman filter + RTS smoother, EKF (symbolic Jacobians), UKF, stochastic EnKF with inflation, bootstrap particle filter, multi-sensor fusion, EnKF assimilation into ODE models with joint parameter estimation, 3D-Var and strong-constraint 4D-Var with adjoint gradients. Reports innovations, NIS/NEES consistency and log-likelihood.

- **Status:** implemented
- **Domains:** navigation-tracking, geoscience, epidemiology, robotics, engineering, ecology
- **Primary packages:** numpy, scipy, sympy, filterpy
- **Optional packages:** pykalman, dapper
- **Data modalities:** time-series, sensor-streams, state-space-models

**Planned (not implemented):** covariance localization (Gaspari-Cohn); ensemble square-root filters (ETKF/LETKF); weak-constraint 4D-Var; adaptive Q/R estimation; pykalman EM parameter learning; DAPPER adapter; auxiliary / regularized particle filters

**Limitations:**
- Dense covariances: state dimension limited to small/medium systems (no localization).
- Model error in 4D-Var is not represented (strong constraint).
- Particle filters degenerate in high dimension; no auxiliary or regularized variants.
- Continuous models are discretized with fixed-step RK4 (Q is the per-step process noise).

## 38. Formal Verification Engine (`formal_verification`)

Formal and semi-formal verification: SMT solving and validity proofs with counterexamples (Z3), bounded model checking and k-induction for symbolic transition systems, LTL safety via BMC, explicit-state reachability and CTL model checking, DTMC and MDP (max/min) probabilistic reachability, CNF SAT (PySAT) with cardinality encodings, linear-arithmetic consistency and explicitly empirical property-based testing. SMT verdicts can be cross-checked by cvc5 when it is installed.

- **Status:** partial
- **Domains:** software-engineering, hardware, control, mathematics, safety-critical-systems, protocols
- **Primary packages:** z3-solver, python-sat, numpy, scipy
- **Optional packages:** cvc5, stormpy, pysmt, crosshair, hypothesis
- **Data modalities:** logical_formulas, transition_systems, kripke_structures, markov_chains, cnf

**Planned (not implemented):** stormpy adapter (PCTL with rewards, large models); pysmt backends; CrossHair symbolic execution of Python contracts; bit-vector and array theories; LTL liveness via lasso-shaped BMC / Büchi automata; IC3/PDR invariant inference

**Limitations:**
- No bit-vector, array or floating-point sorts in the formula language (Bool, Int, Real only).
- Nonlinear integer arithmetic is undecidable: Z3 may return unknown (reported as verdict 'unknown').
- BMC without a completeness threshold only shows absence of counterexamples up to the bound (verdict 'unknown').
- LTL support is the safety fragment G(phi) with nested X operators; liveness (F, U) is not checked by BMC here.
- Explicit-state algorithms are limited to ~100k states; DTMC to 20k states (dense linear solve on the 'maybe' set).
- Property-based tests are random sampling: absence of counterexamples is empirical, never a proof.
- SAT time limits apply only to Glucose, MiniSat and MapleSAT; the default CaDiCaL (and Lingeling) cannot be interrupted in-process, and UNSAT answers carry no proof certificate.
- MDP reachability covers unbounded (max/min) reachability only, up to 5000 states and 200k transitions; no rewards, bounded-step or PCTL nesting.
- The cvc5 cross-check re-decides the same z3-built formula (via SMT-LIB 2); it guards against a solver bug, not a modelling error.

## 39. Scientific Discovery Engine (`scientific_discovery`)

Data-driven discovery of candidate scientific structure: SINDy (pysindy + independent numpy STLSQ), weak-form SINDy for noisy data, PDE-FIND for spatio-temporal fields, Hankel (delay-embedding) DMD, sparse symbolic regression with Pareto front, DMD and EDMD/Koopman, conservation-law discovery, Buckingham Pi dimensional analysis, scaling laws, latent-space SINDy, hidden-variable heuristics, model comparison with simulation-based validation, and hypothesis generation. Results are candidates validated on held-out data, never proofs.

- **Status:** partial
- **Domains:** physics, biology, ecology, chemistry, engineering, climate, neuroscience
- **Primary packages:** pysindy, pydmd, numpy, scipy, sympy
- **Optional packages:** pysr, deepxde, neuraloperator, pykoopman
- **Data modalities:** time_series, trajectories, tabular, snapshots, dimensions

**Planned (not implemented):** physics-informed neural networks (deepxde); neural operators (neuraloperator); weak-form PDE discovery; HAVOK (forced delay-coordinate models); SINDy with control inputs; Bayesian SINDy posteriors; pykoopman deep Koopman models

**Limitations:**
- SINDy/regression accuracy depends strongly on derivative estimation; noisy data needs smoothing, the weak form or more samples.
- PDE-FIND uses finite differences: with 1% noise it already picks the wrong terms, and a high held-out R^2 does not certify the support. No weak-form PDE discovery.
- Hankel DMD assumes uniform sampling and a (near) finite-dimensional Koopman-invariant subspace.
- Exhaustive subset search is exponential in max_terms and is capped by max_subsets.
- Hidden-variable detection is heuristic (delay-embedding gain and false nearest neighbours), not a test with controlled error rates.
- PySR symbolic regression requires Julia and the pysr package (not bundled); PINNs and neural operators are not implemented.

## 40. Autonomous Research Engine (`autonomous_research`)

Bounded research orchestration: pattern-oriented modeling with ABC, multi-criteria candidate ranking, deterministic research planning; role-based orchestration with budgets and approvals via /api/v1/research.

- **Status:** partial
- **Domains:** all
- **Primary packages:** numpy, scipy
- **Optional packages:** anthropic (optional narrative/hypothesis proposals; external transfer needs approval)
- **Data modalities:** equations, tabular, time_series

**Planned (not implemented):** SMC-ABC; active-learning experiment selection loop; literature retrieval connectors (approval-gated)

**Limitations:**
- No literature retrieval: references are recorded only when supplied by the user.
- Orchestration is rule-based; LLM use is optional, approval-gated and limited to proposing hypotheses.
- ABC uses rejection sampling (no SMC-ABC) and may need many simulations for tight posteriors.

