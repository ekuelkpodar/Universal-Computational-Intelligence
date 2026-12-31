# UCIP Web Workbench

The workbench (`apps/web`) is the browser front end of the platform. It is a thin client over
the REST API (`/api/v1`): every engine, algorithm, input form, number and chart on screen comes
from an API response. Engine lists are never hard-coded — laboratories declare *which* engines
they are interested in, and only the engines the registry actually reports are shown (missing
ones are listed as "not registered on this server").

Development, build and authentication instructions are in `apps/web/README.md`.

## Layout and navigation

* **Sidebar.** Pages are grouped (Platform, Laboratories, Knowledge & research, Registries,
  Operations). Each group can be folded; the group holding the current page always stays open.
  *Collapse* shrinks the sidebar to an icon rail. Both choices are remembered in this browser.
  On small screens the sidebar opens as a drawer from the menu button.
* **Top bar.** A breadcrumb shows where you are. The connection button shows whether the API is
  reachable; clicking it shows the server version, engine count, isolation mode and access mode
  (with a link to set an API key). The last button switches between light and dark themes.
* **Search (command palette).** Press <kbd>Ctrl</kbd>/<kbd>⌘</kbd>+<kbd>K</kbd> or <kbd>/</kbd>, or
  click the search box, to find any page, engine or algorithm by name, identifier, capability or
  description (all words must match). <kbd>↑</kbd>/<kbd>↓</kbd> move, <kbd>Enter</kbd> opens,
  <kbd>Esc</kbd> closes. Choosing an algorithm opens its engine on the *Run* tab with that algorithm
  selected. With an empty query the palette lists recently opened items and common actions
  (switch theme, new workflow, upload a dataset).
* **Accessibility.** A *Skip to content* link is the first focusable element, keyboard focus is
  always visible, icon-only buttons have labels, and animations are reduced when the operating
  system asks for reduced motion.

## Shared building blocks

| Component | Purpose | Endpoints |
|---|---|---|
| `SchemaForm` | Renders an algorithm's JSON-Schema `input_schema` (enums, numbers with bounds, booleans, multi-select enums, `$ref`/`$defs`, nullable unions, free JSON) with client-side validation, schema defaults, "skeleton" insertion and `+ dataset ref` buttons. | – |
| `RunAlgorithm` | Engine → algorithm selection, algorithm metadata, form or raw-JSON mode, execution options (seed, timeout, priority, cache, experiment), *Validate* and *Run*, session run history. | `GET /engines`, `GET /engines/{id}/algorithms/{alg}`, `POST /engines/{id}/validate`, `POST /engines/{id}/execute`, `GET /experiments` |
| `JobView` | Live job status via SSE (`/jobs/{id}/events?api_key=…`) with polling fallback, progress, cancel, error, warnings, assumptions, validation checks, uncertainty table, visualizations, outputs JSON tree, artifacts, provenance (incl. PROV-JSON), raw request. | `GET /jobs/{id}`, `GET /jobs/{id}/events`, `POST /jobs/{id}/cancel`, `GET /jobs/{id}/provenance` |
| `VizRenderer` | Renders engine `VisualizationSpec`s: Plotly figures (lazy), networks (Cytoscape), tables, LaTeX (KaTeX); unknown kinds fall back to JSON. | – |
| `DatasetPicker` | Inserts `{"$ref": "dataset:<id>#col"}` / `#c1,c2` / whole-table references into any form field. | `GET /datasets` |
| `LabLauncher` | Lists the algorithms of the engines a laboratory targets (resolved against the live registry) next to a `RunAlgorithm`. | `GET /engines` |
| `SweepPanel` | Parameter sweep: builds a one-node workflow with a `sweep`, executes it and plots a metric against the swept parameter. | `POST /workflows`, `POST /workflows/{id}/execute`, `GET /workflow-runs/{id}` |
| `TimeSeriesExplorer` | Replays time-indexed outputs of runs with a slider/play head and overlays several runs. | – |
| `GraphEditor`, `CyGraph` | Interactive graph editing (add/connect/delete, edge-list import/export) and rendering. | – |

## Pages

### Platform

* **Home** (`/`) — plain-language introduction for new users: what the platform does, eight task cards that open the laboratories, a four-step "how it works", the external-validation headline figures (from `docs/EXTERNAL_VALIDATION.md`), live counts and recent runs. `GET /overview`, `GET /jobs`.
* **Dashboard** (`/dashboard`) — counts of engines/algorithms/jobs/datasets/workflows/experiments/models/hypotheses/research projects, job outcome stats, resource utilisation, algorithm maturity breakdown, recent findings and recent jobs. `GET /overview`, `GET /jobs`.
* **Engine Explorer** (`/engines`) — grid or table of all registered engines with search and filters (subsystem, domain, status, data modality, "available algorithms only"), all filter state in the URL. `GET /engines`.
* **Engine detail** (`/engines/:id`) — overview (capabilities, packages, assumptions, limitations, planned work), algorithm table, *Run* tab (`RunAlgorithm`, accepts `?algorithm=` and `?inputs=` deep links), engine documentation (Markdown) and health check. `GET /engines/{id}`, `GET /engines/{id}/health`.
* **Jobs** (`/jobs`, `/jobs/:id`) — filterable job list (auto-refreshes while jobs run) and full `JobView`. `GET /jobs`, `GET /jobs/{id}`.
* **Workflow Builder** (`/workflows`, `/workflows/:id`, `/workflows/new`) — list, import JSON, local templates; React Flow canvas with drag-and-drop palette (live registry), engine/approval/sub-workflow nodes, per-node `SchemaForm` with "← upstream" output references (`{"$ref": "node:<id>.outputs.<path>"}`), sweeps, conditions, retries, timeouts, seeds, `validation_required`; validate (errors pinned to nodes), save (versioned), execute, live per-node run state, approval gates (approve/reject → resume), replay with reproducibility verdict, version history. `POST /workflows/validate`, `POST /workflows`, `GET /workflows/{id}`, `POST /workflows/{id}/execute`, `GET /workflow-runs/{id}`, `POST /workflow-runs/{id}/resume`, `POST /workflow-runs/{id}/replay`.

### Laboratories

All laboratories run real engine algorithms through `POST /engines/{id}/execute` and show the
full job result; each also has an "all algorithms" launcher for the engines it targets.

* **Mathematical** — expression workbench (KaTeX preview rendered from `symbolic_computing.substitute`; simplify/expand/factor/differentiate/integrate/series/limit/solve; numeric roots), function plotter (numerical vs symbolic derivative, arbitrary-precision evaluation), ODE solver with presets and phase portrait (`numerical.ode_solve`).
* **Network** — graph editor plus random-graph generation, centrality, communities and summary statistics (`graph.*`); propagation/resilience, temporal/multilayer/hypergraph and synchronisation launchers with the current graph injected into matching schema fields.
* **Simulation** — simulation, agent-based, system-dynamics, multiscale, stochastic processes, propagation and network-dynamics launchers, parameter sweeps and time-series replay/overlay.
* **Statistical** — statistical, probability, information-theory, uncertainty, sensitivity-analysis, machine-learning and spatial launchers with dataset auto-binding.
* **Causal** — causal discovery/inference launcher with DAG rendering of discovered structure.
* **Optimization** — optimization, decision, control, game-theory and inverse-problem launchers; Pareto-front detection and plotting for multi-objective results.
* **Complexity** — complexity analysis, information theory, temporal, signal processing, topological and synchronisation launchers.
* **Discovery** (`/labs/discovery`, `?inv=<id>` preselects a run) — question-driven investigations (`POST /discovery/investigate`, `GET /discovery/runs[/{id}]`): stage stepper with per-stage summaries and jobs, candidate models with KaTeX equations, complexity-vs-hold-out-error plot, observed-vs-predicted overlay from the stored hold-out predictions, linked hypotheses, Markdown report.
* **Digital Twin** — digital-twin, forecasting, temporal, anomaly and control launchers with time-series replay.

### Knowledge & research

* **Research Workspace** (`/research`, `/research/:id`) — research projects (question, datasets, domain, objective, constraints, literature, budgets, approval checkpoints, optional LLM use), agent log, plan, budget usage, approvals (`POST /research/{id}/approve`), cancel, skeptic/experiment/reproducibility/safety findings, hypotheses comparison and report. Hypothesis registry with detail pages (`/research/hyp_…`): status transitions (`POST /hypotheses/{id}/status`, server-enforced rules), evidence (`POST /hypotheses/{id}/evidence`), revision history.
* **Knowledge Graph Explorer** (`/knowledge`) — Cytoscape view of `GET /knowledge/graph` with focus entity, depth, type filters (classes from the ontology), node limit and layout; entity search (`POST /knowledge/query {search}`); node panel with literal properties and incoming/outgoing relations (click to refocus); SPARQL console with examples (`POST /knowledge/query {sparql}`, SELECT/ASK/CONSTRUCT); ontology classes/properties, Turtle, SHACL shapes and on-demand SHACL validation (`POST /knowledge/validate`).

### Registries

* **Datasets** (`/datasets`, `/datasets/:id`) — drag-and-drop upload with metadata (`POST /datasets`), searchable list; detail: preview, profile (schema/statistics, histograms, missingness, correlation heatmap, leakage warnings, modality hints), declarative transform builder producing new versions (`POST /datasets/{id}/transform`), lineage (`GET /datasets/{id}/versions`), objective-based algorithm recommendations (`POST /recommend`) with one-click runs whose inputs are auto-bound to dataset columns, metadata and delete.
* **Experiments** (`/experiments`, `/experiments/:id`) — create/search experiments (`POST/GET /experiments`); detail: runs table with varying parameters and selectable scalar output metrics (each run's job is fetched), metric-vs-parameter comparison plot, "Add run" (a `RunAlgorithm` pre-bound to the experiment), and a **reproducibility check** that re-submits each run's exact request with the cache disabled and compares outputs leaf-by-leaf (relative tolerance 1e-9).
* **Models** (`/models`, `/models/:id`) — search/filter by kind, register (JSON document), multi-select comparison (`POST /models/compare`); detail: model card (intended use, calibration data, source execution, metrics, assumptions, limitations, validation), versions with comparison, representation and parameters.
* **Domain Marketplace** (`/domains`, `/domains/:id`) — domain plugin cards (engine availability, workflow/dataset counts); detail: disclaimers, description, engines (missing ones flagged), assumptions, constraints, known relationships, validation rules, ontology/units/entities/relationships, model templates; workflows can be opened in the builder or imported and saved (`POST /workflows`); shipped datasets can be registered (`POST /domains/{id}/datasets/{file}/register`).

### Operations

* **Resource Monitor** (`/resources`) — CPU/memory/disk/GPU, worker pool and isolation, running/queued jobs, job outcome counters, duration histogram, jobs and failure rate per engine, live queue; auto-refresh every 3 s. `GET /resources`.
* **Administration** (`/admin`) — engine enable/disable switches (`POST /engines/{id}/enabled`), API keys (list, create with show-once dialog, revoke: `GET/POST /admin/keys`, `DELETE /admin/keys/{id}`), execution defaults (`GET/POST /admin/settings`), audit log with filter (`GET /admin/audit`), external integrations, engine and domain load errors. Shows a notice instead when the key lacks the admin role.
* **Settings** (`/settings`) — API key (stored in localStorage, access test incl. admin detection), theme, server info (`GET /health`), local data.

## Verification

`npm run build` (strict `tsc -b` + Vite) completes with zero type errors. A Playwright script
loads every route (34 including detail pages and the 404 page) in dark and light themes and fails
on console errors, uncaught exceptions, HTTP ≥ 400 API responses or the error boundary; all
routes pass. The end-to-end script opens the Engine Explorer, selects *Numerical Engine → Run →
quad*, fills `exp(-x^2)` on [-5, 5] through the generated form, validates, runs and checks the
output (1.7724538509…, i.e. √π); uploads a CSV through the Datasets page and opens its profile;
and runs the experiment reproducibility check (all runs reproduced bit-for-bit).

## Known gaps (API side)

* `POST /engines/{id}/validate` does not resolve `$ref` dataset/node references (execution does), so validating a form that contains references reports spurious type errors. The form shows a hint when this happens. (`packages/ucip/src/ucip/api/app.py`, `validate_input`.)
* ~~Discovery runs do not persist per-candidate predictions.~~ Fixed: runs store the hold-out window (`holdout`, downsampled to at most 2,000 points) and each candidate's `holdout_prediction`; the chart plots exactly what was validated. Runs recorded before this change fall back to re-simulation, labelled as such.
* ~~`ResearchRequest` has no engine allow-list.~~ Fixed: the "permitted engines" checklist is sent as `allowed_engines` and enforced by the orchestrator and the discovery pipeline.
* ~~`POST /workflow-runs/{id}/replay` executes synchronously.~~ Fixed: it returns 202 with the new run id; the builder polls the run and shows the reproducibility verdict when it finishes.
* `POST /recommend` accepts unknown objective names silently (returns no recommendations instead of a 422). (`packages/ucip/src/ucip/runtime/selector.py`.)
* ~~Experiment runs do not record reproductions.~~ Fixed: `POST /jobs/{id}/reproduce` creates a job with `reproduction_of` and a `reproduction` verdict (output hashes compared), and appends it to the original job's `reproductions`.
* ~~Execution defaults changed under Administration are not persisted across API restarts.~~ Fixed: defaults and engine switches are saved in the store.
* The FastAPI SPA handler only mounts `/assets`; other root-level static files (e.g. `favicon.ico`, `robots.txt`) cannot be served, so the favicon is inlined.
* Domain manifests reference engines that are not registered on every server (e.g. `stochastic_processes`, `anomaly_detection`); the UI flags them, and workflows using them fail validation until those engines exist.
