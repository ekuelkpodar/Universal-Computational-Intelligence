# UCIP Workbench (web client)

The browser workbench for the Universal Computational Intelligence Platform (Applied Insight).
It is a single-page React application that talks exclusively to the UCIP REST API under
`/api/v1`. It ships no data of its own: engine lists, algorithm schemas, datasets, jobs and
results are always fetched from the API.

Stack: Vite 8, React 19, TypeScript (strict), Tailwind CSS v4, react-router 7, TanStack Query 5,
Plotly (lazy-loaded), Cytoscape (lazy-loaded), React Flow (`@xyflow/react`), KaTeX and `marked`.
UI primitives (buttons, tabs, tables, dialogs, …) are hand-written in `src/components/ui.tsx`.

## Development

```bash
# 1. start the API (from the repository root)
source .venv/bin/activate
UCIP_HOME=$(mktemp -d) UCIP_ISOLATION=thread uvicorn apps.api.main:app --port 8000

# 2. start the dev server (from apps/web)
npm install
npm run dev            # http://localhost:5173
```

The dev server (and `npm run preview`, port 4173) proxies `/api` to `http://127.0.0.1:8000`.
Point it elsewhere with `UCIP_API_URL=http://host:port npm run dev`.

## Build

```bash
npm run build          # tsc -b && vite build  →  apps/web/dist
npm run typecheck      # type-check only
```

When `apps/web/dist/index.html` exists, the FastAPI app serves the workbench at `/`
(static files from `/assets`, every other non-API path falls back to `index.html`). Restart the
API after the first build so it picks up the directory; set `UCIP_WEB_DIST` to serve a build
from another location. Because only `/assets` is mounted, everything the page needs is bundled
under `assets/` (the favicon is inlined in `index.html`).

Routes are code-split with `React.lazy`; heavy libraries live in their own chunks and are only
downloaded by the pages that use them (Plotly ≈ 4.6 MB raw / 1.4 MB gzip, Cytoscape ≈ 440 KB,
KaTeX ≈ 260 KB, React Flow ≈ 190 KB). The initial bundle is ≈ 230 KB (≈ 73 KB gzip).

## Authentication

In local-development mode (no API keys configured on the server) no key is needed. When the
server has keys (`UCIP_API_KEYS="<key>:<role>[:<name>],…"` or keys created under
Administration → API keys), open **Settings** and paste a key:

* it is stored in `localStorage` (`ucip.apiKey`) in this browser only;
* every request sends `Authorization: Bearer <key>`;
* the live job stream (`EventSource` on `/api/v1/jobs/{id}/events`) cannot set headers, so the
  key is passed as `?api_key=<key>` on that URL only.

Roles: `viewer` (read), `researcher` (run, upload, register), `admin` (Administration page).

## Layout

```
src/
  main.tsx, App.tsx, nav.ts     shell: sidebar groups, top bar (health, auth mode, theme), routes
  lib/                          API client, query hooks, settings store, types, formatting,
                                job runner, dataset auto-binding, series extraction, workflow types
  components/                   ui primitives, SchemaForm, RunAlgorithm, JobView, VizRenderer,
                                Plot, CyGraph, GraphEditor, DatasetPicker, LabLauncher,
                                SweepPanel, TimeSeriesExplorer, JsonTree, Latex, Markdown
  pages/                        one module per route (labs under pages/labs/)
```

See `docs/WEB_WORKBENCH.md` for a page-by-page description, the endpoints each page uses and
known gaps.
