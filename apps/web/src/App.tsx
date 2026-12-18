import { Component, lazy, Suspense, useState, type ErrorInfo, type ReactNode } from 'react'
import { Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { NAV } from './nav'
import { useHealth } from './lib/queries'
import { settings, useApiKey, useTheme } from './lib/settings'
import { Badge, Loading, cx } from './components/ui'

const Home = lazy(() => import('./pages/Home'))
const Overview = lazy(() => import('./pages/Overview'))
const Engines = lazy(() => import('./pages/Engines'))
const EngineDetail = lazy(() => import('./pages/EngineDetail'))
const Jobs = lazy(() => import('./pages/Jobs'))
const JobPage = lazy(() => import('./pages/JobPage'))
const Datasets = lazy(() => import('./pages/Datasets'))
const DatasetDetail = lazy(() => import('./pages/DatasetDetail'))
const Workflows = lazy(() => import('./pages/Workflows'))
const WorkflowBuilder = lazy(() => import('./pages/WorkflowBuilder'))
const MathLab = lazy(() => import('./pages/labs/MathLab'))
const NetworkLab = lazy(() => import('./pages/labs/NetworkLab'))
const SimulationLab = lazy(() => import('./pages/labs/SimulationLab'))
const StatisticsLab = lazy(() => import('./pages/labs/StatisticsLab'))
const CausalLab = lazy(() => import('./pages/labs/CausalLab'))
const OptimizationLab = lazy(() => import('./pages/labs/OptimizationLab'))
const ComplexityLab = lazy(() => import('./pages/labs/ComplexityLab'))
const DiscoveryLab = lazy(() => import('./pages/labs/DiscoveryLab'))
const DigitalTwinLab = lazy(() => import('./pages/labs/DigitalTwinLab'))
const Research = lazy(() => import('./pages/Research'))
const ResearchDetail = lazy(() => import('./pages/ResearchDetail'))
const Knowledge = lazy(() => import('./pages/Knowledge'))
const Experiments = lazy(() => import('./pages/Experiments'))
const ExperimentDetail = lazy(() => import('./pages/ExperimentDetail'))
const Models = lazy(() => import('./pages/Models'))
const ModelDetail = lazy(() => import('./pages/ModelDetail'))
const Domains = lazy(() => import('./pages/Domains'))
const DomainDetail = lazy(() => import('./pages/DomainDetail'))
const Resources = lazy(() => import('./pages/Resources'))
const Admin = lazy(() => import('./pages/Admin'))
const Settings = lazy(() => import('./pages/Settings'))

class Boundary extends Component<{ children: ReactNode; resetKey: string }, { error: Error | null }> {
  state = { error: null as Error | null }
  static getDerivedStateFromError(error: Error) {
    return { error }
  }
  componentDidUpdate(prev: { resetKey: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null })
  }
  componentDidCatch(error: Error, info: ErrorInfo) {
    console.warn('UI error', error, info.componentStack)
  }
  render() {
    if (this.state.error)
      return (
        <div className="rounded border border-danger/40 bg-danger/8 p-4 text-xs">
          <div className="mb-1 font-semibold text-danger">This view failed to render.</div>
          <pre className="font-mono whitespace-pre-wrap">{String(this.state.error.message)}</pre>
          <button type="button" className="mt-2 cursor-pointer text-accent underline" onClick={() => this.setState({ error: null })}>
            Retry
          </button>
        </div>
      )
    return this.props.children
  }
}

function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <nav className="flex h-full flex-col overflow-y-auto px-2 py-3">
      <Link to="/" className="mb-4 flex items-center gap-2 px-2" onClick={onNavigate}>
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent font-mono text-sm font-bold text-accent-fg shadow-sm">U</div>
        <div className="leading-tight">
          <div className="text-[13.5px] font-semibold tracking-tight">UCIP Workbench</div>
          <div className="text-[10.5px] text-muted">Applied Insight</div>
        </div>
      </Link>
      {NAV.map((g) => (
        <div key={g.label} className="mb-3">
          <div className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-[0.08em] text-muted/80">{g.label}</div>
          {g.items.map((it) => (
            <NavLink
              key={it.to}
              to={it.to}
              end={it.to === '/'}
              onClick={onNavigate}
              title={it.hint}
              className={({ isActive }) =>
                cx(
                  'flex items-center gap-2 rounded-md px-2 py-[5px] text-[13px] transition-colors',
                  isActive ? 'bg-accent/12 font-medium text-accent' : 'text-muted hover:bg-panel-2 hover:text-fg',
                )
              }
            >
              <span className="w-4 text-center font-mono text-[12px] opacity-80">{it.icon}</span>
              {it.label}
            </NavLink>
          ))}
        </div>
      ))}
    </nav>
  )
}

function TopBar({ onMenu }: { onMenu: () => void }) {
  const health = useHealth()
  const theme = useTheme()
  const key = useApiKey()
  const h = health.data
  return (
    <header className="flex h-11 shrink-0 items-center gap-3 border-b border-line bg-panel px-3">
      <button type="button" className="cursor-pointer text-muted hover:text-fg lg:hidden" onClick={onMenu} aria-label="Menu">
        ☰
      </button>
      <div className="flex min-w-0 items-center gap-2 text-xs">
        {health.isLoading && <Badge tone="muted">connecting…</Badge>}
        {health.error && <Badge tone="danger">API unreachable</Badge>}
        {h && (
          <>
            <Badge tone="ok">API {h.status}</Badge>
            <span className="hidden font-mono text-muted sm:inline">v{h.version}</span>
            <span className="hidden text-muted md:inline">· {h.engines} engines · isolation {h.isolation}</span>
            {h.auth_enabled ? (
              <Badge tone={key ? 'accent' : 'warn'} title={h.mode}>
                {key ? 'secured · key set' : 'secured · no API key'}
              </Badge>
            ) : (
              <Badge tone="warn" title={h.mode}>
                local mode · auth disabled
              </Badge>
            )}
          </>
        )}
      </div>
      <div className="ml-auto flex items-center gap-2">
        <a href="/api/v1/docs" target="_blank" rel="noreferrer" className="hidden text-xs text-muted hover:text-fg sm:inline">
          API docs ↗
        </a>
        <button
          type="button"
          onClick={() => settings.setTheme(theme === 'dark' ? 'light' : 'dark')}
          className="h-7 cursor-pointer rounded border border-line px-2 text-xs text-muted hover:text-fg"
          title="Toggle theme"
        >
          {theme === 'dark' ? '☾ dark' : '☀ light'}
        </button>
      </div>
    </header>
  )
}

function NotFound() {
  return (
    <div className="py-16 text-center text-sm text-muted">
      Page not found. <Link to="/" className="text-accent underline">Back to overview</Link>
    </div>
  )
}

export function App() {
  const [menu, setMenu] = useState(false)
  const loc = useLocation()
  return (
    <div className="flex h-full">
      <aside className="hidden w-56 shrink-0 border-r border-line bg-panel lg:block">
        <Sidebar />
      </aside>
      {menu && (
        <div className="fixed inset-0 z-40 lg:hidden" onClick={() => setMenu(false)}>
          <div className="absolute inset-0 bg-black/50" />
          <aside className="absolute top-0 left-0 h-full w-60 border-r border-line bg-panel" onClick={(e) => e.stopPropagation()}>
            <Sidebar onNavigate={() => setMenu(false)} />
          </aside>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar onMenu={() => setMenu(true)} />
        <main className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto max-w-[1600px] px-4 py-4 lg:px-6">
            <Boundary resetKey={loc.pathname}>
              <Suspense fallback={<Loading label="Loading view…" />}>
                <Routes>
                  <Route path="/" element={<Home />} />
                  <Route path="/dashboard" element={<Overview />} />
                  <Route path="/engines" element={<Engines />} />
                  <Route path="/engines/:id" element={<EngineDetail />} />
                  <Route path="/jobs" element={<Jobs />} />
                  <Route path="/jobs/:id" element={<JobPage />} />
                  <Route path="/datasets" element={<Datasets />} />
                  <Route path="/datasets/:id" element={<DatasetDetail />} />
                  <Route path="/workflows" element={<Workflows />} />
                  <Route path="/workflows/:id" element={<WorkflowBuilder />} />
                  <Route path="/labs/math" element={<MathLab />} />
                  <Route path="/labs/network" element={<NetworkLab />} />
                  <Route path="/labs/simulation" element={<SimulationLab />} />
                  <Route path="/labs/statistics" element={<StatisticsLab />} />
                  <Route path="/labs/causal" element={<CausalLab />} />
                  <Route path="/labs/optimization" element={<OptimizationLab />} />
                  <Route path="/labs/complexity" element={<ComplexityLab />} />
                  <Route path="/labs/discovery" element={<DiscoveryLab />} />
                  <Route path="/labs/digital-twin" element={<DigitalTwinLab />} />
                  <Route path="/research" element={<Research />} />
                  <Route path="/research/:id" element={<ResearchDetail />} />
                  <Route path="/knowledge" element={<Knowledge />} />
                  <Route path="/experiments" element={<Experiments />} />
                  <Route path="/experiments/:id" element={<ExperimentDetail />} />
                  <Route path="/models" element={<Models />} />
                  <Route path="/models/:id" element={<ModelDetail />} />
                  <Route path="/domains" element={<Domains />} />
                  <Route path="/domains/:id" element={<DomainDetail />} />
                  <Route path="/resources" element={<Resources />} />
                  <Route path="/admin" element={<Admin />} />
                  <Route path="/settings" element={<Settings />} />
                  <Route path="*" element={<NotFound />} />
                </Routes>
              </Suspense>
            </Boundary>
          </div>
        </main>
      </div>
    </div>
  )
}
