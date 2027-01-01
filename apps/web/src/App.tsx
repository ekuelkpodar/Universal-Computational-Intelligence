import { Component, Fragment, lazy, Suspense, useCallback, useEffect, useRef, useState, type ErrorInfo, type ReactNode } from 'react'
import { Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { useQueryClient } from '@tanstack/react-query'
import {
  Atom,
  BookOpenText,
  ChevronDown,
  ChevronRight,
  Compass,
  ExternalLink,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Sun,
  TriangleAlert,
  X,
} from 'lucide-react'
import { NAV, NAV_FOOTER, navItemFor, type NavItem } from './nav'
import { useHealth } from './lib/queries'
import { loadJSON, saveJSON, settings, useApiKey, useTheme } from './lib/settings'
import { Badge, EmptyState, Loading, cx } from './components/ui'
import { CommandPalette, Kbd, usePaletteShortcut } from './components/CommandPalette'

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
        <div className="rounded-lg border border-danger/40 bg-danger/8 p-4 text-xs">
          <div className="mb-1 flex items-center gap-2 font-semibold text-danger">
            <TriangleAlert className="size-4" aria-hidden /> This view failed to render.
          </div>
          <pre className="font-mono whitespace-pre-wrap">{String(this.state.error.message)}</pre>
          <button type="button" className="mt-2 cursor-pointer text-accent underline" onClick={() => this.setState({ error: null })}>
            Retry
          </button>
        </div>
      )
    return this.props.children
  }
}

function useStoredBool(key: string, initial: boolean): [boolean, (v: boolean) => void] {
  const [v, setV] = useState(() => loadJSON<boolean>(key, initial))
  return [v, (nv: boolean) => {
    setV(nv)
    saveJSON(key, nv)
  }]
}

function Brand({ compact }: { compact?: boolean }) {
  return (
    <span className="flex items-center gap-2.5">
      <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-gradient-to-br from-accent to-[color-mix(in_srgb,var(--accent)_60%,#1e3a8a)] text-accent-fg shadow-sm">
        <Atom className="size-[18px]" aria-hidden />
      </span>
      {!compact && (
        <span className="min-w-0 leading-tight">
          <span className="block truncate text-[13.5px] font-semibold tracking-tight">UCIP Workbench</span>
          <span className="block truncate text-[11px] text-muted">Applied Insight</span>
        </span>
      )}
    </span>
  )
}

function NavEntry({ it, rail, onNavigate }: { it: NavItem; rail?: boolean; onNavigate?: () => void }) {
  const Icon = it.icon
  return (
    <NavLink
      to={it.to}
      end={it.to === '/'}
      onClick={onNavigate}
      title={rail ? `${it.label} — ${it.hint ?? ''}` : it.hint}
      aria-label={rail ? it.label : undefined}
      className={({ isActive }) =>
        cx(
          'group relative flex items-center gap-2.5 rounded-md text-[13px] transition-colors',
          rail ? 'size-9 justify-center' : 'h-8 px-2.5',
          isActive ? 'bg-accent/10 font-medium text-accent' : 'text-muted hover:bg-panel-2 hover:text-fg',
        )
      }
    >
      {({ isActive }) => (
        <>
          {isActive && !rail && <span className="absolute top-1.5 bottom-1.5 -left-2 w-[3px] rounded-r bg-accent" aria-hidden />}
          <Icon className="size-4 shrink-0" aria-hidden />
          {!rail && <span className="truncate">{it.label}</span>}
        </>
      )}
    </NavLink>
  )
}

function Sidebar({ onNavigate, rail, onToggleRail }: { onNavigate?: () => void; rail?: boolean; onToggleRail?: () => void }) {
  const loc = useLocation()
  const [closed, setClosed] = useState<Record<string, boolean>>(() => loadJSON('ucip.nav.closed', {}))
  const toggle = (id: string) => {
    const next = { ...closed, [id]: !closed[id] }
    setClosed(next)
    saveJSON('ucip.nav.closed', next)
  }
  return (
    <nav aria-label="Main" className="flex h-full flex-col">
      <div className={cx('flex h-14 shrink-0 items-center', rail ? 'justify-center' : 'px-4')}>
        <Link to="/" onClick={onNavigate} className="rounded-lg" aria-label="UCIP Workbench home">
          <Brand compact={rail} />
        </Link>
      </div>
      <div className={cx('min-h-0 flex-1 overflow-y-auto pb-3', rail ? 'px-2.5' : 'px-3')}>
        {NAV.map((g) => {
          const holdsActive = g.items.some((it) => (it.to === '/' ? loc.pathname === '/' : loc.pathname.startsWith(it.to)))
          const isClosed = !rail && closed[g.id] && !holdsActive
          return (
            <div key={g.id} className={rail ? 'mb-2 flex flex-col items-center gap-0.5 border-b border-line pb-2 last:border-0' : 'mb-3'}>
              {!rail && (
                <button
                  type="button"
                  onClick={() => toggle(g.id)}
                  aria-expanded={!isClosed}
                  className="flex w-full cursor-pointer items-center justify-between rounded px-2.5 pt-1 pb-1 text-[11px] font-semibold tracking-[0.06em] text-muted uppercase hover:text-fg"
                >
                  {g.label}
                  <ChevronDown className={cx('size-3.5 transition-transform', isClosed && '-rotate-90')} aria-hidden />
                </button>
              )}
              {!isClosed && (
                <div className={rail ? 'contents' : 'space-y-px'}>
                  {g.items.map((it) => (
                    <NavEntry key={it.to} it={it} rail={rail} onNavigate={onNavigate} />
                  ))}
                </div>
              )}
            </div>
          )
        })}
      </div>
      <div className={cx('shrink-0 border-t border-line py-2', rail ? 'flex flex-col items-center gap-0.5 px-2.5' : 'space-y-px px-3')}>
        {NAV_FOOTER.map((it) => (
          <NavEntry key={it.to} it={it} rail={rail} onNavigate={onNavigate} />
        ))}
        <a
          href="/api/v1/docs"
          target="_blank"
          rel="noreferrer"
          title="Interactive API reference (opens in a new tab)"
          aria-label={rail ? 'API reference' : undefined}
          className={cx(
            'flex items-center gap-2.5 rounded-md text-[13px] text-muted transition-colors hover:bg-panel-2 hover:text-fg',
            rail ? 'size-9 justify-center' : 'h-8 px-2.5',
          )}
        >
          <BookOpenText className="size-4 shrink-0" aria-hidden />
          {!rail && (
            <>
              <span>API reference</span>
              <ExternalLink className="ml-auto size-3 opacity-60" aria-hidden />
            </>
          )}
        </a>
        {onToggleRail && (
          <button
            type="button"
            onClick={onToggleRail}
            title={rail ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-label={rail ? 'Expand sidebar' : 'Collapse sidebar'}
            className={cx(
              'flex cursor-pointer items-center gap-2.5 rounded-md text-[13px] text-muted transition-colors hover:bg-panel-2 hover:text-fg',
              rail ? 'size-9 justify-center' : 'h-8 w-full px-2.5',
            )}
          >
            {rail ? <PanelLeftOpen className="size-4" aria-hidden /> : <PanelLeftClose className="size-4" aria-hidden />}
            {!rail && <span>Collapse</span>}
          </button>
        )}
      </div>
    </nav>
  )
}

function Breadcrumbs() {
  const loc = useLocation()
  const hit = navItemFor(loc.pathname)
  if (!hit) return <span className="truncate text-[13px] font-medium">Page not found</span>
  const rest = decodeURIComponent(loc.pathname.slice(hit.item.to.length).replace(/^\//, ''))
  return (
    <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1.5 text-[13px]">
      {hit.group && hit.item.to !== '/' && (
        <>
          <span className="hidden truncate text-muted sm:inline">{hit.group.label}</span>
          <ChevronRight className="hidden size-3.5 shrink-0 text-muted/60 sm:block" aria-hidden />
        </>
      )}
      {rest ? (
        <>
          <Link to={hit.item.to} className="truncate text-muted hover:text-fg">
            {hit.item.label}
          </Link>
          <ChevronRight className="size-3.5 shrink-0 text-muted/60" aria-hidden />
          <span className="truncate font-mono text-xs font-medium" aria-current="page">{rest}</span>
        </>
      ) : (
        <span className="truncate font-medium" aria-current="page">{hit.item.label}</span>
      )}
    </nav>
  )
}

function StatusMenu() {
  const health = useHealth()
  const key = useApiKey()
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const h = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false)
    const k = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', h)
    document.addEventListener('keydown', k)
    return () => {
      document.removeEventListener('mousedown', h)
      document.removeEventListener('keydown', k)
    }
  }, [open])
  const h = health.data
  const state = health.isLoading ? 'connecting' : health.error ? 'offline' : 'online'
  const dot = state === 'online' ? 'bg-ok' : state === 'offline' ? 'bg-danger' : 'bg-muted animate-pulse'
  const label = state === 'online' ? 'Connected' : state === 'offline' ? 'API unreachable' : 'Connecting…'
  const authWarn = h && (!h.auth_enabled || !key)
  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label={`Server status: ${label}${authWarn ? ' (authentication note)' : ''}`}
        className="flex h-8 cursor-pointer items-center gap-2 rounded-md border border-line px-2.5 text-xs text-muted transition-colors hover:bg-panel-2 hover:text-fg"
      >
        <span className={cx('size-2 rounded-full', dot)} aria-hidden />
        <span className="hidden sm:inline">{label}</span>
        {h && <span className="hidden font-mono text-[11px] md:inline">v{h.version}</span>}
        {authWarn && <span className="size-1.5 rounded-full bg-warn" title="Authentication note" aria-hidden />}
      </button>
      {open && (
        <div role="dialog" aria-label="Connection details" className="absolute top-10 right-0 z-50 w-72 animate-pop-in rounded-lg border border-line bg-panel p-3 shadow-lg">
          <div className="mb-2 flex items-center gap-2 text-[13px] font-semibold">
            <span className={cx('size-2 rounded-full', dot)} aria-hidden /> {label}
          </div>
          {health.error ? (
            <p className="text-xs text-muted">The workbench cannot reach the UCIP API. Check that the server is running (`ucip serve`).</p>
          ) : h ? (
            <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1.5 text-xs">
              <dt className="text-muted">Version</dt>
              <dd className="font-mono">{h.version}</dd>
              <dt className="text-muted">Engines</dt>
              <dd>{h.engines}</dd>
              <dt className="text-muted">Isolation</dt>
              <dd>{h.isolation}</dd>
              <dt className="text-muted">Access</dt>
              <dd>
                {h.auth_enabled ? (
                  <Badge tone={key ? 'ok' : 'warn'}>{key ? 'secured · key set' : 'secured · no key set'}</Badge>
                ) : (
                  <Badge tone="warn">local mode · auth off</Badge>
                )}
              </dd>
            </dl>
          ) : null}
          {h && <p className="mt-2 text-[11px] leading-snug text-muted">{h.mode}</p>}
          <div className="mt-3 flex gap-2 border-t border-line pt-3">
            <Link to="/settings" onClick={() => setOpen(false)} className="text-xs font-medium text-accent hover:underline">
              {h?.auth_enabled && !key ? 'Set API key' : 'Settings'}
            </Link>
            <Link to="/resources" onClick={() => setOpen(false)} className="text-xs font-medium text-accent hover:underline">
              Resource monitor
            </Link>
          </div>
        </div>
      )}
    </div>
  )
}

function TopBar({ onMenu, onSearch }: { onMenu: () => void; onSearch: () => void }) {
  const theme = useTheme()
  const mac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)
  return (
    <header className="flex h-14 shrink-0 items-center gap-3 border-b border-line bg-panel/85 px-3 backdrop-blur supports-[backdrop-filter]:bg-panel/70 lg:px-5">
      <button
        type="button"
        className="grid size-8 cursor-pointer place-items-center rounded-md text-muted hover:bg-panel-2 hover:text-fg lg:hidden"
        onClick={onMenu}
        aria-label="Open navigation"
      >
        <Menu className="size-[18px]" />
      </button>
      <div className="min-w-0 flex-1">
        <Breadcrumbs />
      </div>
      <button
        type="button"
        onClick={onSearch}
        className="flex h-8 cursor-pointer items-center gap-2 rounded-md border border-line bg-panel-2/60 pr-1.5 pl-2.5 text-xs whitespace-nowrap text-muted transition-colors hover:border-line-strong hover:text-fg sm:w-72"
        aria-label="Search (Ctrl+K)"
      >
        <Search className="size-3.5 shrink-0" aria-hidden />
        <span className="hidden truncate sm:inline">Search engines, algorithms…</span>
        <span className="ml-auto hidden items-center gap-0.5 sm:flex">
          <Kbd>{mac ? '⌘' : 'Ctrl'}</Kbd>
          <Kbd>K</Kbd>
        </span>
      </button>
      <StatusMenu />
      <button
        type="button"
        onClick={() => settings.setTheme(theme === 'dark' ? 'light' : 'dark')}
        className="grid size-8 cursor-pointer place-items-center rounded-md border border-line text-muted transition-colors hover:bg-panel-2 hover:text-fg"
        title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
        aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
      >
        {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
      </button>
    </header>
  )
}

function NotFound() {
  return (
    <EmptyState
      pageTitle
      icon={Compass}
      title="Page not found"
      action={
        <Link to="/" className="text-[13px] font-medium text-accent hover:underline">
          Back to home
        </Link>
      }
    >
      The address may be mistyped, or the page has moved. Press <Kbd>/</Kbd> to search.
    </EmptyState>
  )
}

/** Remount on query change, so links like ?algorithm=… open the right algorithm from any page. */
function Keyed({ children }: { children: ReactNode }) {
  const loc = useLocation()
  return <Fragment key={loc.pathname + loc.search}>{children}</Fragment>
}

/**
 * When the API answers again after being unreachable (e.g. the hosted Space woke up), reload every request that
 * failed meanwhile, so open pages fill in without a manual reload. Queries retry once and then stay failed otherwise.
 */
function useReloadFailedOnReconnect() {
  const health = useHealth()
  const qc = useQueryClient()
  const wasDown = useRef(false)
  useEffect(() => {
    if (health.isError) wasDown.current = true
    else if (health.isSuccess && wasDown.current) {
      wasDown.current = false
      void qc.refetchQueries({ predicate: (q) => q.state.status === 'error' })
    }
  }, [health.isError, health.isSuccess, health.dataUpdatedAt, qc])
}

export function App() {
  useReloadFailedOnReconnect()
  const [menu, setMenu] = useState(false)
  const [palette, setPalette] = useState(false)
  const [rail, setRail] = useStoredBool('ucip.nav.rail', false)
  const loc = useLocation()
  const openPalette = useCallback(() => setPalette(true), [])
  usePaletteShortcut(openPalette)
  const mainRef = useRef<HTMLElement>(null)
  useEffect(() => {
    mainRef.current?.scrollTo({ top: 0 })
  }, [loc.pathname])
  return (
    <div className="flex h-full">
      <a
        href="#main"
        className="sr-only z-[70] rounded-md bg-accent px-3 py-2 text-accent-fg focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
      >
        Skip to content
      </a>
      <aside className={cx('hidden shrink-0 border-r border-line bg-panel transition-[width] duration-200 lg:block', rail ? 'w-[60px]' : 'w-60')}>
        <Sidebar rail={rail} onToggleRail={() => setRail(!rail)} />
      </aside>
      {menu && (
        <div className="fixed inset-0 z-40 lg:hidden" onClick={() => setMenu(false)}>
          <div className="absolute inset-0 animate-fade-in bg-black/50" />
          <aside
            className="absolute top-0 left-0 h-full w-64 animate-slide-in border-r border-line bg-panel shadow-lg"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              type="button"
              onClick={() => setMenu(false)}
              aria-label="Close navigation"
              className="absolute top-3.5 right-3 grid size-7 cursor-pointer place-items-center rounded-md text-muted hover:bg-panel-2 hover:text-fg"
            >
              <X className="size-4" />
            </button>
            <Sidebar onNavigate={() => setMenu(false)} />
          </aside>
        </div>
      )}
      <CommandPalette open={palette} onClose={() => setPalette(false)} />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar onMenu={() => setMenu(true)} onSearch={openPalette} />
        <main id="main" ref={mainRef} className="min-h-0 flex-1 overflow-y-auto" tabIndex={-1}>
          <div className="mx-auto max-w-[1600px] px-4 py-6 lg:px-8">
            <Boundary resetKey={loc.pathname}>
              <Suspense fallback={<Loading label="Loading view…" />}>
                <Routes>
                  <Route path="/" element={<Home />} />
                  <Route path="/dashboard" element={<Overview />} />
                  <Route path="/engines" element={<Engines />} />
                  <Route path="/engines/:id" element={<Keyed><EngineDetail /></Keyed>} />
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
