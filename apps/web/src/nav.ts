import {
  Activity,
  Boxes,
  Copy,
  Database,
  FlaskConical,
  FunctionSquare,
  GitFork,
  Home,
  LayoutDashboard,
  ListChecks,
  Network,
  Orbit,
  Package,
  Repeat,
  Search,
  Settings,
  ShieldCheck,
  Sigma,
  Sparkles,
  Store,
  Target,
  Waves,
  Workflow,
  type LucideIcon,
} from 'lucide-react'

export interface NavItem {
  to: string
  label: string
  icon: LucideIcon
  /** One plain-language line, shown as a tooltip and in search. */
  hint?: string
  /** Extra words that should find this page in the command palette. */
  keywords?: string
}
export interface NavGroup {
  id: string
  label: string
  items: NavItem[]
}

export const NAV: NavGroup[] = [
  {
    id: 'platform',
    label: 'Platform',
    items: [
      { to: '/', label: 'Home', icon: Home, hint: 'What UCIP is and where to start', keywords: 'start welcome' },
      { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard, hint: 'Live counts of engines, jobs, data and resources', keywords: 'overview status' },
      { to: '/engines', label: 'Engine Explorer', icon: Boxes, hint: 'Browse and run any of the 40 engines', keywords: 'algorithms catalog' },
      { to: '/jobs', label: 'Jobs', icon: ListChecks, hint: 'Every run, with results and provenance', keywords: 'runs history results' },
      { to: '/workflows', label: 'Workflow Builder', icon: Workflow, hint: 'Chain several engines into one reusable pipeline', keywords: 'pipeline dag' },
    ],
  },
  {
    id: 'labs',
    label: 'Laboratories',
    items: [
      { to: '/labs/math', label: 'Mathematical', icon: FunctionSquare, hint: 'Equations: simplify, solve, integrate, plot', keywords: 'symbolic calculus ode lotka volterra predator prey' },
      { to: '/labs/network', label: 'Network', icon: Network, hint: 'Graphs, centrality and communities', keywords: 'graph' },
      { to: '/labs/simulation', label: 'Simulation', icon: Repeat, hint: 'Models that evolve over time', keywords: 'ode agents queue sir epidemic predator prey' },
      { to: '/labs/statistics', label: 'Statistical', icon: Sigma, hint: 'Describe data and test hypotheses', keywords: 'regression test' },
      { to: '/labs/causal', label: 'Causal', icon: GitFork, hint: 'Cause and effect from data', keywords: 'treatment effect dag' },
      { to: '/labs/optimization', label: 'Optimization', icon: Target, hint: 'Find the best decision under constraints', keywords: 'linear programming' },
      { to: '/labs/complexity', label: 'Complexity', icon: Waves, hint: 'Chaos, tipping points and power laws', keywords: 'entropy chaos' },
      { to: '/labs/discovery', label: 'Discovery', icon: Sparkles, hint: 'Recover equations from measurements', keywords: 'sindy symbolic regression' },
      { to: '/labs/digital-twin', label: 'Digital Twin', icon: Copy, hint: 'Simulated twins: state estimation and monitoring', keywords: 'kalman filter' },
    ],
  },
  {
    id: 'knowledge',
    label: 'Knowledge & Research',
    items: [
      { to: '/research', label: 'Research Workspace', icon: Search, hint: 'Bounded research projects with approval steps', keywords: 'hypothesis' },
      { to: '/knowledge', label: 'Knowledge Graph', icon: Orbit, hint: 'Engines, data, jobs and findings as linked data', keywords: 'rdf ontology sparql' },
    ],
  },
  {
    id: 'registries',
    label: 'Registries',
    items: [
      { to: '/datasets', label: 'Datasets', icon: Database, hint: 'Upload and inspect data', keywords: 'upload csv data' },
      { to: '/experiments', label: 'Experiments', icon: FlaskConical, hint: 'Group, compare and re-run related runs', keywords: 'compare' },
      { to: '/models', label: 'Models', icon: Package, hint: 'Versioned models with metrics and model cards', keywords: 'registry' },
      { to: '/domains', label: 'Domain Marketplace', icon: Store, hint: 'Field-specific ontologies, data and workflows', keywords: 'domains packs' },
    ],
  },
  {
    id: 'ops',
    label: 'Operations',
    items: [
      { to: '/resources', label: 'Resource Monitor', icon: Activity, hint: 'CPU, memory and worker load', keywords: 'cpu memory workers' },
      { to: '/admin', label: 'Administration', icon: ShieldCheck, hint: 'Engines, API keys, defaults and audit log', keywords: 'keys audit' },
    ],
  },
]

/** Shown pinned at the bottom of the sidebar rather than in a group. */
export const NAV_FOOTER: NavItem[] = [
  { to: '/settings', label: 'Settings', icon: Settings, hint: 'Theme and API key (stored in this browser)', keywords: 'theme api key preferences' },
]

export const ALL_NAV_ITEMS: NavItem[] = [...NAV.flatMap((g) => g.items), ...NAV_FOOTER]

/** The page a path belongs to (longest matching prefix), for breadcrumbs. */
export function navItemFor(pathname: string): { item: NavItem; group?: NavGroup } | undefined {
  let best: { item: NavItem; group?: NavGroup } | undefined
  const consider = (item: NavItem, group?: NavGroup) => {
    const match = item.to === '/' ? pathname === '/' : pathname === item.to || pathname.startsWith(item.to + '/')
    if (match && (!best || item.to.length > best.item.to.length)) best = { item, group }
  }
  NAV.forEach((g) => g.items.forEach((it) => consider(it, g)))
  NAV_FOOTER.forEach((it) => consider(it))
  return best
}
