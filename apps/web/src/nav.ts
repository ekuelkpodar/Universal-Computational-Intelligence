export interface NavItem {
  to: string
  label: string
  icon: string
  /** One plain-language line, shown as a tooltip. */
  hint?: string
}
export interface NavGroup {
  label: string
  items: NavItem[]
}

export const NAV: NavGroup[] = [
  {
    label: 'Platform',
    items: [
      { to: '/', label: 'Home', icon: '⌂', hint: 'What UCIP is and where to start' },
      { to: '/dashboard', label: 'Dashboard', icon: '◳', hint: 'Live counts of engines, jobs, data and resources' },
      { to: '/engines', label: 'Engine Explorer', icon: '⚙', hint: 'Browse and run any of the 40 engines' },
      { to: '/jobs', label: 'Jobs', icon: '≡', hint: 'Every run, with results and provenance' },
      { to: '/workflows', label: 'Workflow Builder', icon: '⇶', hint: 'Chain several engines into one reusable pipeline' },
    ],
  },
  {
    label: 'Laboratories',
    items: [
      { to: '/labs/math', label: 'Mathematical', icon: '∑', hint: 'Equations: simplify, solve, integrate, plot' },
      { to: '/labs/network', label: 'Network', icon: '⋈', hint: 'Graphs, centrality and communities' },
      { to: '/labs/simulation', label: 'Simulation', icon: '↻', hint: 'Models that evolve over time' },
      { to: '/labs/statistics', label: 'Statistical', icon: 'σ', hint: 'Describe data and test hypotheses' },
      { to: '/labs/causal', label: 'Causal', icon: '→', hint: 'Cause and effect from data' },
      { to: '/labs/optimization', label: 'Optimization', icon: '⌖', hint: 'Find the best decision under constraints' },
      { to: '/labs/complexity', label: 'Complexity', icon: '∿', hint: 'Chaos, tipping points and power laws' },
      { to: '/labs/discovery', label: 'Discovery', icon: '✧', hint: 'Recover equations from measurements' },
      { to: '/labs/digital-twin', label: 'Digital Twin', icon: '⧉', hint: 'Simulated twins: state estimation and monitoring' },
    ],
  },
  {
    label: 'Knowledge & Research',
    items: [
      { to: '/research', label: 'Research Workspace', icon: '⌕', hint: 'Bounded research projects with approval steps' },
      { to: '/knowledge', label: 'Knowledge Graph', icon: '⬡', hint: 'Engines, data, jobs and findings as linked data' },
    ],
  },
  {
    label: 'Registries',
    items: [
      { to: '/datasets', label: 'Datasets', icon: '▦', hint: 'Upload and inspect data' },
      { to: '/experiments', label: 'Experiments', icon: '⚗', hint: 'Group, compare and re-run related runs' },
      { to: '/models', label: 'Models', icon: '◇', hint: 'Versioned models with metrics and model cards' },
      { to: '/domains', label: 'Domain Marketplace', icon: '⊞', hint: 'Field-specific ontologies, data and workflows' },
    ],
  },
  {
    label: 'Operations',
    items: [
      { to: '/resources', label: 'Resource Monitor', icon: '▤', hint: 'CPU, memory and worker load' },
      { to: '/admin', label: 'Administration', icon: '⚿', hint: 'Engines, API keys, defaults and audit log' },
      { to: '/settings', label: 'Settings', icon: '⚙', hint: 'Theme and API key (stored in this browser)' },
    ],
  },
]
