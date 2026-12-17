export interface NavItem {
  to: string
  label: string
  icon: string
}
export interface NavGroup {
  label: string
  items: NavItem[]
}

export const NAV: NavGroup[] = [
  {
    label: 'Platform',
    items: [
      { to: '/', label: 'Overview', icon: '◳' },
      { to: '/engines', label: 'Engine Explorer', icon: '⚙' },
      { to: '/jobs', label: 'Jobs', icon: '≡' },
      { to: '/workflows', label: 'Workflow Builder', icon: '⇶' },
    ],
  },
  {
    label: 'Laboratories',
    items: [
      { to: '/labs/math', label: 'Mathematical', icon: '∑' },
      { to: '/labs/network', label: 'Network', icon: '⋈' },
      { to: '/labs/simulation', label: 'Simulation', icon: '↻' },
      { to: '/labs/statistics', label: 'Statistical', icon: 'σ' },
      { to: '/labs/causal', label: 'Causal', icon: '→' },
      { to: '/labs/optimization', label: 'Optimization', icon: '⌖' },
      { to: '/labs/complexity', label: 'Complexity', icon: '∿' },
      { to: '/labs/discovery', label: 'Discovery', icon: '✧' },
      { to: '/labs/digital-twin', label: 'Digital Twin', icon: '⧉' },
    ],
  },
  {
    label: 'Knowledge & Research',
    items: [
      { to: '/research', label: 'Research Workspace', icon: '⌕' },
      { to: '/knowledge', label: 'Knowledge Graph', icon: '⬡' },
    ],
  },
  {
    label: 'Registries',
    items: [
      { to: '/datasets', label: 'Datasets', icon: '▦' },
      { to: '/experiments', label: 'Experiments', icon: '⚗' },
      { to: '/models', label: 'Models', icon: '◇' },
      { to: '/domains', label: 'Domain Marketplace', icon: '⊞' },
    ],
  },
  {
    label: 'Operations',
    items: [
      { to: '/resources', label: 'Resource Monitor', icon: '▤' },
      { to: '/admin', label: 'Administration', icon: '⚿' },
      { to: '/settings', label: 'Settings', icon: '⚙' },
    ],
  },
]
