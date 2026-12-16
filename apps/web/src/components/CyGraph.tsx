import { useEffect, useRef, useState } from 'react'
import type { Core, ElementDefinition, EventObject, StylesheetJson } from 'cytoscape'
import { useTheme } from '../lib/settings'
import { Spinner, cx } from './ui'

export const PALETTE = ['#3b82c4', '#e07b39', '#3aa676', '#c9485b', '#8a63c9', '#b08a2e', '#2aa3a3', '#d05fa6', '#6f8796', '#7fa33a']

export function groupColor(g: unknown, groups: unknown[]): string {
  const i = groups.indexOf(g)
  return PALETTE[(i < 0 ? 0 : i) % PALETTE.length]
}

/** Map numeric values onto a sequential blue→amber ramp. */
export function rampColor(t: number): string {
  const c0 = [59, 130, 196]
  const c1 = [235, 168, 52]
  const x = Math.max(0, Math.min(1, t))
  const c = c0.map((a, i) => Math.round(a + (c1[i] - a) * x))
  return `rgb(${c[0]},${c[1]},${c[2]})`
}

export interface CyNode {
  id: string
  label?: string
  group?: string | number | null
  value?: number | null
  color?: string
}
export interface CyEdge {
  source: string
  target: string
  weight?: number | null
  label?: string
  color?: string
}

type CytoscapeFn = (opts: import('cytoscape').CytoscapeOptions) => Core
let cyPromise: Promise<CytoscapeFn> | null = null
const loadCy = () => (cyPromise ??= import('cytoscape').then((m) => ((m as unknown as { default?: CytoscapeFn }).default ?? (m as unknown as CytoscapeFn))))

export interface CyGraphProps {
  nodes: CyNode[]
  edges: CyEdge[]
  directed?: boolean
  layout?: 'cose' | 'breadthfirst' | 'circle' | 'grid' | 'concentric'
  height?: number | string
  className?: string
  selected?: string[]
  onNodeTap?: (id: string) => void
  onEdgeTap?: (index: number) => void
  onBackgroundTap?: () => void
  sizeByValue?: boolean
  /** change to force a fresh layout */
  relayoutKey?: string | number
}

export function CyGraph({
  nodes,
  edges,
  directed,
  layout = 'cose',
  height = 420,
  className,
  selected,
  onNodeTap,
  onEdgeTap,
  onBackgroundTap,
  sizeByValue = true,
  relayoutKey,
}: CyGraphProps) {
  const lastRelayout = useRef(relayoutKey)
  const el = useRef<HTMLDivElement>(null)
  const cy = useRef<Core | null>(null)
  const nodeKey = useRef('')
  const [ready, setReady] = useState(false)
  const theme = useTheme()
  const handlers = useRef({ onNodeTap, onEdgeTap, onBackgroundTap })
  handlers.current = { onNodeTap, onEdgeTap, onBackgroundTap }

  const style = (dark: boolean): StylesheetJson => [
    {
      selector: 'node',
      style: {
        'background-color': 'data(color)',
        label: 'data(label)',
        color: dark ? '#d5dbe2' : '#1d232a',
        'font-size': 10,
        'text-valign': 'bottom',
        'text-margin-y': 3,
        width: 'data(size)',
        height: 'data(size)',
        'border-width': 1,
        'border-color': dark ? '#0d1014' : '#ffffff',
        'text-outline-width': 0,
      },
    },
    {
      selector: 'edge',
      style: {
        width: 'data(w)',
        'line-color': 'data(color)',
        'target-arrow-color': 'data(color)',
        'target-arrow-shape': directed ? 'triangle' : 'none',
        'curve-style': directed ? 'bezier' : 'haystack',
        'arrow-scale': 0.9,
        opacity: 0.75,
        label: 'data(label)',
        'font-size': 9,
        color: dark ? '#8d97a3' : '#5b6470',
      },
    },
    { selector: 'node.sel', style: { 'border-width': 3, 'border-color': '#22a3c3' } },
    { selector: 'node:selected', style: { 'border-width': 3, 'border-color': '#22a3c3' } },
  ]

  const toElements = (): ElementDefinition[] => {
    const vals = nodes.map((n) => n.value).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
    const vmin = vals.length ? Math.min(...vals) : 0
    const vmax = vals.length ? Math.max(...vals) : 1
    const groups = [...new Set(nodes.map((n) => n.group).filter((g) => g !== undefined && g !== null))]
    const big = nodes.length > 300
    const ids = new Set(nodes.map((n) => n.id))
    const dark = theme === 'dark'
    const ws = edges.map((e) => (typeof e.weight === 'number' ? Math.abs(e.weight) : 1))
    const wmax = Math.max(1e-12, ...ws)
    return [
      ...nodes.map((n) => {
        const t = typeof n.value === 'number' && vmax > vmin ? (n.value - vmin) / (vmax - vmin) : 0.5
        const size = sizeByValue && typeof n.value === 'number' ? (big ? 4 : 12) + t * (big ? 10 : 22) : big ? 6 : 18
        return {
          group: 'nodes' as const,
          data: {
            id: n.id,
            label: big ? '' : (n.label ?? n.id),
            color: n.color ?? (n.group !== undefined && n.group !== null ? groupColor(n.group, groups) : PALETTE[0]),
            size,
          },
        }
      }),
      ...edges
        .filter((e) => ids.has(e.source) && ids.has(e.target))
        .map((e, i) => ({
          group: 'edges' as const,
          data: {
            id: `e${i}`,
            idx: i,
            source: e.source,
            target: e.target,
            label: nodes.length > 120 ? '' : (e.label ?? ''),
            w: 0.8 + (ws[i] / wmax) * 2.5,
            color: e.color ?? (dark ? '#56606c' : '#a5adb8'),
          },
        })),
    ]
  }

  // mount
  useEffect(() => {
    let alive = true
    void loadCy().then((cytoscape) => {
      if (!alive || !el.current) return
      const inst = cytoscape({ container: el.current, elements: [], style: style(theme === 'dark'), minZoom: 0.05, maxZoom: 5 })
      inst.on('tap', 'node', (ev: EventObject) => handlers.current.onNodeTap?.(ev.target.id()))
      inst.on('tap', 'edge', (ev: EventObject) => handlers.current.onEdgeTap?.(ev.target.data('idx') as number))
      inst.on('tap', (ev: EventObject) => {
        if (ev.target === inst) handlers.current.onBackgroundTap?.()
      })
      cy.current = inst
      setReady(true)
    })
    return () => {
      alive = false
      cy.current?.destroy()
      cy.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // elements
  useEffect(() => {
    const c = cy.current
    if (!c || !ready) return
    const pos: Record<string, { x: number; y: number }> = {}
    c.nodes().forEach((n) => {
      pos[n.id()] = { ...n.position() }
    })
    c.elements().remove()
    c.add(toElements())
    const key = nodes.map((n) => n.id).sort().join('|') + '#' + edges.length
    const placed = nodes.filter((n) => pos[n.id]).length
    const mostlyPlaced = nodes.length > 0 && placed >= Math.max(1, nodes.length * 0.6)
    const force = relayoutKey !== lastRelayout.current
    lastRelayout.current = relayoutKey
    if (force || (key !== nodeKey.current && !mostlyPlaced)) {
      nodeKey.current = key
      const opts =
        layout === 'cose'
          ? { name: 'cose', animate: false, nodeRepulsion: () => 8000, idealEdgeLength: () => 60, padding: 20, randomize: true }
          : layout === 'breadthfirst'
            ? { name: 'breadthfirst', directed: true, padding: 20, spacingFactor: 1.1 }
            : { name: layout, padding: 20 }
      c.layout(opts as Parameters<Core['layout']>[0]).run()
    } else {
      nodeKey.current = key
      const ext = c.extent()
      const cx0 = (ext.x1 + ext.x2) / 2
      const cy0 = (ext.y1 + ext.y2) / 2
      c.nodes().forEach((n) => {
        const p = pos[n.id()]
        if (p) n.position(p)
        else n.position({ x: cx0 + (Math.random() - 0.5) * 80, y: cy0 + (Math.random() - 0.5) * 80 })
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodes, edges, ready, theme, layout, relayoutKey])

  useEffect(() => {
    const c = cy.current
    if (!c || !ready) return
    c.style(style(theme === 'dark'))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [theme, ready, directed])

  useEffect(() => {
    const c = cy.current
    if (!c || !ready) return
    c.nodes().removeClass('sel')
    for (const id of selected ?? []) c.getElementById(id).addClass('sel')
  }, [selected, ready, nodes])

  return (
    <div className={cx('relative w-full overflow-hidden rounded border border-line bg-panel-2/40', className)} style={{ height }}>
      {!ready && (
        <div className="absolute inset-0 flex items-center justify-center text-xs text-muted">
          <Spinner className="mr-2 h-3 w-3" /> loading graph…
        </div>
      )}
      <div ref={el} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%' }} />
      {ready && (
        <div className="absolute right-1.5 bottom-1.5 flex gap-1">
          <button type="button" className="cursor-pointer rounded border border-line bg-panel px-1.5 text-[11px] text-muted hover:text-fg" onClick={() => cy.current?.fit(undefined, 20)}>
            fit
          </button>
        </div>
      )}
    </div>
  )
}
