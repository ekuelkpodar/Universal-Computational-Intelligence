import { useMemo, useState, type ReactNode } from 'react'
import type { Dict, VizSpec } from '../lib/types'
import { fmtNum } from '../lib/format'
import { CyGraph, type CyEdge, type CyNode } from './CyGraph'
import { JsonBlock } from './JsonTree'
import { Latex } from './Latex'
import { Plot } from './Plot'
import { Badge, Table, Td, Th, cx } from './ui'

function NetworkViz({ spec, height }: { spec: Extract<VizSpec, { kind: 'network' }>; height: number }) {
  const [sel, setSel] = useState<string | null>(null)
  const nodes: CyNode[] = useMemo(
    () => spec.nodes.map((n) => ({ id: String(n.id), label: n.label ?? String(n.id), group: n.group ?? null, value: n.value ?? null })),
    [spec],
  )
  const edges: CyEdge[] = useMemo(
    () => spec.edges.map((e) => ({ source: String(e.source), target: String(e.target), weight: e.weight ?? null })),
    [spec],
  )
  const selNode = sel ? spec.nodes.find((n) => String(n.id) === sel) : null
  const degree = sel ? edges.filter((e) => e.source === sel || e.target === sel).length : 0
  return (
    <div>
      <CyGraph nodes={nodes} edges={edges} directed={spec.directed} height={height} selected={sel ? [sel] : []} onNodeTap={setSel} onBackgroundTap={() => setSel(null)} />
      <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-muted">
        <span>
          {spec.nodes.length} nodes · {spec.edges.length} edges {spec.directed ? '· directed' : ''}
        </span>
        {spec.truncated && <Badge tone="warn">truncated for display</Badge>}
        {selNode && (
          <span className="font-mono text-fg">
            {String(selNode.label ?? selNode.id)} · group {String(selNode.group ?? '—')} · value {fmtNum(selNode.value)} · degree {degree}
          </span>
        )}
      </div>
    </div>
  )
}

function TableViz({ spec }: { spec: Extract<VizSpec, { kind: 'table' }> }) {
  return (
    <Table maxHeight={360}>
      <thead>
        <tr>
          {spec.columns.map((c) => (
            <Th key={c}>{c}</Th>
          ))}
        </tr>
      </thead>
      <tbody>
        {spec.rows.map((r, i) => (
          <tr key={i}>
            {(Array.isArray(r) ? r : [r]).map((c, j) => (
              <Td key={j} mono={typeof c === 'number'}>
                {typeof c === 'number' ? fmtNum(c, 6) : c === null || c === undefined ? '—' : typeof c === 'object' ? JSON.stringify(c) : String(c)}
              </Td>
            ))}
          </tr>
        ))}
      </tbody>
    </Table>
  )
}

export function VizRenderer({ spec, height = 340, className }: { spec: VizSpec; height?: number; className?: string }) {
  let body: ReactNode
  if (spec.kind === 'plotly' && 'figure' in spec && spec.figure && typeof spec.figure === 'object') {
    const fig = spec.figure as { data: Dict[]; layout?: Dict }
    body = <Plot data={fig.data ?? []} layout={fig.layout} height={height} />
  } else if (spec.kind === 'network' && Array.isArray((spec as { nodes?: unknown }).nodes)) {
    body = <NetworkViz spec={spec as Extract<VizSpec, { kind: 'network' }>} height={height} />
  } else if (spec.kind === 'table' && Array.isArray((spec as { rows?: unknown }).rows)) {
    body = <TableViz spec={spec as Extract<VizSpec, { kind: 'table' }>} />
  } else if (spec.kind === 'latex' && Array.isArray((spec as { expressions?: unknown }).expressions)) {
    body = (
      <div className="space-y-1">
        {((spec as { expressions: string[] }).expressions ?? []).map((e, i) => (
          <Latex key={i} expr={String(e)} />
        ))}
      </div>
    )
  } else {
    body = (
      <div>
        <div className="mb-1 text-xs text-muted">Unknown visualization kind "{spec.kind}" — raw spec:</div>
        <JsonBlock value={spec} maxHeight={240} />
      </div>
    )
  }
  const showTitle = spec.kind !== 'plotly' && spec.title
  return (
    <div className={cx('min-w-0', className)}>
      {showTitle && <div className="mb-1 text-xs font-semibold">{spec.title}</div>}
      {body}
    </div>
  )
}

export function VizGrid({ specs, height }: { specs: VizSpec[]; height?: number }) {
  if (!specs.length) return null
  return (
    <div className={cx('grid gap-3', specs.length > 1 && 'xl:grid-cols-2')}>
      {specs.map((s, i) => (
        <div key={i} className="min-w-0 rounded border border-line bg-panel p-2">
          <VizRenderer spec={s} height={height} />
        </div>
      ))}
    </div>
  )
}
