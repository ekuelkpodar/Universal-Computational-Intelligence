import { useMemo, useState } from 'react'
import { CyGraph, type CyEdge, type CyNode } from './CyGraph'
import { Badge, Button, Dialog, Input, Textarea, cx } from './ui'

export interface EditableGraph {
  nodes: string[]
  edges: [string, string, number?][]
}

export function parseEdgeList(text: string): EditableGraph {
  const nodes = new Set<string>()
  const edges: [string, string, number?][] = []
  for (const raw of text.split('\n')) {
    const line = raw.replace(/#.*/, '').trim()
    if (!line) continue
    const parts = line.split(/[\s,;]+|->|--/).map((p) => p.trim()).filter(Boolean)
    if (parts.length === 1) {
      nodes.add(parts[0])
      continue
    }
    const [a, b, w] = parts
    nodes.add(a)
    nodes.add(b)
    const wn = w !== undefined ? Number(w) : undefined
    edges.push(wn !== undefined && Number.isFinite(wn) ? [a, b, wn] : [a, b])
  }
  return { nodes: [...nodes], edges }
}

export function toEdgeList(g: EditableGraph): string {
  const used = new Set(g.edges.flatMap((e) => [e[0], e[1]]))
  return [...g.edges.map((e) => e.filter((x) => x !== undefined).join(' ')), ...g.nodes.filter((n) => !used.has(n))].join('\n')
}

/** Graph input for engines: {edges: [[u,v(,w)]], nodes, directed}. */
export function toGraphInput(g: EditableGraph, directed: boolean) {
  return { edges: g.edges.map((e) => (e[2] !== undefined ? [e[0], e[1], e[2]] : [e[0], e[1]])), nodes: g.nodes, directed }
}

export function GraphEditor({
  graph,
  onChange,
  directed,
  colors,
  values,
  layout = 'cose',
  height = 440,
  edgeColors,
  relayoutKey,
}: {
  relayoutKey?: string | number
  graph: EditableGraph
  onChange: (g: EditableGraph) => void
  directed?: boolean
  colors?: Record<string, string>
  values?: Record<string, number>
  edgeColors?: Record<string, string>
  layout?: 'cose' | 'breadthfirst' | 'circle'
  height?: number
}) {
  const [name, setName] = useState('')
  const [connect, setConnect] = useState(false)
  const [pending, setPending] = useState<string | null>(null)
  const [sel, setSel] = useState<{ kind: 'node'; id: string } | { kind: 'edge'; idx: number } | null>(null)
  const [importOpen, setImportOpen] = useState(false)
  const [importText, setImportText] = useState('')
  const [weight, setWeight] = useState('')

  const nodes: CyNode[] = useMemo(() => graph.nodes.map((n) => ({ id: n, label: n, color: colors?.[n], value: values?.[n] ?? null })), [graph.nodes, colors, values])
  const edges: CyEdge[] = useMemo(
    () =>
      graph.edges.map((e) => ({
        source: e[0],
        target: e[1],
        weight: e[2] ?? null,
        label: e[2] !== undefined ? String(e[2]) : '',
        color: edgeColors?.[`${e[0]}->${e[1]}`],
      })),
    [graph.edges, edgeColors],
  )

  const addNode = () => {
    const n = name.trim() || `n${graph.nodes.length + 1}`
    if (graph.nodes.includes(n)) return
    onChange({ ...graph, nodes: [...graph.nodes, n] })
    setName('')
  }

  const tapNode = (id: string) => {
    if (connect) {
      if (!pending) setPending(id)
      else {
        if (pending !== id && !graph.edges.some((e) => e[0] === pending && e[1] === id)) {
          const w = weight.trim() === '' ? undefined : Number(weight)
          onChange({ ...graph, edges: [...graph.edges, w !== undefined && Number.isFinite(w) ? [pending, id, w] : [pending, id]] })
        }
        setPending(null)
      }
    } else setSel({ kind: 'node', id })
  }

  const remove = () => {
    if (!sel) return
    if (sel.kind === 'node') onChange({ nodes: graph.nodes.filter((n) => n !== sel.id), edges: graph.edges.filter((e) => e[0] !== sel.id && e[1] !== sel.id) })
    else onChange({ ...graph, edges: graph.edges.filter((_, i) => i !== sel.idx) })
    setSel(null)
  }

  const selectedIds = [pending, sel?.kind === 'node' ? sel.id : null].filter((x): x is string => !!x)

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <Input className="h-7 w-32" placeholder="node name" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && addNode()} />
        <Button size="sm" variant="outline" onClick={addNode}>
          + node
        </Button>
        <Button size="sm" variant={connect ? 'primary' : 'outline'} onClick={() => { setConnect(!connect); setPending(null) }}>
          {connect ? 'connecting… (click source, then target)' : '+ edge'}
        </Button>
        {connect && <Input className="h-7 w-20 font-mono" placeholder="weight" value={weight} onChange={(e) => setWeight(e.target.value)} />}
        <Button size="sm" variant="outline" disabled={!sel} onClick={remove}>
          delete selected
        </Button>
        <Button size="sm" variant="outline" onClick={() => { setImportText(toEdgeList(graph)); setImportOpen(true) }}>
          edit as edge list
        </Button>
        <Button size="sm" variant="ghost" onClick={() => onChange({ nodes: [], edges: [] })}>
          clear
        </Button>
        <span className="ml-auto text-[11px] text-muted">
          {graph.nodes.length} nodes · {graph.edges.length} edges{directed ? ' · directed' : ''}
        </span>
      </div>
      <CyGraph
        nodes={nodes}
        edges={edges}
        directed={directed}
        layout={layout}
        height={height}
        relayoutKey={relayoutKey}
        selected={selectedIds}
        onNodeTap={tapNode}
        onEdgeTap={(i) => setSel({ kind: 'edge', idx: i })}
        onBackgroundTap={() => { setSel(null); setPending(null) }}
      />
      <div className={cx('min-h-5 text-[11px] text-muted')}>
        {sel?.kind === 'node' && (
          <span>
            selected node <Badge>{sel.id}</Badge>
            {values?.[sel.id] !== undefined && <span className="ml-1 font-mono">value {values[sel.id].toPrecision(4)}</span>} — in/out:{' '}
            {graph.edges.filter((e) => e[1] === sel.id).length}/{graph.edges.filter((e) => e[0] === sel.id).length}
          </span>
        )}
        {sel?.kind === 'edge' && graph.edges[sel.idx] && (
          <span>
            selected edge <Badge>{graph.edges[sel.idx][0]} → {graph.edges[sel.idx][1]}</Badge>
          </span>
        )}
      </div>
      <Dialog
        open={importOpen}
        onClose={() => setImportOpen(false)}
        title="Edge list"
        footer={
          <>
            <Button variant="ghost" onClick={() => setImportOpen(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              onClick={() => {
                onChange(parseEdgeList(importText))
                setImportOpen(false)
              }}
            >
              Replace graph
            </Button>
          </>
        }
      >
        <div className="mb-1 text-xs text-muted">One edge per line: “source target [weight]” (also “a -&gt; b”, commas). A single token adds an isolated node. “#” starts a comment.</div>
        <Textarea mono rows={14} value={importText} onChange={(e) => setImportText(e.target.value)} />
      </Dialog>
    </div>
  )
}
