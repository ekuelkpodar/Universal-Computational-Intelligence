import { useMemo, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { get, post } from '../lib/api'
import { CyGraph, groupColor } from '../components/CyGraph'
import {
  Badge,
  Button,
  Card,
  Checkbox,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  Loading,
  Mono,
  Notice,
  PageHeader,
  Select,
  TabPanel,
  Table,
  Tabs,
  Td,
  Textarea,
  Th,
  Tr,
} from '../components/ui'

interface SubgraphNode {
  id: string
  label: string
  group: string
}
interface Subgraph {
  nodes: SubgraphNode[]
  edges: { source: string; target: string; label: string }[]
  properties: Record<string, Record<string, string[]>>
  counts?: { triples?: number; nodes?: number }
}
interface SearchHit {
  id: string
  label: string
  types: string[]
  score: number
}
interface Ontology {
  namespace: string
  classes: string[]
  properties: string[]
  turtle: string
  shapes: string
}
type SparqlResult =
  | { type: 'SELECT'; vars: string[]; rows: (string | number | null)[][] | Record<string, unknown>[]; truncated?: boolean }
  | { type: 'ASK'; boolean: boolean }
  | { type: string; triples?: unknown[] }

const EXAMPLES: Record<string, string> = {
  'Engines and status': `PREFIX ucip: <https://applied-insight.org/ucip#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?engine ?label ?status WHERE {
  ?engine a ucip:Engine ; rdfs:label ?label .
  OPTIONAL { ?engine ucip:status ?status }
} ORDER BY ?label`,
  'Class instance counts': `SELECT ?type (COUNT(?s) AS ?n) WHERE { ?s a ?type } GROUP BY ?type ORDER BY DESC(?n)`,
  'Any triples?': `ASK { ?s ?p ?o }`,
}

function localName(iri: string): string {
  const m = /[#/]([^#/]+)$/.exec(iri)
  return m ? m[1] : iri
}

export default function Knowledge() {
  const [focus, setFocus] = useState('')
  const [depth, setDepth] = useState(1)
  const [types, setTypes] = useState<string[]>([])
  const [limit, setLimit] = useState(400)
  const [selected, setSelected] = useState<string | null>(null)
  const [layout, setLayout] = useState<'cose' | 'concentric' | 'breadthfirst' | 'circle'>('cose')

  const ontology = useQuery({ queryKey: ['kg-ontology'], queryFn: () => get<Ontology>('/knowledge/ontology') })
  const graph = useQuery({
    queryKey: ['kg-graph', focus, depth, types.join(','), limit],
    queryFn: () =>
      get<Subgraph>('/knowledge/graph', { focus: focus || undefined, depth, types: types.length ? types.join(',') : undefined, limit }),
  })
  const groups = useMemo(() => [...new Set(graph.data?.nodes.map((n) => n.group) ?? [])].sort(), [graph.data])

  return (
    <div>
      <PageHeader
        title="Knowledge Graph Explorer"
        subtitle="The platform's RDF knowledge graph: engines, algorithms, datasets, jobs, hypotheses and models, with ontology and SHACL shapes."
      />
      <Tabs
        tabs={[
          { id: 'graph', label: 'Graph' },
          { id: 'sparql', label: 'SPARQL console' },
          { id: 'ontology', label: 'Ontology & shapes' },
        ]}
      >
        <TabPanel id="graph" keep>
          <div className="grid gap-3 xl:grid-cols-[280px_1fr_320px]">
            <div className="space-y-3">
              <EntitySearch
                onPick={(id) => {
                  setFocus(id)
                  setSelected(id)
                }}
              />
              <Card title="Filters">
                <div className="space-y-2">
                  <Field label="Focus entity (IRI)" hint={focus ? undefined : 'Empty = whole graph (up to limit).'}>
                    <div className="flex gap-1">
                      <Input value={focus} onChange={(e) => setFocus(e.target.value)} placeholder="https://applied-insight.org/ucip#…" className="font-mono text-xs" />
                      {focus && (
                        <Button size="sm" variant="ghost" onClick={() => setFocus('')}>
                          ✕
                        </Button>
                      )}
                    </div>
                  </Field>
                  <div className="grid grid-cols-2 gap-2">
                    <Field label="Depth">
                      <Select value={depth} onChange={(e) => setDepth(Number(e.target.value))}>
                        {[0, 1, 2, 3].map((d) => (
                          <option key={d}>{d}</option>
                        ))}
                      </Select>
                    </Field>
                    <Field label="Node limit">
                      <Select value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
                        {[100, 400, 800, 2000].map((d) => (
                          <option key={d}>{d}</option>
                        ))}
                      </Select>
                    </Field>
                  </div>
                  <Field label="Layout">
                    <Select value={layout} onChange={(e) => setLayout(e.target.value as typeof layout)}>
                      <option value="cose">force (cose)</option>
                      <option value="concentric">concentric</option>
                      <option value="breadthfirst">hierarchy</option>
                      <option value="circle">circle</option>
                    </Select>
                  </Field>
                  <Field label="Entity types" hint="From the ontology. None checked = all types.">
                    <div className="grid max-h-48 grid-cols-2 gap-x-2 gap-y-0.5 overflow-y-auto">
                      {ontology.data?.classes.map((c) => (
                        <Checkbox
                          key={c}
                          label={c}
                          checked={types.includes(c)}
                          onChange={(v) => setTypes((t) => (v ? [...t, c] : t.filter((x) => x !== c)))}
                        />
                      ))}
                    </div>
                  </Field>
                </div>
              </Card>
            </div>
            <Card
              title="Graph"
              subtitle={
                graph.data
                  ? `${graph.data.nodes.length} nodes · ${graph.data.edges.length} edges shown${graph.data.counts?.triples != null ? ` · ${graph.data.counts.triples} triples in store` : ''}`
                  : undefined
              }
              actions={graph.isFetching ? <Badge tone="muted">loading…</Badge> : undefined}
              bodyClassName="p-0"
            >
              <ErrorBox error={graph.error} className="m-3" />
              {graph.data && graph.data.nodes.length === 0 && (
                <div className="p-3">
                  <EmptyState title="No entities match">Clear the focus/type filters, or run some jobs and upload datasets to populate the graph.</EmptyState>
                </div>
              )}
              {graph.data && graph.data.nodes.length > 0 && (
                <>
                  <CyGraph
                    nodes={graph.data.nodes.map((n) => ({ id: n.id, label: n.label, group: n.group, color: groupColor(n.group, groups) }))}
                    edges={graph.data.edges.map((e) => ({ source: e.source, target: e.target, label: e.label }))}
                    directed
                    layout={layout}
                    height={620}
                    sizeByValue={false}
                    selected={selected ? [selected] : []}
                    onNodeTap={setSelected}
                    onBackgroundTap={() => setSelected(null)}
                    relayoutKey={`${focus}|${depth}|${types.join(',')}|${limit}|${layout}`}
                  />
                  <div className="flex flex-wrap gap-2 border-t border-line px-3 py-2">
                    {groups.map((g) => (
                      <span key={g} className="inline-flex items-center gap-1 text-[11px] text-muted">
                        <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: groupColor(g, groups) }} />
                        {g}
                      </span>
                    ))}
                  </div>
                </>
              )}
              {graph.isLoading && <Loading />}
            </Card>
            <NodeDetail
              id={selected}
              graph={graph.data}
              onFocus={(id) => {
                setFocus(id)
                setSelected(id)
              }}
            />
          </div>
        </TabPanel>
        <TabPanel id="sparql" keep>
          <SparqlConsole />
        </TabPanel>
        <TabPanel id="ontology">
          <OntologyView ontology={ontology.data} loading={ontology.isLoading} error={ontology.error} />
        </TabPanel>
      </Tabs>
    </div>
  )
}

function EntitySearch({ onPick }: { onPick: (id: string) => void }) {
  const [q, setQ] = useState('')
  const m = useMutation({ mutationFn: (s: string) => post<{ results: SearchHit[] }>('/knowledge/query', { search: s, limit: 50 }) })
  return (
    <Card title="Entity search">
      <form
        className="flex gap-1"
        onSubmit={(e) => {
          e.preventDefault()
          if (q.trim()) m.mutate(q.trim())
        }}
      >
        <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="label or IRI fragment" />
        <Button type="submit" size="sm" loading={m.isPending}>
          Search
        </Button>
      </form>
      <ErrorBox error={m.error} className="mt-2" />
      {m.data && (
        <div className="mt-2 max-h-64 space-y-0.5 overflow-y-auto">
          {m.data.results.length === 0 && <div className="text-xs text-muted">No matches.</div>}
          {m.data.results.map((r) => (
            <button
              key={r.id}
              type="button"
              onClick={() => onPick(r.id)}
              className="block w-full cursor-pointer rounded px-1.5 py-1 text-left text-xs hover:bg-panel-2"
              title={r.id}
            >
              <div className="font-medium">{r.label}</div>
              <div className="text-[10px] text-muted">{r.types.join(', ')}</div>
            </button>
          ))}
        </div>
      )}
    </Card>
  )
}

function NodeDetail({ id, graph, onFocus }: { id: string | null; graph: Subgraph | undefined; onFocus: (id: string) => void }) {
  if (!id || !graph) {
    return (
      <Card title="Entity">
        <div className="text-xs text-muted">Click a node to see its properties and relations.</div>
      </Card>
    )
  }
  const node = graph.nodes.find((n) => n.id === id)
  const props = graph.properties[id] ?? {}
  const out = graph.edges.filter((e) => e.source === id)
  const inc = graph.edges.filter((e) => e.target === id)
  const label = (nid: string) => graph.nodes.find((n) => n.id === nid)?.label ?? localName(nid)
  return (
    <Card
      title={node?.label ?? localName(id)}
      subtitle={node?.group}
      actions={
        <Button size="sm" variant="outline" onClick={() => onFocus(id)}>
          Focus
        </Button>
      }
    >
      <div className="mb-2 break-all font-mono text-[10px] text-muted">{id}</div>
      <div className="space-y-2">
        <div>
          <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted">Properties</div>
          {Object.keys(props).length === 0 && <div className="text-xs text-muted">No literal properties returned for this node.</div>}
          <dl className="space-y-1 text-xs">
            {Object.entries(props).map(([k, vs]) => (
              <div key={k}>
                <dt className="font-mono text-[11px] text-muted">{k}</dt>
                {vs.map((v, i) => (
                  <dd key={i} className="ml-2 break-words">
                    {v}
                  </dd>
                ))}
              </div>
            ))}
          </dl>
        </div>
        <RelList title={`Outgoing (${out.length})`} rels={out.map((e) => [e.label, e.target])} label={label} onFocus={onFocus} />
        <RelList title={`Incoming (${inc.length})`} rels={inc.map((e) => [e.label, e.source])} label={label} onFocus={onFocus} />
      </div>
    </Card>
  )
}

function RelList({
  title,
  rels,
  label,
  onFocus,
}: {
  title: string
  rels: [string, string][]
  label: (id: string) => string
  onFocus: (id: string) => void
}) {
  return (
    <div>
      <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted">{title}</div>
      <div className="max-h-56 space-y-0.5 overflow-y-auto">
        {rels.slice(0, 200).map(([p, o], i) => (
          <button key={i} type="button" onClick={() => onFocus(o)} className="block w-full cursor-pointer truncate rounded px-1 text-left text-xs hover:bg-panel-2" title={o}>
            <Mono className="text-muted">{p}</Mono> → {label(o)}
          </button>
        ))}
      </div>
    </div>
  )
}

function SparqlConsole() {
  const [text, setText] = useState(EXAMPLES['Engines and status'])
  const [limit, setLimit] = useState(500)
  const m = useMutation({ mutationFn: () => post<SparqlResult>('/knowledge/query', { sparql: text, limit }) })
  const r = m.data
  return (
    <div className="space-y-3">
      <Card
        title="SPARQL query"
        actions={
          <Select className="w-52" value="" onChange={(e) => e.target.value && setText(EXAMPLES[e.target.value])}>
            <option value="">Load example…</option>
            {Object.keys(EXAMPLES).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </Select>
        }
      >
        <Textarea
          mono
          rows={9}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) m.mutate()
          }}
        />
        <div className="mt-2 flex items-center gap-2">
          <Button variant="primary" onClick={() => m.mutate()} loading={m.isPending}>
            Run query
          </Button>
          <span className="text-xs text-muted">Ctrl/⌘+Enter · row limit</span>
          <Input type="number" className="w-24" value={limit} onChange={(e) => setLimit(Number(e.target.value) || 100)} />
        </div>
      </Card>
      <ErrorBox error={m.error} title="Query failed" />
      {r && r.type === 'ASK' && 'boolean' in r && (
        <Notice tone={r.boolean ? 'ok' : 'warn'}>
          ASK result: <b>{String(r.boolean)}</b>
        </Notice>
      )}
      {r && r.type === 'SELECT' && 'vars' in r && (
        <Card title={`Results · ${r.rows.length} rows${r.truncated ? ' (truncated)' : ''}`}>
          {r.rows.length === 0 ? (
            <div className="text-xs text-muted">The query returned no rows.</div>
          ) : (
            <Table maxHeight={520}>
              <thead>
                <tr>
                  {r.vars.map((v) => (
                    <Th key={v}>?{v}</Th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {r.rows.map((row, i) => (
                  <Tr key={i}>
                    {r.vars.map((v, j) => {
                      const cell = Array.isArray(row) ? row[j] : (row as Record<string, unknown>)[v]
                      return (
                        <Td key={v} mono className="max-w-md break-all">
                          {cell == null ? '' : String(cell)}
                        </Td>
                      )
                    })}
                  </Tr>
                ))}
              </tbody>
            </Table>
          )}
        </Card>
      )}
      {r && r.type !== 'SELECT' && r.type !== 'ASK' && (
        <Card title={`${r.type} result`}>
          <pre className="max-h-[480px] overflow-auto font-mono text-xs">{JSON.stringify(r, null, 2)}</pre>
        </Card>
      )}
    </div>
  )
}

function OntologyView({ ontology, loading, error }: { ontology: Ontology | undefined; loading: boolean; error: unknown }) {
  const v = useMutation({ mutationFn: () => post<{ conforms: boolean; report?: string; message?: string }>('/knowledge/validate') })
  if (loading) return <Loading />
  if (error) return <ErrorBox error={error} />
  if (!ontology) return null
  return (
    <div className="space-y-3">
      <div className="grid gap-3 lg:grid-cols-3">
        <Card title={`Classes (${ontology.classes.length})`} subtitle={<Mono>{ontology.namespace}</Mono>}>
          <div className="flex flex-wrap gap-1">
            {ontology.classes.map((c) => (
              <Badge key={c}>{c}</Badge>
            ))}
          </div>
        </Card>
        <Card title={`Properties (${ontology.properties.length})`}>
          <div className="flex flex-wrap gap-1">
            {ontology.properties.map((c) => (
              <Badge key={c} tone="muted" className="font-mono">
                {c}
              </Badge>
            ))}
          </div>
        </Card>
        <Card
          title="SHACL validation"
          actions={
            <Button size="sm" variant="primary" onClick={() => v.mutate()} loading={v.isPending}>
              Validate graph
            </Button>
          }
        >
          {!v.data && !v.error && <div className="text-xs text-muted">Validate the live graph against the SHACL shapes below.</div>}
          <ErrorBox error={v.error} />
          {v.data && (
            <div className="space-y-2">
              <Badge tone={v.data.conforms ? 'ok' : 'danger'}>{v.data.conforms ? 'conforms' : 'does not conform'}</Badge>
              <pre className="max-h-64 overflow-auto whitespace-pre-wrap font-mono text-[11px]">{v.data.report ?? v.data.message}</pre>
            </div>
          )}
        </Card>
      </div>
      <div className="grid gap-3 xl:grid-cols-2">
        <Card title="Ontology (Turtle)">
          <pre className="max-h-[560px] overflow-auto font-mono text-[11px] leading-snug">{ontology.turtle}</pre>
        </Card>
        <Card title="SHACL shapes (Turtle)">
          <pre className="max-h-[560px] overflow-auto font-mono text-[11px] leading-snug">{ontology.shapes}</pre>
        </Card>
      </div>
    </div>
  )
}
