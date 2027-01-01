import { useCallback, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { errorText } from '../../lib/api'
import { useEngines, type LauncherTarget } from '../../lib/queries'
import { runJob } from '../../lib/run'
import type { Dict, Job, JsonSchema } from '../../lib/types'
import { groupColor, rampColor } from '../../components/CyGraph'
import { GraphEditor, parseEdgeList, toGraphInput, type EditableGraph } from '../../components/GraphEditor'
import { JobView } from '../../components/JobView'
import { LabLauncher } from '../../components/LabLauncher'
import { Badge, Button, Card, Checkbox, ErrorBox, Field, Input, PageHeader, Select, TabPanel, Table, Tabs, Td, Th } from '../../components/ui'

const SAMPLE = `# two communities joined by a bridge
a b
a c
b c
c d
d e
e f
d f
f g
g h
h i
g i
i a`

const PROPAGATION: LauncherTarget[] = [{ engine: 'propagation' }, { engine: ['resilience', 'network_resilience'] }]
const DYNAMICS: LauncherTarget[] = [
  { engine: 'network_dynamics', algorithms: ['temporal', 'multilayer', 'higher_order', 'dynamic_communities', 'snapshot'] },
  { engine: 'graph', algorithms: ['hypergraph', 'bipartite'] },
]
const KURAMOTO: LauncherTarget[] = [{ engine: 'network_dynamics', algorithms: ['kuramoto', 'stuart_landau', 'adaptive_voter', 'growth_model'] }]
const ALL_GRAPH: LauncherTarget[] = [{ engine: 'graph' }]

const MODELS = ['erdos_renyi', 'barabasi_albert', 'watts_strogatz', 'random_geometric', 'stochastic_block', 'configuration']

export default function NetworkLab() {
  const engines = useEngines()
  const [graph, setGraph] = useState<EditableGraph>(() => parseEdgeList(SAMPLE))
  const [directed, setDirected] = useState(false)
  const [relayout, setRelayout] = useState(0)
  const [gen, setGen] = useState({ model: 'barabasi_albert', n: '40', p: '0.08', m: '2', k: '4' })
  const [measure, setMeasure] = useState('betweenness')
  const [colors, setColors] = useState<Record<string, string> | undefined>()
  const [values, setValues] = useState<Record<string, number> | undefined>()
  const [legend, setLegend] = useState<string>('')
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [job, setJob] = useState<Job | null>(null)

  const has = (e: string, a: string) => !!engines.data?.find((x) => x.id === e)?.algorithms.some((y) => y.id === a && y.available)
  const gi = useMemo(() => toGraphInput(graph, directed), [graph, directed])

  const wrap = async (label: string, fn: () => Promise<void>) => {
    setBusy(label)
    setErr(null)
    try {
      await fn()
    } catch (e) {
      setErr(errorText(e))
    } finally {
      setBusy(null)
    }
  }

  const generate = () =>
    wrap('gen', async () => {
      const j = await runJob('graph', 'random_graph', {
        model: gen.model,
        n: Number(gen.n),
        p: Number(gen.p),
        m: Number(gen.m),
        k: Number(gen.k),
        return_edges: true,
      })
      const g = (j.result?.outputs?.graph as { edges?: unknown[][]; nodes?: unknown[] } | undefined) ?? {}
      const edges = (g.edges ?? []).map((e) => [String(e[0]), String(e[1])] as [string, string])
      const nodes = g.nodes ? g.nodes.map(String) : [...new Set(edges.flat())]
      setGraph({ nodes, edges })
      setColors(undefined)
      setValues(undefined)
      setLegend('')
      setRelayout((r) => r + 1)
      setJob(j)
    })

  const centrality = () =>
    wrap('cent', async () => {
      const j = await runJob('graph', 'centrality', { graph: gi, measures: [measure] })
      setJob(j)
      const c = (j.result?.outputs?.centrality as Record<string, Record<string, number>> | undefined)?.[measure] ?? {}
      const vs = Object.values(c)
      const mn = Math.min(...vs)
      const mx = Math.max(...vs)
      setValues(c)
      setColors(Object.fromEntries(Object.entries(c).map(([k, v]) => [k, rampColor(mx > mn ? (v - mn) / (mx - mn) : 0.5)])))
      setLegend(`${measure} centrality: blue = low (${mn.toPrecision(3)}), amber = high (${mx.toPrecision(3)}); node size ∝ value`)
    })

  const communities = () =>
    wrap('comm', async () => {
      const j = await runJob('graph', 'community_detection', { graph: { ...gi, directed: false } })
      setJob(j)
      const m = (j.result?.outputs?.membership as Record<string, number> | undefined) ?? {}
      const groups = [...new Set(Object.values(m))]
      setValues(undefined)
      setColors(Object.fromEntries(Object.entries(m).map(([k, g]) => [k, groupColor(g, groups)])))
      setLegend(`${groups.length} communities (${String(j.result?.outputs?.method ?? '')}, modularity ${Number(j.result?.outputs?.modularity ?? NaN).toPrecision(3)})`)
    })

  const stats = () => wrap('stats', async () => setJob(await runJob('graph', 'graph_stats', { graph: gi })))

  const presetFn = useCallback(
    (_e: string, _a: string, schema: JsonSchema): Dict | undefined => {
      const p = schema.properties ?? {}
      const out: Dict = {}
      if (p.graph) out.graph = gi
      if (p.graph_a) out.graph_a = gi
      return out
    },
    [gi],
  )

  const topValues = values ? Object.entries(values).sort((a, b) => b[1] - a[1]).slice(0, 10) : []

  return (
    <div>
      <PageHeader title="Network Laboratory" subtitle="Build or generate a graph, then analyse structure, spreading dynamics, resilience and higher-order/temporal structure with the live network engines." />
      <div className="grid gap-3 xl:grid-cols-[minmax(0,1fr)_360px]">
        <Card title="Graph editor" actions={<Checkbox label="directed" checked={directed} onChange={setDirected} />}>
          <GraphEditor graph={graph} onChange={(g) => { setGraph(g); setColors(undefined); setValues(undefined); setLegend('') }} directed={directed} colors={colors} values={values} relayoutKey={relayout} height={460} />
          {legend && <div className="mt-1 text-xs text-muted">{legend}</div>}
        </Card>
        <div className="space-y-3">
          <Card title="Generate (graph.random_graph)">
            <div className="grid grid-cols-2 gap-2">
              <Field label="Model" className="col-span-2">
                <Select value={gen.model} onChange={(e) => setGen({ ...gen, model: e.target.value })}>
                  {MODELS.map((m) => <option key={m}>{m}</option>)}
                </Select>
              </Field>
              <Field label="n"><Input className="font-mono" value={gen.n} onChange={(e) => setGen({ ...gen, n: e.target.value })} /></Field>
              <Field label="p (ER/WS)"><Input className="font-mono" value={gen.p} onChange={(e) => setGen({ ...gen, p: e.target.value })} /></Field>
              <Field label="m (BA)"><Input className="font-mono" value={gen.m} onChange={(e) => setGen({ ...gen, m: e.target.value })} /></Field>
              <Field label="k (WS)"><Input className="font-mono" value={gen.k} onChange={(e) => setGen({ ...gen, k: e.target.value })} /></Field>
            </div>
            <Button className="mt-2 w-full" variant="outline" disabled={!has('graph', 'random_graph')} loading={busy === 'gen'} onClick={() => void generate()}>
              Generate & replace graph
            </Button>
          </Card>
          <Card title="Analyse">
            <div className="space-y-2">
              <div className="flex gap-2">
                <Select aria-label="Centrality measure" value={measure} onChange={(e) => setMeasure(e.target.value)}>
                  {['degree', 'betweenness', 'closeness', 'eigenvector', 'pagerank', 'katz'].map((m) => <option key={m}>{m}</option>)}
                </Select>
                <Button variant="primary" disabled={!has('graph', 'centrality') || !graph.edges.length} loading={busy === 'cent'} onClick={() => void centrality()}>
                  Centrality
                </Button>
              </div>
              <div className="flex gap-2">
                <Button className="flex-1" variant="outline" disabled={!has('graph', 'community_detection') || !graph.edges.length} loading={busy === 'comm'} onClick={() => void communities()}>
                  Communities
                </Button>
                <Button className="flex-1" variant="outline" disabled={!has('graph', 'graph_stats') || !graph.edges.length} loading={busy === 'stats'} onClick={() => void stats()}>
                  Summary stats
                </Button>
              </div>
              <ErrorBox error={err} />
              {topValues.length > 0 && (
                <Table maxHeight={240}>
                  <thead><tr><Th>Node</Th><Th>{measure}</Th></tr></thead>
                  <tbody>
                    {topValues.map(([k, v]) => <tr key={k}><Td mono>{k}</Td><Td mono>{v.toPrecision(4)}</Td></tr>)}
                  </tbody>
                </Table>
              )}
              {job && (
                <div className="text-[11px] text-muted">
                  last job <Link className="font-mono hover:text-accent" to={`/jobs/${job.id}`}>{job.id}</Link> <Badge tone={job.status === 'succeeded' ? 'ok' : 'danger'}>{job.status}</Badge>
                </div>
              )}
            </div>
          </Card>
        </div>
      </div>
      <div className="mt-4">
        <Tabs
          tabs={[
            { id: 'result', label: 'Last analysis' },
            { id: 'prop', label: 'Propagation & resilience' },
            { id: 'dyn', label: 'Temporal / multilayer / hypergraph' },
            { id: 'sync', label: 'Synchronization & adaptive' },
            { id: 'all', label: 'All graph algorithms' },
          ]}
        >
          <TabPanel id="result">{job ? <JobView key={job.id} jobId={job.id} compact /> : <div className="text-xs text-muted">Run an analysis above; its full result (validation, uncertainty, visualizations) appears here.</div>}</TabPanel>
          <TabPanel id="prop" keep>
            <div className="mb-2 text-xs text-muted">Algorithms with a <code className="font-mono">graph</code> input are pre-filled with the graph from the editor.</div>
            <LabLauncher targets={PROPAGATION} presetFn={presetFn} />
          </TabPanel>
          <TabPanel id="dyn" keep>
            <LabLauncher targets={DYNAMICS} presetFn={presetFn} />
          </TabPanel>
          <TabPanel id="sync" keep>
            <LabLauncher targets={KURAMOTO} presetFn={presetFn} />
          </TabPanel>
          <TabPanel id="all" keep>
            <LabLauncher targets={ALL_GRAPH} presetFn={presetFn} />
          </TabPanel>
        </Tabs>
      </div>
    </div>
  )
}
