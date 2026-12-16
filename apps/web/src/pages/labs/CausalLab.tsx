import { useCallback, useState } from 'react'
import { autoBind } from '../../lib/autobind'
import { useDataset, type LauncherTarget } from '../../lib/queries'
import type { Dict, Job, JsonSchema } from '../../lib/types'
import { DatasetSelect } from '../../components/DatasetSelect'
import { GraphEditor, parseEdgeList, type EditableGraph } from '../../components/GraphEditor'
import { LabLauncher } from '../../components/LabLauncher'
import { Badge, Button, Card, Field, List, Notice, PageHeader, Select, TabPanel, Tabs } from '../../components/ui'

const DISCOVERY: LauncherTarget[] = [{ engine: 'causal', algorithms: ['discovery'] }]
const IDENT: LauncherTarget[] = [{ engine: 'causal', algorithms: ['identify', 'counterfactual'] }]
const ESTIMATION: LauncherTarget[] = [{ engine: 'causal', algorithms: ['estimate', 'refute', 'sensitivity'] }]

const ASSUMPTIONS = [
  'Causal Markov condition: each variable is independent of its non-descendants given its parents.',
  'Faithfulness: all observed independencies are implied by the graph (no exact cancellations).',
  'Causal sufficiency (unless bidirected edges are drawn): no unmeasured common causes of two measured variables.',
  'Positivity/overlap for effect estimation: every unit has a non-zero chance of each treatment level.',
  'Consistency and no interference (SUTVA) between units.',
  'Discovery output is a Markov equivalence class (CPDAG/PAG) — undirected edges are not oriented by the data.',
]

const SAMPLE = `# confounded treatment example
Z X
Z Y
X M
M Y`

export default function CausalLab() {
  const [graph, setGraph] = useState<EditableGraph>(() => parseEdgeList(SAMPLE))
  const [dsId, setDsId] = useState('')
  const ds = useDataset(dsId || undefined)
  const [treatment, setTreatment] = useState('X')
  const [outcome, setOutcome] = useState('Y')
  const [relayout, setRelayout] = useState(0)
  const [candidate, setCandidate] = useState<{ graph: EditableGraph; label: string; job: string } | null>(null)

  const presetFn = useCallback(
    (_e: string, _a: string, schema: JsonSchema): Dict | undefined => {
      const p = schema.properties ?? {}
      const out: Dict = ds.data ? autoBind(schema, ds.data) : {}
      if (p.edges) out.edges = graph.edges.map((e) => [e[0], e[1]])
      if (p.nodes) out.nodes = graph.nodes
      const arr = (k: string) => {
        const s = p[k]
        return s?.type === 'array' || s?.anyOf?.some((x) => x.type === 'array')
      }
      if (p.treatment && treatment) out.treatment = arr('treatment') ? [treatment] : treatment
      if (p.outcome && outcome) out.outcome = arr('outcome') ? [outcome] : outcome
      if (p.covariates && ds.data) out.covariates = (ds.data.schema ?? []).filter((c) => c.kind === 'numeric' && c.name !== treatment && c.name !== outcome).map((c) => c.name)
      return out
    },
    [graph, ds.data, treatment, outcome],
  )

  const onFinished = useCallback((job: Job) => {
    const o = job.result?.outputs as Dict | undefined
    const edges = o?.edges
    if (job.status === 'succeeded' && Array.isArray(edges) && edges.length && typeof edges[0] === 'object' && edges[0] !== null && 'source' in edges[0]) {
      const es = edges as { source: string; target: string; type?: string }[]
      const g: EditableGraph = {
        nodes: (o?.nodes as string[] | undefined) ?? [...new Set(es.flatMap((e) => [e.source, e.target]))],
        edges: es.flatMap((e) => (e.type === 'undirected' || e.type === 'bidirected' ? [[e.source, e.target] as [string, string], [e.target, e.source] as [string, string]] : [[e.source, e.target] as [string, string]])),
      }
      setCandidate({ graph: g, label: String(o?.graph_kind ?? o?.method ?? 'candidate'), job: job.id })
    }
  }, [])

  const nodes = graph.nodes
  return (
    <div>
      <PageHeader
        title="Causal Laboratory"
        subtitle="Draw a causal DAG, discover candidate structures from data, check identification and estimate effects. A discovered structure is a candidate consistent with the data under strong assumptions — it is not proof of causation."
      />
      <div className="grid gap-3 xl:grid-cols-[minmax(0,1fr)_380px]">
        <Card title="Causal graph (directed)" subtitle="edges are cause → effect; used as `edges` by identification algorithms">
          <GraphEditor graph={graph} onChange={setGraph} directed layout="breadthfirst" relayoutKey={relayout} height={400} />
          {candidate && (
            <Notice tone="warn" className="mt-2">
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone="warn">candidate structure ≠ proof</Badge>
                <span>
                  Job {candidate.job.slice(-8)} returned a {candidate.label} with {candidate.graph.edges.length} directed arcs (undirected edges shown both ways).
                </span>
                <Button size="sm" variant="outline" onClick={() => { setGraph(candidate.graph); setRelayout((r) => r + 1); setCandidate(null) }}>
                  Load into editor
                </Button>
                <Button size="sm" variant="ghost" onClick={() => setCandidate(null)}>
                  dismiss
                </Button>
              </div>
            </Notice>
          )}
        </Card>
        <div className="space-y-3">
          <Card title="Query">
            <div className="space-y-2">
              <Field label="Observational dataset" hint="numeric columns are bound as `data`">
                <DatasetSelect value={dsId} onChange={setDsId} />
              </Field>
              {ds.data && (
                <Button size="sm" variant="outline" onClick={() => { setGraph({ nodes: (ds.data!.schema ?? []).map((c) => c.name), edges: [] }); setRelayout((r) => r + 1) }}>
                  Use dataset columns as nodes
                </Button>
              )}
              <div className="grid grid-cols-2 gap-2">
                <Field label="Treatment">
                  <Select value={treatment} onChange={(e) => setTreatment(e.target.value)}>
                    {[...new Set([...nodes, ...(ds.data?.schema?.map((c) => c.name) ?? [])])].map((n) => <option key={n}>{n}</option>)}
                  </Select>
                </Field>
                <Field label="Outcome">
                  <Select value={outcome} onChange={(e) => setOutcome(e.target.value)}>
                    {[...new Set([...nodes, ...(ds.data?.schema?.map((c) => c.name) ?? [])])].map((n) => <option key={n}>{n}</option>)}
                  </Select>
                </Field>
              </div>
            </div>
          </Card>
          <Card title="Assumptions (make them explicit)">
            <List items={ASSUMPTIONS} />
          </Card>
        </div>
      </div>
      <div className="mt-4">
        <Tabs
          tabs={[
            { id: 'disc', label: '1 · Discovery (candidate structure)' },
            { id: 'ident', label: '2 · Identification' },
            { id: 'est', label: '3 · Estimation & refutation' },
          ]}
        >
          <TabPanel id="disc" keep>
            <Notice tone="warn" className="mb-2">
              Structure learning returns a candidate equivalence class under the Markov, faithfulness and sufficiency assumptions. Treat every edge as a hypothesis to be tested.
            </Notice>
            <LabLauncher targets={DISCOVERY} presetFn={presetFn} onFinished={onFinished} resetKey={dsId} />
          </TabPanel>
          <TabPanel id="ident" keep>
            <LabLauncher targets={IDENT} presetFn={presetFn} resetKey={`${JSON.stringify(graph.edges)}|${treatment}|${outcome}`} />
          </TabPanel>
          <TabPanel id="est" keep>
            <LabLauncher targets={ESTIMATION} presetFn={presetFn} resetKey={`${dsId}|${treatment}|${outcome}`} />
          </TabPanel>
        </Tabs>
      </div>
    </div>
  )
}
