import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { post, get } from '../lib/api'
import { isRecord } from '../lib/format'
import { useEngines, useDatasets } from '../lib/queries'
import type { Dataset } from '../lib/types'
import { setPendingWorkflow, type WorkflowDef, type WorkflowDoc } from '../lib/workflow'
import { JsonBlock } from '../components/JsonTree'
import { Badge, Button, Card, EmptyState, ErrorBox, KV, List, Loading, Mono, Notice, PageHeader, TabPanel, Table, Tabs, Td, Th, Tr } from '../components/ui'

interface DomainManifest {
  id: string
  name: string
  version: string
  description: string
  disciplines: string[]
  ontology: { classes?: string[]; relations?: string[]; [k: string]: unknown }
  entities: Record<string, unknown>[]
  relationships: Record<string, unknown>[]
  units: Record<string, string>
  constraints: Record<string, unknown>[]
  known_relationships: Record<string, unknown>[]
  supported_engines: string[]
  workflows: { id: string; name: string; description: string; workflow: WorkflowDef }[]
  model_templates: Record<string, unknown>[]
  datasets: { file: string; name?: string; description?: string; license?: string; synthetic?: boolean; [k: string]: unknown }[]
  visualization_templates: Record<string, unknown>[]
  validation_rules: Record<string, unknown>[]
  assumptions: string[]
  disclaimers: string[]
  license: string
}

function RecordTable({ rows, empty }: { rows: Record<string, unknown>[]; empty: string }) {
  if (!rows.length) return <div className="text-xs text-muted">{empty}</div>
  const cols = [...new Set(rows.flatMap((r) => Object.keys(r)))]
  return (
    <Table>
      <thead>
        <tr>
          {cols.map((c) => (
            <Th key={c}>{c}</Th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <Tr key={i}>
            {cols.map((c) => {
              const v = r[c]
              return (
                <Td key={c} mono={c === 'id' || c === 'expression'} className="max-w-md break-words text-xs">
                  {v == null ? '' : typeof v === 'object' ? <span className="font-mono">{JSON.stringify(v)}</span> : String(v)}
                </Td>
              )
            })}
          </Tr>
        ))}
      </tbody>
    </Table>
  )
}

export default function DomainDetail() {
  const { id = '' } = useParams()
  const nav = useNavigate()
  const qc = useQueryClient()
  const engines = useEngines()
  const q = useQuery({ queryKey: ['domain', id], queryFn: () => get<DomainManifest>(`/domains/${encodeURIComponent(id)}`) })
  const datasets = useDatasets()
  const [preview, setPreview] = useState<string | null>(null)
  const register = useMutation({
    mutationFn: (file: string) => post<Dataset>(`/domains/${encodeURIComponent(id)}/datasets/${encodeURIComponent(file)}/register`),
    onSuccess: (d) => {
      void qc.invalidateQueries({ queryKey: ['datasets'] })
      nav(`/datasets/${d.id}`)
    },
  })
  const saveWf = useMutation({
    mutationFn: (def: WorkflowDef) => post<WorkflowDoc>('/workflows', def),
    onSuccess: (d) => {
      void qc.invalidateQueries({ queryKey: ['workflows'] })
      nav(`/workflows/${d.id}`)
    },
  })

  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  const d = q.data!
  const registered = new Set(engines.data?.map((e) => e.id) ?? [])
  const fromDomain = (datasets.data ?? []).filter((x) => x.domain === d.id)
  const otherOntology = Object.entries(d.ontology).filter(([k]) => k !== 'classes' && k !== 'relations')

  return (
    <div>
      <PageHeader
        title={d.name}
        subtitle={
          <>
            <Mono>{d.id}</Mono> · v{d.version} · {d.license}
          </>
        }
      />
      {d.disclaimers.length > 0 && (
        <Notice tone="warn" className="mb-3">
          {d.disclaimers.map((x, i) => (
            <div key={i}>{x}</div>
          ))}
        </Notice>
      )}
      <Tabs
        tabs={[
          { id: 'overview', label: 'Overview' },
          { id: 'workflows', label: `Workflows (${d.workflows.length})` },
          { id: 'datasets', label: `Datasets (${d.datasets.length})` },
          { id: 'ontology', label: 'Ontology & units' },
          { id: 'models', label: `Model templates (${d.model_templates.length})` },
          { id: 'raw', label: 'Manifest' },
        ]}
      >
        <TabPanel id="overview">
          <div className="grid gap-3 lg:grid-cols-2">
            <Card title="Description">
              <p className="text-[13px]">{d.description}</p>
              <div className="mt-2 flex flex-wrap gap-1">
                {d.disciplines.map((x) => (
                  <Badge key={x}>{x}</Badge>
                ))}
              </div>
            </Card>
            <Card title="Engines used">
              <div className="flex flex-wrap gap-1">
                {d.supported_engines.map((e) =>
                  registered.has(e) ? (
                    <Link key={e} to={`/engines/${e}`}>
                      <Badge tone="ok">{e}</Badge>
                    </Link>
                  ) : (
                    <Badge key={e} tone="warn" title="Not registered on this server">
                      {e} (missing)
                    </Badge>
                  ),
                )}
              </div>
            </Card>
            <Card title="Assumptions">
              <List items={d.assumptions} empty="None declared." />
            </Card>
            <Card title="Constraints">
              <RecordTable rows={d.constraints} empty="None declared." />
            </Card>
            <Card title="Known relationships" className="lg:col-span-2">
              <RecordTable rows={d.known_relationships} empty="None declared." />
            </Card>
            <Card title="Validation rules" className="lg:col-span-2">
              <RecordTable rows={d.validation_rules} empty="None declared." />
            </Card>
          </div>
        </TabPanel>
        <TabPanel id="workflows">
          {d.workflows.length === 0 && <EmptyState title="This domain ships no workflows" />}
          <ErrorBox error={saveWf.error} className="mb-2" />
          <div className="space-y-3">
            {d.workflows.map((w) => {
              const nodes = w.workflow.nodes ?? []
              const missing = [...new Set(nodes.map((n) => n.engine_id).filter((e): e is string => !!e && !registered.has(e)))]
              return (
                <Card
                  key={w.id}
                  title={w.name}
                  subtitle={w.description}
                  actions={
                    <>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => {
                          setPendingWorkflow(w.workflow)
                          nav('/workflows/new')
                        }}
                      >
                        Open in builder
                      </Button>
                      <Button size="sm" variant="primary" loading={saveWf.isPending} onClick={() => saveWf.mutate(w.workflow)}>
                        Import & save
                      </Button>
                    </>
                  }
                >
                  {missing.length > 0 && (
                    <Notice tone="warn" className="mb-2">
                      Uses engines not registered on this server: {missing.join(', ')}. Those nodes will fail validation until the engines are available.
                    </Notice>
                  )}
                  <div className="flex flex-wrap items-center gap-1 text-xs">
                    {nodes.map((n, i) => (
                      <span key={n.id} className="inline-flex items-center gap-1">
                        {i > 0 && <span className="text-muted">·</span>}
                        <Badge tone={n.engine_id && !registered.has(n.engine_id) ? 'warn' : 'neutral'}>
                          {n.id}: {n.engine_id ? `${n.engine_id}.${n.algorithm_id}` : (n.type ?? 'node')}
                        </Badge>
                        {(n.depends_on ?? []).length > 0 && <span className="text-[10px] text-muted">← {(n.depends_on ?? []).join(', ')}</span>}
                      </span>
                    ))}
                  </div>
                  <button type="button" className="mt-2 cursor-pointer text-xs text-muted hover:text-fg" onClick={() => setPreview(preview === w.id ? null : w.id)}>
                    {preview === w.id ? '▾ hide definition' : '▸ show definition'}
                  </button>
                  {preview === w.id && <JsonBlock value={w.workflow} className="mt-2" />}
                </Card>
              )
            })}
          </div>
        </TabPanel>
        <TabPanel id="datasets">
          {d.datasets.length === 0 && <EmptyState title="This domain ships no datasets" />}
          <ErrorBox error={register.error} className="mb-2" />
          {d.datasets.length > 0 && (
            <Table>
              <thead>
                <tr>
                  <Th>File</Th>
                  <Th>Description</Th>
                  <Th>License</Th>
                  <Th />
                </tr>
              </thead>
              <tbody>
                {d.datasets.map((x) => (
                  <Tr key={x.file}>
                    <Td mono>
                      {x.name ?? x.file}
                      {x.synthetic && (
                        <Badge tone="info" className="ml-1">
                          synthetic
                        </Badge>
                      )}
                    </Td>
                    <Td className="text-xs">{x.description}</Td>
                    <Td className="text-xs">{x.license ?? '—'}</Td>
                    <Td>
                      <Button size="sm" variant="primary" loading={register.isPending && register.variables === x.file} onClick={() => register.mutate(x.file)}>
                        Register as dataset
                      </Button>
                    </Td>
                  </Tr>
                ))}
              </tbody>
            </Table>
          )}
          {fromDomain.length > 0 && (
            <Card title="Already registered from this domain" className="mt-3">
              <div className="flex flex-wrap gap-2 text-xs">
                {fromDomain.map((x) => (
                  <Link key={x.id} className="font-mono text-accent hover:underline" to={`/datasets/${x.id}`}>
                    {x.name} ({x.id})
                  </Link>
                ))}
              </div>
            </Card>
          )}
        </TabPanel>
        <TabPanel id="ontology">
          <div className="grid gap-3 lg:grid-cols-2">
            <Card title="Classes">
              <div className="flex flex-wrap gap-1">
                {(d.ontology.classes ?? []).map((c) => (
                  <Badge key={c}>{c}</Badge>
                ))}
                {!(d.ontology.classes ?? []).length && <span className="text-xs text-muted">None.</span>}
              </div>
            </Card>
            <Card title="Relations">
              <div className="flex flex-wrap gap-1">
                {(d.ontology.relations ?? []).map((c) => (
                  <Badge key={c} tone="muted" className="font-mono">
                    {c}
                  </Badge>
                ))}
                {!(d.ontology.relations ?? []).length && <span className="text-xs text-muted">None.</span>}
              </div>
            </Card>
            <Card title="Units">
              {Object.keys(d.units).length === 0 ? (
                <div className="text-xs text-muted">No units declared.</div>
              ) : (
                <KV items={Object.entries(d.units).map(([k, v]) => [<Mono key={k}>{k}</Mono>, v])} />
              )}
            </Card>
            <Card title="Entities">
              <RecordTable rows={d.entities} empty="No entities declared." />
            </Card>
            <Card title="Relationships" className="lg:col-span-2">
              <RecordTable rows={d.relationships} empty="No relationships declared." />
            </Card>
            {otherOntology.length > 0 && (
              <Card title="Other ontology fields" className="lg:col-span-2">
                <JsonBlock value={Object.fromEntries(otherOntology)} />
              </Card>
            )}
          </div>
        </TabPanel>
        <TabPanel id="models">
          {d.model_templates.length === 0 && <EmptyState title="No model templates" />}
          <div className="grid gap-3 lg:grid-cols-2">
            {d.model_templates.map((m, i) => (
              <Card key={i} title={String(m.id ?? `template ${i + 1}`)} subtitle={isRecord(m) && m.kind ? String(m.kind) : undefined}>
                <JsonBlock value={m} />
              </Card>
            ))}
          </div>
          {d.visualization_templates.length > 0 && (
            <Card title="Visualization templates" className="mt-3">
              <JsonBlock value={d.visualization_templates} />
            </Card>
          )}
        </TabPanel>
        <TabPanel id="raw">
          <JsonBlock value={d} maxHeight={700} />
        </TabPanel>
      </Tabs>
    </div>
  )
}
