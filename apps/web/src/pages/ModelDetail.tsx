import { Link, useParams } from 'react-router-dom'
import { useMutation, useQuery } from '@tanstack/react-query'
import { get, post } from '../lib/api'
import { fmtNum, fmtTime } from '../lib/format'
import { JsonBlock } from '../components/JsonTree'
import { Badge, Button, Card, EmptyState, ErrorBox, KV, List, Loading, Mono, PageHeader, TabPanel, Table, Tabs, Td, Th, Tr } from '../components/ui'
import { ComparisonTable, type ModelDoc } from './Models'

export default function ModelDetail() {
  const { id = '' } = useParams()
  const q = useQuery({ queryKey: ['model', id], queryFn: () => get<ModelDoc>(`/models/${encodeURIComponent(id)}`) })
  const cmp = useMutation({
    mutationFn: (ids: string[]) =>
      post<{ models: { id: string; name: string; version: string }[]; metrics: string[]; table: (number | null)[][] }>('/models/compare', { ids }),
  })
  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  const m = q.data!
  const versions = [...(m.versions ?? [])].sort((a, b) => Number(b.version) - Number(a.version))
  const card = m.model_card ?? {}
  return (
    <div>
      <PageHeader
        title={
          <>
            {m.name} <span className="font-mono text-sm text-muted">v{m.version}</span>
          </>
        }
        subtitle={
          <>
            <Badge>{m.kind}</Badge> <Mono>{m.id}</Mono> · {m.status ?? 'registered'} · {fmtTime(m.created_at)} {m.owner ? `· ${m.owner}` : ''}
          </>
        }
      />
      <Tabs
        tabs={[
          { id: 'card', label: 'Model card' },
          { id: 'versions', label: `Versions (${versions.length})` },
          { id: 'representation', label: 'Representation & parameters' },
          { id: 'raw', label: 'Raw' },
        ]}
      >
        <TabPanel id="card">
          <div className="grid gap-3 lg:grid-cols-2">
            <Card title="Summary">
              <KV
                items={[
                  ['Intended use', String(card.intended_use ?? m.intended_use ?? '—')],
                  [
                    'Calibration data',
                    m.calibration_dataset ? (
                      <Link className="font-mono text-accent hover:underline" to={`/datasets/${m.calibration_dataset}`}>
                        {m.calibration_dataset}
                      </Link>
                    ) : (
                      '—'
                    ),
                  ],
                  [
                    'Source execution',
                    m.source_execution ? (
                      <Link className="font-mono text-accent hover:underline" to={`/jobs/${m.source_execution}`}>
                        {m.source_execution}
                      </Link>
                    ) : (
                      '—'
                    ),
                  ],
                  ['Dependencies', Object.keys(m.dependencies ?? {}).length ? Object.entries(m.dependencies).map(([k, v]) => `${k} ${v}`).join(', ') : '—'],
                  ['Artifacts', m.artifacts?.length ? m.artifacts.join(', ') : '—'],
                ]}
              />
            </Card>
            <Card title="Metrics">
              {Object.keys(m.metrics ?? {}).length === 0 ? (
                <div className="text-xs text-muted">No metrics recorded.</div>
              ) : (
                <Table>
                  <tbody>
                    {Object.entries(m.metrics).map(([k, v]) => (
                      <Tr key={k}>
                        <Td className="text-muted">{k}</Td>
                        <Td mono>{fmtNum(v, 6)}</Td>
                      </Tr>
                    ))}
                  </tbody>
                </Table>
              )}
            </Card>
            <Card title="Assumptions">
              <List items={m.assumptions} empty="None declared." />
            </Card>
            <Card title="Limitations">
              <List items={m.limitations} empty="None declared." />
            </Card>
            <Card title="Validation" className="lg:col-span-2">
              {Object.keys(m.validation ?? {}).length ? <JsonBlock value={m.validation} /> : <div className="text-xs text-muted">No validation record.</div>}
            </Card>
          </div>
        </TabPanel>
        <TabPanel id="versions">
          {versions.length <= 1 && <EmptyState title="Only one version">Registering a model with the same name creates a new version.</EmptyState>}
          {versions.length > 1 && (
            <>
              <div className="mb-2">
                <Button size="sm" onClick={() => cmp.mutate(versions.map((v) => v.id))} loading={cmp.isPending}>
                  Compare all versions
                </Button>
              </div>
              <ErrorBox error={cmp.error} />
              {cmp.data && <ComparisonTable data={cmp.data} onClose={() => cmp.reset()} />}
              <Table>
                <thead>
                  <tr>
                    <Th>Version</Th>
                    <Th>ID</Th>
                    <Th>Metrics</Th>
                    <Th>Created</Th>
                  </tr>
                </thead>
                <tbody>
                  {versions.map((v) => (
                    <Tr key={v.id} selected={v.id === m.id}>
                      <Td mono>v{v.version}</Td>
                      <Td mono>
                        <Link className="text-accent hover:underline" to={`/models/${v.id}`}>
                          {v.id}
                        </Link>
                      </Td>
                      <Td className="text-xs">
                        {Object.entries(v.metrics ?? {}).map(([k, x]) => (
                          <span key={k} className="mr-2">
                            <span className="text-muted">{k}</span> <span className="font-mono">{fmtNum(x)}</span>
                          </span>
                        ))}
                      </Td>
                      <Td className="text-xs text-muted">{fmtTime(v.created_at)}</Td>
                    </Tr>
                  ))}
                </tbody>
              </Table>
            </>
          )}
        </TabPanel>
        <TabPanel id="representation">
          <div className="grid gap-3 lg:grid-cols-2">
            <Card title="Representation">
              <JsonBlock value={m.representation} />
            </Card>
            <Card title="Parameters">
              <JsonBlock value={m.parameters} />
            </Card>
          </div>
        </TabPanel>
        <TabPanel id="raw">
          <JsonBlock value={m} maxHeight={700} />
        </TabPanel>
      </Tabs>
    </div>
  )
}
