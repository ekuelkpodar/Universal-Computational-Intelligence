import { useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { get } from '../lib/api'
import { useEngine } from '../lib/queries'
import type { Dict } from '../lib/types'
import { JsonTree } from '../components/JsonTree'
import { Markdown } from '../components/Markdown'
import { RunAlgorithm } from '../components/RunAlgorithm'
import { Badge, Button, Card, EmptyState, ErrorBox, KV, List, Loading, PageHeader, StatusBadge, TabPanel, Table, Tabs, Td, Th, Tr } from '../components/ui'

export default function EngineDetail() {
  const { id } = useParams()
  const [sp] = useSearchParams()
  const { data: e, isLoading, error } = useEngine(id)
  const [alg, setAlg] = useState<string | undefined>(sp.get('algorithm') ?? undefined)
  const [tab, setTab] = useState(sp.get('algorithm') ? 'run' : 'overview')
  const initialInputs = useMemo(() => {
    const raw = sp.get('inputs')
    if (!raw) return undefined
    try {
      return JSON.parse(raw) as Dict
    } catch {
      return undefined
    }
  }, [sp])
  const health = useQuery({
    queryKey: ['engine-health', id],
    queryFn: () => get<Dict>(`/engines/${encodeURIComponent(id!)}/health`),
    enabled: !!id && tab === 'health',
  })

  if (isLoading) return <Loading />
  if (error) return <ErrorBox error={error} title={`Engine ${id}`} />
  if (!e) return null

  const open = (a: string) => {
    setAlg(a)
    setTab('run')
  }

  return (
    <div>
      <div className="mb-1 text-xs text-muted">
        <Link to="/engines" className="hover:text-accent">
          Engines
        </Link>{' '}
        / {e.id}
      </div>
      <PageHeader
        title={
          <span className="flex items-center gap-2">
            <span className="font-mono text-sm text-muted">#{e.number}</span> {e.name} <StatusBadge status={e.status} />
            {!e.enabled && <Badge tone="danger">disabled</Badge>}
          </span>
        }
        subtitle={e.description}
        actions={
          <Button variant="primary" onClick={() => setTab('run')}>
            Run an algorithm
          </Button>
        }
      />
      <Tabs
        value={tab}
        onChange={setTab}
        tabs={[
          { id: 'overview', label: 'Overview' },
          { id: 'algorithms', label: `Algorithms (${e.algorithms.length})` },
          { id: 'run', label: 'Run' },
          { id: 'docs', label: 'Documentation' },
          { id: 'health', label: 'Health' },
        ]}
      >
        <TabPanel id="overview">
          <div className="grid gap-3 lg:grid-cols-3">
            <Card title="Metadata">
              <KV
                items={[
                  ['ID', <span key="i" className="font-mono">{e.id}</span>],
                  ['Version', e.version],
                  ['Subsystem', e.subsystem],
                  ['License', e.license],
                  ['Benchmark', e.benchmark ?? '—'],
                  ['Domains', e.domains.join(', ') || '—'],
                  ['Modalities', e.data_modalities.join(', ') || '—'],
                ]}
              />
            </Card>
            <Card title="Packages">
              <div className="space-y-2 text-xs">
                <div>
                  <div className="mb-1 text-muted">Primary</div>
                  <div className="flex flex-wrap gap-1">
                    {e.primary_packages.map((p) => (
                      <Badge key={p}>{p}</Badge>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="mb-1 text-muted">Optional</div>
                  <div className="flex flex-wrap gap-1">
                    {e.optional_packages.length ? e.optional_packages.map((p) => <Badge key={p} tone="muted">{p}</Badge>) : '—'}
                  </div>
                </div>
              </div>
            </Card>
            <Card title="Capabilities">
              <div className="flex flex-wrap gap-1">
                {e.capabilities.map((c) => (
                  <Badge key={c} tone="muted">
                    {c}
                  </Badge>
                ))}
              </div>
            </Card>
            <Card title="Assumptions">
              <List items={e.assumptions} />
            </Card>
            <Card title="Limitations">
              <List items={e.limitations} />
            </Card>
            <Card title="Planned (not implemented)">
              <List items={e.planned} empty="Nothing planned is declared." />
            </Card>
          </div>
        </TabPanel>
        <TabPanel id="algorithms">
          <Table>
            <thead>
              <tr>
                <Th>Algorithm</Th>
                <Th>Status</Th>
                <Th>Available</Th>
                <Th>Backend</Th>
                <Th>Complexity</Th>
                <Th>Description</Th>
                <Th />
              </tr>
            </thead>
            <tbody>
              {e.algorithms.map((a) => (
                <Tr key={a.id}>
                  <Td>
                    <div className="font-mono text-xs">{a.id}</div>
                    <div className="text-[11px] text-muted">{a.name}</div>
                  </Td>
                  <Td>
                    <StatusBadge status={a.status} />
                  </Td>
                  <Td>{a.available ? <Badge tone="ok">yes</Badge> : <Badge tone="danger" title={a.missing.join(', ')}>missing {a.missing.join(', ')}</Badge>}</Td>
                  <Td className="text-xs">{a.backend}</Td>
                  <Td mono>{a.complexity ?? '—'}</Td>
                  <Td className="max-w-lg text-xs text-muted">
                    {a.description}
                    {a.assumptions.length > 0 && <div className="mt-0.5 text-[11px]">Assumes: {a.assumptions.join('; ')}</div>}
                  </Td>
                  <Td>
                    <Button size="sm" variant="outline" disabled={!a.available} onClick={() => open(a.id)}>
                      Run
                    </Button>
                  </Td>
                </Tr>
              ))}
            </tbody>
          </Table>
        </TabPanel>
        <TabPanel id="run" keep>
          <RunAlgorithm engineId={e.id} algorithmId={alg} lockEngine initialInputs={initialInputs} title={`Run ${e.name}`} />
        </TabPanel>
        <TabPanel id="docs">
          {e.documentation ? (
            <Card>
              <Markdown source={e.documentation} />
            </Card>
          ) : (
            <EmptyState title="No documentation file for this engine">
              The API looks for <code className="font-mono">docs/engines/{e.id}.md</code> in the repository.
            </EmptyState>
          )}
        </TabPanel>
        <TabPanel id="health">
          <Card title="Health check (live)">
            {health.isLoading && <Loading />}
            <ErrorBox error={health.error} />
            {health.data && <JsonTree value={health.data} />}
            {!health.data && e.health && <JsonTree value={e.health} />}
          </Card>
        </TabPanel>
      </Tabs>
    </div>
  )
}
