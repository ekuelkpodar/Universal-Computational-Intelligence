import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { get } from '../lib/api'
import { fmtTime } from '../lib/format'
import { builtinStudies, setPendingWorkflow, templates, type WorkflowDef } from '../lib/workflow'
import { Badge, Button, Card, Dialog, EmptyState, ErrorBox, Loading, PageHeader, Table, Td, Textarea, Th, Tr } from '../components/ui'

interface WfSummary {
  id: string
  name: string
  version: number
  owner?: string
  created_at?: string
  updated_at?: string
  n_nodes: number
  description?: string
}

export default function Workflows() {
  const nav = useNavigate()
  const q = useQuery({ queryKey: ['workflows'], queryFn: () => get<WfSummary[]>('/workflows') })
  const [tpls, setTpls] = useState(templates.list())
  const [importOpen, setImportOpen] = useState(false)
  const [text, setText] = useState('')
  const [err, setErr] = useState<string | null>(null)

  const openDef = (def: WorkflowDef) => {
    setPendingWorkflow(def)
    nav('/workflows/new')
  }

  return (
    <div>
      <PageHeader
        title="Workflow Builder"
        subtitle="Compose engines into versioned DAGs with parameter sweeps, conditions, approval gates and sub-workflows. Every run is checkpointed and can be resumed or replayed."
        actions={
          <>
            <Button variant="outline" onClick={() => setImportOpen(true)}>
              Import JSON
            </Button>
            <Button variant="primary" onClick={() => nav('/workflows/new')}>
              New workflow
            </Button>
          </>
        }
      />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div>
          {q.isLoading && <Loading />}
          <ErrorBox error={q.error} />
          {q.data && q.data.length === 0 && (
            <EmptyState title="No saved workflows" action={<Button variant="primary" onClick={() => nav('/workflows/new')}>Create a workflow</Button>}>
              Drag engine algorithms onto the canvas, connect them, configure inputs and save. Domain plugins can also contribute workflows.
            </EmptyState>
          )}
          {q.data && q.data.length > 0 && (
            <Table>
              <thead>
                <tr>
                  <Th>Name</Th>
                  <Th>Version</Th>
                  <Th>Nodes</Th>
                  <Th>Owner</Th>
                  <Th>Updated</Th>
                </tr>
              </thead>
              <tbody>
                {q.data.map((w) => (
                  <Tr key={w.id} onClick={() => nav(`/workflows/${w.id}`)}>
                    <Td>
                      <div className="font-medium">{w.name}</div>
                      <div className="font-mono text-[11px] text-muted">{w.id}</div>
                      {w.description && <div className="text-[11px] text-muted">{w.description}</div>}
                    </Td>
                    <Td>
                      <Badge>v{w.version}</Badge>
                    </Td>
                    <Td mono>{w.n_nodes}</Td>
                    <Td className="text-xs">{w.owner ?? '—'}</Td>
                    <Td className="text-xs text-muted">{fmtTime(w.updated_at ?? w.created_at)}</Td>
                  </Tr>
                ))}
              </tbody>
            </Table>
          )}
        </div>
        <Card title="Local templates" subtitle="Saved in this browser (localStorage)">
          {tpls.length === 0 ? (
            <div className="text-xs text-muted">Use “Save as template” in the builder to keep reusable starting points.</div>
          ) : (
            <ul className="space-y-1.5">
              {tpls.map((t) => (
                <li key={t.name} className="flex items-center justify-between gap-2 text-xs">
                  <button type="button" className="cursor-pointer truncate text-left hover:text-accent" onClick={() => openDef({ ...t.definition, id: undefined, version: 1 })}>
                    <div className="font-medium">{t.name}</div>
                    <div className="text-[11px] text-muted">
                      {t.definition.nodes.length} nodes · {fmtTime(t.saved_at)}
                    </div>
                  </button>
                  <Button size="sm" variant="ghost" onClick={() => { templates.remove(t.name); setTpls(templates.list()) }}>
                    remove
                  </Button>
                </li>
              ))}
            </ul>
          )}
          <div className="mt-3 border-t border-border pt-2">
            <div className="mb-1 text-[11px] font-medium text-muted">Built-in studies</div>
            {builtinStudies.map((d) => (
              <button key={d.name} type="button" className="block cursor-pointer text-left text-xs hover:text-accent" onClick={() => openDef({ ...d, version: 1 })}>
                {d.name}
              </button>
            ))}
          </div>
          <div className="mt-3 text-[11px] text-muted">
            Domain workflows can be imported from the <Link to="/domains" className="text-accent underline underline-offset-2">Domain Marketplace</Link>.
          </div>
        </Card>
      </div>
      <Dialog
        open={importOpen}
        onClose={() => setImportOpen(false)}
        title="Import workflow definition"
        wide
        footer={
          <>
            <Button variant="ghost" onClick={() => setImportOpen(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              onClick={() => {
                try {
                  const d = JSON.parse(text) as WorkflowDef
                  if (!Array.isArray(d.nodes)) throw new Error('definition needs a "nodes" array')
                  setErr(null)
                  openDef(d)
                } catch (e) {
                  setErr((e as Error).message)
                }
              }}
            >
              Open in builder
            </Button>
          </>
        }
      >
        <Textarea mono rows={16} value={text} onChange={(e) => setText(e.target.value)} placeholder='{"name": "...", "nodes": [{"id": "a", "engine_id": "numerical", "algorithm_id": "quad", "inputs": {...}}]}' />
        <ErrorBox error={err} className="mt-2" />
      </Dialog>
    </div>
  )
}
