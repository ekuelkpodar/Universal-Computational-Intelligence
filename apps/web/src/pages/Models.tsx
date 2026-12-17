import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { get, post } from '../lib/api'
import { fmtNum, fmtTime } from '../lib/format'
import {
  Badge,
  Button,
  Card,
  Dialog,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  Loading,
  PageHeader,
  Select,
  Table,
  Td,
  Textarea,
  Th,
  Tr,
} from '../components/ui'

export interface ModelDoc {
  id: string
  name: string
  kind: string
  version: string
  representation: Record<string, unknown>
  parameters: Record<string, unknown>
  calibration_dataset: string | null
  metrics: Record<string, number>
  validation: Record<string, unknown>
  assumptions: string[]
  limitations: string[]
  intended_use: string
  dependencies: Record<string, string>
  artifacts: string[]
  source_execution: string | null
  owner?: string | null
  status?: string
  created_at?: string
  model_card?: Record<string, unknown>
  versions?: { id: string; version: string; created_at: string; metrics: Record<string, number> | null }[]
}

interface CompareResp {
  models: { id: string; name: string; version: string }[]
  metrics: string[]
  table: (number | null)[][]
}

export default function Models() {
  const [search, setSearch] = useState('')
  const [kind, setKind] = useState('')
  const [sel, setSel] = useState<string[]>([])
  const [open, setOpen] = useState(false)
  const nav = useNavigate()
  const all = useQuery({ queryKey: ['models', '', ''], queryFn: () => get<ModelDoc[]>('/models') })
  const q = useQuery({
    queryKey: ['models', kind, search],
    queryFn: () => get<ModelDoc[]>('/models', { kind: kind || undefined, search: search || undefined }),
  })
  const kinds = useMemo(() => [...new Set(all.data?.map((m) => m.kind) ?? [])].sort(), [all.data])
  const cmp = useMutation({ mutationFn: (ids: string[]) => post<CompareResp>('/models/compare', { ids }) })

  return (
    <div>
      <PageHeader
        title="Model Registry"
        subtitle="Versioned scientific models (equations, statistical, ML, simulation, digital twins) with metrics, validation and model cards."
        actions={
          <Button variant="primary" onClick={() => setOpen(true)}>
            Register model
          </Button>
        }
      />
      <div className="mb-3 flex flex-wrap gap-2">
        <Input className="w-64" placeholder="Search…" value={search} onChange={(e) => setSearch(e.target.value)} />
        <Select className="w-48" value={kind} onChange={(e) => setKind(e.target.value)}>
          <option value="">All kinds</option>
          {kinds.map((k) => (
            <option key={k}>{k}</option>
          ))}
        </Select>
        <Button disabled={sel.length < 2} onClick={() => cmp.mutate(sel)} loading={cmp.isPending}>
          Compare selected ({sel.length})
        </Button>
        {sel.length > 0 && (
          <Button variant="ghost" onClick={() => setSel([])}>
            Clear selection
          </Button>
        )}
      </div>
      <ErrorBox error={cmp.error} className="mb-3" />
      {cmp.data && <ComparisonTable data={cmp.data} onClose={() => cmp.reset()} />}
      {q.isLoading && <Loading />}
      <ErrorBox error={q.error} />
      {q.data && q.data.length === 0 && (
        <EmptyState
          title={search || kind ? 'No models match' : 'No models registered yet'}
          action={
            <Button variant="primary" onClick={() => setOpen(true)}>
              Register a model
            </Button>
          }
        >
          Models are registered from the API (POST /api/v1/models), by the discovery pipeline, or with the form here — e.g. a calibrated equation with its validation metrics.
        </EmptyState>
      )}
      {q.data && q.data.length > 0 && (
        <Table>
          <thead>
            <tr>
              <Th />
              <Th>Name</Th>
              <Th>Kind</Th>
              <Th>Version</Th>
              <Th>Metrics</Th>
              <Th>Source</Th>
              <Th>Owner</Th>
              <Th>Created</Th>
            </tr>
          </thead>
          <tbody>
            {q.data.map((m) => (
              <Tr key={m.id} onClick={() => nav(`/models/${m.id}`)} selected={sel.includes(m.id)}>
                <Td>
                  <input
                    type="checkbox"
                    aria-label={`select ${m.name}`}
                    checked={sel.includes(m.id)}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => setSel((s) => (e.target.checked ? [...s, m.id] : s.filter((x) => x !== m.id)))}
                    className="accent-[var(--accent)]"
                  />
                </Td>
                <Td>
                  <div className="font-medium">{m.name}</div>
                  <div className="font-mono text-[10px] text-muted">{m.id}</div>
                </Td>
                <Td>
                  <Badge>{m.kind}</Badge>
                </Td>
                <Td mono>v{m.version}</Td>
                <Td className="text-xs">
                  {Object.entries(m.metrics ?? {})
                    .slice(0, 4)
                    .map(([k, v]) => (
                      <span key={k} className="mr-2 whitespace-nowrap">
                        <span className="text-muted">{k}</span> <span className="font-mono">{fmtNum(v)}</span>
                      </span>
                    ))}
                </Td>
                <Td mono className="text-xs">
                  {m.source_execution ? (
                    <Link to={`/jobs/${m.source_execution}`} onClick={(e) => e.stopPropagation()} className="text-accent hover:underline">
                      {m.source_execution}
                    </Link>
                  ) : (
                    '—'
                  )}
                </Td>
                <Td className="text-xs">{m.owner ?? '—'}</Td>
                <Td className="text-xs text-muted">{fmtTime(m.created_at)}</Td>
              </Tr>
            ))}
          </tbody>
        </Table>
      )}
      <RegisterModel open={open} onClose={() => setOpen(false)} onDone={(id) => nav(`/models/${id}`)} />
    </div>
  )
}

export function ComparisonTable({ data, onClose }: { data: CompareResp; onClose?: () => void }) {
  // best value per metric is not assumed (lower vs higher is metric-specific); we only highlight min and max.
  return (
    <Card
      title="Model comparison"
      className="mb-3"
      actions={
        onClose && (
          <Button size="sm" variant="ghost" onClick={onClose}>
            Close
          </Button>
        )
      }
    >
      {data.metrics.length === 0 ? (
        <div className="text-xs text-muted">The selected models share no recorded metrics.</div>
      ) : (
        <Table>
          <thead>
            <tr>
              <Th>Model</Th>
              {data.metrics.map((m) => (
                <Th key={m}>{m}</Th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.models.map((m, i) => (
              <Tr key={m.id}>
                <Td>
                  <Link to={`/models/${m.id}`} className="text-accent hover:underline">
                    {m.name}
                  </Link>{' '}
                  <span className="font-mono text-xs text-muted">v{m.version}</span>
                </Td>
                {data.metrics.map((k, j) => {
                  const col = data.table.map((r) => r[j]).filter((v): v is number => typeof v === 'number')
                  const v = data.table[i][j]
                  const tag = col.length > 1 && v != null ? (v === Math.min(...col) ? 'min' : v === Math.max(...col) ? 'max' : '') : ''
                  return (
                    <Td key={k} mono>
                      {fmtNum(v)} {tag && <span className="text-[10px] text-muted">({tag})</span>}
                    </Td>
                  )
                })}
              </Tr>
            ))}
          </tbody>
        </Table>
      )}
    </Card>
  )
}

const TEMPLATE = `{
  "name": "",
  "kind": "symbolic_equation",
  "representation": { "equations": [] },
  "parameters": {},
  "metrics": {},
  "assumptions": [],
  "limitations": [],
  "intended_use": "",
  "source_execution": null
}`

function RegisterModel({ open, onClose, onDone }: { open: boolean; onClose: () => void; onDone: (id: string) => void }) {
  const qc = useQueryClient()
  const [text, setText] = useState(TEMPLATE)
  const m = useMutation({
    mutationFn: () => {
      let body: unknown
      try {
        body = JSON.parse(text)
      } catch (e) {
        throw new Error(`Invalid JSON: ${(e as Error).message}`)
      }
      return post<ModelDoc>('/models', body)
    },
    onSuccess: (d) => {
      void qc.invalidateQueries({ queryKey: ['models'] })
      onClose()
      onDone(d.id)
    },
  })
  return (
    <Dialog
      open={open}
      onClose={onClose}
      wide
      title="Register model"
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" loading={m.isPending} onClick={() => m.mutate()}>
            Register
          </Button>
        </>
      }
    >
      <Field
        label="Model document (JSON)"
        hint="The server validates the document (ScientificModel schema) and reports allowed kinds on error. Registering a name that exists creates a new version."
      >
        <Textarea mono rows={16} value={text} onChange={(e) => setText(e.target.value)} />
      </Field>
      <ErrorBox error={m.error} className="mt-2" />
    </Dialog>
  )
}
