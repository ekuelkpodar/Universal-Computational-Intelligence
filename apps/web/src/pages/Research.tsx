import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { get, post } from '../lib/api'
import { fmtTime } from '../lib/format'
import { useDatasets, useEngines } from '../lib/queries'
import type { Dict } from '../lib/types'
import { Badge, Button, Card, Checkbox, EmptyState, ErrorBox, Field, Input, Loading, Notice, PageHeader, Select, StatusBadge, TabPanel, Table, Tabs, Td, Textarea, Th, Tr } from '../components/ui'

interface ResearchSummary {
  id: string
  question: string
  status: string
  created_at: string
  budget?: Dict
}

const lines = (s: string) => s.split('\n').map((x) => x.trim()).filter(Boolean)

function Hypotheses() {
  const [status, setStatus] = useState('')
  const [search, setSearch] = useState('')
  const q = useQuery({ queryKey: ['hypotheses', status, search], queryFn: () => get<Dict[]>('/hypotheses', { status, search }) })
  const nav = useNavigate()
  return (
    <div className="space-y-2">
      <div className="flex gap-2">
        <Input className="w-72" placeholder="search statements…" value={search} onChange={(e) => setSearch(e.target.value)} />
        <Select className="w-56" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">all statuses</option>
          {['proposed', 'untested', 'under_investigation', 'provisionally_supported', 'contradicted', 'inconclusive', 'independently_replicated'].map((s) => <option key={s}>{s}</option>)}
        </Select>
      </div>
      {q.isLoading && <Loading />}
      <ErrorBox error={q.error} />
      {q.data && q.data.length === 0 && <EmptyState title="No hypotheses">They are created by investigations, research projects, or manually via the API.</EmptyState>}
      {q.data && q.data.length > 0 && (
        <Table>
          <thead>
            <tr><Th>Statement</Th><Th>Status</Th><Th>Origin</Th><Th>Evidence (+ / − / ?)</Th><Th>Created</Th></tr>
          </thead>
          <tbody>
            {q.data.map((h) => {
              const ev = (h.evidence as Dict[]) ?? []
              return (
                <Tr key={String(h.id)} onClick={() => nav(`/research/${String(h.id)}`)}>
                  <Td className="max-w-2xl text-xs">{String(h.statement)}</Td>
                  <Td><StatusBadge status={String(h.status)} /></Td>
                  <Td className="text-xs">{String(h.origin)}</Td>
                  <Td mono>{ev.filter((e) => e.kind === 'supporting').length} / {ev.filter((e) => e.kind === 'contradicting').length} / {ev.filter((e) => e.kind === 'inconclusive').length}</Td>
                  <Td className="text-xs text-muted">{fmtTime(h.created_at as string)}</Td>
                </Tr>
              )
            })}
          </tbody>
        </Table>
      )}
    </div>
  )
}

export default function Research() {
  const nav = useNavigate()
  const qc = useQueryClient()
  const engines = useEngines()
  const datasets = useDatasets()
  const list = useQuery({ queryKey: ['research'], queryFn: () => get<ResearchSummary[]>('/research'), refetchInterval: 5000 })
  const [f, setF] = useState({
    question: '',
    datasets: [] as string[],
    domain: '',
    objective: 'auto',
    time: '',
    targets: '',
    constraints: '',
    literature: '',
    maxJobs: '200',
    maxSeconds: '1800',
    maxInv: '5',
    checkpoints: ['plan'] as string[],
    useLlm: false,
    reproduce: '2',
    seed: '0',
  })
  const [permitted, setPermitted] = useState<string[] | null>(null)
  const create = useMutation({
    mutationFn: () =>
      post<{ id: string }>('/research', {
        question: f.question,
        dataset_ids: f.datasets,
        domain: f.domain || null,
        objective: f.objective,
        time_column: f.time || null,
        target_columns: f.targets ? f.targets.split(',').map((s) => s.trim()).filter(Boolean) : null,
        known_constraints: lines(f.constraints),
        literature: lines(f.literature),
        budget: { max_jobs: Number(f.maxJobs), max_seconds: Number(f.maxSeconds), max_investigations: Number(f.maxInv) },
        approval_checkpoints: f.checkpoints,
        use_llm: f.useLlm,
        reproduce_top_k: Number(f.reproduce),
        seed: Number(f.seed) || 0,
        allowed_engines: permitted,
      }),
    onSuccess: (r) => {
      void qc.invalidateQueries({ queryKey: ['research'] })
      nav(`/research/${r.id}`)
    },
  })
  const allEngines = engines.data?.map((e) => e.id) ?? []
  const perm = permitted ?? allEngines
  const toggleCk = (c: string, b: boolean) => setF({ ...f, checkpoints: b ? [...f.checkpoints, c] : f.checkpoints.filter((x) => x !== c) })

  return (
    <div>
      <PageHeader
        title="Research Workspace"
        subtitle="Bounded, auditable research projects: a deterministic state machine of named roles (planner, statistician, mechanism modeller, skeptic, reproducibility auditor…) calling engines under explicit budgets and human approval checkpoints."
      />
      <Tabs tabs={[{ id: 'projects', label: 'Projects' }, { id: 'new', label: 'New project' }, { id: 'hyp', label: 'Hypothesis registry' }]}>
        <TabPanel id="projects">
          {list.isLoading && <Loading />}
          <ErrorBox error={list.error} />
          {list.data && list.data.length === 0 && <EmptyState title="No research projects">Open “New project”, state a question, select datasets and set budgets.</EmptyState>}
          {list.data && list.data.length > 0 && (
            <Table>
              <thead><tr><Th>Question</Th><Th>Status</Th><Th>Budget</Th><Th>Created</Th></tr></thead>
              <tbody>
                {list.data.map((r) => (
                  <Tr key={r.id} onClick={() => nav(`/research/${r.id}`)}>
                    <Td>
                      <div className="text-[13px]">{r.question}</div>
                      <div className="font-mono text-[11px] text-muted">{r.id}</div>
                    </Td>
                    <Td><StatusBadge status={r.status} /></Td>
                    <Td mono className="text-[11px]">{r.budget ? `${String(r.budget.max_jobs)} jobs · ${String(r.budget.max_seconds)} s` : '—'}</Td>
                    <Td className="text-xs text-muted">{fmtTime(r.created_at)}</Td>
                  </Tr>
                ))}
              </tbody>
            </Table>
          )}
        </TabPanel>
        <TabPanel id="new" keep>
          <div className="grid gap-3 xl:grid-cols-2">
            <Card title="Question & data">
              <div className="space-y-2">
                <Field label="Research question">
                  <Textarea rows={3} value={f.question} onChange={(e) => setF({ ...f, question: e.target.value })} placeholder="e.g. Which mechanism best explains the observed oscillations, and how robust is it?" />
                </Field>
                <Field label="Datasets" hint="each dataset gets a discovery investigation (bounded by max investigations)">
                  <div className="max-h-40 space-y-0.5 overflow-y-auto rounded border border-line p-1.5">
                    {(datasets.data ?? []).length === 0 && <div className="text-xs text-muted">No datasets registered — the project can only plan and propose.</div>}
                    {datasets.data?.map((d) => (
                      <Checkbox key={d.id} label={<span className="text-xs">{d.name} <span className="font-mono text-muted">{d.id}</span></span>} checked={f.datasets.includes(d.id)} onChange={(b) => setF({ ...f, datasets: b ? [...f.datasets, d.id] : f.datasets.filter((x) => x !== d.id) })} />
                    ))}
                  </div>
                </Field>
                <div className="grid grid-cols-3 gap-2">
                  <Field label="Objective">
                    <Select value={f.objective} onChange={(e) => setF({ ...f, objective: e.target.value })}>
                      {['auto', 'dynamics', 'relationship', 'structure'].map((o) => <option key={o}>{o}</option>)}
                    </Select>
                  </Field>
                  <Field label="Time column"><Input value={f.time} onChange={(e) => setF({ ...f, time: e.target.value })} /></Field>
                  <Field label="Target columns"><Input value={f.targets} placeholder="a, b" onChange={(e) => setF({ ...f, targets: e.target.value })} /></Field>
                </div>
                <Field label="Domain plugin (optional)"><Input value={f.domain} onChange={(e) => setF({ ...f, domain: e.target.value })} /></Field>
                <Field label="Known constraints (one per line)"><Textarea rows={2} value={f.constraints} onChange={(e) => setF({ ...f, constraints: e.target.value })} /></Field>
                <Field label="Literature (user-supplied references; recorded, never fetched)"><Textarea rows={2} value={f.literature} onChange={(e) => setF({ ...f, literature: e.target.value })} /></Field>
              </div>
            </Card>
            <div className="space-y-3">
              <Card title="Budgets & controls">
                <div className="grid grid-cols-3 gap-2">
                  <Field label="Max jobs"><Input className="font-mono" value={f.maxJobs} onChange={(e) => setF({ ...f, maxJobs: e.target.value })} /></Field>
                  <Field label="Max seconds"><Input className="font-mono" value={f.maxSeconds} onChange={(e) => setF({ ...f, maxSeconds: e.target.value })} /></Field>
                  <Field label="Max investigations"><Input className="font-mono" value={f.maxInv} onChange={(e) => setF({ ...f, maxInv: e.target.value })} /></Field>
                  <Field label="Reproduce top-k"><Input className="font-mono" value={f.reproduce} onChange={(e) => setF({ ...f, reproduce: e.target.value })} /></Field>
                  <Field label="Seed"><Input className="font-mono" value={f.seed} onChange={(e) => setF({ ...f, seed: e.target.value })} /></Field>
                </div>
                <div className="mt-3 space-y-1">
                  <div className="text-xs font-medium">Approval checkpoints (pause for a human)</div>
                  <Checkbox label="plan — review the plan before computation" checked={f.checkpoints.includes('plan')} onChange={(b) => toggleCk('plan', b)} />
                  <Checkbox label="final — review findings before the report is finalised" checked={f.checkpoints.includes('final')} onChange={(b) => toggleCk('final', b)} />
                  <Checkbox label="external_llm — always enforced when an LLM is used" checked disabled onChange={() => undefined} />
                  <Checkbox label="allow the configured LLM provider to draft narrative / propose hypotheses" checked={f.useLlm} onChange={(b) => setF({ ...f, useLlm: b })} />
                </div>
              </Card>
              <Card title="Permitted engines" subtitle="Engines the orchestrator may call">
                <Notice tone="info" className="mb-2">
                  Sent as <code className="font-mono">allowed_engines</code> and enforced server-side: calls to unchecked engines are skipped and logged as <code className="font-mono">not_allowed</code>, which can leave stages without results. Leave everything checked to allow all engines.
                </Notice>
                {permitted && (
                  <button type="button" className="mb-1 text-xs underline" onClick={() => setPermitted(null)}>
                    reset to all engines
                  </button>
                )}
                <div className="grid max-h-48 grid-cols-2 gap-x-2 overflow-y-auto">
                  {allEngines.map((e) => (
                    <Checkbox key={e} label={<span className="font-mono text-[11px]">{e}</span>} checked={perm.includes(e)} onChange={(b) => setPermitted(b ? [...perm, e] : perm.filter((x) => x !== e))} />
                  ))}
                </div>
              </Card>
              <Button variant="primary" className="w-full" disabled={f.question.trim().length < 3} loading={create.isPending} onClick={() => create.mutate()}>
                Start research project
              </Button>
              <ErrorBox error={create.error} />
              {f.datasets.length === 0 && <Badge tone="warn">no datasets selected: nothing will be tested</Badge>}
            </div>
          </div>
        </TabPanel>
        <TabPanel id="hyp">
          <Hypotheses />
        </TabPanel>
      </Tabs>
    </div>
  )
}
