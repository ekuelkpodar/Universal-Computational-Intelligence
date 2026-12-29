import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { get, post } from '../lib/api'
import { fmtNum, fmtTime } from '../lib/format'
import type { Dict } from '../lib/types'
import { JsonTree } from '../components/JsonTree'
import { Markdown } from '../components/Markdown'
import { Badge, Button, Card, ErrorBox, Field, Input, KV, List, Loading, Notice, PageHeader, ProgressBar, Select, StatusBadge, TabPanel, Table, Tabs, Td, Th } from '../components/ui'

const TERMINAL = new Set(['completed', 'failed', 'cancelled', 'budget_exhausted'])
const TRANSITIONS: Record<string, string[]> = {
  proposed: ['untested', 'under_investigation', 'contradicted', 'inconclusive'],
  untested: ['under_investigation', 'contradicted', 'inconclusive'],
  under_investigation: ['provisionally_supported', 'contradicted', 'inconclusive'],
  provisionally_supported: ['independently_replicated', 'contradicted', 'inconclusive', 'under_investigation'],
  inconclusive: ['under_investigation', 'contradicted', 'provisionally_supported'],
  contradicted: ['under_investigation'],
  independently_replicated: ['contradicted', 'under_investigation'],
}

function HypothesisDetail({ id }: { id: string }) {
  const qc = useQueryClient()
  const q = useQuery({ queryKey: ['hypothesis', id], queryFn: () => get<Dict>(`/hypotheses/${id}`) })
  const [st, setSt] = useState({ status: '', reason: '' })
  const [ev, setEv] = useState({ kind: 'supporting', description: '', metric: '', value: '', quality: 'moderate', source: 'computation', execution_id: '' })
  const setStatus = useMutation({
    mutationFn: () => post<Dict>(`/hypotheses/${id}/status`, st),
    onSuccess: (d) => qc.setQueryData(['hypothesis', id], d),
  })
  const addEv = useMutation({
    mutationFn: () => post<Dict>(`/hypotheses/${id}/evidence`, { ...ev, value: ev.value === '' ? null : Number(ev.value), metric: ev.metric || null, execution_id: ev.execution_id || null }),
    onSuccess: (d) => {
      qc.setQueryData(['hypothesis', id], d)
      setEv({ ...ev, description: '', value: '' })
    },
  })
  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  const h = q.data!
  const evidence = (h.evidence as Dict[]) ?? []
  return (
    <div>
      <div className="mb-1 text-xs text-muted">
        <Link to="/research" className="hover:text-accent">Research</Link> / hypothesis {id}
      </div>
      <PageHeader title={<span className="flex items-center gap-2">Hypothesis <StatusBadge status={String(h.status)} /></span>} subtitle={String(h.statement)} />
      <div className="grid gap-3 xl:grid-cols-2">
        <Card title="Definition">
          <KV
            items={[
              ['Research question', String(h.research_question || '—')],
              ['Mathematical form', h.mathematical_form ? <code key="m" className="font-mono text-xs">{String(h.mathematical_form)}</code> : '—'],
              ['Mechanism', String(h.mechanism ?? '—')],
              ['Origin', String(h.origin)],
              ['Domain', String(h.domain ?? '—')],
              ['Related datasets', ((h.related_datasets as string[]) ?? []).map((d) => <Link key={d} className="mr-1 font-mono text-accent" to={`/datasets/${d}`}>{d}</Link>)],
            ]}
          />
          <div className="mt-3 grid gap-3 md:grid-cols-2">
            <div>
              <div className="mb-1 text-xs font-semibold">Assumptions</div>
              <List items={h.assumptions as string[]} />
            </div>
            <div>
              <div className="mb-1 text-xs font-semibold">Falsification criteria</div>
              <List items={h.falsification_criteria as string[]} />
            </div>
          </div>
        </Card>
        <Card title="Change status" subtitle="Transitions are restricted; support requires recorded supporting evidence, replication requires ≥2 independent sources">
          <div className="flex flex-wrap items-end gap-2">
            <Field label="New status">
              <Select className="w-56" value={st.status} onChange={(e) => setSt({ ...st, status: e.target.value })}>
                <option value="">—</option>
                {(TRANSITIONS[String(h.status)] ?? []).map((s) => <option key={s}>{s}</option>)}
              </Select>
            </Field>
            <Field label="Reason" className="flex-1">
              <Input value={st.reason} onChange={(e) => setSt({ ...st, reason: e.target.value })} />
            </Field>
            <Button variant="primary" disabled={!st.status || !st.reason} loading={setStatus.isPending} onClick={() => setStatus.mutate()}>
              Apply
            </Button>
          </div>
          <ErrorBox error={setStatus.error} className="mt-2" />
          <div className="mt-3 text-xs font-semibold">Revision history</div>
          <ul className="mt-1 space-y-0.5 text-[11px]">
            {((h.revisions as Dict[]) ?? []).map((r, i) => (
              <li key={i}>
                <span className="text-muted">{fmtTime(r.at as string)}</span> {String(r.change)} {r.reason ? `— ${String(r.reason)}` : ''} {r.by ? <span className="text-muted">({String(r.by)})</span> : null}
              </li>
            ))}
          </ul>
        </Card>
      </div>
      <Card title={`Evidence (${evidence.length})`} className="mt-3">
        <Table>
          <thead><tr><Th>Kind</Th><Th>Description</Th><Th>Metric</Th><Th>Value</Th><Th>Quality</Th><Th>Source</Th><Th>Job</Th></tr></thead>
          <tbody>
            {evidence.map((e) => (
              <tr key={String(e.id)}>
                <Td><Badge tone={e.kind === 'supporting' ? 'ok' : e.kind === 'contradicting' ? 'danger' : 'warn'}>{String(e.kind)}</Badge></Td>
                <Td className="text-xs">{String(e.description)}</Td>
                <Td mono>{String(e.metric ?? '—')}</Td>
                <Td mono>{fmtNum(e.value as number | undefined)}</Td>
                <Td className="text-xs">{String(e.quality)}</Td>
                <Td className="text-xs">{String(e.source)}</Td>
                <Td>{e.execution_id ? <Link className="font-mono text-xs text-accent" to={`/jobs/${String(e.execution_id)}`}>{String(e.execution_id).slice(-8)}</Link> : '—'}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
        <div className="mt-3 grid gap-2 md:grid-cols-7">
          <Select value={ev.kind} onChange={(e) => setEv({ ...ev, kind: e.target.value })}>
            {['supporting', 'contradicting', 'inconclusive'].map((k) => <option key={k}>{k}</option>)}
          </Select>
          <Input className="md:col-span-2" placeholder="description" value={ev.description} onChange={(e) => setEv({ ...ev, description: e.target.value })} />
          <Input placeholder="metric" value={ev.metric} onChange={(e) => setEv({ ...ev, metric: e.target.value })} />
          <Input placeholder="value" className="font-mono" value={ev.value} onChange={(e) => setEv({ ...ev, value: e.target.value })} />
          <Input placeholder="job id (optional)" className="font-mono" value={ev.execution_id} onChange={(e) => setEv({ ...ev, execution_id: e.target.value })} />
          <Button variant="outline" disabled={!ev.description} loading={addEv.isPending} onClick={() => addEv.mutate()}>
            Add evidence
          </Button>
        </div>
        <ErrorBox error={addEv.error} className="mt-2" />
      </Card>
    </div>
  )
}

function ProjectDetail({ id }: { id: string }) {
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ['research', id],
    queryFn: () => get<Dict>(`/research/${id}`),
    refetchInterval: (query) => (query.state.data && TERMINAL.has(String(query.state.data.status)) ? false : 1500),
  })
  const doc = q.data
  const hids = (doc?.hypothesis_ids as string[] | undefined) ?? []
  const hyps = useQuery({
    queryKey: ['research-hyps', id, hids.join(',')],
    queryFn: () => Promise.all(hids.map((h) => get<Dict>(`/hypotheses/${h}`))),
    enabled: hids.length > 0,
  })
  const approve = useMutation({
    mutationFn: (a: Record<string, boolean>) => post(`/research/${id}/approve`, { approvals: a }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['research', id] }),
  })
  const cancel = useMutation({ mutationFn: () => post(`/research/${id}/cancel`), onSuccess: () => qc.invalidateQueries({ queryKey: ['research', id] }) })

  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  if (!doc) return null
  const budget = (doc.budget as Dict) ?? {}
  const usage = (doc.usage as Dict) ?? {}
  const plan = doc.plan as Dict | null
  const steps = (doc.steps as Dict[]) ?? []
  const findings = (doc.findings as Dict) ?? {}
  const pending = doc.pending_approval as { checkpoint: string; reason: string } | null
  const status = String(doc.status)
  const bar = (u: unknown, b: unknown) => (Number(b) > 0 ? Number(u ?? 0) / Number(b) : 0)

  return (
    <div>
      <div className="mb-1 text-xs text-muted">
        <Link to="/research" className="hover:text-accent">Research</Link> / {id}
      </div>
      <PageHeader
        title={<span className="flex items-center gap-2">Research project <StatusBadge status={status} /></span>}
        subtitle={String(doc.question)}
        actions={!TERMINAL.has(status) && <Button variant="danger" size="sm" loading={cancel.isPending} onClick={() => cancel.mutate()}>Cancel project</Button>}
      />
      {pending && (
        <Notice tone="warn" className="mb-3">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="warn">awaiting approval: {pending.checkpoint}</Badge>
            <span>{pending.reason}</span>
            <span className="ml-auto flex gap-2">
              <Button size="sm" variant="primary" loading={approve.isPending} onClick={() => approve.mutate({ [pending.checkpoint]: true })}>Approve</Button>
              <Button size="sm" variant="danger" loading={approve.isPending} onClick={() => approve.mutate({ [pending.checkpoint]: false })}>Deny</Button>
            </span>
          </div>
        </Notice>
      )}
      <ErrorBox error={approve.error} className="mb-2" />
      {Boolean(doc.error) && <ErrorBox error={String(doc.error)} title="Project failed" className="mb-2" />}
      <div className="mb-3 grid gap-3 md:grid-cols-3">
        {[
          ['Jobs', usage.jobs, budget.max_jobs],
          ['Seconds', usage.seconds, budget.max_seconds],
          ['Investigations', usage.investigations, budget.max_investigations],
        ].map(([l, u, b]) => (
          <Card key={String(l)}>
            <div className="mb-1 flex justify-between text-xs">
              <span>{String(l)}</span>
              <span className="font-mono">
                {fmtNum(u as number)} / {fmtNum(b as number)}
              </span>
            </div>
            <ProgressBar value={bar(u, b)} />
          </Card>
        ))}
      </div>
      <Tabs
        tabs={[
          { id: 'plan', label: 'Plan' },
          { id: 'log', label: `Agent log (${steps.length})` },
          { id: 'hyp', label: `Hypotheses (${hids.length})` },
          { id: 'evidence', label: 'Findings' },
          { id: 'report', label: 'Report' },
          { id: 'raw', label: 'Raw' },
        ]}
      >
        <TabPanel id="plan">
          {!plan ? (
            <div className="text-xs text-muted">The planner has not produced a plan yet.</div>
          ) : (
            <div className="space-y-3">
              {Array.isArray(plan.warnings) && plan.warnings.length > 0 && <Notice tone="warn"><List items={plan.warnings as string[]} /></Notice>}
              <Table>
                <thead><tr><Th>#</Th><Th>Role</Th><Th>Action</Th><Th>Engines</Th></tr></thead>
                <tbody>
                  {((plan.steps as Dict[]) ?? []).map((s, i) => (
                    <tr key={i}>
                      <Td mono>{i + 1}</Td>
                      <Td className="text-xs font-medium">{String(s.role)}</Td>
                      <Td className="text-xs">{String(s.do ?? s.action ?? '')}</Td>
                      <Td mono className="text-[11px]">{Array.isArray(s.engines) ? (s.engines as string[]).join(', ') : String(s.engines ?? '')}</Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
              <JsonTree value={Object.fromEntries(Object.entries(plan).filter(([k]) => k !== 'steps'))} defaultOpen={1} />
            </div>
          )}
        </TabPanel>
        <TabPanel id="log">
          <Table maxHeight={560}>
            <thead><tr><Th>Time</Th><Th>Role</Th><Th>Action</Th><Th>Job</Th><Th>Detail</Th></tr></thead>
            <tbody>
              {steps.map((s, i) => {
                const { at, role, action, job_id, status: st, ...rest } = s
                return (
                  <tr key={i}>
                    <Td className="text-[11px] whitespace-nowrap text-muted">{fmtTime(at as string)}</Td>
                    <Td className="text-xs font-medium" title={String(((doc.roles as Dict) ?? {})[String(role)] ?? '')}>{String(role)}</Td>
                    <Td mono>{String(action)}</Td>
                    <Td>{job_id ? <Link className="font-mono text-xs text-accent" to={`/jobs/${String(job_id)}`}>{String(job_id).slice(-8)}</Link> : ''} {st ? <StatusBadge status={String(st)} /> : null}</Td>
                    <Td className="max-w-md font-mono text-[11px] text-muted">{Object.keys(rest).length ? JSON.stringify(rest).slice(0, 300) : ''}</Td>
                  </tr>
                )
              })}
            </tbody>
          </Table>
        </TabPanel>
        <TabPanel id="hyp">
          {hyps.isLoading && <Loading />}
          {hids.length === 0 && <div className="text-xs text-muted">No hypotheses yet.</div>}
          {hyps.data && (
            <Table>
              <thead><tr><Th>Hypothesis</Th><Th>Status</Th><Th>Origin</Th><Th>Supporting</Th><Th>Contradicting</Th><Th>Inconclusive</Th><Th>Key metric</Th></tr></thead>
              <tbody>
                {hyps.data.map((h) => {
                  const ev = (h.evidence as Dict[]) ?? []
                  const m = ev.find((e) => e.metric)
                  return (
                    <tr key={String(h.id)}>
                      <Td className="max-w-xl text-xs"><Link className="hover:text-accent" to={`/research/${String(h.id)}`}>{String(h.statement)}</Link></Td>
                      <Td><StatusBadge status={String(h.status)} /></Td>
                      <Td className="text-xs">{String(h.origin)}</Td>
                      <Td mono>{ev.filter((e) => e.kind === 'supporting').length}</Td>
                      <Td mono>{ev.filter((e) => e.kind === 'contradicting').length}</Td>
                      <Td mono>{ev.filter((e) => e.kind === 'inconclusive').length}</Td>
                      <Td mono className="text-[11px]">{m ? `${String(m.metric)} = ${fmtNum(m.value as number)}` : '—'}</Td>
                    </tr>
                  )
                })}
              </tbody>
            </Table>
          )}
        </TabPanel>
        <TabPanel id="evidence">
          <div className="grid gap-3 xl:grid-cols-2">
            <Card title="Investigations">
              {((findings.investigations as Dict[]) ?? []).length === 0 && <div className="text-xs text-muted">None yet.</div>}
              {((findings.investigations as Dict[]) ?? []).map((inv) => (
                <div key={String(inv.id)} className="mb-2 text-xs">
                  <Link className="font-mono text-accent" to={`/labs/discovery?inv=${String(inv.id)}`}>{String(inv.id)}</Link> on <span className="font-mono">{String(inv.dataset_id)}</span> <StatusBadge status={String(inv.status)} />
                  {Array.isArray(inv.ranking) && <List className="mt-1" items={(inv.ranking as Dict[]).map((r) => `${String(r.rank)}. ${String(r.name)} — hold-out RMSE ${fmtNum(r.holdout_rmse as number)} (${String(r.status)})`)} />}
                </div>
              ))}
            </Card>
            <Card title="Skeptic review">
              {((findings.skeptic as Dict[]) ?? []).length === 0 ? <div className="text-xs text-muted">No challenges recorded.</div> : ((findings.skeptic as Dict[]) ?? []).map((c, i) => (
                <div key={i} className="mb-2 text-xs"><span className="font-mono">{String(c.hypothesis_id)}</span><List items={(c.issues as string[]) ?? []} /></div>
              ))}
            </Card>
            <Card title="Proposed next experiments">
              <List items={(((findings.experiments as Dict)?.suggestions as Dict[]) ?? []).map((s) => String(s.design ?? JSON.stringify(s)))} empty="None." />
            </Card>
            <Card title="Reproducibility">
              {((findings.reproducibility as Dict[]) ?? []).length === 0 ? <div className="text-xs text-muted">No re-executions yet.</div> : (
                <ul className="space-y-1 text-xs">
                  {((findings.reproducibility as Dict[]) ?? []).map((c, i) => (
                    <li key={i}>
                      <Link className="font-mono text-accent" to={`/jobs/${String(c.job_id)}`}>{String(c.job_id).slice(-8)}</Link> → <Link className="font-mono text-accent" to={`/jobs/${String(c.rerun_job_id)}`}>{String(c.rerun_job_id).slice(-8)}</Link>{' '}
                      {c.verdict
                        ? <Badge tone={c.verdict === 'exact' || c.verdict === 'numerically_equivalent' ? 'ok' : 'warn'}>{String(c.verdict).replace(/_/g, ' ')}</Badge>
                        : <Badge tone={c.identical_outputs ? 'ok' : 'warn'}>{c.identical_outputs ? 'identical outputs' : 'outputs differ'}</Badge>}
                      {c.claim ? <span className="ml-1 text-muted">claim <span className="font-mono">{String(c.claim).slice(-8)}</span> · chain audit {String(c.audit)}</span> : null}
                    </li>
                  ))}
                </ul>
              )}
            </Card>
            {(((findings.replay as Dict)?.investigations as Dict[]) ?? []).length > 0 && (
              <Card title="Evidence-chain replay">
                <ul className="space-y-1 text-xs">
                  {(((findings.replay as Dict).investigations as Dict[]) ?? []).map((r, i) => (
                    <li key={i}>
                      <span className="font-mono">{String(r.investigation_id).slice(-8)}</span>: {Object.entries((r.summary as Dict) ?? {}).map(([k, v]) => `${k} ${String(v)}`).join(' · ')}
                      {' · '}evidence recompute {String(((r.evidence_recompute as Dict) ?? {}).status ?? 'n/a')}
                      <List items={((r.uncovered as Dict[]) ?? []).map((u) => `not covered: ${String(u.candidate)} (${String(u.cause)})`)} />
                    </li>
                  ))}
                </ul>
              </Card>
            )}
            <Card title="Safety notes"><List items={(findings.safety as string[]) ?? []} empty="None." /></Card>
            <Card title="Domain & literature"><JsonTree value={{ domain: findings.domain ?? null, literature: findings.literature ?? null }} /></Card>
          </div>
        </TabPanel>
        <TabPanel id="report">
          {doc.report_markdown ? <Card><Markdown source={String(doc.report_markdown)} /></Card> : <div className="text-xs text-muted">The report writer assembles the report at the end of the project.</div>}
        </TabPanel>
        <TabPanel id="raw">
          <JsonTree value={doc} defaultOpen={1} />
        </TabPanel>
      </Tabs>
    </div>
  )
}

export default function ResearchDetail() {
  const { id } = useParams()
  if (!id) return null
  return id.startsWith('hyp_') ? <HypothesisDetail id={id} /> : <ProjectDetail id={id} />
}

