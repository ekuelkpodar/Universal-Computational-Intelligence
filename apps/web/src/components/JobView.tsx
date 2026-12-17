import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { API_BASE, eventsUrl, get, post } from '../lib/api'
import { fmtDuration, fmtNum, fmtTime } from '../lib/format'
import { TERMINAL, type EngineResult, type Job, type UncertaintyEstimate } from '../lib/types'
import { JsonBlock, JsonTree } from './JsonTree'
import { VizGrid } from './VizRenderer'
import { Badge, Button, Card, ErrorBox, KV, List, Loading, Mono, ProgressBar, StatusBadge, TabPanel, Table, Tabs, Td, Th, Notice } from './ui'

function num(v: number | number[] | null | undefined): string {
  if (v === null || v === undefined) return '—'
  if (Array.isArray(v)) {
    if (v.length <= 4) return `[${v.map((x) => fmtNum(x)).join(', ')}]`
    return `[${v.slice(0, 3).map((x) => fmtNum(x)).join(', ')}, … (${v.length})]`
  }
  return fmtNum(v, 5)
}

export function UncertaintyTable({ items }: { items: UncertaintyEstimate[] }) {
  if (!items.length) return <div className="text-xs text-muted">No uncertainty estimates reported by this algorithm.</div>
  return (
    <Table>
      <thead>
        <tr>
          <Th>Quantity</Th>
          <Th>Kind</Th>
          <Th>Estimate</Th>
          <Th>Lower</Th>
          <Th>Upper</Th>
          <Th>Std</Th>
          <Th>Level</Th>
          <Th>Source</Th>
          <Th>Method</Th>
          <Th>Interpretation</Th>
        </tr>
      </thead>
      <tbody>
        {items.map((u, i) => (
          <tr key={i}>
            <Td mono>{u.quantity}</Td>
            <Td>
              <Badge tone="info">{u.kind.replace(/_/g, ' ')}</Badge>
            </Td>
            <Td mono>{num(u.estimate)}</Td>
            <Td mono>{num(u.lower)}</Td>
            <Td mono>{num(u.upper)}</Td>
            <Td mono>{num(u.std)}</Td>
            <Td mono>{u.level != null ? fmtNum(u.level) : '—'}</Td>
            <Td>{u.source ?? '—'}</Td>
            <Td mono>{u.method || '—'}</Td>
            <Td className="max-w-md text-xs">{u.interpretation || '—'}</Td>
          </tr>
        ))}
      </tbody>
    </Table>
  )
}

export function ValidationTable({ validation }: { validation: EngineResult['validation'] | undefined }) {
  const checks = validation?.checks ?? []
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2 text-xs">
        Scientific validation: <StatusBadge status={validation?.state ?? 'not_validated'} />
      </div>
      {checks.length > 0 ? (
        <Table>
          <thead>
            <tr>
              <Th>Check</Th>
              <Th>Result</Th>
              <Th>Severity</Th>
              <Th>Detail</Th>
            </tr>
          </thead>
          <tbody>
            {checks.map((c, i) => {
              const { name, passed, severity, detail, ...rest } = c
              return (
                <tr key={i}>
                  <Td mono>{String(name ?? `check ${i + 1}`)}</Td>
                  <Td>{passed ? <Badge tone="ok">passed</Badge> : <Badge tone={severity === 'warning' ? 'warn' : 'danger'}>not passed</Badge>}</Td>
                  <Td className="text-xs">{String(severity ?? 'error')}</Td>
                  <Td className="text-xs">
                    {detail === null || detail === undefined ? '' : typeof detail === 'object' ? JSON.stringify(detail) : String(detail)}
                    {Object.keys(rest).length > 0 && <span className="ml-1 font-mono text-[11px] text-muted">{JSON.stringify(rest)}</span>}
                  </Td>
                </tr>
              )
            })}
          </tbody>
        </Table>
      ) : (
        <div className="text-xs text-muted">No validation checks reported.</div>
      )}
      {validation?.messages && validation.messages.length > 0 && <List items={validation.messages} />}
    </div>
  )
}

interface Live {
  status?: string
  progress?: number | null
  message?: string | null
}

/** Live job monitor: SSE progress with polling fallback, then the full EngineResult. */
export function JobView({ jobId, onFinished, compact }: { jobId: string; onFinished?: (job: Job) => void; compact?: boolean }) {
  const qc = useQueryClient()
  const [live, setLive] = useState<Live>({})
  const [sse, setSse] = useState<'connecting' | 'open' | 'failed' | 'closed'>('connecting')
  const finishedFor = useRef<string | null>(null)
  const [prov, setProv] = useState<unknown>(null)
  const [provErr, setProvErr] = useState<unknown>(null)

  const q = useQuery({
    queryKey: ['job', jobId],
    queryFn: () => get<Job>(`/jobs/${encodeURIComponent(jobId)}`),
    refetchInterval: (query) => {
      const st = query.state.data?.status
      if (st && TERMINAL.has(st)) return false
      return sse === 'open' ? 5000 : 1000
    },
  })
  const job = q.data
  const terminal = !!job && TERMINAL.has(job.status)

  useEffect(() => {
    setLive({})
    setProv(null)
    setProvErr(null)
    if (typeof EventSource === 'undefined') {
      setSse('failed')
      return
    }
    const es = new EventSource(eventsUrl(jobId))
    setSse('connecting')
    es.onopen = () => setSse('open')
    es.onmessage = (ev) => {
      try {
        const d = JSON.parse(ev.data as string) as Live
        setLive(d)
        if (d.status && TERMINAL.has(d.status)) {
          es.close()
          setSse('closed')
          void qc.invalidateQueries({ queryKey: ['job', jobId] })
        }
      } catch {
        /* ignore malformed event */
      }
    }
    es.onerror = () => {
      es.close()
      setSse((s) => (s === 'closed' ? s : 'failed'))
    }
    return () => es.close()
  }, [jobId, qc])

  useEffect(() => {
    if (job && terminal && finishedFor.current !== job.id) {
      finishedFor.current = job.id
      void qc.invalidateQueries({ queryKey: ['jobs'] })
      onFinished?.(job)
    }
  }, [job, terminal, onFinished, qc])

  const cancel = useMutation({
    mutationFn: () => post<Job>(`/jobs/${encodeURIComponent(jobId)}/cancel`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['job', jobId] }),
  })

  if (q.isLoading) return <Loading label="Loading job…" />
  if (q.error) return <ErrorBox error={q.error} title="Could not load job" />
  if (!job) return null

  const status = terminal ? job.status : (live.status ?? job.status)
  const progress = terminal ? 1 : (live.progress ?? job.progress ?? 0)
  const message = terminal ? job.message : (live.message ?? job.message)
  const r = job.result
  const vizCount = r?.visualizations?.length ?? 0

  return (
    <div className="space-y-3">
      <div className="rounded-md border border-line bg-panel p-3">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status={status} />
          <Link to={`/engines/${job.engine_id}`} className="font-mono text-xs hover:text-accent">
            {job.engine_id}.{job.algorithm_id}
          </Link>
          <Link to={`/jobs/${job.id}`} className="font-mono text-[11px] text-muted hover:text-accent">
            {job.id}
          </Link>
          {r?.cached && <Badge tone="accent">cached result</Badge>}
          <span className="ml-auto flex items-center gap-2 text-xs text-muted">
            {!terminal && <span>live: {sse === 'open' ? 'SSE stream' : sse === 'connecting' ? 'connecting…' : 'polling'}</span>}
            {terminal && <span>duration {fmtDuration(r?.duration_s ?? job.runtime_s)}</span>}
            {!terminal && (
              <Button size="sm" variant="danger" loading={cancel.isPending} onClick={() => cancel.mutate()}>
                Cancel
              </Button>
            )}
          </span>
        </div>
        {!terminal && (
          <div className="mt-2 space-y-1">
            <ProgressBar value={progress} />
            <div className="flex justify-between text-[11px] text-muted">
              <span>{message || status}</span>
              <span className="font-mono">{Math.round((progress ?? 0) * 100)}%</span>
            </div>
          </div>
        )}
        <ErrorBox error={cancel.error} className="mt-2" />
        {job.error && (
          <div className="mt-2 rounded border border-danger/40 bg-danger/8 p-2">
            <div className="text-xs font-semibold text-danger">Error</div>
            <pre className="mt-1 max-h-48 overflow-auto font-mono text-xs whitespace-pre-wrap text-danger">{job.error}</pre>
          </div>
        )}
      </div>

      {terminal && r && (
        <Tabs
          defaultValue={vizCount ? 'viz' : 'summary'}
          tabs={[
            { id: 'viz', label: `Visualizations (${vizCount})`, hidden: !vizCount },
            { id: 'summary', label: 'Validation & uncertainty' },
            { id: 'outputs', label: 'Outputs' },
            { id: 'provenance', label: 'Provenance' },
            { id: 'request', label: 'Request', hidden: compact },
          ]}
        >
          <TabPanel id="viz">
            <VizGrid specs={r.visualizations} />
          </TabPanel>
          <TabPanel id="summary">
            <div className="space-y-3">
              {r.errors?.length > 0 && (
                <Notice tone="warn">
                  <div className="mb-1 font-semibold text-danger">Errors</div>
                  <List items={r.errors} />
                </Notice>
              )}
              <ValidationTable validation={r.validation} />
              <div className="grid gap-3 lg:grid-cols-2">
                <Card title={`Warnings (${r.warnings?.length ?? 0})`}>
                  <List items={r.warnings} empty="No warnings." />
                </Card>
                <Card title={`Assumptions (${r.assumptions?.length ?? 0})`}>
                  <List items={r.assumptions} empty="No assumptions declared." />
                </Card>
              </div>
              <div>
                <div className="mb-1 text-xs font-semibold">Uncertainty</div>
                <UncertaintyTable items={r.uncertainty ?? []} />
              </div>
            </div>
          </TabPanel>
          <TabPanel id="outputs">
            <div className="rounded border border-line bg-panel p-2">
              <JsonTree value={r.outputs} />
            </div>
            {r.artifacts && r.artifacts.length > 0 && (
              <div className="mt-3">
                <div className="mb-1 text-xs font-semibold">Artifacts</div>
                <ul className="space-y-0.5 text-xs">
                  {r.artifacts.map((a, i) => (
                    <li key={i}>
                      <a className="text-accent hover:underline" href={`${API_BASE}/artifacts/${String(a.id)}`}>
                        {String(a.name)}
                      </a>{' '}
                      <Mono className="text-muted">{String(a.media_type ?? '')}</Mono>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </TabPanel>
          <TabPanel id="provenance">
            <div className="space-y-2">
              <KV
                items={[
                  ['Created', fmtTime(job.created_at)],
                  ['Started', fmtTime(job.started_at)],
                  ['Ended', fmtTime(job.ended_at)],
                  ['Owner', job.owner ?? '—'],
                  ['Input hash', <Mono key="h">{String(r.provenance?.input_hash ?? '—')}</Mono>],
                  ['Seed', String(r.provenance?.seed ?? job.request?.seed ?? '—')],
                ]}
              />
              <div className="flex gap-2">
                <a className="text-xs text-accent hover:underline" href={`${API_BASE}/jobs/${job.id}/provenance`} target="_blank" rel="noreferrer">
                  W3C PROV-JSON ↗
                </a>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    setProvErr(null)
                    get(`/jobs/${encodeURIComponent(job.id)}/provenance`).then(setProv, setProvErr)
                  }}
                >
                  Load PROV-JSON here
                </Button>
              </div>
              <ErrorBox error={provErr} />
              {prov != null && <JsonBlock value={prov} />}
              <div className="text-xs font-semibold">Provenance record</div>
              <JsonTree value={r.provenance ?? {}} defaultOpen={1} />
            </div>
          </TabPanel>
          <TabPanel id="request">
            <JsonBlock value={job.request ?? {}} />
          </TabPanel>
        </Tabs>
      )}
      {terminal && !r && !job.error && <div className="text-xs text-muted">The job finished without a result payload.</div>}
    </div>
  )
}
