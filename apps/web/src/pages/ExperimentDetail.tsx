import { useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useMutation, useQueries, useQuery, useQueryClient } from '@tanstack/react-query'
import { get } from '../lib/api'
import { fmtDuration, fmtNum, fmtTime } from '../lib/format'
import { compareOutputs, reproduceJob, type OutputDiff } from '../lib/run'
import { scalarLeaves } from '../lib/series'
import type { Job } from '../lib/types'
import { JsonBlock } from '../components/JsonTree'
import { Plot } from '../components/Plot'
import { RunAlgorithm } from '../components/RunAlgorithm'
import {
  Badge,
  Button,
  Card,
  Checkbox,
  EmptyState,
  ErrorBox,
  Field,
  KV,
  Loading,
  Mono,
  PageHeader,
  Select,
  StatusBadge,
  TabPanel,
  Table,
  Tabs,
  Td,
  Th,
  Tr,
} from '../components/ui'
import type { ExperimentDoc } from './Experiments'

interface RunRow {
  job_id: string
  engine_id: string
  algorithm_id: string
  status: string
  parameters: Record<string, unknown> | null
  seed: number | null
  created_at: string
  runtime_s: number | null
  validation: string | null
}

type Repro = { status: 'running' } | { status: 'done'; job: Job; diff: OutputDiff | null } | { status: 'error'; error: unknown }

export default function ExperimentDetail() {
  const { id = '' } = useParams()
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ['experiment', id],
    queryFn: () => get<ExperimentDoc & { runs: RunRow[] }>(`/experiments/${encodeURIComponent(id)}`),
    refetchInterval: (query) => (query.state.data?.runs.some((r) => r.status === 'running' || r.status === 'queued') ? 2000 : false),
  })
  const runs = useMemo(() => q.data?.runs ?? [], [q.data])
  const shown = runs.slice(0, 60)
  const jobs = useQueries({
    queries: shown.map((r) => ({
      queryKey: ['job', r.job_id],
      queryFn: () => get<Job>(`/jobs/${encodeURIComponent(r.job_id)}`),
      staleTime: 60_000,
    })),
  })
  const jobMap = useMemo(() => {
    const m: Record<string, Job> = {}
    jobs.forEach((j) => {
      if (j.data) m[j.data.id] = j.data
    })
    return m
  }, [jobs])

  // parameter columns: scalar request inputs/parameters that vary across runs (or all if one run)
  const paramOf = (j: Job | undefined): Record<string, number | string> => {
    if (!j?.request) return {}
    const out: Record<string, number | string> = {}
    const src = { ...(j.request.inputs ?? {}), ...(j.request.parameters ?? {}) }
    for (const [k, v] of Object.entries(src)) {
      if (typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean') out[k] = typeof v === 'boolean' ? String(v) : v
    }
    if (j.request.seed != null) out.seed = j.request.seed
    return out
  }
  const metricOf = (j: Job | undefined) => (j?.result?.outputs ? scalarLeaves(j.result.outputs) : {})
  const paramCols = useMemo(() => {
    const all: Record<string, Set<string>> = {}
    for (const r of shown) {
      for (const [k, v] of Object.entries(paramOf(jobMap[r.job_id]))) (all[k] ??= new Set()).add(String(v))
    }
    const keys = Object.keys(all)
    const varying = keys.filter((k) => all[k].size > 1)
    return (varying.length ? varying : keys).slice(0, 8)
  }, [jobMap, shown.length])
  const metricCols = useMemo(() => {
    const counts: Record<string, number> = {}
    for (const r of shown) for (const k of Object.keys(metricOf(jobMap[r.job_id]))) counts[k] = (counts[k] ?? 0) + 1
    return Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([k]) => k)
  }, [jobMap, shown.length])
  const [shownMetrics, setShownMetrics] = useState<string[] | null>(null)
  const visibleMetrics = shownMetrics ?? metricCols.slice(0, 6)

  const [repro, setRepro] = useState<Record<string, Repro>>({})
  const reproduce = useMutation({
    mutationFn: async (jobIds: string[]) => {
      for (const jid of jobIds) {
        setRepro((r) => ({ ...r, [jid]: { status: 'running' } }))
        try {
          const orig = jobMap[jid] ?? (await get<Job>(`/jobs/${encodeURIComponent(jid)}`))
          const next = await reproduceJob(orig)
          const diff = next.status === 'succeeded' && orig.result ? compareOutputs(orig.result.outputs, next.result?.outputs) : null
          setRepro((r) => ({ ...r, [jid]: { status: 'done', job: next, diff } }))
        } catch (e) {
          setRepro((r) => ({ ...r, [jid]: { status: 'error', error: e } }))
        }
      }
      void qc.invalidateQueries({ queryKey: ['experiment', id] })
    },
  })

  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  const x = q.data!
  const reproIds = new Set(Object.values(repro).flatMap((r) => (r.status === 'done' ? [r.job.id] : [])))
  const succeeded = shown.filter((r) => r.status === 'succeeded' && !reproIds.has(r.job_id))

  return (
    <div>
      <PageHeader
        title={x.name}
        subtitle={
          <>
            <Mono>{x.id}</Mono> · {x.status} · created {fmtTime(x.created_at)} {x.owner ? `by ${x.owner}` : ''}
          </>
        }
        actions={
          <Button
            variant="outline"
            disabled={!succeeded.length}
            loading={reproduce.isPending}
            onClick={() => reproduce.mutate(succeeded.map((r) => r.job_id))}
            title="Re-run every succeeded run with identical inputs and seed, cache disabled, and compare outputs"
          >
            Reproduce all runs ({succeeded.length})
          </Button>
        }
      />
      {x.description && <p className="mb-3 max-w-4xl text-[13px]">{x.description}</p>}
      <Tabs
        tabs={[
          { id: 'runs', label: `Runs (${runs.length})` },
          { id: 'compare', label: 'Compare' },
          { id: 'add', label: 'Add run' },
          { id: 'definition', label: 'Definition' },
        ]}
      >
        <TabPanel id="runs">
          {runs.length === 0 ? (
            <EmptyState title="No runs recorded yet">
              Open the “Add run” tab (or pick this experiment under Execution options in any run form) to record executions here.
            </EmptyState>
          ) : (
            <>
              {metricCols.length > 0 && (
                <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-muted">Metric columns:</span>
                  {metricCols.slice(0, 24).map((m) => (
                    <Checkbox
                      key={m}
                      label={<Mono>{m}</Mono>}
                      checked={visibleMetrics.includes(m)}
                      onChange={(v) => setShownMetrics(v ? [...visibleMetrics, m] : visibleMetrics.filter((k) => k !== m))}
                    />
                  ))}
                </div>
              )}
              <Table maxHeight={620}>
                <thead>
                  <tr>
                    <Th>Status</Th>
                    <Th>Engine · algorithm</Th>
                    <Th>Job</Th>
                    {paramCols.map((p) => (
                      <Th key={p}>{p}</Th>
                    ))}
                    {visibleMetrics.map((m) => (
                      <Th key={m} className="text-accent">
                        {m}
                      </Th>
                    ))}
                    <Th>Validation</Th>
                    <Th>Duration</Th>
                    <Th>Reproducibility</Th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => {
                    const j = jobMap[r.job_id]
                    const p = paramOf(j)
                    const mt = metricOf(j)
                    const rp = repro[r.job_id]
                    return (
                      <Tr key={r.job_id}>
                        <Td>
                          <StatusBadge status={r.status} />
                        </Td>
                        <Td mono>
                          {r.engine_id}.{r.algorithm_id}
                        </Td>
                        <Td mono>
                          <Link className="text-accent hover:underline" to={`/jobs/${r.job_id}`}>
                            {r.job_id}
                          </Link>
                          {reproIds.has(r.job_id) && <div className="text-[10px] text-muted">reproduction</div>}
                        </Td>
                        {paramCols.map((k) => (
                          <Td key={k} mono>
                            {p[k] === undefined ? '—' : fmtNum(p[k])}
                          </Td>
                        ))}
                        {visibleMetrics.map((m) => (
                          <Td key={m} mono>
                            {fmtNum(mt[m])}
                          </Td>
                        ))}
                        <Td>{r.validation ? <StatusBadge status={r.validation} /> : '—'}</Td>
                        <Td mono>{fmtDuration(r.runtime_s)}</Td>
                        <Td>
                          {!rp && r.status === 'succeeded' && !reproIds.has(r.job_id) && (
                            <Button size="sm" variant="ghost" onClick={() => reproduce.mutate([r.job_id])} disabled={reproduce.isPending}>
                              Reproduce
                            </Button>
                          )}
                          {rp?.status === 'running' && <Badge tone="info">re-running…</Badge>}
                          {rp?.status === 'error' && <ErrorBox error={rp.error} />}
                          {rp?.status === 'done' && <ReproResult r={rp} />}
                        </Td>
                      </Tr>
                    )
                  })}
                </tbody>
              </Table>
              {runs.length > shown.length && <div className="mt-1 text-xs text-muted">Parameters/metrics loaded for the first {shown.length} runs.</div>}
            </>
          )}
        </TabPanel>
        <TabPanel id="compare">
          <CompareView runs={shown} jobMap={jobMap} paramOf={paramOf} metricOf={metricOf} paramCols={paramCols} metricCols={metricCols} />
        </TabPanel>
        <TabPanel id="add" keep>
          <RunAlgorithm
            experimentId={x.id}
            title={`Run under experiment “${x.name}”`}
            onFinished={() => void qc.invalidateQueries({ queryKey: ['experiment', id] })}
          />
        </TabPanel>
        <TabPanel id="definition">
          <Card>
            <KV
              items={[
                ['Tags', x.tags.length ? x.tags.join(', ') : '—'],
                ['Updated', fmtTime(x.updated_at)],
              ]}
            />
            <div className="mt-3">
              <JsonBlock value={x.definition} />
            </div>
          </Card>
        </TabPanel>
      </Tabs>
    </div>
  )
}

function ReproResult({ r }: { r: Extract<Repro, { status: 'done' }> }) {
  if (r.job.status !== 'succeeded')
    return (
      <span className="text-xs">
        <StatusBadge status={r.job.status} />{' '}
        <Link className="text-accent hover:underline" to={`/jobs/${r.job.id}`}>
          {r.job.id}
        </Link>
      </span>
    )
  const d = r.diff
  return (
    <div className="text-xs">
      {d?.identical ? (
        <Badge tone="ok" title={`${d.compared} leaves compared; max relative difference ${d.maxRelDiff.toExponential(2)}`}>
          reproduced
        </Badge>
      ) : (
        <Badge tone="danger" title={d?.differing.slice(0, 10).join('\n')}>
          differs ({d?.differing.length ?? '?'} paths)
        </Badge>
      )}{' '}
      <Link className="font-mono text-accent hover:underline" to={`/jobs/${r.job.id}`}>
        {r.job.id}
      </Link>
      {d && !d.identical && <div className="mt-0.5 max-w-xs truncate font-mono text-[10px] text-muted">{d.differing.slice(0, 3).join(', ')}</div>}
    </div>
  )
}

function CompareView({
  runs,
  jobMap,
  paramOf,
  metricOf,
  paramCols,
  metricCols,
}: {
  runs: RunRow[]
  jobMap: Record<string, Job>
  paramOf: (j: Job | undefined) => Record<string, number | string>
  metricOf: (j: Job | undefined) => Record<string, number>
  paramCols: string[]
  metricCols: string[]
}) {
  const [xKey, setXKey] = useState('')
  const [yKey, setYKey] = useState('')
  const xk = xKey || paramCols[0] || 'run index'
  const yk = yKey || metricCols[0] || ''
  const ok = runs.filter((r) => jobMap[r.job_id]?.status === 'succeeded')
  if (!ok.length) return <EmptyState title="Nothing to compare">At least one succeeded run with numeric outputs is needed.</EmptyState>
  if (!metricCols.length) return <EmptyState title="No numeric outputs">These runs have no scalar numeric outputs to compare.</EmptyState>
  const groups: Record<string, { x: (number | string)[]; y: number[]; text: string[] }> = {}
  ok.forEach((r, i) => {
    const j = jobMap[r.job_id]
    const yv = metricOf(j)[yk]
    if (yv === undefined) return
    const xv = xk === 'run index' ? i : paramOf(j)[xk]
    if (xv === undefined) return
    const g = (groups[`${r.engine_id}.${r.algorithm_id}`] ??= { x: [], y: [], text: [] })
    g.x.push(xv)
    g.y.push(yv)
    g.text.push(r.job_id)
  })
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-3">
        <Field label="X (parameter)">
          <Select className="w-56" value={xk} onChange={(e) => setXKey(e.target.value)}>
            <option>run index</option>
            {paramCols.map((p) => (
              <option key={p}>{p}</option>
            ))}
          </Select>
        </Field>
        <Field label="Y (metric)">
          <Select className="w-72" value={yk} onChange={(e) => setYKey(e.target.value)}>
            {metricCols.map((p) => (
              <option key={p}>{p}</option>
            ))}
          </Select>
        </Field>
      </div>
      <Card title={`${yk} vs ${xk}`}>
        <Plot
          data={Object.entries(groups).map(([name, g]) => ({ type: 'scatter', mode: 'markers', name, x: g.x, y: g.y, text: g.text, marker: { size: 9 } }))}
          layout={{ xaxis: { title: { text: xk } }, yaxis: { title: { text: yk } }, showlegend: true }}
          height={380}
        />
      </Card>
    </div>
  )
}
