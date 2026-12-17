import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { get } from '../lib/api'
import { fmtBytes, fmtDuration, fmtNum, fmtPct } from '../lib/format'
import type { Dict, ResourceSnapshot } from '../lib/types'
import { Plot } from '../components/Plot'
import { Card, Checkbox, EmptyState, ErrorBox, KV, Loading, PageHeader, ProgressBar, Stat, StatusBadge, Table, Td, Th, Tr } from '../components/ui'

interface ResourcesResp {
  system: ResourceSnapshot
  jobs: Record<string, number | string>
  recent_durations_s: number[]
  by_engine: Record<string, { total: number; failed: number }>
  queue: { id: string; engine_id: string; algorithm_id: string; status: string; priority: number | null }[]
}

export default function Resources() {
  const [auto, setAuto] = useState(true)
  const q = useQuery({ queryKey: ['resources'], queryFn: () => get<ResourcesResp>('/resources'), refetchInterval: auto ? 3000 : false })
  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  const r = q.data!
  const s = r.system
  const mem = s.memory ?? {}
  const st = s.storage ?? {}
  const j = r.jobs
  const engines = Object.entries(r.by_engine).sort((a, b) => b[1].total - a[1].total)
  const diskUsed = st.disk_total_bytes != null && st.disk_free_bytes != null ? 1 - st.disk_free_bytes / st.disk_total_bytes : null
  return (
    <div>
      <PageHeader
        title="Resource Monitor"
        subtitle="Host utilization, worker pool, queue and recent job statistics, as reported by the API."
        actions={<Checkbox label="Auto-refresh (3 s)" checked={auto} onChange={setAuto} />}
      />
      <div className="mb-3 grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-6">
        <Stat label="CPU (est.)" value={fmtPct(s.cpu_utilization_est)} hint={`${s.cpu_count ?? '—'} cores · load ${fmtNum(s.load_avg?.['1m'], 3)}`} />
        <Stat label="Memory used" value={fmtPct(mem.used_fraction)} hint={`${fmtBytes(mem.available_bytes)} free of ${fmtBytes(mem.total_bytes)}`} />
        <Stat label="Workers" value={String(j.workers ?? '—')} hint={`isolation: ${j.isolation ?? '—'}`} />
        <Stat label="Running / queued" value={`${j.running ?? 0} / ${j.queued ?? 0}`} hint="current" to="/jobs" />
        <Stat label="Jobs submitted" value={String(j.submitted ?? 0)} hint={`${j.succeeded ?? 0} ok · ${j.failed ?? 0} failed · ${j.cache_hits ?? 0} cache hits`} />
        <Stat label="UCIP storage" value={fmtBytes(st.used_by_ucip_bytes)} hint={`${fmtBytes(st.disk_free_bytes)} disk free`} />
      </div>
      <div className="grid gap-3 xl:grid-cols-2">
        <Card title="Host">
          <div className="space-y-3">
            <div>
              <div className="mb-1 flex justify-between text-xs">
                <span className="text-muted">CPU utilization (load / cores)</span>
                <span className="font-mono">{fmtPct(s.cpu_utilization_est)}</span>
              </div>
              <ProgressBar value={s.cpu_utilization_est} />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-xs">
                <span className="text-muted">Memory</span>
                <span className="font-mono">{fmtPct(mem.used_fraction)}</span>
              </div>
              <ProgressBar value={mem.used_fraction} />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-xs">
                <span className="text-muted">Disk ({st.ucip_home ?? 'UCIP_HOME'})</span>
                <span className="font-mono">{fmtPct(diskUsed)}</span>
              </div>
              <ProgressBar value={diskUsed} />
            </div>
            <KV
              items={[
                ['Load average', s.load_avg ? Object.entries(s.load_avg).map(([k, v]) => `${k}: ${fmtNum(v, 3)}`).join(' · ') : '—'],
                ['API process', s.process ? <ProcessInfo p={s.process} /> : '—'],
                ['GPUs', s.gpus && s.gpus.length ? <GpuList gpus={s.gpus} /> : 'none detected'],
              ]}
            />
          </div>
        </Card>
        <Card title="Job statistics (since API start)">
          <KV
            items={[
              ['Total runtime', fmtDuration(Number(j.total_runtime_s))],
              ['Succeeded', String(j.succeeded ?? 0)],
              ['Failed', String(j.failed ?? 0)],
              ['Timed out', String(j.timed_out ?? 0)],
              ['Cancelled', String(j.cancelled ?? 0)],
              ['Cache hits', String(j.cache_hits ?? 0)],
            ]}
          />
        </Card>
        <Card title={`Recent job durations (${r.recent_durations_s.length})`}>
          {r.recent_durations_s.length === 0 ? (
            <EmptyState title="No completed jobs yet">Run an algorithm to see the duration distribution.</EmptyState>
          ) : (
            <Plot
              data={[{ type: 'histogram', x: r.recent_durations_s.map((d) => d * 1000), nbinsx: 30, name: 'duration' }]}
              layout={{ xaxis: { title: { text: 'duration (ms)' }, type: 'linear' }, yaxis: { title: { text: 'jobs' } }, bargap: 0.05 }}
              height={280}
            />
          )}
        </Card>
        <Card title="Jobs and failure rate by engine (last 500 jobs)">
          {engines.length === 0 ? (
            <EmptyState title="No jobs yet" />
          ) : (
            <Plot
              data={[
                { type: 'bar', name: 'succeeded/other', x: engines.map(([e]) => e), y: engines.map(([, v]) => v.total - v.failed) },
                { type: 'bar', name: 'failed / timed out', x: engines.map(([e]) => e), y: engines.map(([, v]) => v.failed), marker: { color: '#c9485b' } },
              ]}
              layout={{ barmode: 'stack', yaxis: { title: { text: 'jobs' } }, showlegend: true, legend: { orientation: 'h', y: 1.15 } }}
              height={280}
            />
          )}
          {engines.length > 0 && (
            <Table className="mt-2" maxHeight={220}>
              <thead>
                <tr>
                  <Th>Engine</Th>
                  <Th>Jobs</Th>
                  <Th>Failed</Th>
                  <Th>Failure rate</Th>
                </tr>
              </thead>
              <tbody>
                {engines.map(([e, v]) => (
                  <Tr key={e}>
                    <Td mono>
                      <Link to={`/engines/${e}`} className="text-accent hover:underline">
                        {e}
                      </Link>
                    </Td>
                    <Td mono>{v.total}</Td>
                    <Td mono>{v.failed}</Td>
                    <Td mono className={v.failed ? 'text-danger' : ''}>
                      {fmtPct(v.total ? v.failed / v.total : null)}
                    </Td>
                  </Tr>
                ))}
              </tbody>
            </Table>
          )}
        </Card>
        <Card title={`Queue (${r.queue.length})`} className="xl:col-span-2">
          {r.queue.length === 0 ? (
            <div className="text-xs text-muted">No queued or running jobs.</div>
          ) : (
            <Table>
              <thead>
                <tr>
                  <Th>Status</Th>
                  <Th>Job</Th>
                  <Th>Engine · algorithm</Th>
                  <Th>Priority</Th>
                </tr>
              </thead>
              <tbody>
                {r.queue.map((x) => (
                  <Tr key={x.id}>
                    <Td>
                      <StatusBadge status={x.status} />
                    </Td>
                    <Td mono>
                      <Link to={`/jobs/${x.id}`} className="text-accent hover:underline">
                        {x.id}
                      </Link>
                    </Td>
                    <Td mono>
                      {x.engine_id}.{x.algorithm_id}
                    </Td>
                    <Td mono>{x.priority ?? '—'}</Td>
                  </Tr>
                ))}
              </tbody>
            </Table>
          )}
        </Card>
      </div>
    </div>
  )
}

function ProcessInfo({ p }: { p: Dict }) {
  return (
    <span className="font-mono text-xs">
      {p.max_rss_kb != null && `max RSS ${fmtBytes(Number(p.max_rss_kb) * 1024)}`}
      {p.user_cpu_s != null && ` · user CPU ${fmtDuration(Number(p.user_cpu_s))}`}
      {p.system_cpu_s != null && ` · sys CPU ${fmtDuration(Number(p.system_cpu_s))}`}
    </span>
  )
}

function GpuList({ gpus }: { gpus: Dict[] }) {
  return (
    <div className="space-y-0.5 font-mono text-xs">
      {gpus.map((g, i) => (
        <div key={i}>
          {Object.entries(g)
            .map(([k, v]) => `${k}=${typeof v === 'number' ? fmtNum(v) : String(v)}`)
            .join(' · ')}
        </div>
      ))}
    </div>
  )
}
