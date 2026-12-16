import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { get } from '../lib/api'
import { fmtBytes, fmtDuration, fmtNum, fmtPct, fmtTime } from '../lib/format'
import { useEngines } from '../lib/queries'
import type { Job, Overview as OverviewT } from '../lib/types'
import { Badge, Card, EmptyState, ErrorBox, Loading, Notice, PageHeader, ProgressBar, Stat, StatusBadge, Table, Td, Th, Tr } from '../components/ui'
import { useNavigate } from 'react-router-dom'

export default function Overview() {
  const ov = useQuery({ queryKey: ['overview'], queryFn: () => get<OverviewT>('/overview'), refetchInterval: 10_000 })
  const jobs = useQuery({ queryKey: ['jobs', 'recent'], queryFn: () => get<Job[]>('/jobs', { limit: 8 }), refetchInterval: 10_000 })
  const engines = useEngines()
  const nav = useNavigate()
  const o = ov.data

  const subsystems = new Map<string, number>()
  for (const e of engines.data ?? []) subsystems.set(e.subsystem, (subsystems.get(e.subsystem) ?? 0) + 1)
  const statusCounts = new Map<string, number>()
  for (const e of engines.data ?? []) for (const a of e.algorithms) statusCounts.set(a.status, (statusCounts.get(a.status) ?? 0) + 1)

  return (
    <div>
      <PageHeader
        title="Platform overview"
        subtitle="Universal Computational Intelligence Platform — live state of engines, jobs, data and research. Every figure on this page comes from the API."
      />
      {ov.isLoading && <Loading />}
      <ErrorBox error={ov.error} title="Overview unavailable" />
      {o && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
            <Stat label="Engines" value={o.engines} hint={`${o.enabled_engines} enabled`} to="/engines" />
            <Stat label="Algorithms" value={o.algorithms} hint={`${o.available_algorithms} available here`} to="/engines" />
            <Stat label="Jobs" value={o.jobs.total ?? 0} hint={`${o.jobs.running ?? 0} running · ${o.jobs.queued ?? 0} queued`} to="/jobs" />
            <Stat label="Datasets" value={o.datasets} to="/datasets" />
            <Stat label="Workflows" value={o.workflows} hint={`${o.workflow_runs} runs`} to="/workflows" />
            <Stat label="Experiments" value={o.experiments} to="/experiments" />
            <Stat label="Models" value={o.models} to="/models" />
            <Stat label="Hypotheses" value={o.hypotheses} to="/research" />
            <Stat label="Research projects" value={o.research_projects} to="/research" />
            <Stat label="Succeeded" value={o.jobs.succeeded ?? 0} to="/jobs" />
            <Stat label="Failed" value={o.jobs.failed ?? 0} to="/jobs" />
            <Stat label="Cache hits" value={fmtNum(o.job_stats.cache_hits as number)} hint={`compute ${fmtDuration(o.job_stats.total_runtime_s as number)}`} />
          </div>

          {Object.keys(o.engine_load_errors ?? {}).length > 0 && (
            <Notice tone="warn">
              <div className="mb-1 font-semibold">Engine load errors</div>
              <ul className="space-y-0.5 font-mono">
                {Object.entries(o.engine_load_errors).map(([k, v]) => (
                  <li key={k}>
                    <span className="font-semibold">{k}</span>: {v}
                  </li>
                ))}
              </ul>
            </Notice>
          )}

          <div className="grid gap-4 xl:grid-cols-3">
            <Card title="Resource utilization" actions={<Link to="/resources" className="text-xs text-accent">monitor →</Link>}>
              {o.resources ? (
                <div className="space-y-3 text-xs">
                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>CPU (load-based estimate, {o.resources.cpu_count} cores)</span>
                      <span className="font-mono">{fmtPct(o.resources.cpu_utilization_est)}</span>
                    </div>
                    <ProgressBar value={o.resources.cpu_utilization_est} />
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>Memory ({fmtBytes(o.resources.memory?.total_bytes)})</span>
                      <span className="font-mono">{fmtPct(o.resources.memory?.used_fraction)}</span>
                    </div>
                    <ProgressBar value={o.resources.memory?.used_fraction} />
                  </div>
                  <div className="flex justify-between text-muted">
                    <span>GPUs</span>
                    <span>{o.resources.gpus?.length ? o.resources.gpus.length : 'none detected'}</span>
                  </div>
                  <div className="flex justify-between text-muted">
                    <span>Workers / isolation</span>
                    <span className="font-mono">
                      {String(o.job_stats.workers ?? '—')} / {String(o.job_stats.isolation ?? '—')}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="text-xs text-muted">No resource snapshot.</div>
              )}
            </Card>
            <Card title="Engine registry">
              <div className="space-y-2 text-xs">
                <div className="flex flex-wrap gap-1">
                  {[...statusCounts.entries()].map(([s, n]) => (
                    <span key={s} className="inline-flex items-center gap-1">
                      <StatusBadge status={s} />
                      <span className="font-mono">{n}</span>
                    </span>
                  ))}
                </div>
                <div className="text-muted">Algorithms by maturity label</div>
                <div className="mt-2 space-y-1">
                  {[...subsystems.entries()]
                    .sort((a, b) => b[1] - a[1])
                    .map(([s, n]) => (
                      <Link key={s} to={`/engines?subsystem=${encodeURIComponent(s)}`} className="flex justify-between hover:text-accent">
                        <span>{s}</span>
                        <span className="font-mono">{n}</span>
                      </Link>
                    ))}
                </div>
              </div>
            </Card>
            <Card title="Recent findings" actions={<Link to="/research" className="text-xs text-accent">research →</Link>}>
              {o.recent_findings.length === 0 ? (
                <div className="text-xs text-muted">No hypotheses yet. Run an investigation in the Discovery Lab or start a research project.</div>
              ) : (
                <ul className="space-y-2 text-xs">
                  {o.recent_findings.map((f) => (
                    <li key={f.id} className="flex items-start justify-between gap-2">
                      <span>{f.statement}</span>
                      <StatusBadge status={f.status} />
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>

          <Card title="Recent jobs" actions={<Link to="/jobs" className="text-xs text-accent">all jobs →</Link>} bodyClassName="p-0">
            {jobs.data && jobs.data.length === 0 ? (
              <div className="p-3">
                <EmptyState title="No jobs yet">Open the Engine Explorer or a laboratory and run an algorithm.</EmptyState>
              </div>
            ) : (
              <Table className="rounded-none border-0">
                <thead>
                  <tr>
                    <Th>Status</Th>
                    <Th>Engine · algorithm</Th>
                    <Th>Job</Th>
                    <Th>Validation</Th>
                    <Th>Duration</Th>
                    <Th>Created</Th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.data?.map((j) => (
                    <Tr key={j.id} onClick={() => nav(`/jobs/${j.id}`)}>
                      <Td>
                        <StatusBadge status={j.status} />
                      </Td>
                      <Td mono>
                        {j.engine_id}.{j.algorithm_id}
                      </Td>
                      <Td mono className="text-muted">
                        {j.id}
                      </Td>
                      <Td>{j.result?.validation?.state ? <StatusBadge status={j.result.validation.state} /> : <Badge tone="muted">—</Badge>}</Td>
                      <Td mono>{fmtDuration(j.runtime_s)}</Td>
                      <Td className="text-xs text-muted">{fmtTime(j.created_at)}</Td>
                    </Tr>
                  ))}
                </tbody>
              </Table>
            )}
          </Card>
        </div>
      )}
    </div>
  )
}
