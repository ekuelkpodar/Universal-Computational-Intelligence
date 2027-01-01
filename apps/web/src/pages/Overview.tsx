import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { get } from '../lib/api'
import { fmtBytes, fmtDuration, fmtNum, fmtPct, fmtTime } from '../lib/format'
import { useEngines } from '../lib/queries'
import type { Job, Overview as OverviewT } from '../lib/types'
import { Button, Card, EmptyState, ErrorBox, KV, Loading, Notice, PageHeader, ProgressBar, Stat, StatusBadge, Table, Td, Th, Tr } from '../components/ui'
import { useNavigate } from 'react-router-dom'
import type { ReactNode } from 'react'
import {
  ArrowRight,
  Boxes,
  Database,
  FunctionSquare,
  LayoutDashboard,
  ListChecks,
  Play,
  Sparkles,
  Upload,
  Workflow,
  Zap,
  type LucideIcon,
} from 'lucide-react'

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

  const total = o?.jobs.total ?? 0
  const succeeded = o?.jobs.succeeded ?? 0
  const failed = o?.jobs.failed ?? 0
  const subs = [...subsystems.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
  const maxSub = Math.max(1, ...subs.map(([, n]) => n))

  return (
    <div>
      <PageHeader
        icon={LayoutDashboard}
        title="Dashboard"
        subtitle="Live state of engines, jobs, data and research. Every figure on this page comes from the API and refreshes every 10 seconds."
        actions={
          <>
            <Button onClick={() => nav('/datasets')}>
              <Upload /> Upload data
            </Button>
            <Button variant="primary" onClick={() => nav('/engines')}>
              <Play /> Run an algorithm
            </Button>
          </>
        }
      />
      {ov.isLoading && <Loading />}
      <ErrorBox error={ov.error} title="Overview unavailable" />
      {o && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat icon={Boxes} label="Engines" value={o.engines} hint={`${o.enabled_engines} enabled`} to="/engines" />
            <Stat icon={Zap} label="Algorithms" value={o.algorithms} hint={`${o.available_algorithms} available on this server`} to="/engines" />
            <Stat
              icon={ListChecks}
              label="Jobs"
              value={total}
              hint={
                total
                  ? `${succeeded} succeeded · ${failed} failed · ${o.jobs.running ?? 0} running`
                  : 'none yet'
              }
              to="/jobs"
            />
            <Stat icon={Database} label="Datasets" value={o.datasets} hint="uploaded and versioned" to="/datasets" />
          </div>

          <div className="grid grid-cols-3 divide-line overflow-hidden rounded-lg border border-line bg-panel shadow-xs sm:grid-cols-6 sm:divide-x">
            {(
              [
                ['Workflows', o.workflows, `${o.workflow_runs} runs`, '/workflows'],
                ['Experiments', o.experiments, null, '/experiments'],
                ['Models', o.models, null, '/models'],
                ['Hypotheses', o.hypotheses, null, '/research'],
                ['Research projects', o.research_projects, null, '/research'],
                ['Cache hits', fmtNum(o.job_stats.cache_hits as number), `${fmtDuration(o.job_stats.total_runtime_s as number)} compute`, null],
              ] as [string, ReactNode, string | null, string | null][]
            ).map(([label, value, hint, to]) => {
              const inner = (
                <>
                  <div className="truncate text-[11px] text-muted">{label}</div>
                  <div className="text-base font-semibold tabular-nums">{value}</div>
                  {hint && <div className="truncate text-[11px] text-muted">{hint}</div>}
                </>
              )
              return to ? (
                <Link key={label} to={to} className="px-4 py-2.5 transition-colors hover:bg-panel-2">
                  {inner}
                </Link>
              ) : (
                <div key={label} className="px-4 py-2.5">
                  {inner}
                </div>
              )
            })}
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

          <div className="grid gap-5 xl:grid-cols-3">
            <div className="min-w-0 space-y-5 xl:col-span-2">
              <Card
                title="Recent jobs"
                subtitle={total ? `${fmtPct(total ? succeeded / total : 0)} of ${total} jobs succeeded` : undefined}
                actions={<CardLink to="/jobs">All jobs</CardLink>}
                bodyClassName="p-0"
              >
                {total > 0 && (
                  <div className="flex h-1 w-full overflow-hidden bg-panel-2" title={`${succeeded} succeeded · ${failed} failed`}>
                    <div className="bg-ok" style={{ width: `${(succeeded / total) * 100}%` }} />
                    <div className="bg-danger" style={{ width: `${(failed / total) * 100}%` }} />
                  </div>
                )}
                {jobs.data && jobs.data.length === 0 ? (
                  <div className="p-4">
                    <EmptyState
                      icon={ListChecks}
                      title="No jobs yet"
                      action={
                        <Button variant="primary" size="sm" onClick={() => nav('/labs/math')}>
                          Run your first calculation
                        </Button>
                      }
                    >
                      Every run is recorded here with its inputs, result, validation checks and provenance.
                    </EmptyState>
                  </div>
                ) : (
                  <Table className="rounded-none border-0">
                    <thead>
                      <tr>
                        <Th>Status</Th>
                        <Th>Engine · algorithm</Th>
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
                          <Td>
                            <div className="font-mono text-xs">
                              {j.engine_id}.<span className="font-semibold">{j.algorithm_id}</span>
                            </div>
                            <div className="font-mono text-[11px] text-muted">{j.id}</div>
                          </Td>
                          <Td>{j.result?.validation?.state ? <StatusBadge status={j.result.validation.state} /> : <span className="text-muted">—</span>}</Td>
                          <Td mono>{fmtDuration(j.runtime_s)}</Td>
                          <Td className="text-xs whitespace-nowrap text-muted">{fmtTime(j.created_at)}</Td>
                        </Tr>
                      ))}
                    </tbody>
                  </Table>
                )}
              </Card>

              <Card
                title="Engine registry"
                subtitle="Engines by subsystem"
                actions={
                  <div className="flex flex-wrap gap-1.5">
                    {[...statusCounts.entries()].map(([s, n]) => (
                      <span key={s} className="inline-flex items-center gap-1 text-xs">
                        <StatusBadge status={s} />
                        <span className="font-mono text-muted">{n}</span>
                      </span>
                    ))}
                  </div>
                }
              >
                <div className="grid gap-x-8 gap-y-1.5 sm:grid-cols-2">
                  {subs.map(([s, n]) => (
                    <Link
                      key={s}
                      to={`/engines?subsystem=${encodeURIComponent(s)}`}
                      className="group grid grid-cols-[minmax(0,1fr)_80px_1.5rem] items-center gap-3 rounded px-1 py-0.5 text-xs hover:bg-panel-2"
                    >
                      <span className="truncate group-hover:text-accent">{s.replace(/-/g, ' ')}</span>
                      <span className="h-1.5 overflow-hidden rounded-full bg-panel-2">
                        <span className="block h-full rounded-full bg-accent/70" style={{ width: `${(n / maxSub) * 100}%` }} />
                      </span>
                      <span className="text-right font-mono text-muted">{n}</span>
                    </Link>
                  ))}
                </div>
              </Card>
            </div>

            <div className="min-w-0 space-y-5">
              <Card title="Quick actions" bodyClassName="p-2">
                {(
                  [
                    [FunctionSquare, 'Work with an equation', 'Simplify, solve, integrate', '/labs/math'],
                    [Upload, 'Upload a dataset', 'CSV, JSON, Parquet, edge lists', '/datasets'],
                    [Workflow, 'Build a workflow', 'Chain engines into a pipeline', '/workflows/new'],
                    [Sparkles, 'Discover an equation', 'Fit governing laws to data', '/labs/discovery'],
                  ] as [LucideIcon, string, string, string][]
                ).map(([Icon, label, hint, to]) => (
                  <Link key={to} to={to} className="group flex items-center gap-3 rounded-md px-2 py-2 transition-colors hover:bg-panel-2">
                    <span className="grid size-8 shrink-0 place-items-center rounded-md bg-accent/10 text-accent">
                      <Icon className="size-4" aria-hidden />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[13px] font-medium">{label}</span>
                      <span className="block truncate text-xs text-muted">{hint}</span>
                    </span>
                    <ArrowRight className="size-4 shrink-0 text-muted opacity-0 transition-opacity group-hover:opacity-100" aria-hidden />
                  </Link>
                ))}
              </Card>

              <Card title="Resource utilization" actions={<CardLink to="/resources">Monitor</CardLink>}>
                {o.resources ? (
                  <div className="space-y-3.5 text-xs">
                    <Meter label={`CPU · ${o.resources.cpu_count} cores (load estimate)`} value={o.resources.cpu_utilization_est} />
                    <Meter label={`Memory · ${fmtBytes(o.resources.memory?.total_bytes)}`} value={o.resources.memory?.used_fraction} />
                    <KV
                      items={[
                        ['GPUs', o.resources.gpus?.length ? o.resources.gpus.length : 'none detected'],
                        ['Workers', String(o.job_stats.workers ?? '—')],
                        ['Isolation', String(o.job_stats.isolation ?? '—')],
                      ]}
                    />
                  </div>
                ) : (
                  <div className="text-xs text-muted">No resource snapshot.</div>
                )}
              </Card>

              <Card title="Recent findings" actions={<CardLink to="/research">Research</CardLink>}>
                {o.recent_findings.length === 0 ? (
                  <div className="text-xs leading-relaxed text-muted">
                    No hypotheses yet. Run an investigation in the{' '}
                    <Link to="/labs/discovery" className="text-accent underline underline-offset-2">
                      Discovery lab
                    </Link>{' '}
                    or start a research project.
                  </div>
                ) : (
                  <ul className="space-y-2.5 text-xs">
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
          </div>
        </div>
      )}
    </div>
  )
}

function CardLink({ to, children }: { to: string; children: ReactNode }) {
  return (
    <Link to={to} className="inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline">
      {children} <ArrowRight className="size-3" aria-hidden />
    </Link>
  )
}

function Meter({ label, value }: { label: string; value: number | null | undefined }) {
  return (
    <div>
      <div className="mb-1.5 flex justify-between gap-2">
        <span className="text-muted">{label}</span>
        <span className="font-mono font-medium">{fmtPct(value)}</span>
      </div>
      <ProgressBar value={value} />
    </div>
  )
}
