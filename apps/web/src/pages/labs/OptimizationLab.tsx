import { useCallback, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { isRecord } from '../../lib/format'
import type { LauncherTarget } from '../../lib/queries'
import type { Dict, Job } from '../../lib/types'
import { LabLauncher } from '../../components/LabLauncher'
import { Plot } from '../../components/Plot'
import { Card, PageHeader, Select } from '../../components/ui'

const TARGETS: LauncherTarget[] = [{ engine: 'optimization' }, { engine: 'decision' }, { engine: 'control_systems', algorithms: ['lqr', 'mpc', 'pid_tuning'] }, { engine: 'game_theory' }, { engine: 'inverse_problems' }]

interface Front {
  points: number[][]
  names: string[]
  job: Job
  key: string
  set?: unknown[]
}

/** Look for a Pareto front (array of objective vectors) anywhere in the outputs. */
function findFront(outputs: Dict | undefined): { points: number[][]; names: string[]; set?: unknown[] } | null {
  if (!outputs) return null
  for (const [k, v] of Object.entries(outputs)) {
    if (!/pareto|front/i.test(k) || !Array.isArray(v) || !v.length) continue
    if (v.every((p) => Array.isArray(p) && p.every((x) => typeof x === 'number'))) {
      const dim = (v[0] as number[]).length
      return { points: v as number[][], names: Array.from({ length: dim }, (_, i) => `f${i + 1}`), set: Array.isArray(outputs.pareto_set) ? (outputs.pareto_set as unknown[]) : undefined }
    }
    if (v.every(isRecord)) {
      const names = Object.keys(v[0] as Dict).filter((n) => typeof (v[0] as Dict)[n] === 'number')
      if (names.length >= 2) return { points: (v as Dict[]).map((p) => names.map((n) => Number(p[n]))), names }
    }
  }
  return null
}

export default function OptimizationLab() {
  const [fronts, setFronts] = useState<Front[]>([])
  const [axes, setAxes] = useState<[number, number]>([0, 1])
  const onFinished = useCallback((job: Job, key: string) => {
    const f = findFront(job.result?.outputs)
    if (f) setFronts((fs) => [...fs.filter((x) => x.job.id !== job.id), { ...f, job, key }].slice(-6))
  }, [])
  const dims = fronts.length ? Math.max(...fronts.map((f) => f.names.length)) : 0
  const data = useMemo(
    () =>
      fronts.map((f) => {
        const pts = [...f.points].sort((a, b) => (a[axes[0]] ?? 0) - (b[axes[0]] ?? 0))
        return {
          type: 'scatter',
          mode: 'markers+lines',
          line: { width: 1, shape: 'hv' },
          name: `${f.key} · ${f.job.id.slice(-6)}`,
          x: pts.map((p) => p[axes[0]]),
          y: pts.map((p) => p[axes[1]]),
          text: f.set ? f.points.map((_, i) => JSON.stringify(f.set?.[i] ?? '')) : undefined,
        }
      }),
    [fronts, axes],
  )
  const layout = useMemo(() => ({ title: { text: 'Pareto front(s) — all objectives minimized' }, xaxis: { title: { text: fronts[0]?.names[axes[0]] ?? 'f1' } }, yaxis: { title: { text: fronts[0]?.names[axes[1]] ?? 'f2' } } }), [fronts, axes])
  return (
    <div>
      <PageHeader title="Optimization & Decision Laboratory" subtitle="Mathematical programming, metaheuristics, multi-objective optimization and decision analysis. Multi-objective results with a Pareto front are plotted below and can be compared across runs." />
      <LabLauncher targets={TARGETS} onFinished={onFinished} title="Optimization & decision" />
      <Card
        className="mt-4"
        title="Pareto front explorer"
        actions={
          dims > 2 && (
            <>
              <Select className="h-7 w-20" value={axes[0]} onChange={(e) => setAxes([Number(e.target.value), axes[1]])}>
                {Array.from({ length: dims }, (_, i) => <option key={i} value={i}>f{i + 1}</option>)}
              </Select>
              <Select className="h-7 w-20" value={axes[1]} onChange={(e) => setAxes([axes[0], Number(e.target.value)])}>
                {Array.from({ length: dims }, (_, i) => <option key={i} value={i}>f{i + 1}</option>)}
              </Select>
            </>
          )
        }
      >
        {fronts.length === 0 ? (
          <div className="text-xs text-muted">Run a multi-objective algorithm (e.g. optimization.multiobjective); any output named like “pareto_front” is plotted here.</div>
        ) : (
          <>
            <Plot data={data} layout={layout} height={380} />
            <div className="mt-1 text-[11px] text-muted">
              {fronts.map((f) => (
                <Link key={f.job.id} to={`/jobs/${f.job.id}`} className="mr-3 font-mono hover:text-accent">
                  {f.job.id} ({f.points.length} points)
                </Link>
              ))}
              Points on a front are mutually non-dominated; choosing among them is a value judgement.
            </div>
          </>
        )}
      </Card>
    </div>
  )
}
