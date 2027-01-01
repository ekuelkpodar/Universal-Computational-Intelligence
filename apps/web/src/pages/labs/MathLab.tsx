import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { useEngines, type LauncherTarget } from '../../lib/queries'
import { runJob } from '../../lib/run'
import { errorText } from '../../lib/api'
import type { Dict, Job } from '../../lib/types'
import { JobView } from '../../components/JobView'
import { JsonTree } from '../../components/JsonTree'
import { LabLauncher } from '../../components/LabLauncher'
import { Latex } from '../../components/Latex'
import { Plot } from '../../components/Plot'
import { Button, Card, ErrorBox, Field, Input, Notice, PageHeader, Select, Spinner, TabPanel, Tabs, Textarea } from '../../components/ui'

const TARGETS: LauncherTarget[] = [{ engine: 'symbolic_computing' }, { engine: 'mathematical' }, { engine: 'numerical' }]

interface Action {
  label: string
  engine: string
  alg: string
  build: (expr: string, v: string) => Dict
}

const ACTIONS: Action[] = [
  { label: 'Simplify', engine: 'symbolic_computing', alg: 'transform', build: (e) => ({ expression: e, operation: 'simplify' }) },
  { label: 'Expand', engine: 'symbolic_computing', alg: 'transform', build: (e) => ({ expression: e, operation: 'expand' }) },
  { label: 'Factor', engine: 'symbolic_computing', alg: 'transform', build: (e) => ({ expression: e, operation: 'factor' }) },
  { label: 'd/d{v}', engine: 'symbolic_computing', alg: 'differentiate', build: (e, v) => ({ expression: e, variables: [v] }) },
  { label: '∫ d{v}', engine: 'symbolic_computing', alg: 'integrate', build: (e, v) => ({ expression: e, variable: v }) },
  { label: 'Series @0', engine: 'symbolic_computing', alg: 'series', build: (e, v) => ({ expression: e, variable: v, point: '0', order: 6 }) },
  { label: 'Limit {v}→0', engine: 'symbolic_computing', alg: 'limit', build: (e, v) => ({ expression: e, variable: v, point: '0' }) },
  { label: 'Solve = 0', engine: 'symbolic_computing', alg: 'solve', build: (e, v) => ({ equations: [e], variables: [v] }) },
  { label: 'Roots (numeric)', engine: 'numerical', alg: 'root_find', build: (e, v) => ({ equations: [e], variables: [v], initial_guess: [1] }) },
]

function latexOf(job: Job | null): string[] {
  if (!job?.result) return []
  const out: string[] = []
  for (const v of job.result.visualizations ?? []) if (v.kind === 'latex' && Array.isArray((v as { expressions?: unknown }).expressions)) out.push(...(v as { expressions: string[] }).expressions)
  const l = job.result.outputs?.latex
  if (!out.length && typeof l === 'string') out.push(l)
  return out
}

function ExpressionWorkbench() {
  const engines = useEngines()
  const [expr, setExpr] = useState('x**2*sin(x) + exp(-x**2/2)')
  const [v, setV] = useState('x')
  const [preview, setPreview] = useState<string | null>(null)
  const [previewErr, setPreviewErr] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [results, setResults] = useState<{ label: string; job: Job | null; error?: string }[]>([])
  const has = (e: string, a: string) => !!engines.data?.find((x) => x.id === e)?.algorithms.some((y) => y.id === a && y.available)
  const symbolic = has('symbolic_computing', 'substitute')

  useEffect(() => {
    if (!symbolic || !expr.trim()) return
    let alive = true
    const h = setTimeout(() => {
      runJob('symbolic_computing', 'substitute', { expression: expr, substitutions: {}, simplify: false }, { wait: 10 })
        .then((j) => {
          if (!alive) return
          setPreview(typeof j.result?.outputs?.latex === 'string' ? (j.result.outputs.latex as string) : null)
          setPreviewErr(null)
        })
        .catch((e: unknown) => alive && setPreviewErr(errorText(e)))
    }, 600)
    return () => {
      alive = false
      clearTimeout(h)
    }
  }, [expr, symbolic])

  const act = async (a: Action) => {
    setBusy(a.label)
    try {
      const job = await runJob(a.engine, a.alg, a.build(expr, v), { wait: 20, throwOnFail: false })
      setResults((r) => [{ label: a.label.replace('{v}', v), job }, ...r].slice(0, 12))
    } catch (e) {
      setResults((r) => [{ label: a.label, job: null, error: errorText(e) }, ...r].slice(0, 12))
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="grid gap-3 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <Card title="Expression" subtitle="SymPy syntax: ** for powers, exp, sin, log, sqrt, oo for infinity">
        <div className="space-y-2">
          <Textarea mono rows={3} aria-label="Expression" value={expr} onChange={(e) => setExpr(e.target.value)} spellCheck={false} />
          <div className="flex items-end gap-2">
            <Field label="Variable">
              <Input className="w-24 font-mono" value={v} onChange={(e) => setV(e.target.value)} />
            </Field>
          </div>
          <div className="min-h-14 rounded border border-line bg-panel-2/50 p-2">
            <div className="mb-1 text-[11px] text-muted">Rendered by the symbolic engine</div>
            {!symbolic ? (
              <div className="text-xs text-muted">symbolic_computing.substitute is not available; preview disabled.</div>
            ) : previewErr ? (
              <div className="text-xs text-danger">{previewErr}</div>
            ) : preview ? (
              <Latex expr={preview} />
            ) : (
              <Spinner className="h-3 w-3" />
            )}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {ACTIONS.map((a) => (
              <Button key={a.label} size="sm" variant="outline" disabled={!has(a.engine, a.alg) || !!busy} loading={busy === a.label} onClick={() => void act(a)} title={`${a.engine}.${a.alg}`}>
                {a.label.replace('{v}', v)}
              </Button>
            ))}
          </div>
        </div>
      </Card>
      <Card title="Results" subtitle="Newest first; each is a recorded job with provenance">
        {results.length === 0 && <div className="text-xs text-muted">Use a quick action to transform the expression.</div>}
        <div className="space-y-2">
          {results.map((r, i) => (
            <div key={i} className="rounded border border-line p-2">
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="font-semibold">{r.label}</span>
                {r.job && (
                  <Link to={`/jobs/${r.job.id}`} className="font-mono text-[11px] text-muted hover:text-accent">
                    {r.job.status} · {r.job.id}
                  </Link>
                )}
              </div>
              {r.error && <div className="text-xs text-danger">{r.error}</div>}
              {r.job?.error && <pre className="font-mono text-xs whitespace-pre-wrap text-danger">{r.job.error}</pre>}
              {latexOf(r.job).map((l, j) => (
                <Latex key={j} expr={l} />
              ))}
              {r.job?.result && latexOf(r.job).length === 0 && <JsonTree value={r.job.result.outputs} defaultOpen={1} />}
            </div>
          ))}
        </div>
      </Card>
    </div>
  )
}

function FunctionPlotter() {
  const [expr, setExpr] = useState('sin(x)*exp(-x/5)')
  const [range, setRange] = useState({ a: '0', b: '20', n: '200' })
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [data, setData] = useState<{ x: number[]; f?: number[]; df?: number[]; jobs: string[] } | null>(null)

  const plot = async () => {
    setBusy(true)
    setErr(null)
    try {
      const a = Number(range.a)
      const b = Number(range.b)
      const n = Math.max(3, Math.min(1000, Number(range.n) || 200))
      if (!(b > a)) throw new Error('upper bound must exceed lower bound')
      const xs = Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1))
      // f'(x) sampled by numerical.differentiate
      const dj = await runJob('numerical', 'differentiate', { expression: expr, variable: 'x', at: xs })
      const df = dj.result?.outputs?.derivative as number[] | undefined
      // f(x) = f(a) + ∫_a^x f'(s) ds, with f(a) from mathematical.arbitrary_precision and f' symbolic → ode_solve
      const jobs = [dj.id]
      let f: number[] | undefined
      try {
        const sd = await runJob('symbolic_computing', 'differentiate', { expression: expr, variables: ['x'] })
        const fa = await runJob('mathematical', 'arbitrary_precision', { expression: expr, digits: 30, substitutions: { x: String(a) } })
        const rhs = String(sd.result?.outputs?.result ?? '').replace(/\bx\b/g, 't')
        const fo = (fa.result?.outputs ?? {}) as Dict
        const f0 = Number(fo.float64 ?? fo.value ?? fo.result)
        if (rhs && Number.isFinite(f0)) {
          const oj = await runJob('numerical', 'ode_solve', { equations: { f: rhs }, initial_conditions: { f: f0 }, t_span: [a, b], n_points: n })
          f = ((oj.result?.outputs?.y as Dict | undefined)?.f as number[] | undefined) ?? undefined
          jobs.push(sd.id, fa.id, oj.id)
        }
      } catch (e) {
        setErr(`f(x) samples unavailable (${errorText(e)}); showing f′ only`)
      }
      setData({ x: xs, f, df, jobs })
    } catch (e) {
      setErr(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const traces = useMemo(() => {
    if (!data) return []
    const t: Dict[] = []
    if (data.f) t.push({ type: 'scatter', mode: 'lines', name: 'f(x)', x: data.x, y: data.f })
    if (data.df) t.push({ type: 'scatter', mode: 'lines', name: "f′(x)", x: data.x, y: data.df, line: { dash: 'dot' } })
    return t
  }, [data])
  const layout = useMemo(() => ({ title: { text: expr }, xaxis: { title: { text: 'x' } } }), [expr])

  return (
    <Card title="Function plotter" subtitle="All samples are computed by the backend: f′ by numerical.differentiate; f by integrating the symbolic derivative with numerical.ode_solve from f(a) (mathematical.arbitrary_precision).">
      <div className="flex flex-wrap items-end gap-2">
        <Field label="f(x)" className="min-w-64 flex-1">
          <Input className="font-mono" value={expr} onChange={(e) => setExpr(e.target.value)} />
        </Field>
        <Field label="a">
          <Input className="w-20 font-mono" value={range.a} onChange={(e) => setRange({ ...range, a: e.target.value })} />
        </Field>
        <Field label="b">
          <Input className="w-20 font-mono" value={range.b} onChange={(e) => setRange({ ...range, b: e.target.value })} />
        </Field>
        <Field label="points">
          <Input className="w-20 font-mono" value={range.n} onChange={(e) => setRange({ ...range, n: e.target.value })} />
        </Field>
        <Button variant="primary" loading={busy} onClick={() => void plot()}>
          Plot
        </Button>
      </div>
      {err && <Notice tone="warn" className="mt-2">{err}</Notice>}
      {data && (
        <div className="mt-3">
          <Plot data={traces} layout={layout} height={360} />
          <div className="mt-1 text-[11px] text-muted">
            Jobs:{' '}
            {data.jobs.map((j) => (
              <Link key={j} to={`/jobs/${j}`} className="mr-2 font-mono hover:text-accent">
                {j}
              </Link>
            ))}
          </div>
        </div>
      )}
    </Card>
  )
}

const ODE_PRESETS: Record<string, { equations: string; ic: string; params: string; t: [number, number] }> = {
  'Harmonic oscillator': { equations: 'x = v\nv = -k*x', ic: 'x = 1\nv = 0', params: 'k = 1', t: [0, 20] },
  'Damped pendulum': { equations: 'theta = omega\nomega = -g/L*sin(theta) - c*omega', ic: 'theta = 2.5\nomega = 0', params: 'g = 9.81\nL = 1\nc = 0.3', t: [0, 20] },
  'Lotka–Volterra': { equations: 'prey = a*prey - b*prey*pred\npred = d*prey*pred - c*pred', ic: 'prey = 10\npred = 5', params: 'a = 1.1\nb = 0.4\nc = 0.4\nd = 0.1', t: [0, 50] },
  'Van der Pol': { equations: 'x = y\ny = mu*(1 - x**2)*y - x', ic: 'x = 2\ny = 0', params: 'mu = 2', t: [0, 30] },
  Lorenz: { equations: 'x = sigma*(y - x)\ny = x*(rho - z) - y\nz = x*y - beta*z', ic: 'x = 1\ny = 1\nz = 1', params: 'sigma = 10\nrho = 28\nbeta = 2.6667', t: [0, 40] },
}

function parsePairs(text: string, numeric: boolean): Record<string, string | number> {
  const out: Record<string, string | number> = {}
  for (const line of text.split('\n')) {
    const m = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:'|′)?\s*=\s*(.+?)\s*$/.exec(line)
    if (!m) continue
    out[m[1]] = numeric ? Number(m[2]) : m[2]
  }
  return out
}

function OdeWidget() {
  const [preset, setPreset] = useState('Lotka–Volterra')
  const [form, setForm] = useState(() => ({ ...ODE_PRESETS['Lotka–Volterra'], method: 'RK45', n: '1000' }))
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [axes, setAxes] = useState<[string, string]>(['', ''])

  const solve = async () => {
    setBusy(true)
    setErr(null)
    try {
      const j = await runJob(
        'numerical',
        'ode_solve',
        {
          equations: parsePairs(form.equations, false),
          initial_conditions: parsePairs(form.ic, true),
          parameters: parsePairs(form.params, true),
          t_span: form.t,
          method: form.method,
          n_points: Number(form.n) || 1000,
        },
        { throwOnFail: false },
      )
      setJob(j)
      const states = Object.keys((j.result?.outputs?.y as Dict) ?? {})
      setAxes([states[0] ?? '', states[1] ?? states[0] ?? ''])
    } catch (e) {
      setErr(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const y = (job?.result?.outputs?.y as Record<string, number[]> | undefined) ?? {}
  const t = (job?.result?.outputs?.t as number[] | undefined) ?? []
  const states = Object.keys(y)
  const series = useMemo(() => states.map((s) => ({ type: 'scatter', mode: 'lines', name: s, x: t, y: y[s] })), [job]) // eslint-disable-line react-hooks/exhaustive-deps
  const phase = useMemo(
    () =>
      axes[0] && axes[1] && y[axes[0]] && y[axes[1]]
        ? [{ type: 'scatter', mode: 'lines', name: `${axes[1]} vs ${axes[0]}`, x: y[axes[0]], y: y[axes[1]], line: { width: 1.5 } }, { type: 'scatter', mode: 'markers', name: 'start', x: [y[axes[0]][0]], y: [y[axes[1]][0]], marker: { size: 8 } }]
        : [],
    [job, axes], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const tsLayout = useMemo(() => ({ title: { text: 'Trajectories' }, xaxis: { title: { text: 't' } } }), [])
  const phLayout = useMemo(() => ({ title: { text: 'Phase portrait' }, xaxis: { title: { text: axes[0] } }, yaxis: { title: { text: axes[1] } } }), [axes])

  return (
    <div className="space-y-3">
      <Card title="ODE initial-value problem (numerical.ode_solve)" actions={
        <Select className="h-7 w-48" value={preset} onChange={(e) => { setPreset(e.target.value); setForm({ ...form, ...ODE_PRESETS[e.target.value] }) }}>
          {Object.keys(ODE_PRESETS).map((k) => <option key={k}>{k}</option>)}
        </Select>
      }>
        <div className="grid gap-3 md:grid-cols-3">
          <Field label="Equations (state = rhs)" hint="one per line: dx/dt written as x = …">
            <Textarea mono rows={5} value={form.equations} onChange={(e) => setForm({ ...form, equations: e.target.value })} />
          </Field>
          <Field label="Initial conditions">
            <Textarea mono rows={5} value={form.ic} onChange={(e) => setForm({ ...form, ic: e.target.value })} />
          </Field>
          <Field label="Parameters">
            <Textarea mono rows={5} value={form.params} onChange={(e) => setForm({ ...form, params: e.target.value })} />
          </Field>
        </div>
        <div className="mt-3 flex flex-wrap items-end gap-2">
          <Field label="t₀">
            <Input className="w-20 font-mono" value={String(form.t[0])} onChange={(e) => setForm({ ...form, t: [Number(e.target.value), form.t[1]] })} />
          </Field>
          <Field label="t₁">
            <Input className="w-20 font-mono" value={String(form.t[1])} onChange={(e) => setForm({ ...form, t: [form.t[0], Number(e.target.value)] })} />
          </Field>
          <Field label="Method">
            <Select className="w-28" value={form.method} onChange={(e) => setForm({ ...form, method: e.target.value })}>
              {['RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'].map((m) => <option key={m}>{m}</option>)}
            </Select>
          </Field>
          <Field label="Points">
            <Input className="w-24 font-mono" value={form.n} onChange={(e) => setForm({ ...form, n: e.target.value })} />
          </Field>
          <Button variant="primary" loading={busy} onClick={() => void solve()}>
            Solve
          </Button>
        </div>
        <ErrorBox error={err} className="mt-2" />
      </Card>
      {job && states.length > 0 && (
        <div className="grid gap-3 xl:grid-cols-2">
          <Card title="Time series">
            <Plot data={series} layout={tsLayout} height={340} />
          </Card>
          <Card
            title="Phase portrait"
            actions={
              <>
                <Select className="h-7 w-28" value={axes[0]} onChange={(e) => setAxes([e.target.value, axes[1]])}>
                  {states.map((s) => <option key={s}>{s}</option>)}
                </Select>
                <Select className="h-7 w-28" value={axes[1]} onChange={(e) => setAxes([axes[0], e.target.value])}>
                  {states.map((s) => <option key={s}>{s}</option>)}
                </Select>
              </>
            }
          >
            <Plot data={phase} layout={phLayout} height={340} />
          </Card>
        </div>
      )}
      {job && <JobView key={job.id} jobId={job.id} compact />}
    </div>
  )
}

export default function MathLab() {
  return (
    <div>
      <PageHeader title="Mathematical Laboratory" subtitle="Symbolic manipulation, numerical analysis and dynamical systems, backed by the symbolic_computing, mathematical and numerical engines." />
      <Tabs
        tabs={[
          { id: 'expr', label: 'Expression workbench' },
          { id: 'plot', label: 'Function plotter' },
          { id: 'ode', label: 'ODE solver' },
          { id: 'all', label: 'All algorithms' },
        ]}
      >
        <TabPanel id="expr" keep>
          <ExpressionWorkbench />
        </TabPanel>
        <TabPanel id="plot" keep>
          <FunctionPlotter />
        </TabPanel>
        <TabPanel id="ode" keep>
          <OdeWidget />
        </TabPanel>
        <TabPanel id="all" keep>
          <LabLauncher targets={TARGETS} />
        </TabPanel>
      </Tabs>
    </div>
  )
}
