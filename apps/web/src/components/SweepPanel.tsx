import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { errorText, get, post } from '../lib/api'
import { resolveTargets, useAlgorithm, useEngines, type LauncherTarget } from '../lib/queries'
import { scalarLeaves } from '../lib/series'
import type { Dict } from '../lib/types'
import { JsonTree } from './JsonTree'
import { Plot } from './Plot'
import { schemaDefaults } from './SchemaForm'
import { Button, Card, ErrorBox, Field, Input, Notice, Select, StatusBadge, Table, Td, Textarea, Th } from './ui'

interface SweepRun {
  parameters: Dict
  status: string
  outputs?: Dict | null
}

/**
 * Parameter sweep executed server-side as a one-node workflow with `sweep` (cartesian product),
 * so every point is a recorded job with provenance.
 */
export function SweepPanel({ targets }: { targets: LauncherTarget[] }) {
  const engines = useEngines()
  const { found } = useMemo(() => resolveTargets(engines.data, targets), [engines.data, targets])
  const [sel, setSel] = useState('')
  const [base, setBase] = useState('{}')
  const [param, setParam] = useState('')
  const [values, setValues] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [run, setRun] = useState<{ id: string; workflow: string; status: string; runs: SweepRun[]; raw: Dict } | null>(null)
  const [metric, setMetric] = useState('')

  const [eng, alg] = sel ? [sel.split('.')[0], sel.slice(sel.indexOf('.') + 1)] : ['', '']
  const detail = useAlgorithm(eng || undefined, alg || undefined)

  useEffect(() => {
    if (!sel && found.length) {
      const a = found[0].algorithms.find((x) => x.available)
      if (a) setSel(`${found[0].engine.id}.${a.id}`)
    }
  }, [found, sel])
  useEffect(() => {
    if (detail.data) {
      const d = schemaDefaults(detail.data.input_schema)
      setBase(JSON.stringify(d, null, 2))
      const numeric = Object.entries(d).find(([, v]) => typeof v === 'number')
      if (numeric) {
        setParam(numeric[0])
        const v = numeric[1] as number
        setValues([0.5, 1, 1.5, 2].map((f) => Number((v * f).toPrecision(4))).join(', '))
      }
    }
  }, [detail.data])

  const start = async () => {
    setBusy(true)
    setErr(null)
    setRun(null)
    try {
      const inputs = JSON.parse(base) as Dict
      delete inputs[param]
      const vals = values.split(',').map((s) => s.trim()).filter(Boolean).map((s) => (isNaN(Number(s)) ? s : Number(s)))
      if (!param || !vals.length) throw new Error('choose a parameter and at least one value')
      const wf = await post<{ id: string; validation?: { valid: boolean; errors: string[] } }>('/workflows', {
        name: `Sweep ${eng}.${alg} over ${param}`,
        description: 'Created by the Simulation Lab sweep panel',
        tags: ['sweep'],
        nodes: [{ id: 'sweep', type: 'engine', engine_id: eng, algorithm_id: alg, inputs, sweep: { [param]: vals } }],
      })
      if (wf.validation && !wf.validation.valid) throw new Error(wf.validation.errors.join('; '))
      const ex = await post<{ run_id: string }>(`/workflows/${wf.id}/execute`)
      let r: Dict = { status: 'running' }
      const t0 = Date.now()
      while ((r.status === 'running' || r.status === 'resuming') && Date.now() - t0 < 900_000) {
        await new Promise((res) => setTimeout(res, 1000))
        r = await get<Dict>(`/workflow-runs/${ex.run_id}`)
        const node = (r.nodes as Record<string, Dict> | undefined)?.sweep
        const runs = (((node?.result as Dict | undefined)?.outputs as Dict | undefined)?.runs as SweepRun[] | undefined) ?? []
        setRun({ id: ex.run_id, workflow: wf.id, status: String(r.status), runs, raw: r })
      }
    } catch (e) {
      setErr(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const metrics = useMemo(() => {
    const s = new Set<string>()
    for (const r of run?.runs ?? []) Object.keys(scalarLeaves(r.outputs)).forEach((k) => s.add(k))
    return [...s]
  }, [run])
  useEffect(() => {
    if (metrics.length && !metrics.includes(metric)) setMetric(metrics[0])
  }, [metrics, metric])

  const plot = useMemo(() => {
    if (!run || !metric) return []
    const pts = run.runs.map((r) => ({ x: r.parameters[param], y: scalarLeaves(r.outputs)[metric] }))
    return [{ type: 'scatter', mode: 'lines+markers', x: pts.map((p) => p.x), y: pts.map((p) => p.y), name: metric }]
  }, [run, metric, param])
  const layout = useMemo(() => ({ title: { text: `${metric} vs ${param}` }, xaxis: { title: { text: param } }, yaxis: { title: { text: metric } } }), [metric, param])

  return (
    <Card title="Parameter sweep (server-side workflow sweep)">
      <div className="grid gap-3 lg:grid-cols-2">
        <div className="space-y-2">
          <Field label="Algorithm">
            <Select value={sel} onChange={(e) => setSel(e.target.value)}>
              {found.flatMap(({ engine, algorithms }) =>
                algorithms.map((a) => (
                  <option key={`${engine.id}.${a.id}`} value={`${engine.id}.${a.id}`} disabled={!a.available}>
                    {engine.id}.{a.id}
                  </option>
                )),
              )}
            </Select>
          </Field>
          <Field label="Base inputs (JSON)" hint="schema defaults are pre-filled; required inputs must be added">
            <Textarea mono rows={8} value={base} onChange={(e) => setBase(e.target.value)} />
          </Field>
        </div>
        <div className="space-y-2">
          <Field label="Swept parameter">
            <Input className="font-mono" value={param} onChange={(e) => setParam(e.target.value)} />
          </Field>
          <Field label="Values (comma separated)" hint="each value becomes one job; ≤ 500 points">
            <Input className="font-mono" value={values} onChange={(e) => setValues(e.target.value)} />
          </Field>
          <Button variant="primary" loading={busy} disabled={!sel} onClick={() => void start()}>
            Run sweep
          </Button>
          <ErrorBox error={err} />
          {run && (
            <Notice>
              Workflow <Link className="font-mono text-accent" to={`/workflows/${run.workflow}`}>{run.workflow}</Link> · run <span className="font-mono">{run.id}</span> <StatusBadge status={run.status} />
            </Notice>
          )}
        </div>
      </div>
      {run && run.runs.length > 0 && (
        <div className="mt-3 grid gap-3 xl:grid-cols-2">
          <div>
            <Field label="Metric">
              <Select value={metric} onChange={(e) => setMetric(e.target.value)}>
                {metrics.map((m) => <option key={m}>{m}</option>)}
              </Select>
            </Field>
            <Plot data={plot} layout={layout} height={300} />
          </div>
          <Table maxHeight={360}>
            <thead>
              <tr><Th>{param}</Th><Th>Status</Th><Th>{metric || 'metric'}</Th></tr>
            </thead>
            <tbody>
              {run.runs.map((r, i) => (
                <tr key={i}>
                  <Td mono>{JSON.stringify(r.parameters[param])}</Td>
                  <Td><StatusBadge status={r.status} /></Td>
                  <Td mono>{metric ? String(scalarLeaves(r.outputs)[metric] ?? '—') : '—'}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        </div>
      )}
      {run && run.status === 'failed' && (
        <div className="mt-3">
          <JsonTree value={run.raw.nodes} defaultOpen={2} />
        </div>
      )}
    </Card>
  )
}
