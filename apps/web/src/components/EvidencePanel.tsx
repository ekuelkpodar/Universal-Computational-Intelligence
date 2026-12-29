import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { get } from '../lib/api'
import { checkTone, compatibility, displayIndices, tableHeader, tableRows, toCsv, valueOrReason, type EvidenceSummary } from '../lib/evidence'
import { Plot } from './Plot'
import { Badge, Button, Card, EmptyState, ErrorBox, Loading, Notice, Table, Td, Th } from './ui'

const MAX_DISPLAY_POINTS = 400

/** Evidence panel: everything a reader needs to judge a result, copied from the stored record (ucip.result-summary/1). */
export function EvidencePanel({ runId }: { runId: string }) {
  const q = useQuery({ queryKey: ['evidence-summary', runId], queryFn: () => get<EvidenceSummary>(`/discovery/runs/${runId}/summary`) })
  const [showTable, setShowTable] = useState(false)
  const s = q.data
  const plot = useMemo(() => {
    if (!s?.series || s.series.x.length === 0) return null
    const ser = s.series
    const firstVar = Object.keys(ser.observed)[0]
    const { idx, downsampled } = displayIndices(ser.x.length, MAX_DISPLAY_POINTS, firstVar ? ser.observed[firstVar] : undefined)
    const pick = (a: number[]) => idx.map((i) => a[i])
    const traces: Record<string, unknown>[] = []
    for (const [v, ys] of Object.entries(ser.observed)) traces.push({ type: 'scatter', mode: 'markers', name: `observed ${v}`, x: pick(ser.x), y: pick(ys) })
    for (const [c, per] of Object.entries(ser.predictions))
      for (const [v, ys] of Object.entries(per)) traces.push({ type: 'scatter', mode: 'lines', name: `${c}: ${v}`, x: pick(ser.x), y: pick(ys) })
    const init = s.timeline?.initialization
    const shapes = init?.time != null ? [{ type: 'line', x0: init.time, x1: init.time, yref: 'paper', y0: 0, y1: 1, line: { dash: 'dot', color: '#8d97a3' } }] : []
    return { traces, downsampled, shown: idx.length, shapes }
  }, [s])

  if (q.isLoading) return <Loading label="Loading evidence…" />
  if (q.error) return <ErrorBox error={q.error} title="Evidence summary unavailable" />
  const compat = compatibility(s)
  if (!s || !compat.ok) return <Notice tone="warn">Evidence panel cannot render this record: {compat.reason}. The raw record is still available.</Notice>

  const tl = s.timeline
  const csv = () => {
    const blob = new Blob([toCsv(tableHeader(s), tableRows(s))], { type: 'text/csv' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `${s.run_id}-stored-points.csv`
    a.click()
    URL.revokeObjectURL(a.href)
  }
  return (
    <div className="space-y-3" aria-label="Evidence panel">
      {s.warnings.map((w) => (
        <Notice key={w} tone="warn">{w}</Notice>
      ))}
      <Card title="Policies and split" subtitle="What the numbers below were computed under">
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm md:grid-cols-4">
          <dt className="text-muted">Scoring policy</dt>
          <dd className="font-mono">{s.policies.scoring}{s.legacy && <Badge tone="warn" className="ml-1">legacy</Badge>}</dd>
          <dt className="text-muted">Promotion policy</dt>
          <dd className="font-mono">{s.policies.promotion ?? 'n/a'}</dd>
          <dt className="text-muted">Selection protocol</dt>
          <dd className="font-mono">{s.policies.selection ?? 'n/a'}</dd>
          <dt className="text-muted">Baseline</dt>
          <dd>{s.baseline ? `${s.baseline.name} (RMSE ${valueOrReason(s.baseline.holdout_rmse)})` : 'none recorded'}</dd>
          <dt className="text-muted">Initialization</dt>
          <dd title={tl?.initialization?.role}>{tl?.initialization ? `${tl.x_label ?? 'x'} = ${tl.initialization.time} (training endpoint, not scored)` : 'n/a'}</dd>
          <dt className="text-muted">Forecast (scored)</dt>
          <dd>{tl?.forecast ? `${tl.forecast.start} … ${tl.forecast.end} (${tl.forecast.n} stored)` : 'n/a'}</dd>
          <dt className="text-muted">Points</dt>
          <dd>{tl?.n_points ?? 'n/a'} held out{tl?.downsampled ? `, ${tl.stored_points} stored (downsampled)` : ''}</dd>
          <dt className="text-muted">Reproducibility</dt>
          <dd>
            {s.reproducibility.status}
            {s.reproducibility.recomputed_from_full_resolution && (
              <Badge tone={s.reproducibility.recomputed_from_full_resolution.agrees ? 'ok' : 'danger'} className="ml-1">
                {s.reproducibility.recomputed_from_full_resolution.agrees ? 'scores re-derived from full data' : 're-derivation mismatch'}
              </Badge>
            )}
          </dd>
        </dl>
      </Card>

      {plot ? (
        <Card
          title="Held-out observations and frozen predictions"
          subtitle={plot.downsampled ? `Display shows ${plot.shown} of ${s.series!.x.length} stored points (min/max per bucket). Export for full resolution.` : 'All stored points shown.'}
          actions={
            <div className="flex gap-2">
              <Button size="sm" onClick={() => setShowTable((v) => !v)}>{showTable ? 'Hide' : 'Show'} data table</Button>
              <Button size="sm" onClick={csv}>Export stored points (CSV)</Button>
              {s.series?.full_resolution_export && (
                <a className="text-accent text-sm hover:underline" href={s.series.full_resolution_export}>Full-resolution evidence</a>
              )}
            </div>
          }
        >
          <Plot data={plot.traces} layout={{ shapes: plot.shapes, xaxis: { title: { text: tl?.x_label ?? 'x' } } }} height={320} />
          {showTable && (
            <Table maxHeight={320}>
              <caption className="sr-only">Stored held-out points and predictions</caption>
              <thead>
                <tr>{tableHeader(s).map((h) => <Th key={h}>{h}</Th>)}</tr>
              </thead>
              <tbody>
                {tableRows(s).map((r, i) => (
                  <tr key={i}>{r.map((v, j) => <Td key={j} mono>{typeof v === 'number' ? v.toPrecision(6) : v}</Td>)}</tr>
                ))}
              </tbody>
            </Table>
          )}
        </Card>
      ) : (
        <EmptyState title="No held-out series stored for this run" />
      )}

      <Card title="Candidates" subtitle="Native errors per state; missing values show their reason">
        <Table>
          <caption className="sr-only">Candidate evidence</caption>
          <thead>
            <tr>
              <Th>Candidate</Th><Th>Native errors (RMSE / MAE per state)</Th><Th>NRMSE</Th><Th>R²</Th><Th>Skill</Th><Th>Uncertainty</Th><Th>Checks</Th><Th>Decision</Th><Th>Jobs</Th>
            </tr>
          </thead>
          <tbody>
            {s.candidates.map((c) => (
              <tr key={c.name}>
                <Td><div className="font-medium">{c.name}</div><div className="text-[11px] text-muted">{c.family}</div></Td>
                <Td mono>
                  {c.native_errors
                    ? Object.entries(c.native_errors).map(([st, e]) => <div key={st}>{st}: {valueOrReason(e.rmse)} / {valueOrReason(e.mae)}</div>)
                    : `n/a (${c.native_errors_reason ?? 'not scored'})`}
                </Td>
                <Td mono>{valueOrReason(c.holdout_nrmse, c.holdout_nrmse_reason)}</Td>
                <Td mono>{valueOrReason(c.holdout_r2, c.holdout_r2_reason)}</Td>
                <Td mono>{valueOrReason(c.skill_vs_baseline, c.skill_reason)}</Td>
                <Td mono>
                  {c.uncertainty?.standard_errors
                    ? Object.entries(c.uncertainty.standard_errors).map(([k, v]) => <div key={k}>±{valueOrReason(v, null, 3)} {k}</div>)
                    : <span title={c.uncertainty_reason ?? ''}>n/a</span>}
                </Td>
                <Td>
                  <div className="flex flex-wrap gap-1">
                    {c.checks.items.map((ch) => (
                      <Badge key={ch.name} tone={checkTone(ch.status)} title={ch.rationale ?? ''}>{ch.name}: {ch.status}</Badge>
                    ))}
                    {c.checks.missing.map((m) => <Badge key={m} tone="muted" title="required by the policy but not in the record">{m}: missing</Badge>)}
                  </div>
                </Td>
                <Td>{c.decision ?? 'n/a'}</Td>
                <Td>{c.jobs.map((j) => <div key={j}><Link className="text-accent hover:underline font-mono text-[11px]" to={`/jobs/${j}`}>{j}</Link></div>)}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      </Card>

      <Card title={`Conflicting findings (${s.conflicts.length})`}>
        {s.conflicts.length === 0 ? <p className="text-sm text-muted">None recorded.</p> : (
          <ul className="list-disc pl-5 text-sm">{s.conflicts.map((c, i) => <li key={i}><b>{c.kind}</b>: {c.detail}</li>)}</ul>
        )}
      </Card>
      <Card title={`Jobs (${s.jobs.length})`}>
        <div className="flex flex-wrap gap-2">{s.jobs.map((j) => <Link key={j} className="text-accent font-mono text-[11px] hover:underline" to={`/jobs/${j}`}>{j}</Link>)}</div>
        {s.optional_services && Object.entries(s.optional_services).filter(([, ok]) => !ok).length > 0 && (
          <p className="mt-2 text-[12px] text-muted">Unavailable optional services: {Object.entries(s.optional_services).filter(([, ok]) => !ok).map(([k]) => k).join(', ')}</p>
        )}
      </Card>
    </div>
  )
}
