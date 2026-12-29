import { useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { errorText, get, post } from '../../lib/api'
import { fmtNum, fmtTime, isRecord } from '../../lib/format'
import { useDataset, type LauncherTarget } from '../../lib/queries'
import { runJob } from '../../lib/run'
import type { Dict } from '../../lib/types'
import { DatasetSelect } from '../../components/DatasetSelect'
import { EvidencePanel } from '../../components/EvidencePanel'
import { JsonTree } from '../../components/JsonTree'
import { LabLauncher } from '../../components/LabLauncher'
import { Latex } from '../../components/Latex'
import { Markdown } from '../../components/Markdown'
import { Plot } from '../../components/Plot'
import { Badge, Button, Card, EmptyState, ErrorBox, Field, Input, Loading, Notice, PageHeader, Select, StatusBadge, TabPanel, Table, Tabs, Td, Textarea, Th, Tr, cx } from '../../components/ui'

const TARGETS: LauncherTarget[] = [
  { engine: 'scientific_discovery' },
  { engine: 'inverse_problems' },
  { engine: 'autonomous_research' },
]

interface Candidate {
  name: string
  family: string
  kind: string
  equations?: Record<string, string> | null
  calibrated_equations?: Record<string, string> | null
  expression?: string | null
  complexity?: number | null
  validation?: Dict | null
  status?: string | null
  hypothesis_id?: string | null
  latex?: unknown
  holdout_prediction?: Record<string, number[]> | null
  promotion?: Promotion | null
  config_id?: string | null
}

interface PromotionCheck {
  name: string
  status: 'passed' | 'failed' | 'unavailable' | 'inapplicable'
  mandatory?: boolean
  rationale?: string
}

interface Promotion {
  policy: string
  decision: string
  blocking: { name: string; status: string }[]
  checks: PromotionCheck[]
}

interface ForecastOrigin {
  time: number
  state: Record<string, number>
  role?: string
}

interface Holdout {
  origin?: ForecastOrigin | null
  scoring_policy?: string
  x_label: string
  x: number[]
  variables: string[]
  observed: Record<string, number[]>
  n_points: number
  stored_points: number
  downsampled: boolean
}

interface Investigation {
  id: string
  question: string
  status: string
  stage: string | null
  stages: Record<string, { status: string; summary?: unknown; calls?: unknown[] }>
  jobs: string[]
  hypothesis_ids: string[]
  candidates: Candidate[]
  holdout?: Holdout | null
  scoring_policy?: string | null
  legacy_metrics?: boolean | null
  corrected_record_id?: string | null
  corrected_from?: string | null
  conclusion_changes?: Dict[] | null
  evaluation_plan_id?: string | null
  test_access?: { purpose: string; prior_access_by?: string[] } | null
  forecast_origin?: ForecastOrigin | null
  request: Dict
  dataset_id?: string | null
  report_markdown?: string
  error?: string
  created_at?: string
  started_at?: string
  ended_at?: string
}

const RUNNING = new Set(['queued', 'running'])

/** Best-effort conversion of an engine expression (Python syntax) into LaTeX for display. */
const GREEK = 'alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Sigma|Phi|Psi|Omega'
const GREEK_RE = new RegExp(`\\b(${GREEK})\\b`, 'g')

/** Variable name → TeX (Greek names become symbols). */
export function varTex(v: string): string {
  return v.replace(GREEK_RE, '\\$1')
}

export function exprToTex(e: string): string {
  return varTex(e)
    .replace(/\*\*\(([^()]*)\)/g, '^{$1}')
    .replace(/\*\*([A-Za-z0-9_.]+)/g, '^{$1}')
    .replace(/\*/g, ' \\cdot ')
    .replace(/\b([A-Za-z]+)_(\w+)/g, '$1_{$2}')
}

function candidateTex(c: Candidate): string[] {
  if (typeof c.latex === 'string' && c.latex) return [c.latex]
  if (Array.isArray(c.latex)) return c.latex.map(String)
  if (isRecord(c.latex)) return Object.entries(c.latex).map(([k, v]) => (String(v).includes('=') ? String(v) : `\\dot{${varTex(k)}} = ${String(v)}`))
  const eqs = c.calibrated_equations ?? c.equations
  if (eqs) return Object.entries(eqs).map(([k, v]) => `\\dot{${varTex(k)}} = ${exprToTex(v)}`)
  if (c.expression) return [`\\hat{y} = ${exprToTex(c.expression)}`]
  return []
}

function StageStepper({ inv }: { inv: Investigation }) {
  const [open, setOpen] = useState<string | null>(null)
  const names = Object.keys(inv.stages ?? {})
  return (
    <div>
      <ol className="flex flex-wrap gap-1">
        {names.map((s, i) => {
          const st = inv.stages[s]?.status ?? 'pending'
          return (
            <li key={s}>
              <button
                type="button"
                onClick={() => setOpen(open === s ? null : s)}
                className={cx(
                  'flex cursor-pointer items-center gap-1.5 rounded border px-2 py-1 text-xs',
                  open === s ? 'border-accent' : 'border-line',
                  st === 'completed' && 'bg-ok/8',
                  st === 'running' && 'bg-accent/10',
                  st === 'failed' && 'bg-danger/10',
                )}
              >
                <span className="font-mono text-[10px] text-muted">{i + 1}</span>
                {s}
                <StatusBadge status={st} />
              </button>
            </li>
          )
        })}
      </ol>
      {open && (
        <div className="mt-2 rounded border border-line p-2">
          <div className="mb-1 text-xs font-semibold">Stage “{open}”</div>
          <JsonTree value={{ summary: inv.stages[open]?.summary ?? null, calls: inv.stages[open]?.calls ?? [] }} defaultOpen={2} />
        </div>
      )}
    </div>
  )
}

const COLORS = ['#3b82c4', '#e07b39', '#3aa676', '#c9485b']

function scoreOf(v: Dict | null | undefined): number | undefined {
  if (!v) return undefined
  const s = v.ranking_score ?? v.holdout_rmse
  return typeof s === 'number' ? s : undefined
}

function scoreText(v: Dict | null | undefined): string {
  if (!v) return '–'
  if (v.status === 'solver_failed') return 'solver failed'
  const s = scoreOf(v)
  if (s === undefined) return '–'
  const metric = v.ranking_metric === 'holdout_nrmse' ? 'nRMSE' : 'RMSE'
  return `${metric} ${s.toPrecision(4)}`
}

function perStateTitle(v: Dict | null | undefined): string {
  const ps = v?.per_state as Record<string, Dict> | undefined
  if (!ps) return ''
  return Object.entries(ps).map(([k, x]) => `${k}: RMSE ${fmtNum(x.rmse as number)} (native units), R² ${x.r2 == null ? `undefined (${String(x.r2_reason)})` : fmtNum(x.r2 as number)}`).join('\n')
}

function depBadge(v: Dict | null | undefined) {
  const d = v?.residual_dependence as Dict | undefined
  const st = d?.status as string | undefined
  if (!st) return <Badge tone="muted" title="not computed (legacy record or no prediction)">missing</Badge>
  const tone: 'ok' | 'danger' | 'muted' = st === 'passed' ? 'ok' : st === 'failed' ? 'danger' : 'muted'
  const failing = (d?.failing_states as string[] | undefined)?.join(', ')
  return <Badge tone={tone} title={failing ? `failing states: ${failing}` : String(d?.reason ?? '')}>{st}</Badge>
}

function promotionCell(c: Candidate) {
  const p = c.promotion
  if (!p) return <span className="text-muted">–</span>
  const title = p.checks
    .filter((k) => k.status !== 'passed')
    .map((k) => `${k.mandatory ? '' : '(advisory) '}${k.name}: ${k.status}${k.rationale ? ` — ${k.rationale}` : ''}`)
    .join('\n')
  if (p.blocking.length === 0) return <span title={title || `all mandatory checks passed (${p.policy})`} className="text-[11px] text-muted">none</span>
  return (
    <div className="flex flex-wrap gap-1" title={title}>
      {p.blocking.map((b) => (
        <Badge key={b.name} tone={b.status === 'failed' ? 'danger' : 'warn'}>
          {b.name.replace(/_/g, ' ')}: {b.status}
        </Badge>
      ))}
    </div>
  )
}

function PlanNotice({ inv }: { inv: Investigation }) {
  if (!inv.evaluation_plan_id) return null
  const acc = inv.test_access
  return (
    <Notice className="mt-2">
      Evaluation plan <span className="font-mono">{inv.evaluation_plan_id}</span> was stored before fitting; candidates were selected on inner folds and the
      outer test was evaluated once{acc ? ` (${acc.purpose})` : ''}.
      {acc?.purpose === 'exploratory' && ' This split was evaluated before, so these results are exploratory, not confirmatory.'}
    </Notice>
  )
}

function ScoringPolicyNotice({ inv }: { inv: Investigation }) {
  const policy = inv.scoring_policy ?? 'ucip.scoring/1'
  if (inv.corrected_from) {
    return (
      <Notice className="mt-2">
        Corrected record ({policy}), replayed from the legacy record <Link className="font-mono underline" to={`/labs/discovery?inv=${inv.corrected_from}`}>{inv.corrected_from}</Link>.
        {' '}Hypothesis statuses in the registry were not changed; {inv.conclusion_changes?.length ?? 0} conclusion(s) would change under the current policy.
      </Notice>
    )
  }
  if (policy === 'ucip.scoring/1') {
    return (
      <Notice tone="warn" className="mt-2">
        <b>Legacy scoring policy (ucip.scoring/1).</b> For dynamics, these held-out metrics included the training endpoint (the simulation&apos;s initial condition) as if it were a held-out point, which inflates R² and lowers RMSE.
        {inv.corrected_record_id ? (
          <> A corrected record exists: <Link className="font-mono underline" to={`/labs/discovery?inv=${inv.corrected_record_id}`}>{inv.corrected_record_id}</Link>.</>
        ) : (
          <> Run <code>ucip rescore-investigations</code> to replay it, or rerun the investigation.</>
        )}
      </Notice>
    )
  }
  return (
    <div className="mt-2 text-[11px] text-muted">
      Scoring policy <span className="font-mono">{policy}</span>
      {inv.forecast_origin ? ` · forecast origin t=${fmtNum(inv.forecast_origin.time)} is the initial condition and is not scored` : ''}
    </div>
  )
}

function ObservedVsPredicted({ inv, cands }: { inv: Investigation; cands: Candidate[] }) {
  // investigations store the held-out data each candidate was scored on; older records fall back to re-simulation
  return inv.holdout ? <StoredHoldoutFit holdout={inv.holdout} cands={cands} /> : <ResimulatedFit inv={inv} cands={cands} />
}

function StoredHoldoutFit({ holdout, cands }: { holdout: Holdout; cands: Candidate[] }) {
  const withPred = cands.filter((c) => c.holdout_prediction)
  const [sel, setSel] = useState(withPred.find((c) => c.family !== 'baseline')?.name ?? withPred[0]?.name ?? '')
  const c = withPred.find((x) => x.name === sel)
  const traces = useMemo(() => {
    if (!c?.holdout_prediction) return []
    const tr: Dict[] = []
    holdout.variables.forEach((v, i) => {
      const color = COLORS[i % COLORS.length]
      if (holdout.origin && typeof holdout.origin.state?.[v] === 'number') {
        tr.push({ type: 'scatter', mode: 'markers', name: `${v} forecast origin (initial condition, not scored)`, x: [holdout.origin.time], y: [holdout.origin.state[v]], marker: { size: 9, symbol: 'diamond-open', color } })
      }
      tr.push({ type: 'scatter', mode: 'markers', name: `${v} observed`, x: holdout.x, y: holdout.observed[v], marker: { size: 4, color } })
      tr.push({ type: 'scatter', mode: holdout.x_label === 'row' ? 'markers' : 'lines', name: `${v} predicted`, x: holdout.x, y: c.holdout_prediction![v], line: { color }, marker: { symbol: 'x', size: 5, color } })
    })
    return tr
  }, [c, holdout])
  if (!withPred.length) return <div className="text-xs text-muted">No candidate produced held-out predictions.</div>
  const v = (c?.validation ?? {}) as Dict
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <Select className="w-80" value={sel} onChange={(e) => setSel(e.target.value)}>
          {withPred.map((x) => <option key={x.name}>{x.name}</option>)}
        </Select>
        <span className="text-[11px] text-muted">
          held-out window exactly as validated ({scoreText(v)}{typeof v.n_scored === 'number' ? ` on ${v.n_scored} future points` : ''})
          {holdout.downsampled ? ` · chart downsampled: ${holdout.stored_points} of ${holdout.n_points} points shown; scores use all points (full-resolution evidence artifact)` : ''}
        </span>
      </div>
      <Plot data={traces} layout={{ title: { text: `Held-out observed vs predicted — ${sel}` }, xaxis: { title: { text: holdout.x_label } } }} height={360} />
    </div>
  )
}

function ResimulatedFit({ inv, cands }: { inv: Investigation; cands: Candidate[] }) {
  const req = inv.request ?? {}
  const timeCol = (req.time_column as string | null) ?? null
  const dsId = inv.dataset_id ?? (req.dataset_id as string | undefined)
  const dyn = cands.filter((c) => c.calibrated_equations || c.equations).filter((c) => c.family !== 'baseline')
  const [sel, setSel] = useState(dyn[0]?.name ?? '')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [traces, setTraces] = useState<Dict[] | null>(null)
  const [split, setSplit] = useState<number | null>(null)

  const simulate = async () => {
    setBusy(true)
    setErr(null)
    try {
      const c = dyn.find((x) => x.name === sel)
      if (!c || !dsId || !timeCol) throw new Error('needs a dataset, a time column and an equation candidate')
      const eqs = (c.calibrated_equations ?? c.equations)!
      const states = Object.keys(eqs)
      const pv = await get<{ columns: string[]; rows: (number | null)[][] }>(`/datasets/${dsId}/preview`, { n: 1000 })
      const ti = pv.columns.indexOf(timeCol)
      const rows = pv.rows.filter((r) => r[ti] !== null && states.every((s) => r[pv.columns.indexOf(s)] !== null)).sort((a, b) => Number(a[ti]) - Number(b[ti]))
      const t = rows.map((r) => Number(r[ti]))
      const obs = Object.fromEntries(states.map((s) => [s, rows.map((r) => Number(r[pv.columns.indexOf(s)]))]))
      const job = await runJob('numerical', 'ode_solve', {
        equations: eqs,
        initial_conditions: Object.fromEntries(states.map((s) => [s, obs[s][0]])),
        t_span: [t[0], t[t.length - 1]],
        n_points: Math.min(2000, Math.max(50, t.length)),
        method: 'LSODA',
        rtol: 1e-6,
        atol: 1e-9,
      })
      const out = job.result!.outputs as { t: number[]; y: Record<string, number[]> }
      const tr: Dict[] = []
      states.forEach((s, i) => {
        tr.push({ type: 'scatter', mode: 'markers', name: `${s} observed`, x: t, y: obs[s], marker: { size: 4, color: ['#3b82c4', '#e07b39', '#3aa676', '#c9485b'][i % 4] } })
        tr.push({ type: 'scatter', mode: 'lines', name: `${s} predicted`, x: out.t, y: out.y[s], line: { color: ['#3b82c4', '#e07b39', '#3aa676', '#c9485b'][i % 4] } })
      })
      const hf = Number(req.holdout_fraction ?? 0.25)
      setSplit(t[Math.max(0, Math.round(t.length * (1 - hf)) - 1)])
      setTraces(tr)
    } catch (e) {
      setErr(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  const layout = useMemo(
    () => ({
      title: { text: `Observed vs predicted — ${sel}` },
      xaxis: { title: { text: timeCol ?? 't' } },
      shapes: split !== null ? [{ type: 'line', x0: split, x1: split, yref: 'paper', y0: 0, y1: 1, line: { dash: 'dash', width: 1, color: '#8d97a3' } }] : [],
      annotations: split !== null ? [{ x: split, yref: 'paper', y: 1, text: 'train | hold-out', showarrow: false, font: { size: 10 } }] : [],
    }),
    [sel, timeCol, split],
  )
  if (!dyn.length || !timeCol)
    return <div className="text-xs text-muted">Observed-vs-predicted trajectories are available for dynamics investigations with equation candidates (time column required).</div>
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <Select className="w-80" value={sel} onChange={(e) => setSel(e.target.value)}>
          {dyn.map((c) => <option key={c.name}>{c.name}</option>)}
        </Select>
        <Button variant="outline" loading={busy} onClick={() => void simulate()}>
          Simulate from first observation
        </Button>
        <span className="text-[11px] text-muted">older record without stored predictions: re-simulated with numerical.ode_solve from the recorded (calibrated) equations</span>
      </div>
      <ErrorBox error={err} />
      {traces && <Plot data={traces} layout={layout} height={360} />}
    </div>
  )
}

function InvestigationView({ id }: { id: string }) {
  const q = useQuery({
    queryKey: ['investigation', id],
    queryFn: () => get<Investigation>(`/discovery/runs/${id}`),
    refetchInterval: (query) => (query.state.data && !RUNNING.has(query.state.data.status) ? false : 1500),
  })
  const hyps = useQuery({
    queryKey: ['inv-hyps', id, q.data?.hypothesis_ids?.join(',')],
    queryFn: () => Promise.all((q.data?.hypothesis_ids ?? []).map((h) => get<Dict>(`/hypotheses/${h}`))),
    enabled: !!q.data?.hypothesis_ids?.length,
  })
  const inv = q.data
  const cands = useMemo(() => inv?.candidates ?? [], [inv])
  const scatter = useMemo(() => {
    const pts = cands.filter((c) => typeof c.complexity === 'number' && typeof scoreOf(c.validation) === 'number')
    return [
      {
        type: 'scatter',
        mode: 'markers+text',
        x: pts.map((c) => c.complexity),
        y: pts.map((c) => scoreOf(c.validation)),
        text: pts.map((c) => c.name),
        textposition: 'top center',
        textfont: { size: 9 },
        marker: { size: 10, color: pts.map((c) => (c.family === 'baseline' ? '#8d97a3' : c.status === 'provisionally_supported' ? '#3aa676' : '#3b82c4')) },
        hovertemplate: '%{text}<br>complexity %{x}<br>hold-out score %{y:.4g}<extra></extra>',
      },
    ]
  }, [cands])
  const scLayout = useMemo(() => ({ title: { text: 'Complexity vs hold-out error (lower-left is better)' }, xaxis: { title: { text: 'complexity (terms)' } }, yaxis: { title: { text: 'hold-out error (RMSE, or normalised RMSE for several states)' }, type: 'log' } }), [])

  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  if (!inv) return null
  return (
    <div className="space-y-3">
      <Card
        title={inv.question}
        subtitle={
          <span className="font-mono">
            {inv.id} · started {fmtTime(inv.started_at ?? inv.created_at)} {inv.ended_at ? `· ended ${fmtTime(inv.ended_at)}` : ''} · {inv.jobs?.length ?? 0} jobs
          </span>
        }
        actions={<StatusBadge status={inv.status} />}
      >
        <StageStepper inv={inv} />
        <ScoringPolicyNotice inv={inv} />
        <PlanNotice inv={inv} />
        {inv.error && <ErrorBox className="mt-2" error={inv.error} title="Investigation failed" />}
      </Card>
      <Tabs
        tabs={[
          { id: 'evidence', label: 'Evidence' },
          { id: 'cands', label: `Candidates (${cands.length})` },
          { id: 'fit', label: 'Observed vs predicted' },
          { id: 'hyp', label: `Hypotheses (${inv.hypothesis_ids?.length ?? 0})` },
          { id: 'report', label: 'Report' },
          { id: 'raw', label: 'Raw record' },
        ]}
      >
        <TabPanel id="evidence">
          {RUNNING.has(inv.status) ? <EmptyState title="Evidence appears when the investigation finishes" /> : <EvidencePanel runId={inv.id} />}
        </TabPanel>
        <TabPanel id="cands">
          {cands.length === 0 ? (
            <EmptyState title={RUNNING.has(inv.status) ? 'Candidates appear after the mechanism and comparison stages' : 'No candidates were produced'} />
          ) : (
            <div className="space-y-3">
              <Table>
                <thead>
                  <tr>
                    <Th>Candidate</Th>
                    <Th>Equation(s)</Th>
                    <Th>Complexity</Th>
                    <Th>Hold-out score</Th>
                    <Th>Hold-out R²</Th>
                    <Th>Skill vs baseline</Th>
                    <Th>Residual dependence</Th>
                    <Th>Blocking checks</Th>
                    <Th>Status</Th>
                  </tr>
                </thead>
                <tbody>
                  {cands.map((c) => (
                    <tr key={c.name}>
                      <Td className="min-w-40">
                        <div className="font-medium">{c.name}</div>
                        <div className="text-[11px] text-muted">
                          {c.family} · {c.kind}
                        </div>
                      </Td>
                      <Td className="max-w-xl whitespace-nowrap">
                        {candidateTex(c).map((t, i) => (
                          <div key={i} className="py-0.5">
                            <Latex expr={t} display={false} className="text-[13px]" />
                          </div>
                        ))}
                        {c.calibrated_equations && <Badge tone="info">calibrated</Badge>}
                      </Td>
                      <Td mono>{fmtNum(c.complexity)}</Td>
                      <Td mono>
                        <span title={perStateTitle(c.validation)}>{scoreText(c.validation)}</span>
                      </Td>
                      <Td mono>
                        <span title={String(c.validation?.holdout_r2_reason ?? '')}>{c.validation?.holdout_r2 == null && c.validation?.holdout_r2_reason ? 'undefined' : fmtNum(c.validation?.holdout_r2 as number | undefined)}</span>
                      </Td>
                      <Td mono>
                        <span title={String(c.validation?.skill_reason ?? '')}>{fmtNum(c.validation?.skill_vs_baseline as number | undefined)}</span>
                      </Td>
                      <Td>{depBadge(c.validation)}</Td>
                      <Td className="max-w-xs">{promotionCell(c)}</Td>
                      <Td>{c.status ? <StatusBadge status={c.status} /> : <Badge tone="muted">{c.family === 'baseline' ? 'baseline' : '—'}</Badge>}</Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
              <Card>
                <Plot data={scatter} layout={scLayout} height={340} />
              </Card>
              <Notice>Criteria are reported separately (predictive skill, complexity, stability); no single confidence percentage is computed. Statuses come from automated held-out validation only.</Notice>
            </div>
          )}
        </TabPanel>
        <TabPanel id="fit">
          <ObservedVsPredicted inv={inv} cands={cands} />
        </TabPanel>
        <TabPanel id="hyp">
          {hyps.isLoading && <Loading />}
          <ErrorBox error={hyps.error} />
          {(hyps.data ?? []).length === 0 && !hyps.isLoading && <div className="text-xs text-muted">No hypotheses recorded yet.</div>}
          <div className="space-y-2">
            {(hyps.data ?? []).map((h) => (
              <div key={String(h.id)} className="rounded border border-line p-2 text-xs">
                <div className="flex items-start justify-between gap-2">
                  <div>{String(h.statement)}</div>
                  <StatusBadge status={String(h.status)} />
                </div>
                <div className="mt-1 text-[11px] text-muted">
                  <span className="font-mono">{String(h.id)}</span> · origin {String(h.origin)} · evidence:{' '}
                  {((h.evidence as Dict[]) ?? []).map((e, i) => (
                    <Badge key={i} tone={e.kind === 'supporting' ? 'ok' : e.kind === 'contradicting' ? 'danger' : 'warn'} className="mr-1">
                      {String(e.kind)}
                    </Badge>
                  ))}
                </div>
                {((h.falsification_criteria as string[]) ?? []).length > 0 && <div className="mt-1 text-[11px] text-muted">Falsified if: {(h.falsification_criteria as string[]).join('; ')}</div>}
              </div>
            ))}
          </div>
        </TabPanel>
        <TabPanel id="report">
          {inv.report_markdown ? (
            <Card actions={<a className="text-xs text-accent" href={`/api/v1/reports/${inv.id}`} target="_blank" rel="noreferrer">raw markdown ↗</a>}>
              <Markdown source={inv.report_markdown} />
            </Card>
          ) : (
            <div className="text-xs text-muted">The report is generated in the final stage.</div>
          )}
        </TabPanel>
        <TabPanel id="raw">
          <JsonTree value={inv} defaultOpen={1} />
        </TabPanel>
      </Tabs>
    </div>
  )
}

function ColumnChips({ cols, value, onChange }: { cols: string[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <div className="flex flex-wrap gap-1">
      {cols.map((c) => (
        <button key={c} type="button" onClick={() => onChange(value.includes(c) ? value.filter((x) => x !== c) : [...value, c])} className={cx('cursor-pointer rounded border px-1.5 font-mono text-[11px]', value.includes(c) ? 'border-accent bg-accent/15' : 'border-line text-muted hover:text-fg')}>
          {c}
        </button>
      ))}
      {cols.length === 0 && <span className="text-[11px] text-muted">select a dataset</span>}
    </div>
  )
}

const lines = (s: string) => s.split('\n').map((x) => x.trim()).filter(Boolean)

export default function DiscoveryLab() {
  const qc = useQueryClient()
  const [f, setF] = useState({ question: '', dataset: '', objective: 'auto', targets: [] as string[], features: [] as string[], time: '', holdout: '0.25', degree: '2', budget: '600', seed: '0', domain: '', constraints: '', hypotheses: '', literature: '' })
  const ds = useDataset(f.dataset || undefined)
  const cols = ds.data?.schema?.map((c) => c.name) ?? []
  const [sp] = useSearchParams()
  const [sel, setSel] = useState<string | null>(sp.get('inv'))
  const invParam = sp.get('inv')
  useEffect(() => {
    if (invParam) setSel(invParam) // follow links between legacy and corrected records
  }, [invParam])
  const runs = useQuery({ queryKey: ['investigations'], queryFn: () => get<{ id: string; question: string; status: string; created_at: string; stage: string | null; scoring_policy?: string; corrected_record_id?: string | null; corrected_from?: string | null }[]>('/discovery/runs'), refetchInterval: 5000 })
  const submit = useMutation({
    mutationFn: () =>
      post<Investigation>('/discovery/investigate', {
        question: f.question,
        dataset_id: f.dataset || null,
        objective: f.objective,
        target_columns: f.targets.length ? f.targets : null,
        feature_columns: f.features.length ? f.features : null,
        time_column: f.time || null,
        holdout_fraction: Number(f.holdout),
        max_polynomial_degree: Number(f.degree),
        budget_s: Number(f.budget),
        seed: Number(f.seed) || 0,
        domain: f.domain || null,
        known_constraints: lines(f.constraints),
        existing_hypotheses: lines(f.hypotheses),
        literature: lines(f.literature),
      }),
    onSuccess: (r) => {
      setSel(r.id)
      void qc.invalidateQueries({ queryKey: ['investigations'] })
    },
  })

  return (
    <div>
      <PageHeader
        title="Discovery Laboratory"
        subtitle="Question-driven investigation pipeline: profiling → structure → patterns → mechanism discovery → calibration → simulation → held-out validation → comparison → report. Every stage calls registered engines and is recorded as jobs."
      />
      <Tabs tabs={[{ id: 'inv', label: 'Investigations' }, { id: 'engines', label: 'Discovery engines' }]}>
        <TabPanel id="inv" keep>
          <div className="grid gap-3 xl:grid-cols-[340px_minmax(0,1fr)]">
            <div className="space-y-3">
              <Card title="New investigation">
                <div className="space-y-2">
                  <Field label="Research question">
                    <Textarea rows={2} value={f.question} placeholder="e.g. What dynamical law governs the predator–prey oscillations?" onChange={(e) => setF({ ...f, question: e.target.value })} />
                  </Field>
                  <Field label="Dataset">
                    <DatasetSelect value={f.dataset} onChange={(id) => setF({ ...f, dataset: id, targets: [], features: [], time: '' })} />
                  </Field>
                  <div className="grid grid-cols-2 gap-2">
                    <Field label="Objective">
                      <Select value={f.objective} onChange={(e) => setF({ ...f, objective: e.target.value })}>
                        {['auto', 'dynamics', 'relationship', 'structure'].map((o) => <option key={o}>{o}</option>)}
                      </Select>
                    </Field>
                    <Field label="Time column">
                      <Select value={f.time} onChange={(e) => setF({ ...f, time: e.target.value })}>
                        <option value="">—</option>
                        {cols.map((c) => <option key={c}>{c}</option>)}
                      </Select>
                    </Field>
                  </div>
                  <Field label="Target columns" hint="dynamics: state variables · relationship: [target]">
                    <ColumnChips cols={cols} value={f.targets} onChange={(v) => setF({ ...f, targets: v })} />
                  </Field>
                  <Field label="Feature columns (relationship)">
                    <ColumnChips cols={cols} value={f.features} onChange={(v) => setF({ ...f, features: v })} />
                  </Field>
                  <div className="grid grid-cols-4 gap-2">
                    <Field label="Hold-out"><Input className="font-mono" value={f.holdout} onChange={(e) => setF({ ...f, holdout: e.target.value })} /></Field>
                    <Field label="Max degree"><Input className="font-mono" value={f.degree} onChange={(e) => setF({ ...f, degree: e.target.value })} /></Field>
                    <Field label="Budget (s)"><Input className="font-mono" value={f.budget} onChange={(e) => setF({ ...f, budget: e.target.value })} /></Field>
                    <Field label="Seed"><Input className="font-mono" value={f.seed} onChange={(e) => setF({ ...f, seed: e.target.value })} /></Field>
                  </div>
                  <Field label="Domain (optional)"><Input value={f.domain} onChange={(e) => setF({ ...f, domain: e.target.value })} /></Field>
                  <Field label="Known constraints (one per line)"><Textarea rows={2} value={f.constraints} onChange={(e) => setF({ ...f, constraints: e.target.value })} /></Field>
                  <Field label="Existing hypotheses (one per line)"><Textarea rows={2} value={f.hypotheses} onChange={(e) => setF({ ...f, hypotheses: e.target.value })} /></Field>
                  <Field label="Literature (user-supplied, recorded not fetched)"><Textarea rows={2} value={f.literature} onChange={(e) => setF({ ...f, literature: e.target.value })} /></Field>
                  <Button variant="primary" className="w-full" disabled={f.question.trim().length < 3 || !f.dataset} loading={submit.isPending} onClick={() => submit.mutate()}>
                    Start investigation
                  </Button>
                  <ErrorBox error={submit.error} />
                </div>
              </Card>
              <Card title="Investigations" bodyClassName="p-0">
                {runs.isLoading && <Loading />}
                <ErrorBox error={runs.error} className="m-2" />
                {runs.data && runs.data.length === 0 && <div className="p-3 text-xs text-muted">None yet.</div>}
                {runs.data && runs.data.length > 0 && (
                  <Table className="rounded-none border-0" maxHeight={360}>
                    <tbody>
                      {runs.data.map((r) => (
                        <Tr key={r.id} onClick={() => setSel(r.id)} selected={r.id === sel}>
                          <Td>
                            <div className="line-clamp-2 text-xs">{r.question}</div>
                            <div className="font-mono text-[10px] text-muted">
                              {r.id} · {fmtTime(r.created_at)}
                            </div>
                          </Td>
                          <Td>
                            <StatusBadge status={r.status} />
                            {r.stage && RUNNING.has(r.status) && <div className="text-[10px] text-muted">{r.stage}</div>}
                            {r.scoring_policy === 'ucip.scoring/1' && <Badge tone="warn" className="mt-0.5" title="metrics computed under the legacy scoring policy">legacy scoring</Badge>}
                            {r.corrected_from && <Badge tone="info" className="mt-0.5">corrected</Badge>}
                          </Td>
                        </Tr>
                      ))}
                    </tbody>
                  </Table>
                )}
              </Card>
            </div>
            <div className="min-w-0">{sel ? <InvestigationView key={sel} id={sel} /> : <EmptyState title="Select or start an investigation">Pick a dataset and ask a question; stage-by-stage progress, candidate equations, validation and the report appear here.</EmptyState>}</div>
          </div>
        </TabPanel>
        <TabPanel id="engines" keep>
          <LabLauncher targets={TARGETS} title="Discovery engines" />
          <div className="mt-2 text-xs text-muted">
            Hypotheses produced by investigations are tracked in the <Link to="/research" className="text-accent">Research Workspace</Link>.
          </div>
        </TabPanel>
      </Tabs>
    </div>
  )
}
