import { useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { del, get, post } from '../lib/api'
import { autoBind } from '../lib/autobind'
import { fmtBytes, fmtNum, fmtPct, fmtTime } from '../lib/format'
import { useDataset } from '../lib/queries'
import type { AlgorithmDetail, Dataset, Dict } from '../lib/types'
import { JsonBlock, JsonTree } from '../components/JsonTree'
import { Plot } from '../components/Plot'
import { CorrelationHeatmap } from '../components/CorrelationHeatmap'
import { RunAlgorithm } from '../components/RunAlgorithm'
import {
  Badge,
  Button,
  Card,
  CopyButton,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  KV,
  List,
  Loading,
  Notice,
  PageHeader,
  Select,
  StatusBadge,
  TabPanel,
  Table,
  Tabs,
  Td,
  Th,
  cx,
} from '../components/ui'

/* --------------------------------------------------------------- profile */

function Histogram({ col }: { col: NonNullable<NonNullable<Dataset['profile']>['columns']>[number] }) {
  const data = useMemo(() => {
    if (col.histogram) {
      const { counts, edges } = col.histogram
      const mids = counts.map((_, i) => (edges[i] + edges[i + 1]) / 2)
      const widths = counts.map((_, i) => edges[i + 1] - edges[i])
      return [{ type: 'bar', x: mids, y: counts, width: widths, marker: { color: '#3b82c4' }, hovertemplate: '%{x:.4g}: %{y}<extra></extra>' }]
    }
    if (col.top_values) {
      const e = Object.entries(col.top_values)
      return [{ type: 'bar', x: e.map((x) => x[0]), y: e.map((x) => x[1]), marker: { color: '#e07b39' } }]
    }
    return []
  }, [col])
  const layout = useMemo(() => ({ title: { text: col.name }, margin: { t: 28, l: 36, r: 8, b: 28 }, showlegend: false, bargap: 0.02 }), [col.name])
  if (!data.length) return <div className="p-2 text-xs text-muted">{col.name}: no distribution summary</div>
  return <Plot data={data} layout={layout} height={170} />
}

function Profile({ ds }: { ds: Dataset }) {
  const p = ds.profile
  const cols = p?.columns ?? []
  const missData = useMemo(() => {
    const m = ds.missingness ?? Object.fromEntries(cols.map((c) => [c.name, c.missing_frac ?? 0]))
    const e = Object.entries(m)
    return [{ type: 'bar', x: e.map((x) => x[0]), y: e.map((x) => x[1]), marker: { color: '#c9485b' }, hovertemplate: '%{x}: %{y:.1%}<extra></extra>' }]
  }, [ds, cols])
  const missLayout = useMemo(() => ({ title: { text: 'Missingness (fraction of rows)' }, yaxis: { tickformat: '.0%', rangemode: 'tozero' } }), [])
  if (!p) return <EmptyState title="No profile">This dataset modality is not profiled as a table.</EmptyState>
  const leakage = [...(p.potential_leakage ?? []), ...(ds.quality?.leakage_warnings ?? [])]
  return (
    <div className="space-y-3">
      <div className="grid gap-2 sm:grid-cols-4">
        <Card>
          <div className="text-[11px] text-muted uppercase">Rows × columns</div>
          <div className="font-mono text-lg">
            {fmtNum(p.n_rows)} × {fmtNum(p.n_columns)}
          </div>
        </Card>
        <Card>
          <div className="text-[11px] text-muted uppercase">Completeness</div>
          <div className="font-mono text-lg">{fmtPct(p.completeness)}</div>
        </Card>
        <Card>
          <div className="text-[11px] text-muted uppercase">Duplicate rows</div>
          <div className="font-mono text-lg">{fmtNum(p.duplicate_rows)}</div>
        </Card>
        <Card>
          <div className="text-[11px] text-muted uppercase">Modality hints</div>
          <div className="mt-1 flex flex-wrap gap-1">{(p.modality_hints ?? []).length ? p.modality_hints!.map((h) => <Badge key={h}>{h}</Badge>) : '—'}</div>
        </Card>
      </div>
      {leakage.length > 0 && (
        <Notice tone="warn">
          <div className="mb-1 font-semibold">Potential leakage</div>
          <List items={leakage.map((l) => (typeof l === 'string' ? l : JSON.stringify(l)))} />
        </Notice>
      )}
      <Card title="Schema & column statistics" bodyClassName="p-0">
        <Table className="rounded-none border-0" maxHeight={420}>
          <thead>
            <tr>
              <Th>Column</Th>
              <Th>Type</Th>
              <Th>Missing</Th>
              <Th>Unique</Th>
              <Th>Mean</Th>
              <Th>Std</Th>
              <Th>Min</Th>
              <Th>Median</Th>
              <Th>Max</Th>
              <Th>Skew</Th>
              <Th>IQR outliers</Th>
              <Th>Unit</Th>
            </tr>
          </thead>
          <tbody>
            {cols.map((c) => (
              <tr key={c.name}>
                <Td mono>{c.name}</Td>
                <Td>
                  <Badge tone="muted">{c.kind ?? c.dtype}</Badge> <span className="font-mono text-[11px] text-muted">{c.dtype}</span>
                  {c.monotonic && <Badge tone="info" className="ml-1">monotonic</Badge>}
                </Td>
                <Td mono>
                  {fmtNum(c.missing)} ({fmtPct(c.missing_frac)})
                </Td>
                <Td mono>{fmtNum(c.unique)}</Td>
                <Td mono>{fmtNum(c.mean)}</Td>
                <Td mono>{fmtNum(c.std)}</Td>
                <Td mono>{fmtNum(c.min)}</Td>
                <Td mono>{fmtNum(c.median)}</Td>
                <Td mono>{fmtNum(c.max)}</Td>
                <Td mono>{fmtNum(c.skew, 3)}</Td>
                <Td mono>{c.outliers_iqr !== undefined ? fmtNum(c.outliers_iqr) : '—'}</Td>
                <Td className="text-xs">{ds.units?.[c.name] ?? ds.schema?.find((s) => s.name === c.name)?.unit ?? '—'}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      </Card>
      <div className="grid gap-3 xl:grid-cols-2">
        <Card title="Missingness">
          <Plot data={missData} layout={missLayout} height={260} />
        </Card>
        <Card title="Correlation heatmap">
          {p.correlation && p.correlation.columns.length > 1 ? (
            <CorrelationHeatmap corr={p.correlation} height={300} />
          ) : (
            <div className="text-xs text-muted">Needs at least two numeric columns.</div>
          )}
        </Card>
      </div>
      <Card title="Distributions">
        <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
          {cols.slice(0, 40).map((c) => (
            <div key={c.name} className="rounded border border-line/70">
              <Histogram col={c} />
            </div>
          ))}
        </div>
        {cols.length > 40 && <div className="mt-2 text-xs text-muted">Showing the first 40 of {cols.length} columns.</div>}
      </Card>
    </div>
  )
}

/* ------------------------------------------------------------- transforms */

type Op = { op: string; [k: string]: unknown }
const OPS = ['dropna', 'fillna', 'select', 'drop', 'rename', 'filter', 'standardize', 'sort', 'head']

function ColumnMulti({ cols, value, onChange }: { cols: string[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <div className="flex flex-wrap gap-1">
      {cols.map((c) => (
        <button
          type="button"
          key={c}
          onClick={() => onChange(value.includes(c) ? value.filter((x) => x !== c) : [...value, c])}
          className={cx('cursor-pointer rounded border px-1.5 font-mono text-[11px]', value.includes(c) ? 'border-accent bg-accent/15' : 'border-line text-muted hover:text-fg')}
        >
          {c}
        </button>
      ))}
    </div>
  )
}

function OpEditor({ op, cols, onChange }: { op: Op; cols: string[]; onChange: (o: Op) => void }) {
  const arr = (k: string) => (Array.isArray(op[k]) ? (op[k] as string[]) : [])
  switch (op.op) {
    case 'dropna':
    case 'select':
    case 'drop':
    case 'standardize':
      return (
        <Field label={op.op === 'dropna' || op.op === 'standardize' ? 'Columns (empty = all applicable)' : 'Columns'}>
          <ColumnMulti cols={cols} value={arr('columns')} onChange={(v) => onChange({ ...op, columns: v.length ? v : undefined })} />
        </Field>
      )
    case 'fillna':
      return (
        <div className="space-y-2">
          <ColumnMulti cols={cols} value={arr('columns')} onChange={(v) => onChange({ ...op, columns: v.length ? v : undefined })} />
          <div className="flex gap-2">
            <Select className="w-32" value={String(op.method ?? 'value')} onChange={(e) => onChange({ ...op, method: e.target.value })}>
              {['value', 'mean', 'median', 'ffill'].map((m) => (
                <option key={m}>{m}</option>
              ))}
            </Select>
            {(op.method ?? 'value') === 'value' && (
              <Input className="w-32 font-mono" placeholder="0" value={String(op.value ?? '')} onChange={(e) => onChange({ ...op, value: e.target.value === '' ? undefined : isNaN(Number(e.target.value)) ? e.target.value : Number(e.target.value) })} />
            )}
          </div>
        </div>
      )
    case 'rename': {
      const m = (op.mapping as Record<string, string>) ?? {}
      return (
        <div className="space-y-1">
          {cols.map((c) => (
            <div key={c} className="flex items-center gap-2">
              <span className="w-32 truncate font-mono text-xs">{c}</span>→
              <Input
                className="h-7 w-48 font-mono"
                placeholder="(unchanged)"
                value={m[c] ?? ''}
                onChange={(e) => {
                  const nm = { ...m }
                  if (e.target.value) nm[c] = e.target.value
                  else delete nm[c]
                  onChange({ ...op, mapping: nm })
                }}
              />
            </div>
          ))}
        </div>
      )
    }
    case 'filter':
      return (
        <div className="flex flex-wrap gap-2">
          <Select className="w-40" value={String(op.column ?? '')} onChange={(e) => onChange({ ...op, column: e.target.value })}>
            <option value="">column…</option>
            {cols.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </Select>
          <Select className="w-20" value={String(op.cmp ?? '>')} onChange={(e) => onChange({ ...op, cmp: e.target.value })}>
            {['==', '!=', '>', '>=', '<', '<='].map((c) => (
              <option key={c}>{c}</option>
            ))}
          </Select>
          <Input className="w-40 font-mono" value={String(op.value ?? '')} onChange={(e) => onChange({ ...op, value: e.target.value === '' || isNaN(Number(e.target.value)) ? e.target.value : Number(e.target.value) })} />
        </div>
      )
    case 'sort':
      return (
        <Select className="w-48" value={String(op.by ?? '')} onChange={(e) => onChange({ ...op, by: e.target.value })}>
          <option value="">sort by…</option>
          {cols.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </Select>
      )
    case 'head':
      return <Input className="w-32 font-mono" value={String(op.n ?? '')} onChange={(e) => onChange({ ...op, n: Number(e.target.value) || 0 })} placeholder="n rows" />
    default:
      return null
  }
}

function Transforms({ ds }: { ds: Dataset }) {
  const cols = ds.schema?.map((c) => c.name) ?? []
  const [ops, setOps] = useState<Op[]>([])
  const [add, setAdd] = useState('dropna')
  const nav = useNavigate()
  const qc = useQueryClient()
  const apply = useMutation({
    mutationFn: () => post<Dataset>(`/datasets/${ds.id}/transform`, { operations: ops.map((o) => Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined))) }),
    onSuccess: (d) => {
      void qc.invalidateQueries({ queryKey: ['datasets'] })
      nav(`/datasets/${d.id}`)
    },
  })
  return (
    <div className="grid gap-3 xl:grid-cols-[minmax(0,1fr)_360px]">
      <Card title="Declarative transformation pipeline" subtitle="Operations are applied in order and produce a new dataset version linked to this one. No code is executed.">
        {ops.length === 0 && <div className="mb-2 text-xs text-muted">No operations yet — add one below.</div>}
        <ol className="space-y-2">
          {ops.map((o, i) => (
            <li key={i} className="rounded border border-line p-2">
              <div className="mb-2 flex items-center gap-2">
                <span className="font-mono text-xs text-muted">{i + 1}.</span>
                <Badge tone="accent">{o.op}</Badge>
                <span className="ml-auto flex gap-1">
                  <Button size="sm" variant="ghost" disabled={i === 0} onClick={() => setOps(ops.map((x, j) => (j === i - 1 ? ops[i] : j === i ? ops[i - 1] : x)))}>
                    ↑
                  </Button>
                  <Button size="sm" variant="ghost" onClick={() => setOps(ops.filter((_, j) => j !== i))}>
                    remove
                  </Button>
                </span>
              </div>
              <OpEditor op={o} cols={cols} onChange={(n) => setOps(ops.map((x, j) => (j === i ? n : x)))} />
            </li>
          ))}
        </ol>
        <div className="mt-3 flex gap-2">
          <Select className="w-40" value={add} onChange={(e) => setAdd(e.target.value)}>
            {OPS.map((o) => (
              <option key={o}>{o}</option>
            ))}
          </Select>
          <Button variant="outline" onClick={() => setOps([...ops, { op: add, ...(add === 'fillna' ? { method: 'mean' } : add === 'filter' ? { cmp: '>' } : {}) }])}>
            Add operation
          </Button>
          <Button variant="primary" className="ml-auto" disabled={!ops.length} loading={apply.isPending} onClick={() => apply.mutate()}>
            Apply → new version
          </Button>
        </div>
        <ErrorBox error={apply.error} className="mt-2" />
      </Card>
      <Card title="Operations JSON">
        <JsonBlock value={{ operations: ops }} />
      </Card>
    </div>
  )
}

/* ---------------------------------------------------------------- lineage */

interface Versions {
  lineage: { id: string; version: number; transformations: unknown; created_at: string }[]
  children: { id: string; version: number }[]
}

function Lineage({ ds }: { ds: Dataset }) {
  const q = useQuery({ queryKey: ['dataset-versions', ds.id], queryFn: () => get<Versions>(`/datasets/${ds.id}/versions`) })
  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  const v = q.data!
  return (
    <div className="space-y-3">
      <Card title="Lineage (this version → origin)">
        <ol className="relative space-y-3 border-l border-line pl-4">
          {v.lineage.map((l) => (
            <li key={l.id} className="relative">
              <span className={cx('absolute top-1 -left-[21px] h-2.5 w-2.5 rounded-full border-2', l.id === ds.id ? 'border-accent bg-accent' : 'border-line bg-panel')} />
              <div className="flex items-center gap-2 text-xs">
                <Link to={`/datasets/${l.id}`} className="font-mono hover:text-accent">
                  {l.id}
                </Link>
                <Badge>v{l.version}</Badge>
                <span className="text-muted">{fmtTime(l.created_at)}</span>
              </div>
              {l.transformations && (Array.isArray(l.transformations) ? l.transformations.length > 0 : true) ? (
                <div className="mt-1">
                  <JsonTree value={l.transformations} defaultOpen={3} />
                </div>
              ) : (
                <div className="text-[11px] text-muted">original upload</div>
              )}
            </li>
          ))}
        </ol>
      </Card>
      <Card title="Derived versions">
        {v.children.length ? (
          <ul className="space-y-1 text-xs">
            {v.children.map((c) => (
              <li key={c.id}>
                <Link to={`/datasets/${c.id}`} className="font-mono hover:text-accent">
                  {c.id}
                </Link>{' '}
                <Badge>v{c.version}</Badge>
              </li>
            ))}
          </ul>
        ) : (
          <div className="text-xs text-muted">No versions derived from this one. Use the Transform tab to create one.</div>
        )}
      </Card>
    </div>
  )
}

/* ---------------------------------------------------------------- methods */

const OBJECTIVES = ['', 'explore', 'forecast', 'classify', 'regress', 'cluster', 'causal', 'discover_equations', 'network_analysis', 'anomaly', 'simulate', 'optimize', 'uncertainty', 'complexity', 'spatial', 'signal']

interface Recommendation {
  objectives: string[]
  detection_reasons: string[]
  recommendations: { objective: string; engine_id: string; algorithm_id: string; reason: string; assumptions: string[]; status: string }[]
  rejected: { engine_id: string; reason: string }[]
  preprocessing: { step: string; columns?: string[]; reason: string }[]
  validation: string[]
  warnings: string[]
  method: string
}

function Methods({ ds }: { ds: Dataset }) {
  const [objective, setObjective] = useState('')
  const [target, setTarget] = useState('')
  const [launch, setLaunch] = useState<{ engine: string; alg: string; inputs: Dict } | null>(null)
  const rec = useMutation({ mutationFn: () => post<Recommendation>('/recommend', { dataset_id: ds.id, objective: objective || null }) })
  const open = async (engine: string, alg: string) => {
    let inputs: Dict = {}
    try {
      const d = await get<AlgorithmDetail>(`/engines/${engine}/algorithms/${alg}`)
      inputs = autoBind(d.input_schema, ds, target || undefined)
    } catch {
      /* fall back to an unbound form */
    }
    setLaunch({ engine, alg, inputs })
  }
  const r = rec.data
  const cols = ds.schema ?? []
  return (
    <div className="space-y-3">
      <Card title="Method recommendation" subtitle="Deterministic rules over the dataset profile and the live registry — a starting point, not an oracle.">
        <div className="flex flex-wrap items-end gap-2">
          <Field label="Objective">
            <Select className="w-52" value={objective} onChange={(e) => setObjective(e.target.value)}>
              {OBJECTIVES.map((o) => (
                <option key={o} value={o}>
                  {o || 'auto-detect from profile'}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Target column (optional)">
            <Select className="w-44" value={target} onChange={(e) => setTarget(e.target.value)}>
              <option value="">—</option>
              {cols.map((c) => (
                <option key={c.name}>{c.name}</option>
              ))}
            </Select>
          </Field>
          <Button variant="primary" loading={rec.isPending} onClick={() => rec.mutate()}>
            Recommend methods
          </Button>
        </div>
        <ErrorBox error={rec.error} className="mt-2" />
        {r && (
          <div className="mt-3 space-y-3">
            <div className="text-xs text-muted">
              Objectives: {r.objectives.join(', ')} {r.detection_reasons.length > 0 && `(${r.detection_reasons.join('; ')})`} · {r.method}
            </div>
            {r.recommendations.length === 0 ? (
              <Notice tone="warn">No registered engine currently provides an algorithm for this objective.</Notice>
            ) : (
              <Table>
                <thead>
                  <tr>
                    <Th>Objective</Th>
                    <Th>Engine · algorithm</Th>
                    <Th>Status</Th>
                    <Th>Why</Th>
                    <Th>Assumptions</Th>
                    <Th />
                  </tr>
                </thead>
                <tbody>
                  {r.recommendations.map((x, i) => (
                    <tr key={i}>
                      <Td className="text-xs">{x.objective}</Td>
                      <Td mono>
                        {x.engine_id}.{x.algorithm_id}
                      </Td>
                      <Td>
                        <StatusBadge status={x.status} />
                      </Td>
                      <Td className="text-xs">{x.reason}</Td>
                      <Td className="max-w-xs text-[11px] text-muted">{x.assumptions.join('; ') || '—'}</Td>
                      <Td>
                        <Button size="sm" variant="outline" onClick={() => void open(x.engine_id, x.algorithm_id)}>
                          Launch with dataset
                        </Button>
                      </Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            )}
            <div className="grid gap-3 lg:grid-cols-3">
              <Card title="Preprocessing">
                <List items={r.preprocessing.map((p) => `${p.step}${p.columns ? ` (${p.columns.join(', ')})` : ''}: ${p.reason}`)} empty="None suggested." />
              </Card>
              <Card title="Validation strategy">
                <List items={r.validation} empty="—" />
              </Card>
              <Card title="Warnings & rejected">
                <List items={[...r.warnings, ...r.rejected.map((x) => `${x.engine_id}: ${x.reason}`)]} empty="None." />
              </Card>
            </div>
          </div>
        )}
      </Card>
      <Card title="Reference snippets" subtitle="Paste into any JSON input, or use “+ dataset ref” in a form.">
        <div className="flex flex-wrap gap-1.5">
          {[`dataset:${ds.id}`, ...cols.map((c) => `dataset:${ds.id}#${c.name}`)].map((ref) => (
            <span key={ref} className="inline-flex items-center rounded border border-line bg-panel-2 pl-1.5 font-mono text-[11px]">
              {ref.includes('#') ? ref.split('#')[1] : 'whole table'}
              <CopyButton text={JSON.stringify({ $ref: ref })} label="copy" />
            </span>
          ))}
        </div>
      </Card>
      {launch && (
        <RunAlgorithm
          key={`${launch.engine}.${launch.alg}.${JSON.stringify(launch.inputs)}`}
          engineId={launch.engine}
          algorithmId={launch.alg}
          initialInputs={launch.inputs}
          title={`Run ${launch.engine}.${launch.alg} on ${ds.name}`}
        />
      )}
    </div>
  )
}

/* ------------------------------------------------------------------- page */

export default function DatasetDetail() {
  const { id } = useParams()
  const { data: ds, isLoading, error } = useDataset(id)
  const nav = useNavigate()
  const qc = useQueryClient()
  const preview = useQuery({
    queryKey: ['dataset-preview', id],
    queryFn: () => get<{ modality: string; columns?: string[]; rows?: unknown[][]; [k: string]: unknown }>(`/datasets/${id}/preview`, { n: 200 }),
    enabled: !!id,
  })
  const remove = useMutation({
    mutationFn: () => del(`/datasets/${id}`),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['datasets'] })
      nav('/datasets')
    },
  })
  if (isLoading) return <Loading />
  if (error) return <ErrorBox error={error} />
  if (!ds) return null
  return (
    <div>
      <div className="mb-1 text-xs text-muted">
        <Link to="/datasets" className="hover:text-accent">
          Datasets
        </Link>{' '}
        / {ds.id}
      </div>
      <PageHeader
        title={
          <span className="flex items-center gap-2">
            {ds.name} <Badge>v{ds.version ?? 1}</Badge> <Badge tone="muted">{ds.modality}</Badge>
          </span>
        }
        subtitle={ds.description || 'No description.'}
        actions={
          <Button
            variant="danger"
            size="sm"
            loading={remove.isPending}
            onClick={() => {
              if (confirm(`Delete dataset ${ds.name} (${ds.id})?`)) remove.mutate()
            }}
          >
            Delete
          </Button>
        }
      />
      <ErrorBox error={remove.error} className="mb-2" />
      <Tabs
        tabs={[
          { id: 'preview', label: 'Preview' },
          { id: 'profile', label: 'Profile' },
          { id: 'transform', label: 'Transform' },
          { id: 'lineage', label: 'Lineage' },
          { id: 'methods', label: 'Recommend & run' },
          { id: 'meta', label: 'Metadata' },
        ]}
      >
        <TabPanel id="preview">
          {preview.isLoading && <Loading />}
          <ErrorBox error={preview.error} />
          {preview.data?.columns && preview.data.rows ? (
            <Table maxHeight={560}>
              <thead>
                <tr>
                  <Th>#</Th>
                  {preview.data.columns.map((c) => (
                    <Th key={c}>{c}</Th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.data.rows.map((r, i) => (
                  <tr key={i}>
                    <Td mono className="text-muted">
                      {i}
                    </Td>
                    {r.map((c, j) => (
                      <Td key={j} mono={typeof c === 'number'}>
                        {c === null ? <span className="text-muted">null</span> : typeof c === 'number' ? fmtNum(c, 6) : String(c)}
                      </Td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </Table>
          ) : (
            preview.data && <JsonBlock value={preview.data} />
          )}
          {preview.data?.rows && <div className="mt-1 text-xs text-muted">First {preview.data.rows.length} rows.</div>}
        </TabPanel>
        <TabPanel id="profile">
          <Profile ds={ds} />
        </TabPanel>
        <TabPanel id="transform" keep>
          <Transforms ds={ds} />
        </TabPanel>
        <TabPanel id="lineage">
          <Lineage ds={ds} />
        </TabPanel>
        <TabPanel id="methods" keep>
          <Methods ds={ds} />
        </TabPanel>
        <TabPanel id="meta">
          <Card>
            <KV
              items={[
                ['ID', <span key="1" className="font-mono">{ds.id}</span>],
                ['Format', ds.format],
                ['Source', ds.source],
                ['License', ds.license],
                ['Domain', ds.domain ?? '—'],
                ['Owner / access', `${ds.owner ?? '—'} / ${ds.access ?? '—'}`],
                ['Size', fmtBytes(ds.size_bytes)],
                ['SHA-256', <span key="2" className="font-mono text-[11px] break-all">{ds.content_hash}</span>],
                ['Parent', ds.parent_id ? <Link key="3" className="font-mono text-accent" to={`/datasets/${ds.parent_id}`}>{ds.parent_id}</Link> : '—'],
                ['Created', fmtTime(ds.created_at)],
              ]}
            />
            <div className="mt-3 text-xs font-semibold">Provenance</div>
            <JsonTree value={ds.provenance ?? {}} />
          </Card>
        </TabPanel>
      </Tabs>
    </div>
  )
}
