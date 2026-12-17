import { useCallback, useState } from 'react'
import { Link } from 'react-router-dom'
import { autoBind } from '../../lib/autobind'
import { useDataset, type LauncherTarget } from '../../lib/queries'
import type { Dict, JsonSchema } from '../../lib/types'
import { CorrelationHeatmap } from '../../components/CorrelationHeatmap'
import { DatasetSelect } from '../../components/DatasetSelect'
import { LabLauncher } from '../../components/LabLauncher'
import { Card, Field, Loading, Notice, PageHeader, Select } from '../../components/ui'

const TARGETS: LauncherTarget[] = [
  { engine: 'statistical' },
  { engine: 'probability' },
  { engine: 'information_theory', algorithms: ['entropy', 'mutual_information', 'information_measures', 'divergence'] },
  { engine: 'uncertainty', algorithms: ['bootstrap', 'monte_carlo', 'propagation'] },
  { engine: 'sensitivity_analysis' },
  { engine: 'machine_learning' },
  { engine: 'spatial' },
]

export default function StatisticsLab() {
  const [dsId, setDsId] = useState('')
  const [target, setTarget] = useState('')
  const ds = useDataset(dsId || undefined)
  const presetFn = useCallback(
    (_e: string, _a: string, schema: JsonSchema): Dict | undefined => (ds.data ? autoBind(schema, ds.data, target || undefined) : undefined),
    [ds.data, target],
  )
  const corr = ds.data?.profile?.correlation
  return (
    <div>
      <PageHeader title="Statistical Laboratory" subtitle="Descriptive and inferential statistics, probability and Bayesian inference. Select a dataset to bind its numeric columns into algorithm inputs automatically." />
      <div className="mb-3 grid gap-3 xl:grid-cols-[minmax(0,1fr)_460px]">
        <Card title="Working dataset">
          <div className="flex flex-wrap items-end gap-3">
            <Field label="Dataset">
              <DatasetSelect className="w-80" value={dsId} onChange={(id) => { setDsId(id); setTarget('') }} />
            </Field>
            {ds.data && (
              <Field label="Target / response column (optional)">
                <Select className="w-48" value={target} onChange={(e) => setTarget(e.target.value)}>
                  <option value="">—</option>
                  {ds.data.schema?.map((c) => <option key={c.name}>{c.name}</option>)}
                </Select>
              </Field>
            )}
            {ds.data && (
              <Link to={`/datasets/${ds.data.id}`} className="pb-1.5 text-xs text-accent">
                open profile →
              </Link>
            )}
          </div>
          {ds.data && (
            <Notice className="mt-3">
              Forms below are pre-filled with <code className="font-mono">{'{"$ref": "dataset:…#column"}'}</code> references to the numeric columns of <b>{ds.data.name}</b> where the input shape allows; adjust them before running.
            </Notice>
          )}
        </Card>
        <Card title="Correlation matrix (from dataset profile)">
          {!dsId && <div className="text-xs text-muted">Select a dataset to see its correlation structure.</div>}
          {ds.isLoading && <Loading />}
          {corr && corr.columns.length > 1 ? <CorrelationHeatmap corr={corr} height={300} /> : ds.data && <div className="text-xs text-muted">Fewer than two numeric columns.</div>}
        </Card>
      </div>
      <LabLauncher targets={TARGETS} presetFn={presetFn} resetKey={`${dsId}|${target}`} title="Statistics & probability" />
    </div>
  )
}
