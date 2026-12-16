import { useCallback, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { isRecord } from '../../lib/format'
import type { LauncherTarget } from '../../lib/queries'
import type { Job } from '../../lib/types'
import { JsonTree } from '../../components/JsonTree'
import { LabLauncher } from '../../components/LabLauncher'
import { TimeSeriesExplorer } from '../../components/TimeSeriesExplorer'
import { Badge, Card, PageHeader, TabPanel, Tabs } from '../../components/ui'

const TARGETS: LauncherTarget[] = [
  { engine: ['digital_twin', 'digital_twins'] },
  { engine: ['anomaly_detection', 'anomaly'] },
  { engine: 'control_systems', algorithms: ['lqg', 'mpc', 'time_response', 'arx_identification', 'fopdt'] },
  { engine: 'forecasting', algorithms: ['conformal', 'rolling_origin', 'baselines'] },
  { engine: 'temporal', algorithms: ['change_point'] },
]

/** Collect alert-like entries (anomalies, alerts, change points, alarms, RUL) from outputs. */
function findAlerts(outputs: unknown): { key: string; items: unknown[] }[] {
  const out: { key: string; items: unknown[] }[] = []
  const walk = (o: unknown, prefix: string, depth: number) => {
    if (!isRecord(o) || depth > 2) return
    for (const [k, v] of Object.entries(o)) {
      const name = prefix ? `${prefix}.${k}` : k
      if (/anomal|alert|alarm|change_?point|fault|exceed|warning|rul|remaining/i.test(k) && v !== null && v !== undefined)
        out.push({ key: name, items: Array.isArray(v) ? v : [v] })
      else if (isRecord(v)) walk(v, name, depth + 1)
    }
  }
  walk(outputs, '', 0)
  return out
}

export default function DigitalTwinLab() {
  const [runs, setRuns] = useState<{ label: string; job: Job }[]>([])
  const onFinished = useCallback((job: Job, key: string) => {
    if (job.status === 'succeeded') setRuns((r) => [...r.filter((x) => x.job.id !== job.id), { label: key, job }].slice(-12))
  }, [])
  const alerts = useMemo(() => runs.flatMap((r) => findAlerts(r.job.result?.outputs).map((a) => ({ ...a, run: r }))), [runs])
  return (
    <div>
      <PageHeader
        title="Digital Twin Laboratory"
        subtitle="State estimation, synthetic sensor streams, remaining-useful-life estimation and anomaly monitoring. Twins are simulation-only: they never actuate real systems."
      />
      <Tabs tabs={[{ id: 'run', label: 'Twin operations' }, { id: 'state', label: `State plots (${runs.length})` }, { id: 'alerts', label: `Alerts (${alerts.length})` }]}>
        <TabPanel id="run" keep>
          <LabLauncher targets={TARGETS} onFinished={onFinished} title="Twin & monitoring" />
        </TabPanel>
        <TabPanel id="state">
          <TimeSeriesExplorer runs={runs} />
        </TabPanel>
        <TabPanel id="alerts">
          {alerts.length === 0 ? (
            <div className="text-xs text-muted">No anomaly, alert, change-point or RUL outputs in this session’s runs yet.</div>
          ) : (
            <div className="space-y-2">
              {alerts.map((a, i) => (
                <Card
                  key={i}
                  title={
                    <span className="flex items-center gap-2">
                      <Badge tone={a.items.length ? 'warn' : 'ok'}>{a.items.length}</Badge> {a.key}
                    </span>
                  }
                  subtitle={
                    <Link to={`/jobs/${a.run.job.id}`} className="font-mono hover:text-accent">
                      {a.run.label} · {a.run.job.id}
                    </Link>
                  }
                >
                  <JsonTree value={a.items.length === 1 ? a.items[0] : a.items} defaultOpen={1} />
                </Card>
              ))}
            </div>
          )}
        </TabPanel>
      </Tabs>
    </div>
  )
}
