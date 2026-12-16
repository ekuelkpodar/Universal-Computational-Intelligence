import { useCallback, useState } from 'react'
import type { LauncherTarget } from '../../lib/queries'
import type { Job } from '../../lib/types'
import { LabLauncher } from '../../components/LabLauncher'
import { SweepPanel } from '../../components/SweepPanel'
import { TimeSeriesExplorer } from '../../components/TimeSeriesExplorer'
import { PageHeader, TabPanel, Tabs } from '../../components/ui'

const TARGETS: LauncherTarget[] = [
  { engine: 'simulation' },
  { engine: ['agent_based', 'agent_based_modeling'] },
  { engine: 'system_dynamics' },
  { engine: 'multiscale' },
  { engine: ['stochastic_processes', 'stochastic'] },
  { engine: 'propagation', algorithms: ['compartmental_ode', 'network_epidemic', 'rumor_model', 'hawkes_process', 'behavioral_contagion', 'intervention_comparison'] },
  { engine: 'network_dynamics', algorithms: ['kuramoto', 'stuart_landau', 'adaptive_voter', 'growth_model'] },
]

export default function SimulationLab() {
  const [runs, setRuns] = useState<{ label: string; job: Job }[]>([])
  const [tab, setTab] = useState('run')
  const onFinished = useCallback((job: Job, key: string) => {
    if (job.status === 'succeeded') setRuns((r) => [...r.filter((x) => x.job.id !== job.id), { label: key, job }].slice(-12))
  }, [])
  return (
    <div>
      <PageHeader
        title="Simulation Laboratory"
        subtitle="Deterministic and stochastic simulation, agent-based and system-dynamics models from the live registry. Finished runs can be replayed with a time slider, overlaid for scenario comparison, or swept over a parameter."
      />
      <Tabs
        value={tab}
        onChange={setTab}
        tabs={[
          { id: 'run', label: 'Model & run' },
          { id: 'replay', label: `Replay & compare (${runs.length})` },
          { id: 'sweep', label: 'Parameter sweep' },
        ]}
      >
        <TabPanel id="run" keep>
          <LabLauncher targets={TARGETS} onFinished={onFinished} title="Simulation models" />
        </TabPanel>
        <TabPanel id="replay">
          <TimeSeriesExplorer runs={runs} />
        </TabPanel>
        <TabPanel id="sweep" keep>
          <SweepPanel targets={TARGETS} />
        </TabPanel>
      </Tabs>
    </div>
  )
}
