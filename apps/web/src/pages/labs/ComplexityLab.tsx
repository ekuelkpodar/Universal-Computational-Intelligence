import type { LauncherTarget } from '../../lib/queries'
import { LabLauncher } from '../../components/LabLauncher'
import { Notice, PageHeader } from '../../components/ui'

const TARGETS: LauncherTarget[] = [
  { engine: ['complexity_analysis', 'complexity'], algorithms: ['assess', 'bifurcation', 'lyapunov', 'recurrence', 'early_warning', 'power_law', 'entropy', 'fractal', 'hurst'] },
  { engine: ['complexity_analysis', 'complexity'] },
  { engine: 'information_theory', algorithms: ['transfer_entropy', 'entropy', 'partial_information', 'mutual_information'] },
  { engine: 'temporal', algorithms: ['change_point', 'periodicity', 'motif'] },
  { engine: 'signal_processing', algorithms: ['spectrum', 'power_spectral', 'wavelet'] },
  { engine: 'network_dynamics', algorithms: ['kuramoto', 'stuart_landau'] },
  { engine: 'topological' },
]

export default function ComplexityLab() {
  return (
    <div>
      <PageHeader
        title="Complexity Laboratory"
        subtitle="Nonlinear dynamics and complex-systems indicators: bifurcation analysis, Lyapunov exponents, recurrence quantification, early-warning signals of critical transitions, power-law fitting, information flow and synchronization."
      />
      <Notice className="mb-3">
        Indicators such as rising autocorrelation or variance are statistical signatures, not proof of an approaching transition; check them against surrogate data and report uncertainty.
      </Notice>
      <LabLauncher targets={TARGETS} title="Complexity indicators" />
    </div>
  )
}
