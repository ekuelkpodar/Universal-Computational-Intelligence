import { useMemo } from 'react'
import { Plot } from './Plot'

export function CorrelationHeatmap({ corr, height = 360 }: { corr: { columns: string[]; matrix: (number | null)[][] }; height?: number }) {
  const data = useMemo(
    () => [
      {
        type: 'heatmap',
        z: corr.matrix,
        x: corr.columns,
        y: corr.columns,
        zmin: -1,
        zmax: 1,
        colorscale: 'RdBu',
        reversescale: true,
        text: corr.matrix.map((r) => r.map((v) => (v === null ? '' : v.toFixed(2)))),
        texttemplate: corr.columns.length <= 12 ? '%{text}' : undefined,
        hovertemplate: '%{y} × %{x}: %{z:.3f}<extra></extra>',
      },
    ],
    [corr],
  )
  const layout = useMemo(() => ({ title: { text: 'Correlation (Pearson)' }, yaxis: { autorange: 'reversed' } }), [])
  return <Plot data={data} layout={layout} height={height} />
}

