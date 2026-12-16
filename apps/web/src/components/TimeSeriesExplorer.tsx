import { useEffect, useMemo, useState } from 'react'
import { fmtNum } from '../lib/format'
import { extractSeries } from '../lib/series'
import type { Dict, Job } from '../lib/types'
import { Plot } from './Plot'
import { Button, Checkbox, EmptyState, Select, Table, Td, Th } from './ui'

/** Replay time-series outputs with a time slider; overlay a series across several runs (scenario comparison). */
export function TimeSeriesExplorer({ runs }: { runs: { label: string; job: Job }[] }) {
  const sets = useMemo(() => runs.map((r) => ({ ...r, s: extractSeries(r.job.result?.outputs) })).filter((r) => r.s), [runs])
  const [active, setActive] = useState(0)
  const [idx, setIdx] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [compare, setCompare] = useState<string[]>([])
  const [compareSeries, setCompareSeries] = useState('')

  const cur = sets[Math.min(active, sets.length - 1)]
  const n = cur?.s?.t.length ?? 0

  useEffect(() => {
    setIdx(Math.max(0, n - 1))
  }, [active, n])
  useEffect(() => {
    if (!playing) return
    const step = Math.max(1, Math.floor(n / 150))
    const h = setInterval(() => setIdx((i) => Math.min(n - 1, i + step)), 40)
    return () => clearInterval(h)
  }, [playing, n])
  useEffect(() => {
    if (playing && idx >= n - 1) setPlaying(false)
  }, [idx, n, playing])

  const data = useMemo(() => {
    if (!cur?.s) return []
    const { t, series } = cur.s
    const out: Dict[] = Object.entries(series)
      .slice(0, 12)
      .map(([k, v]) => ({ type: 'scatter', mode: 'lines', name: k, x: t.slice(0, idx + 1), y: v.slice(0, idx + 1) }))
    return out
  }, [cur, idx])
  const layout = useMemo(
    () =>
      cur?.s
        ? {
            title: { text: `${cur.label} — replay` },
            xaxis: { title: { text: cur.s.tName }, range: [Math.min(...cur.s.t), Math.max(...cur.s.t)] },
            shapes: [{ type: 'line', x0: cur.s.t[idx], x1: cur.s.t[idx], yref: 'paper', y0: 0, y1: 1, line: { color: '#22a3c3', width: 1, dash: 'dot' } }],
          }
        : {},
    [cur, idx],
  )

  const allNames = useMemo(() => [...new Set(sets.flatMap((r) => Object.keys(r.s!.series)))], [sets])
  useEffect(() => {
    if (!compareSeries && allNames.length) setCompareSeries(allNames[0])
  }, [allNames, compareSeries])
  const cmpData = useMemo(
    () =>
      sets
        .filter((r) => compare.includes(r.job.id) && r.s!.series[compareSeries])
        .map((r) => ({ type: 'scatter', mode: 'lines', name: r.label, x: r.s!.t, y: r.s!.series[compareSeries] })),
    [sets, compare, compareSeries],
  )
  const cmpLayout = useMemo(() => ({ title: { text: `Scenario comparison: ${compareSeries}` } }), [compareSeries])

  if (!sets.length)
    return <EmptyState title="No time-series outputs yet">Run a simulation; outputs with a time axis (t, time, …) and equal-length numeric series appear here for replay and comparison.</EmptyState>

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Select className="w-72" value={String(active)} onChange={(e) => setActive(Number(e.target.value))}>
          {sets.map((r, i) => (
            <option key={r.job.id} value={i}>
              {r.label} · {r.job.id.slice(-6)}
            </option>
          ))}
        </Select>
        <Button size="sm" variant="outline" onClick={() => { if (idx >= n - 1) setIdx(0); setPlaying(!playing) }}>
          {playing ? '❚❚ pause' : '▶ replay'}
        </Button>
        <input type="range" min={0} max={Math.max(0, n - 1)} value={idx} onChange={(e) => { setPlaying(false); setIdx(Number(e.target.value)) }} className="min-w-48 flex-1 accent-[var(--accent)]" />
        <span className="font-mono text-xs text-muted">
          {cur?.s?.tName} = {fmtNum(cur?.s?.t[idx])} ({idx + 1}/{n})
        </span>
      </div>
      <div className="grid gap-3 xl:grid-cols-[minmax(0,1fr)_260px]">
        <Plot data={data} layout={layout} height={340} />
        <Table maxHeight={340}>
          <thead>
            <tr><Th>Series</Th><Th>value at cursor</Th></tr>
          </thead>
          <tbody>
            {Object.entries(cur?.s?.series ?? {}).map(([k, v]) => (
              <tr key={k}><Td mono>{k}</Td><Td mono>{fmtNum(v[idx])}</Td></tr>
            ))}
          </tbody>
        </Table>
      </div>
      <div className="rounded border border-line p-2">
        <div className="mb-2 flex flex-wrap items-center gap-3 text-xs">
          <span className="font-semibold">Overlay runs:</span>
          {sets.map((r) => (
            <Checkbox key={r.job.id} label={`${r.label} · ${r.job.id.slice(-6)}`} checked={compare.includes(r.job.id)} onChange={(b) => setCompare(b ? [...compare, r.job.id] : compare.filter((x) => x !== r.job.id))} />
          ))}
          <Select className="ml-auto h-7 w-56" value={compareSeries} onChange={(e) => setCompareSeries(e.target.value)}>
            {allNames.map((s) => <option key={s}>{s}</option>)}
          </Select>
        </div>
        {cmpData.length ? <Plot data={cmpData} layout={cmpLayout} height={300} /> : <div className="text-xs text-muted">Tick two or more runs (e.g. the same model with different parameters) to overlay a series.</div>}
      </div>
    </div>
  )
}
