import { useEffect, useRef, useState } from 'react'
import { useTheme } from '../lib/settings'
import type { Dict } from '../lib/types'
import { Spinner, cx } from './ui'

type PlotlyT = typeof import('plotly.js-dist-min').default
let plotlyPromise: Promise<PlotlyT> | null = null
function loadPlotly(): Promise<PlotlyT> {
  plotlyPromise ??= import('plotly.js-dist-min').then((m) => m.default)
  return plotlyPromise
}

function isObj(v: unknown): v is Dict {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

/** Theme the figure without discarding the engine's own layout choices. */
function themed(layout: Dict | undefined, dark: boolean, height?: number): Dict {
  const fg = dark ? '#d5dbe2' : '#1d232a'
  const grid = dark ? '#262d36' : '#e3e7ec'
  const base: Dict = {
    ...(layout ?? {}),
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, ui-sans-serif, system-ui, sans-serif', size: 11, color: fg, ...(isObj(layout?.font) ? layout.font : {}) },
    autosize: true,
    margin: { t: 36, l: 52, r: 16, b: 40, ...(isObj(layout?.margin) ? layout.margin : {}) },
    legend: { orientation: 'h', y: -0.18, ...(isObj(layout?.legend) ? layout.legend : {}) },
  }
  if (height) base.height = height
  const title = layout?.title
  if (isObj(title)) base.title = { ...title, font: { size: 12, color: fg }, x: 0.01 }
  else if (typeof title === 'string') base.title = { text: title, font: { size: 12, color: fg }, x: 0.01 }
  for (const k of Object.keys(base)) {
    if (/^[xy]axis\d*$/.test(k) || k === 'xaxis' || k === 'yaxis') {
      const ax = isObj(base[k]) ? (base[k] as Dict) : {}
      base[k] = { gridcolor: grid, zerolinecolor: grid, linecolor: grid, ...ax }
    }
  }
  if (!base.xaxis) base.xaxis = { gridcolor: grid, zerolinecolor: grid }
  if (!base.yaxis) base.yaxis = { gridcolor: grid, zerolinecolor: grid }
  if (isObj(base.scene)) {
    const sc = base.scene as Dict
    for (const a of ['xaxis', 'yaxis', 'zaxis']) sc[a] = { gridcolor: grid, ...(isObj(sc[a]) ? (sc[a] as Dict) : {}) }
  }
  return base
}

export interface PlotProps {
  data: Dict[]
  layout?: Dict
  height?: number
  className?: string
  onClick?: (ev: unknown) => void
}

export function Plot({ data, layout, height = 320, className, onClick }: PlotProps) {
  const ref = useRef<HTMLDivElement>(null)
  const theme = useTheme()
  const [ready, setReady] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const clickRef = useRef(onClick)
  clickRef.current = onClick
  const bound = useRef(false)

  useEffect(() => {
    let alive = true
    const el = ref.current
    if (!el) return
    loadPlotly()
      .then((Plotly) => {
        if (!alive) return
        return Plotly.react(el, data, themed(layout, theme === 'dark', height), {
          responsive: true,
          displaylogo: false,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
        }).then((gd) => {
          if (!alive) return
          setReady(true)
          if (!bound.current) {
            bound.current = true
            gd.on('plotly_click', (ev) => clickRef.current?.(ev))
          }
        })
      })
      .catch((e: unknown) => alive && setErr(String(e)))
    return () => {
      alive = false
    }
  }, [data, layout, theme, height])

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => {
      if (plotlyPromise) void plotlyPromise.then((P) => el.isConnected && el.querySelector('.main-svg') && P.Plots.resize(el))
    })
    ro.observe(el)
    return () => {
      ro.disconnect()
      if (plotlyPromise) void plotlyPromise.then((P) => P.purge(el))
    }
  }, [])

  return (
    <div className={cx('relative w-full', className)} style={{ minHeight: height }}>
      {!ready && !err && (
        <div className="absolute inset-0 flex items-center justify-center text-xs text-muted">
          <Spinner className="mr-2 h-3 w-3" /> rendering plot…
        </div>
      )}
      {err && <div className="text-xs text-danger">Plot failed: {err}</div>}
      <div ref={ref} className="w-full" />
    </div>
  )
}
