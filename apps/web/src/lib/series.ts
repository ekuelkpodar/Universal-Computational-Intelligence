import { isRecord } from './format'

export interface SeriesSet {
  t: number[]
  tName: string
  series: Record<string, number[]>
}

const TIME_KEYS = ['t', 'time', 'times', 'timestamps', 't_eval', 'steps', 'step', 'x']

function isNumArray(v: unknown): v is number[] {
  return Array.isArray(v) && v.length > 1 && v.every((x) => typeof x === 'number' || x === null)
}

/**
 * Find time-series in an arbitrary engine output: a time axis (t/time/…) plus numeric arrays of the same
 * length, searched up to three levels deep (e.g. {t, y: {S, I, R}} or {times, series: {...}}).
 */
export function extractSeries(outputs: unknown): SeriesSet | null {
  if (!isRecord(outputs)) return null
  const flat: Record<string, number[]> = {}
  const walk = (o: unknown, prefix: string, depth: number) => {
    if (depth > 3 || !isRecord(o)) return
    for (const [k, v] of Object.entries(o)) {
      const name = prefix ? `${prefix}.${k}` : k
      if (isNumArray(v)) flat[name] = v as number[]
      else if (isRecord(v)) walk(v, name, depth + 1)
    }
  }
  walk(outputs, '', 0)
  const names = Object.keys(flat)
  if (!names.length) return null
  let tName = names.find((n) => TIME_KEYS.includes(n.split('.').pop()!.toLowerCase()))
  const byLen = new Map<number, string[]>()
  for (const n of names) byLen.set(flat[n].length, [...(byLen.get(flat[n].length) ?? []), n])
  if (!tName) {
    // fall back to the most common length; use the index as time axis
    const [len, group] = [...byLen.entries()].sort((a, b) => b[1].length - a[1].length)[0]
    return { t: Array.from({ length: len }, (_, i) => i), tName: 'index', series: Object.fromEntries(group.map((n) => [n, flat[n]])) }
  }
  const t = flat[tName]
  const series = Object.fromEntries(names.filter((n) => n !== tName && flat[n].length === t.length).map((n) => [n, flat[n]]))
  if (!Object.keys(series).length) return null
  return { t, tName, series }
}

/** Collect numeric scalar leaves (for sweep/compare tables). */
export function scalarLeaves(o: unknown, prefix = '', depth = 0, out: Record<string, number> = {}): Record<string, number> {
  if (depth > 3 || !isRecord(o)) return out
  for (const [k, v] of Object.entries(o)) {
    const name = prefix ? `${prefix}.${k}` : k
    if (typeof v === 'number' && Number.isFinite(v)) out[name] = v
    else if (isRecord(v)) scalarLeaves(v, name, depth + 1, out)
  }
  return out
}
