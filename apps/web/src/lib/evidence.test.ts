import { describe, expect, it } from 'vitest'
import { compatibility, displayIndices, tableHeader, tableRows, toCsv, valueOrReason, type EvidenceSummary } from './evidence'

const summary: EvidenceSummary = {
  schema: 'ucip.result-summary/1',
  run_id: 'inv_1',
  status: 'succeeded',
  legacy: false,
  warnings: [],
  policies: { scoring: 'ucip.scoring/2', promotion: 'ucip.promotion.dynamics/1', selection: null },
  timeline: { x_label: 't', initialization: { time: 19 }, forecast: { start: 20, end: 23, n: 4 }, downsampled: false },
  baseline: null,
  candidates: [],
  conflicts: [],
  reproducibility: { status: 'not replicated' },
  series: { x: [20, 21, 22, 23], observed: { x: [10, 11, 12, 13] }, predictions: { fixed: { x: [1, 2, 3, 4] } }, downsampled: false, full_resolution_export: null },
  jobs: [],
}

describe('evidence helpers', () => {
  it('shows a reason instead of inventing a value', () => {
    expect(valueOrReason(null, 'no_scale_for:x')).toBe('n/a (no_scale_for:x)')
    expect(valueOrReason(9)).toBe('9.000')
  })

  it('display downsampling keeps the ends and the extremes of every bucket', () => {
    const y = Array.from({ length: 1000 }, (_, i) => Math.sin(i / 7) + (i === 517 ? 50 : 0))
    const { idx, downsampled } = displayIndices(y.length, 100, y)
    expect(downsampled).toBe(true)
    expect(idx[0]).toBe(0)
    expect(idx[idx.length - 1]).toBe(999)
    expect(idx).toContain(517) // the spike survives
    expect(idx.length).toBeLessThanOrEqual(100)
    expect(displayIndices(50, 100).downsampled).toBe(false)
  })

  it('the data table holds exactly the stored values', () => {
    expect(tableHeader(summary)).toEqual(['t', 'observed x', 'fixed: x'])
    expect(tableRows(summary)).toEqual([[20, 10, 1], [21, 11, 2], [22, 12, 3], [23, 13, 4]])
    expect(toCsv(['a,b', 'c'], [[1, 'x"y']])).toBe('"a,b",c\n1,"x""y"\n')
  })

  it('refuses unknown schemas but renders legacy and minimal records', () => {
    expect(compatibility(summary).ok).toBe(true)
    expect(compatibility({ ...summary, legacy: true, series: undefined }).ok).toBe(true)
    expect(compatibility({ schema: 'other/9' }).ok).toBe(false)
    expect(compatibility(null).ok).toBe(false)
    expect(tableRows({ ...summary, series: undefined })).toEqual([])
  })
})
