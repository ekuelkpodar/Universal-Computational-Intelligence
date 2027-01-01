// Evidence summary (ucip.result-summary/1) helpers for the evidence panel. Pure functions, unit-tested.

export type CheckItem = { name: string; status: 'passed' | 'failed' | 'unavailable' | 'skipped'; value?: unknown; threshold?: unknown; rationale?: string; mandatory?: boolean }
export type Checks = { items: CheckItem[]; passed: number; failed: number; unavailable: number; missing: string[] }
export type NativeError = { rmse: number | null; mae: number | null; r2: number | null; r2_reason?: string | null; n?: number | null }
export type SummaryCandidate = {
  name: string
  family?: string
  kind?: string
  status?: string
  equations?: Record<string, string> | null
  complexity?: number | null
  native_errors: Record<string, NativeError> | null
  native_errors_reason?: string | null
  holdout_rmse?: number | null
  holdout_rmse_reason?: string | null
  holdout_nrmse?: number | null
  holdout_nrmse_reason?: string | null
  holdout_r2?: number | null
  holdout_r2_reason?: string | null
  skill_vs_baseline?: number | null
  skill_reason?: string | null
  uncertainty: { standard_errors: Record<string, number> | null; identifiability?: unknown; source_job?: string } | null
  uncertainty_reason?: string | null
  decision?: string | null
  checks: Checks
  jobs: string[]
}
export type EvidenceSummary = {
  schema: string
  run_id: string
  question?: string
  status: string | null
  legacy: boolean
  warnings: string[]
  policies: { scoring: string; promotion: string | null; selection: string | null }
  timeline?: {
    x_label?: string | null
    initialization: { time: number | null; index?: number | null; state?: Record<string, number>; role?: string } | null
    forecast: { start: number; end: number; n: number } | null
    n_points?: number | null
    stored_points?: number | null
    downsampled: boolean
  }
  baseline: { name: string; holdout_rmse: number | null; holdout_nrmse: number | null } | null
  candidates: SummaryCandidate[]
  conflicts: { kind: string; detail: string; candidates?: string[] }[]
  reproducibility: { status: string; evidence_sha256?: string | null; full_resolution_artifact?: string | null; recomputed_from_full_resolution?: { agrees: boolean; checked: number } | null; replications?: { id: string; decisions: string[] }[] }
  series?: { x: number[]; observed: Record<string, number[]>; predictions: Record<string, Record<string, number[]>>; downsampled: boolean; full_resolution_export: string | null }
  jobs: string[]
  optional_services?: Record<string, boolean>
}

export const SUPPORTED_SCHEMA = 'ucip.result-summary/1'

/** A value with its reason when missing: never invent a number. */
export function valueOrReason(v: number | null | undefined, reason?: string | null, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return reason ? `n/a (${reason})` : 'n/a'
  return Number(v).toPrecision(digits)
}

/**
 * Downsample a series for display only (min/max per bucket, first and last kept), so peaks survive. Returns the
 * kept indices; the full-resolution data stay available for export. Never used for scoring.
 */
export function displayIndices(n: number, maxPoints: number, y?: number[]): { idx: number[]; downsampled: boolean } {
  if (n <= maxPoints || maxPoints < 4) return { idx: Array.from({ length: n }, (_, i) => i), downsampled: false }
  const buckets = Math.floor((maxPoints - 2) / 2)
  const out = new Set<number>([0, n - 1])
  const size = (n - 2) / buckets
  for (let b = 0; b < buckets; b++) {
    const lo = 1 + Math.floor(b * size)
    const hi = Math.min(n - 1, 1 + Math.floor((b + 1) * size))
    if (lo >= hi) continue
    if (!y) {
      out.add(lo)
      continue
    }
    let mi = lo
    let ma = lo
    for (let i = lo; i < hi; i++) {
      if (y[i] < y[mi]) mi = i
      if (y[i] > y[ma]) ma = i
    }
    out.add(mi)
    out.add(ma)
  }
  return { idx: [...out].sort((a, b) => a - b), downsampled: true }
}

/** Rows of the accessible data table: exactly the stored values, one row per stored point. */
export function tableRows(s: EvidenceSummary): (string | number)[][] {
  const ser = s.series
  if (!ser) return []
  const vars = Object.keys(ser.observed)
  const cands = Object.keys(ser.predictions)
  return ser.x.map((x, i) => [x, ...vars.map((v) => ser.observed[v][i]), ...cands.flatMap((c) => vars.map((v) => ser.predictions[c]?.[v]?.[i] ?? ''))])
}

export function tableHeader(s: EvidenceSummary): string[] {
  const ser = s.series
  if (!ser) return []
  const vars = Object.keys(ser.observed)
  return [s.timeline?.x_label ?? 'x', ...vars.map((v) => `observed ${v}`), ...Object.keys(ser.predictions).flatMap((c) => vars.map((v) => `${c}: ${v}`))]
}

export function toCsv(header: string[], rows: (string | number)[][]): string {
  const esc = (v: string | number) => {
    const t = String(v)
    return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t
  }
  return [header, ...rows].map((r) => r.map(esc).join(',')).join('\n') + '\n'
}

/** Is this summary something the panel can render, and if not, why. Legacy and minimal records render with warnings. */
export function compatibility(s: Partial<EvidenceSummary> | null | undefined): { ok: boolean; reason?: string } {
  if (!s) return { ok: false, reason: 'no summary' }
  if (s.schema !== SUPPORTED_SCHEMA) return { ok: false, reason: `unsupported summary schema ${s.schema ?? '(none)'}` }
  return { ok: true }
}

export function checkTone(status: string): 'ok' | 'danger' | 'warn' | 'neutral' {
  return status === 'passed' ? 'ok' : status === 'failed' ? 'danger' : status === 'unavailable' ? 'warn' : 'neutral'
}
