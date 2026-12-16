import { get, post } from './api'
import { TERMINAL, type Dict, type Job } from './types'

/** Submit a job and wait for it to finish (server-side wait, then polling). Throws on failure status. */
export async function runJob(engineId: string, algorithmId: string, inputs: Dict, opts: { wait?: number; seed?: number; throwOnFail?: boolean } = {}): Promise<Job> {
  const body: Dict = { algorithm_id: algorithmId, inputs }
  if (opts.seed !== undefined) body.seed = opts.seed
  let job = await post<Job>(`/engines/${encodeURIComponent(engineId)}/execute`, body, { wait: opts.wait ?? 20 })
  const started = Date.now()
  while (!TERMINAL.has(job.status) && Date.now() - started < 600_000) {
    await new Promise((r) => setTimeout(r, 800))
    job = await get<Job>(`/jobs/${encodeURIComponent(job.id)}`)
  }
  if ((opts.throwOnFail ?? true) && job.status !== 'succeeded') {
    throw new Error(`${engineId}.${algorithmId} ${job.status}: ${job.error ?? job.result?.errors?.join('; ') ?? 'no detail'}`)
  }
  return job
}

/** Re-submit a finished job's exact request (same inputs, parameters and seed) with the result cache disabled. */
export async function reproduceJob(job: Job): Promise<Job> {
  const req = job.request ?? {}
  const body: Dict = {
    algorithm_id: job.algorithm_id,
    inputs: req.inputs ?? {},
    parameters: req.parameters ?? {},
    use_cache: false,
  }
  if (req.seed !== undefined && req.seed !== null) body.seed = req.seed
  if (req.experiment_id) body.experiment_id = req.experiment_id
  if (req.timeout_s) body.timeout_s = req.timeout_s
  let next = await post<Job>(`/engines/${encodeURIComponent(job.engine_id)}/execute`, body, { wait: 30 })
  const started = Date.now()
  while (!TERMINAL.has(next.status) && Date.now() - started < 600_000) {
    await new Promise((r) => setTimeout(r, 800))
    next = await get<Job>(`/jobs/${encodeURIComponent(next.id)}`)
  }
  return next
}

export interface OutputDiff {
  identical: boolean
  /** max |a-b| / max(|a|,|b|,1e-300) over numeric leaves */
  maxRelDiff: number
  differing: string[]
  compared: number
}

/** Structural comparison of two output trees; numbers compared with a relative tolerance. */
export function compareOutputs(a: unknown, b: unknown, rtol = 1e-9): OutputDiff {
  const res: OutputDiff = { identical: true, maxRelDiff: 0, differing: [], compared: 0 }
  const walk = (x: unknown, y: unknown, path: string) => {
    if (res.differing.length > 50) return
    if (typeof x === 'number' && typeof y === 'number') {
      res.compared++
      if (Number.isNaN(x) && Number.isNaN(y)) return
      const d = Math.abs(x - y) / Math.max(Math.abs(x), Math.abs(y), 1e-300)
      if (x !== y) res.maxRelDiff = Math.max(res.maxRelDiff, d)
      if (x !== y && d > rtol) {
        res.identical = false
        res.differing.push(path || '(root)')
      }
      return
    }
    if (Array.isArray(x) && Array.isArray(y)) {
      if (x.length !== y.length) {
        res.identical = false
        res.differing.push(`${path} (length ${x.length} vs ${y.length})`)
        return
      }
      x.forEach((v, i) => walk(v, y[i], `${path}[${i}]`))
      return
    }
    if (x && y && typeof x === 'object' && typeof y === 'object') {
      const keys = new Set([...Object.keys(x), ...Object.keys(y)])
      for (const k of keys) walk((x as Dict)[k], (y as Dict)[k], path ? `${path}.${k}` : k)
      return
    }
    res.compared++
    if (x !== y) {
      res.identical = false
      res.differing.push(path || '(root)')
    }
  }
  walk(a, b, '')
  return res
}
