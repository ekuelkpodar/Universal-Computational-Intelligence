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
