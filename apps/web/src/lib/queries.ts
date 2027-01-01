import { QueryClient, useQuery } from '@tanstack/react-query'
import { get } from './api'
import type { AlgorithmDetail, Dataset, EngineDetail, EngineMeta, Health } from './types'

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, staleTime: 15_000, refetchOnWindowFocus: false },
  },
})

export function useHealth() {
  // poll faster while the server is unreachable, so a waking server is noticed (and failed views reloaded) quickly
  return useQuery({ queryKey: ['health'], queryFn: () => get<Health>('/health'), refetchInterval: (q) => (q.state.status === 'error' ? 5_000 : 30_000) })
}

/** Live engine registry (never hardcoded: engines are added continuously). */
export function useEngines() {
  return useQuery({ queryKey: ['engines'], queryFn: () => get<EngineMeta[]>('/engines'), staleTime: 60_000 })
}

export function useEngine(id: string | undefined) {
  return useQuery({
    queryKey: ['engine', id],
    queryFn: () => get<EngineDetail>(`/engines/${encodeURIComponent(id!)}`),
    enabled: !!id,
  })
}

export function useAlgorithm(engineId: string | undefined, algorithmId: string | undefined) {
  return useQuery({
    queryKey: ['algorithm', engineId, algorithmId],
    queryFn: () =>
      get<AlgorithmDetail>(`/engines/${encodeURIComponent(engineId!)}/algorithms/${encodeURIComponent(algorithmId!)}`),
    enabled: !!engineId && !!algorithmId,
    staleTime: 300_000,
  })
}

export function useDatasets(search?: string) {
  return useQuery({
    queryKey: ['datasets', search ?? ''],
    queryFn: () => get<Dataset[]>('/datasets', { search, limit: 500 }),
  })
}

export function useDataset(id: string | undefined) {
  return useQuery({
    queryKey: ['dataset', id],
    queryFn: () => get<Dataset>(`/datasets/${encodeURIComponent(id!)}`),
    enabled: !!id,
  })
}

/**
 * Find algorithms in the live registry matching preferred engine ids and algorithm id tokens.
 * Returns only entries that actually exist; labs use this to build curated launchers.
 */
export interface LauncherTarget {
  /** engine id, or candidate ids (first registered one wins) */
  engine: string | string[]
  /** algorithm ids or substrings, in preference order; empty = all algorithms of the engine */
  algorithms?: string[]
}

export function resolveTargets(engines: EngineMeta[] | undefined, targets: LauncherTarget[]) {
  const found: { engine: EngineMeta; algorithms: EngineMeta['algorithms'] }[] = []
  const missing: string[] = []
  for (const t of targets) {
    const cands = Array.isArray(t.engine) ? t.engine : [t.engine]
    const eng = cands.map((c) => engines?.find((e) => e.id === c)).find((e): e is EngineMeta => !!e)
    if (!eng) {
      missing.push(cands.join(' / '))
      continue
    }
    let algs = eng.algorithms
    if (t.algorithms && t.algorithms.length) {
      const picked: typeof algs = []
      for (const tok of t.algorithms) {
        for (const a of algs) {
          if ((a.id === tok || a.id.includes(tok)) && !picked.includes(a)) picked.push(a)
        }
      }
      algs = picked.length ? picked : eng.algorithms
    }
    const prev = found.find((f) => f.engine.id === eng.id)
    if (prev) prev.algorithms = [...prev.algorithms, ...algs.filter((a) => !prev.algorithms.includes(a))]
    else found.push({ engine: eng, algorithms: algs })
  }
  return { found, missing }
}
