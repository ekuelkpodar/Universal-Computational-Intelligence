import { settings } from './settings'

export const API_BASE = '/api/v1'

export class ApiError extends Error {
  status: number
  detail: unknown
  constructor(status: number, message: string, detail: unknown) {
    super(message)
    this.status = status
    this.detail = detail
  }
}

function detailMessage(detail: unknown, fallback: string): string {
  if (detail == null) return fallback
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        if (d && typeof d === 'object' && 'msg' in d) {
          const loc = Array.isArray((d as { loc?: unknown[] }).loc) ? (d as { loc: unknown[] }).loc.join('.') : ''
          return `${loc ? loc + ': ' : ''}${String((d as { msg: unknown }).msg)}`
        }
        return JSON.stringify(d)
      })
      .join('; ')
  }
  if (typeof detail === 'object') {
    const o = detail as Record<string, unknown>
    if (Array.isArray(o.errors)) return o.errors.map(String).join('; ')
    return JSON.stringify(detail)
  }
  return String(detail)
}

export function authHeaders(): Record<string, string> {
  const key = settings.apiKey()
  return key ? { Authorization: `Bearer ${key}` } : {}
}

export interface RequestOptions {
  method?: string
  body?: unknown
  form?: FormData
  query?: Record<string, string | number | boolean | null | undefined>
  signal?: AbortSignal
  raw?: boolean
}

export function buildUrl(path: string, query?: RequestOptions['query']): string {
  const url = `${API_BASE}${path}`
  if (!query) return url
  const qs = new URLSearchParams()
  for (const [k, v] of Object.entries(query)) {
    if (v !== undefined && v !== null && v !== '') qs.set(k, String(v))
  }
  const s = qs.toString()
  return s ? `${url}?${s}` : url
}

export async function api<T = unknown>(path: string, opts: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = { ...authHeaders() }
  let body: BodyInit | undefined
  if (opts.form) body = opts.form
  else if (opts.body !== undefined) {
    headers['Content-Type'] = 'application/json'
    body = JSON.stringify(opts.body)
  }
  let res: Response
  try {
    res = await fetch(buildUrl(path, opts.query), {
      method: opts.method ?? (body ? 'POST' : 'GET'),
      headers,
      body,
      signal: opts.signal,
    })
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    throw new ApiError(0, `Network error: cannot reach the UCIP API (${(e as Error).message})`, null)
  }
  const ct = res.headers.get('content-type') ?? ''
  if (!res.ok) {
    let detail: unknown = null
    try {
      detail = ct.includes('json') ? ((await res.json()) as { detail?: unknown }).detail : await res.text()
    } catch {
      /* ignore */
    }
    const fallback = res.status === 401 ? 'Unauthorized: set a valid API key in Settings' : `${res.status} ${res.statusText}`
    throw new ApiError(res.status, detailMessage(detail, fallback), detail)
  }
  if (opts.raw || !ct.includes('json')) return (await res.text()) as T
  return (await res.json()) as T
}

export const get = <T,>(path: string, query?: RequestOptions['query']) => api<T>(path, { query })
export const post = <T,>(path: string, body?: unknown, query?: RequestOptions['query']) =>
  api<T>(path, { method: 'POST', body: body ?? {}, query })
export const del = <T,>(path: string) => api<T>(path, { method: 'DELETE' })

export function eventsUrl(jobId: string): string {
  const key = settings.apiKey()
  return `${API_BASE}/jobs/${encodeURIComponent(jobId)}/events${key ? `?api_key=${encodeURIComponent(key)}` : ''}`
}

export function errorText(e: unknown): string {
  if (!e) return ''
  if (e instanceof ApiError) return e.status ? `${e.message} (HTTP ${e.status})` : e.message
  if (e instanceof Error) return e.message
  return String(e)
}
