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
  if (typeof detail === 'string') return detail.trim() || fallback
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

/** Statuses that mean the API did not answer (the proxy or gateway answered for it, or nothing did). */
export const UNREACHABLE_STATUSES = [0, 502, 503, 504]

/**
 * A plain-language explanation of a failed request, for people rather than logs; null when the raw message is the
 * best explanation (e.g. a validation error from the API). `settings` asks the UI to link to the Settings page.
 */
export function errorHelp(e: unknown): { title: string; hint: string; settings?: boolean } | null {
  if (!(e instanceof ApiError)) return null
  if (UNREACHABLE_STATUSES.includes(e.status))
    return {
      title: 'The UCIP server is not responding',
      hint: 'It may be starting up: the hosted app sleeps when unused and takes a minute or two to wake. This page reloads its data by itself once the server answers.',
    }
  if (e.status === 401) return { title: 'An API key is needed', hint: 'Enter your API key under Settings. It is stored only in this browser.', settings: true }
  if (e.status === 403) return { title: 'Not permitted', hint: "Your API key's role does not allow this action. Ask an administrator for a key with a suitable role.", settings: true }
  if (e.status === 429) return { title: 'Too many requests', hint: 'The server is limiting requests from this key. Wait a moment and try again.' }
  return null
}

export function errorText(e: unknown): string {
  if (!e) return ''
  if (e instanceof ApiError) return e.status ? `${e.message} (HTTP ${e.status})` : e.message
  if (e instanceof Error) return e.message
  return String(e)
}

/**
 * Splits the API's input-validation message ("invalid input for E.A: 2 problems: a: …; b: …") into a heading and one
 * line per problem. Messages in any other shape come back as a single line.
 */
export function splitProblems(message: string): { heading: string; problems: string[] } {
  const m = /^(invalid input for [\w.]+): (?:\d+ problems: )?([\s\S]*)$/.exec(message)
  if (!m) return { heading: message, problems: [] }
  const problems = m[2].split(/; (?=(?:[\w.[\]]+: )|and \d+ more$)/).filter(Boolean)
  return { heading: m[1], problems }
}
