import { useSyncExternalStore } from 'react'

type Listener = () => void
const listeners = new Set<Listener>()

function read(key: string, fallback: string): string {
  try {
    return localStorage.getItem(key) ?? fallback
  } catch {
    return fallback
  }
}

function write(key: string, value: string | null) {
  try {
    if (value === null || value === '') localStorage.removeItem(key)
    else localStorage.setItem(key, value)
  } catch {
    /* storage unavailable */
  }
  listeners.forEach((l) => l())
}

function subscribe(l: Listener) {
  listeners.add(l)
  return () => listeners.delete(l)
}

export type Theme = 'dark' | 'light'

export const settings = {
  apiKey: () => read('ucip.apiKey', ''),
  setApiKey: (k: string) => write('ucip.apiKey', k.trim() || null),
  theme: (): Theme => (read('ucip.theme', 'dark') === 'light' ? 'light' : 'dark'),
  setTheme: (t: Theme) => {
    write('ucip.theme', t)
    document.documentElement.classList.toggle('dark', t === 'dark')
  },
}

export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, settings.theme, () => 'dark' as Theme)
}

export function useApiKey(): string {
  return useSyncExternalStore(subscribe, settings.apiKey, () => '')
}

/** Small JSON-in-localStorage helper (templates, recent items). */
export function loadJSON<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

export function saveJSON(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    /* ignore */
  }
}
