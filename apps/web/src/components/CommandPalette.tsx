import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { Boxes, CornerDownLeft, FileUp, Moon, Plus, Search, Sun, Zap, type LucideIcon } from 'lucide-react'
import { ALL_NAV_ITEMS } from '../nav'
import { useEngines } from '../lib/queries'
import { loadJSON, saveJSON, settings, useTheme } from '../lib/settings'
import { cx } from './ui'

interface Entry {
  id: string
  section: 'Recent' | 'Actions' | 'Pages' | 'Engines' | 'Algorithms'
  label: string
  detail?: string
  icon: LucideIcon
  /** lower-cased text the query is matched against */
  hay: string
  run: () => void
}

const RECENT_KEY = 'ucip.palette.recent'
const SECTION_LIMIT: Record<Entry['section'], number> = { Recent: 5, Actions: 4, Pages: 8, Engines: 8, Algorithms: 12 }

/**
 * Every query word must appear; earlier and label matches rank higher. On otherwise equal evidence with no label
 * match, an algorithm outranks its engine: "pagerank" should open the algorithm that computes it, not the engine
 * whose capability list merely mentions it.
 */
function score(e: Entry, words: string[]): number {
  if (words.length === 0) return 1
  const label = e.label.toLowerCase()
  let s = 0
  let labelHit = false
  for (const w of words) {
    const i = e.hay.indexOf(w)
    if (i < 0) return 0
    if (label.includes(w)) labelHit = true
    s += label.startsWith(w) ? 30 : label.includes(w) ? 15 : 5
    s -= Math.min(i, 40) / 10
  }
  return s + (!labelHit && e.section === 'Algorithms' ? 5 : 0)
}

export function usePaletteShortcut(open: () => void) {
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const typing = e.target instanceof HTMLElement && (e.target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName))
      if ((e.key === 'k' || e.key === 'K') && (e.metaKey || e.ctrlKey)) {
        e.preventDefault()
        open()
      } else if (e.key === '/' && !typing && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault()
        open()
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [open])
}

export function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const nav = useNavigate()
  const theme = useTheme()
  const engines = useEngines()
  const [q, setQ] = useState('')
  const [active, setActive] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLDivElement>(null)

  // Keyboard users return to where they were (the search button, or the field they pressed "/" from) on close.
  const returnTo = useRef<HTMLElement | null>(null)
  useEffect(() => {
    if (open) {
      returnTo.current = document.activeElement instanceof HTMLElement && document.activeElement !== document.body ? document.activeElement : null
      setQ('')
      setActive(0)
      requestAnimationFrame(() => inputRef.current?.focus())
    } else if (returnTo.current) {
      const el = returnTo.current
      returnTo.current = null
      if (el.isConnected) el.focus({ preventScroll: true })
    }
  }, [open])

  const entries = useMemo<Entry[]>(() => {
    const go = (to: string, label: string) => () => {
      const recent = loadJSON<{ to: string; label: string }[]>(RECENT_KEY, []).filter((r) => r.to !== to)
      saveJSON(RECENT_KEY, [{ to, label }, ...recent].slice(0, 8))
      nav(to)
    }
    const out: Entry[] = [
      {
        id: 'a:theme',
        section: 'Actions',
        label: theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme',
        icon: theme === 'dark' ? Sun : Moon,
        hay: 'theme dark light mode appearance toggle',
        run: () => settings.setTheme(theme === 'dark' ? 'light' : 'dark'),
      },
      { id: 'a:wf', section: 'Actions', label: 'New workflow', icon: Plus, hay: 'new workflow create pipeline', run: go('/workflows/new', 'New workflow') },
      { id: 'a:ds', section: 'Actions', label: 'Upload a dataset', icon: FileUp, hay: 'upload dataset data csv import', run: go('/datasets', 'Datasets') },
      { id: 'a:run', section: 'Actions', label: 'Run a calculation in the Mathematical lab', icon: Zap, hay: 'run calculation quick start math', run: go('/labs/math', 'Mathematical') },
    ]
    for (const it of ALL_NAV_ITEMS)
      out.push({
        id: 'p:' + it.to,
        section: 'Pages',
        label: it.label,
        detail: it.hint,
        icon: it.icon,
        hay: `${it.label} ${it.hint ?? ''} ${it.keywords ?? ''}`.toLowerCase(),
        run: go(it.to, it.label),
      })
    for (const e of engines.data ?? []) {
      out.push({
        id: 'e:' + e.id,
        section: 'Engines',
        label: e.name,
        detail: `${e.algorithms.length} algorithms · ${e.subsystem}`,
        icon: Boxes,
        hay: `${e.name} ${e.id} ${e.subsystem} ${e.capabilities.join(' ')} ${e.domains.join(' ')}`.toLowerCase().replace(/_/g, ' '),
        run: go(`/engines/${e.id}`, e.name),
      })
      for (const a of e.algorithms)
        out.push({
          id: `g:${e.id}.${a.id}`,
          section: 'Algorithms',
          label: a.name || a.id,
          detail: e.name,
          icon: Zap,
          hay: `${a.name} ${a.id} ${(a.capabilities ?? []).join(' ')} ${e.name} ${a.description ?? ''}`.toLowerCase().replace(/_/g, ' '),
          run: go(`/engines/${e.id}?algorithm=${encodeURIComponent(a.id)}`, `${a.name || a.id} · ${e.name}`),
        })
    }
    return out
  }, [engines.data, nav, theme])

  const results = useMemo(() => {
    const words = q.toLowerCase().trim().split(/\s+/).filter(Boolean)
    if (words.length === 0) {
      const recent: Entry[] = loadJSON<{ to: string; label: string }[]>(RECENT_KEY, [])
        .slice(0, SECTION_LIMIT.Recent)
        .map((r) => ({
          id: 'r:' + r.to,
          section: 'Recent',
          label: r.label,
          detail: r.to,
          icon: ALL_NAV_ITEMS.find((n) => n.to === r.to)?.icon ?? Search,
          hay: '',
          run: () => nav(r.to),
        }))
      return [...recent, ...entries.filter((e) => e.section === 'Actions'), ...entries.filter((e) => e.section === 'Pages')]
    }
    const scored = entries.map((e) => ({ e, s: score(e, words) })).filter((x) => x.s > 0)
    const bySection = new Map<string, Entry[]>()
    const best = new Map<string, number>()
    for (const { e, s } of scored.sort((a, b) => b.s - a.s)) {
      const list = bySection.get(e.section) ?? []
      if (list.length < SECTION_LIMIT[e.section]) list.push(e)
      bySection.set(e.section, list)
      if (!best.has(e.section)) best.set(e.section, s)
    }
    // the section holding the strongest match comes first, so Enter opens the best hit
    return [...bySection.keys()].sort((a, b) => (best.get(b) ?? 0) - (best.get(a) ?? 0)).flatMap((k) => bySection.get(k) ?? [])
  }, [q, entries, nav])

  useEffect(() => setActive(0), [q])
  useEffect(() => {
    listRef.current?.querySelector<HTMLElement>(`[data-idx="${active}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [active])

  if (!open) return null

  const choose = (e: Entry | undefined) => {
    if (!e) return
    onClose()
    e.run()
  }
  const onKey = (ev: React.KeyboardEvent) => {
    if (ev.key === 'ArrowDown') {
      ev.preventDefault()
      setActive((i) => Math.min(results.length - 1, i + 1))
    } else if (ev.key === 'ArrowUp') {
      ev.preventDefault()
      setActive((i) => Math.max(0, i - 1))
    } else if (ev.key === 'Enter') {
      ev.preventDefault()
      choose(results[active])
    } else if (ev.key === 'Escape') {
      ev.preventDefault()
      onClose()
    }
  }

  let lastSection = ''
  const rows: ReactNode[] = []
  results.forEach((e, i) => {
    if (e.section !== lastSection) {
      lastSection = e.section
      rows.push(
        <div key={'h:' + e.section} className="px-3 pt-3 pb-1 text-[11px] font-semibold tracking-wide text-muted uppercase">
          {e.section}
        </div>,
      )
    }
    const Icon = e.icon
    rows.push(
      <div
        key={e.id}
        role="option"
        aria-selected={i === active}
        data-idx={i}
        onMouseMove={() => setActive(i)}
        onClick={() => choose(e)}
        className={cx(
          'mx-1.5 flex cursor-pointer items-center gap-3 rounded-md px-2.5 py-2',
          i === active ? 'bg-accent/10 text-fg' : 'text-fg/90',
        )}
      >
        <Icon className={cx('size-4 shrink-0', i === active ? 'text-accent' : 'text-muted')} aria-hidden />
        <span className="truncate text-[13px] font-medium">{e.label}</span>
        {e.detail && <span className="ml-auto truncate pl-3 text-xs text-muted">{e.detail}</span>}
        {i === active && <CornerDownLeft className="size-3.5 shrink-0 text-muted" aria-hidden />}
      </div>,
    )
  })

  return (
    <div
      className="fixed inset-0 z-[60] flex animate-fade-in items-start justify-center bg-black/40 p-4 pt-[12vh] backdrop-blur-[2px]"
      onMouseDown={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Search"
        className="w-full max-w-xl animate-pop-in overflow-hidden rounded-xl border border-line bg-panel shadow-lg"
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2.5 border-b border-line px-4">
          <Search className="size-4 shrink-0 text-muted" aria-hidden />
          <input
            ref={inputRef}
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={onKey}
            placeholder="Search pages, engines and algorithms…"
            aria-label="Search pages, engines and algorithms"
            role="combobox"
            aria-expanded="true"
            aria-controls="palette-results"
            className="h-12 w-full bg-transparent text-sm outline-none placeholder:text-muted/70"
          />
          <kbd className="shrink-0 rounded border border-line bg-panel-2 px-1.5 py-0.5 font-mono text-[10px] text-muted">Esc</kbd>
        </div>
        <div id="palette-results" ref={listRef} role="listbox" className="max-h-[min(60vh,440px)] overflow-y-auto pb-1.5">
          {results.length === 0 ? (
            <div className="px-4 py-10 text-center text-[13px] text-muted">
              No matches for “{q}”.
              {engines.isLoading && <div className="mt-1 text-xs">Engines are still loading…</div>}
            </div>
          ) : (
            rows
          )}
        </div>
        <div className="flex items-center gap-4 border-t border-line bg-panel-2/50 px-4 py-2 text-[11px] text-muted">
          <span><Kbd>↑</Kbd> <Kbd>↓</Kbd> to move</span>
          <span><Kbd>Enter</Kbd> to open</span>
          <span className="ml-auto">{(engines.data ?? []).reduce((n, e) => n + e.algorithms.length, 0) || '…'} algorithms searchable</span>
        </div>
      </div>
    </div>
  )
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded border border-line bg-panel px-1 py-px font-mono text-[10px] text-muted">{children}</kbd>
}
