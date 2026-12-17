import { useState } from 'react'
import { cx } from './ui'

const MAX_ARRAY = 50
const MAX_KEYS = 200

function summary(v: unknown): string {
  if (Array.isArray(v)) {
    if (v.length && v.every((x) => typeof x === 'number')) {
      const nums = v as number[]
      let mn = Infinity
      let mx = -Infinity
      for (const n of nums) {
        if (n < mn) mn = n
        if (n > mx) mx = n
      }
      return `number[${v.length}]  min ${fmt(mn)} · max ${fmt(mx)}`
    }
    return `[${v.length}]`
  }
  if (v && typeof v === 'object') return `{${Object.keys(v).length}}`
  return ''
}

function fmt(n: number) {
  return Number.isInteger(n) ? String(n) : Number(n.toPrecision(5)).toString()
}

function Leaf({ v }: { v: unknown }) {
  if (v === null || v === undefined) return <span className="text-muted">null</span>
  if (typeof v === 'string')
    return <span className="break-all text-emerald-700 dark:text-emerald-300">"{v.length > 2000 ? v.slice(0, 2000) + '…' : v}"</span>
  if (typeof v === 'number') return <span className="text-sky-700 dark:text-sky-300">{String(v)}</span>
  if (typeof v === 'boolean') return <span className="text-violet-700 dark:text-violet-300">{String(v)}</span>
  return <span>{String(v)}</span>
}

function Node({ name, value, depth, defaultOpen }: { name?: string; value: unknown; depth: number; defaultOpen: number }) {
  const isObj = value !== null && typeof value === 'object'
  const [open, setOpen] = useState(depth < defaultOpen)
  const [showAll, setShowAll] = useState(false)
  if (!isObj) {
    return (
      <div className="pl-3">
        {name !== undefined && <span className="text-muted">{name}: </span>}
        <Leaf v={value} />
      </div>
    )
  }
  const entries: [string, unknown][] = Array.isArray(value)
    ? (value as unknown[]).map((v, i) => [String(i), v])
    : Object.entries(value as Record<string, unknown>)
  const limit = Array.isArray(value) ? MAX_ARRAY : MAX_KEYS
  const shown = showAll ? entries : entries.slice(0, limit)
  const compactNums = Array.isArray(value) && value.length <= 12 && value.every((x) => typeof x === 'number' || x === null)
  if (compactNums) {
    return (
      <div className="pl-3">
        {name !== undefined && <span className="text-muted">{name}: </span>}
        <span className="text-sky-700 dark:text-sky-300">[{(value as (number | null)[]).map((x) => (x === null ? 'null' : fmt(x))).join(', ')}]</span>
      </div>
    )
  }
  return (
    <div className="pl-3">
      <button type="button" className="cursor-pointer text-left hover:text-accent" onClick={() => setOpen(!open)}>
        <span className="inline-block w-3 text-muted">{open ? '▾' : '▸'}</span>
        {name !== undefined && <span className="text-muted">{name}: </span>}
        <span className="text-muted/80">{summary(value)}</span>
      </button>
      {open && (
        <div className="border-l border-line/60">
          {shown.map(([k, v]) => (
            <Node key={k} name={k} value={v} depth={depth + 1} defaultOpen={defaultOpen} />
          ))}
          {entries.length > shown.length && (
            <button type="button" className="cursor-pointer pl-3 text-accent hover:underline" onClick={() => setShowAll(true)}>
              … {entries.length - shown.length} more (show all)
            </button>
          )}
        </div>
      )}
    </div>
  )
}

export function JsonTree({ value, defaultOpen = 2, className }: { value: unknown; defaultOpen?: number; className?: string }) {
  return (
    <div className={cx('-ml-3 overflow-x-auto font-mono text-xs leading-5', className)}>
      <Node value={value} depth={0} defaultOpen={defaultOpen} />
    </div>
  )
}

export function JsonBlock({ value, className, maxHeight = 400 }: { value: unknown; className?: string; maxHeight?: number }) {
  let text: string
  try {
    text = JSON.stringify(value, null, 2)
  } catch {
    text = String(value)
  }
  if (text && text.length > 200_000) text = text.slice(0, 200_000) + '\n… (truncated)'
  return (
    <pre className={cx('overflow-auto rounded border border-line bg-panel-2 p-2 font-mono text-xs', className)} style={{ maxHeight }}>
      {text}
    </pre>
  )
}
