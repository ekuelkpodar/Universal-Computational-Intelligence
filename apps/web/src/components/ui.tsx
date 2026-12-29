import {
  createContext,
  useContext,
  useEffect,
  useId,
  useState,
  type ButtonHTMLAttributes,
  type InputHTMLAttributes,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from 'react'
import { Link } from 'react-router-dom'
import { errorText } from '../lib/api'

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(' ')
}

/* ------------------------------------------------------------------ Button */
type Variant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'outline'
const variantCls: Record<Variant, string> = {
  primary: 'bg-accent text-accent-fg hover:brightness-110 border border-transparent',
  secondary: 'bg-panel-2 text-fg hover:bg-line/60 border border-line',
  outline: 'bg-transparent text-fg hover:bg-panel-2 border border-line',
  ghost: 'bg-transparent text-muted hover:text-fg hover:bg-panel-2 border border-transparent',
  danger: 'bg-danger/90 text-white hover:bg-danger border border-transparent',
}

export function Button({
  variant = 'secondary',
  size = 'md',
  className,
  loading,
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: 'sm' | 'md'; loading?: boolean }) {
  return (
    <button
      type="button"
      {...rest}
      disabled={rest.disabled || loading}
      className={cx(
        'inline-flex items-center justify-center gap-1.5 rounded font-medium whitespace-nowrap transition-colors disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer',
        size === 'sm' ? 'h-7 px-2 text-xs' : 'h-8 px-3 text-[13px]',
        variantCls[variant],
        className,
      )}
    >
      {loading && <Spinner className="h-3 w-3" />}
      {children}
    </button>
  )
}

export function Spinner({ className }: { className?: string }) {
  return (
    <span
      aria-label="loading"
      className={cx('inline-block animate-spin rounded-full border-2 border-current border-t-transparent', className ?? 'h-4 w-4')}
    />
  )
}

/* -------------------------------------------------------------------- Card */
export function Card({
  title,
  actions,
  children,
  className,
  bodyClassName,
  subtitle,
}: {
  title?: ReactNode
  subtitle?: ReactNode
  actions?: ReactNode
  children?: ReactNode
  className?: string
  bodyClassName?: string
}) {
  return (
    <section className={cx('rounded-md border border-line bg-panel', className)}>
      {(title || actions) && (
        <header className="flex items-center justify-between gap-2 border-b border-line px-3 py-2">
          <div className="min-w-0">
            {title && <h3 className="truncate text-[13px] font-semibold">{title}</h3>}
            {subtitle && <div className="truncate text-xs text-muted">{subtitle}</div>}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-1.5">{actions}</div>}
        </header>
      )}
      <div className={cx('p-3', bodyClassName)}>{children}</div>
    </section>
  )
}

export function Stat({ label, value, hint, to }: { label: string; value: ReactNode; hint?: ReactNode; to?: string }) {
  const body = (
    <div className="rounded-md border border-line bg-panel px-3 py-2.5 transition-colors hover:border-accent/60">
      <div className="text-[11px] font-medium uppercase tracking-wide text-muted">{label}</div>
      <div className="mt-0.5 font-mono text-xl font-semibold tabular-nums">{value}</div>
      {hint && <div className="mt-0.5 truncate text-xs text-muted">{hint}</div>}
    </div>
  )
  return to ? <Link to={to}>{body}</Link> : body
}

/* ------------------------------------------------------------------- Badge */
type Tone = 'neutral' | 'ok' | 'warn' | 'danger' | 'info' | 'accent' | 'muted'
const toneCls: Record<Tone, string> = {
  neutral: 'bg-panel-2 text-fg border-line',
  ok: 'bg-ok/12 text-ok border-ok/30',
  warn: 'bg-warn/12 text-warn border-warn/30',
  danger: 'bg-danger/12 text-danger border-danger/30',
  info: 'bg-sky-500/12 text-sky-600 dark:text-sky-300 border-sky-500/30',
  accent: 'bg-accent/12 text-accent border-accent/30',
  muted: 'bg-transparent text-muted border-line',
}

export function Badge({ tone = 'neutral', children, className, title }: { tone?: Tone; children: ReactNode; className?: string; title?: string }) {
  return (
    <span
      title={title}
      className={cx(
        'inline-flex items-center gap-1 rounded border px-1.5 py-px text-[11px] font-medium whitespace-nowrap leading-4',
        toneCls[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}

const statusTone: Record<string, Tone> = {
  implemented: 'ok',
  experimental: 'info',
  partial: 'warn',
  optional: 'accent',
  external: 'muted',
  planned: 'muted',
  succeeded: 'ok',
  passed: 'ok',
  completed: 'ok',
  approved: 'ok',
  supported: 'ok',
  provisionally_supported: 'ok',
  independently_replicated: 'ok',
  running: 'info',
  resuming: 'info',
  queued: 'neutral',
  pending: 'neutral',
  proposed: 'neutral',
  untested: 'neutral',
  under_investigation: 'info',
  awaiting_approval: 'warn',
  warning: 'warn',
  inconclusive: 'warn',
  not_evaluated: 'muted',
  timed_out: 'warn',
  cancelled: 'muted',
  skipped: 'muted',
  blocked: 'muted',
  not_validated: 'muted',
  failed: 'danger',
  error: 'danger',
  contradicted: 'danger',
  rejected: 'danger',
}

export function StatusBadge({ status, className }: { status: string | null | undefined; className?: string }) {
  const s = status ?? 'unknown'
  const running = s === 'running' || s === 'resuming'
  return (
    <Badge tone={statusTone[s] ?? 'neutral'} className={className}>
      {running && <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-current" />}
      {s.replace(/_/g, ' ')}
    </Badge>
  )
}

/* ------------------------------------------------------------------ Inputs */
const fieldCls =
  'w-full rounded border border-line bg-panel px-2 py-1 text-[13px] text-fg placeholder:text-muted/70 focus:border-accent focus:outline-none focus:ring-1 focus:ring-accent/40 disabled:opacity-60'

/** base field classes; an explicit width in className replaces the default w-full */
const fieldBase = (className?: string) => (/(^|\s)w-/.test(className ?? '') ? fieldCls.replace(/^w-full /, '') : fieldCls)

export function Input({ className, ...rest }: InputHTMLAttributes<HTMLInputElement>) {
  return <input {...rest} className={cx(fieldBase(className), 'h-8', className)} />
}

export function Textarea({ className, mono, ...rest }: TextareaHTMLAttributes<HTMLTextAreaElement> & { mono?: boolean }) {
  return <textarea {...rest} className={cx(fieldBase(className), mono && 'font-mono text-xs', className)} />
}

export function Select({ className, children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select {...rest} className={cx(fieldBase(className), 'h-8 pr-6', className)}>
      {children}
    </select>
  )
}

export function Checkbox({ label, checked, onChange, disabled, title }: { label: ReactNode; checked: boolean; onChange: (v: boolean) => void; disabled?: boolean; title?: string }) {
  const id = useId()
  return (
    <label htmlFor={id} className="inline-flex cursor-pointer items-center gap-1.5 text-[13px] select-none" title={title}>
      <input id={id} type="checkbox" className="h-3.5 w-3.5 accent-[var(--accent)]" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  )
}

export function Field({ label, hint, error, children, required, className }: { label: ReactNode; hint?: ReactNode; error?: ReactNode; children: ReactNode; required?: boolean; className?: string }) {
  return (
    <div className={cx('space-y-1', className)}>
      <div className="flex items-baseline gap-1 text-xs font-medium text-fg">
        {label}
        {required && <span className="text-danger">*</span>}
      </div>
      {children}
      {hint && !error && <div className="text-[11px] leading-snug text-muted">{hint}</div>}
      {error && <div className="text-[11px] text-danger">{error}</div>}
    </div>
  )
}

/* -------------------------------------------------------------------- Tabs */
interface TabsCtx {
  value: string
  set: (v: string) => void
}
const TabsContext = createContext<TabsCtx | null>(null)

export function Tabs({
  tabs,
  value,
  onChange,
  defaultValue,
  children,
  className,
}: {
  tabs: { id: string; label: ReactNode; hidden?: boolean }[]
  value?: string
  onChange?: (v: string) => void
  defaultValue?: string
  children: ReactNode
  className?: string
}) {
  const [inner, setInner] = useState(defaultValue ?? tabs.find((t) => !t.hidden)?.id ?? '')
  const cur = value ?? inner
  const set = (v: string) => {
    setInner(v)
    onChange?.(v)
  }
  return (
    <TabsContext.Provider value={{ value: cur, set }}>
      <div className={className}>
        <div role="tablist" className="mb-3 flex flex-wrap gap-0.5 border-b border-line">
          {tabs
            .filter((t) => !t.hidden)
            .map((t) => (
              <button
                key={t.id}
                role="tab"
                type="button"
                aria-selected={cur === t.id}
                onClick={() => set(t.id)}
                className={cx(
                  '-mb-px cursor-pointer border-b-2 px-3 py-1.5 text-[13px] font-medium transition-colors',
                  cur === t.id ? 'border-accent text-fg' : 'border-transparent text-muted hover:text-fg',
                )}
              >
                {t.label}
              </button>
            ))}
        </div>
        {children}
      </div>
    </TabsContext.Provider>
  )
}

/** `keep` keeps the panel mounted (state preserved) while hidden. */
export function TabPanel({ id, children, keep }: { id: string; children: ReactNode; keep?: boolean }) {
  const ctx = useContext(TabsContext)
  const active = !!ctx && ctx.value === id
  const [seen, setSeen] = useState(active)
  useEffect(() => {
    if (active) setSeen(true)
  }, [active])
  if (!active && !(keep && seen)) return null
  return (
    <div role="tabpanel" hidden={!active}>
      {children}
    </div>
  )
}

/* ------------------------------------------------------------------- Table */
export function Table({ children, className, maxHeight }: { children: ReactNode; className?: string; maxHeight?: number | string }) {
  return (
    <div className={cx('overflow-auto rounded border border-line', className)} style={maxHeight ? { maxHeight } : undefined}>
      <table className="w-full border-collapse text-[12.5px]">{children}</table>
    </div>
  )
}
export function Th({ children, className, onClick }: { children?: ReactNode; className?: string; onClick?: () => void }) {
  return (
    <th
      onClick={onClick}
      className={cx(
        'sticky top-0 z-[1] border-b border-line bg-panel-2 px-2 py-1.5 text-left text-[11px] font-semibold uppercase tracking-wide text-muted whitespace-nowrap',
        onClick && 'cursor-pointer hover:text-fg',
        className,
      )}
    >
      {children}
    </th>
  )
}
export function Td({ children, className, mono, colSpan, title }: { children?: ReactNode; className?: string; mono?: boolean; colSpan?: number; title?: string }) {
  return (
    <td colSpan={colSpan} title={title} className={cx('border-b border-line/70 px-2 py-1 align-top', mono && 'font-mono text-xs', className)}>
      {children}
    </td>
  )
}
export function Tr({ children, className, onClick, selected }: { children: ReactNode; className?: string; onClick?: () => void; selected?: boolean }) {
  return (
    <tr onClick={onClick} className={cx(onClick && 'cursor-pointer hover:bg-panel-2', selected && 'bg-accent/10', className)}>
      {children}
    </tr>
  )
}

/* ------------------------------------------------------------------ Dialog */
export function Dialog({
  open,
  onClose,
  title,
  children,
  footer,
  wide,
}: {
  open: boolean
  onClose: () => void
  title: ReactNode
  children: ReactNode
  footer?: ReactNode
  wide?: boolean
}) {
  useEffect(() => {
    if (!open) return
    const h = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [open, onClose])
  if (!open) return null
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/50 p-6 pt-[8vh]" onMouseDown={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        className={cx('w-full rounded-md border border-line bg-panel shadow-2xl', wide ? 'max-w-4xl' : 'max-w-lg')}
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-line px-4 py-2.5">
          <h2 className="text-sm font-semibold">{title}</h2>
          <button type="button" onClick={onClose} className="cursor-pointer text-muted hover:text-fg" aria-label="Close">
            ✕
          </button>
        </div>
        <div className="max-h-[70vh] overflow-y-auto p-4">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-line px-4 py-2.5">{footer}</div>}
      </div>
    </div>
  )
}

/* --------------------------------------------------------- States & layout */
export function EmptyState({ title, children, action }: { title: ReactNode; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-md border border-dashed border-line px-6 py-8 text-center">
      <div className="text-[13px] font-medium">{title}</div>
      {children && <div className="mt-1 max-w-xl text-xs text-muted">{children}</div>}
      {action && <div className="mt-3">{action}</div>}
    </div>
  )
}

export function ErrorBox({ error, title, className }: { error: unknown; title?: string; className?: string }) {
  if (!error) return null
  return (
    <div className={cx('rounded border border-danger/40 bg-danger/8 px-3 py-2 text-xs text-danger', className)}>
      {title && <div className="mb-0.5 font-semibold">{title}</div>}
      <div className="font-mono break-words whitespace-pre-wrap">{errorText(error)}</div>
    </div>
  )
}

export function Notice({ tone = 'info', children, className }: { tone?: 'info' | 'warn' | 'ok'; children: ReactNode; className?: string }) {
  const cls = tone === 'warn' ? 'border-warn/40 bg-warn/8' : tone === 'ok' ? 'border-ok/40 bg-ok/8' : 'border-accent/35 bg-accent/6'
  return <div className={cx('rounded border px-3 py-2 text-xs', cls, className)}>{children}</div>
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 py-6 text-xs text-muted">
      <Spinner className="h-3.5 w-3.5" /> {label}
    </div>
  )
}

export function PageHeader({ title, subtitle, actions }: { title: ReactNode; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
      <div className="min-w-0">
        <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
        {subtitle && <p className="mt-0.5 max-w-4xl text-xs text-muted">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function KV({ items, className }: { items: [ReactNode, ReactNode][]; className?: string }) {
  return (
    <dl className={cx('grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-[12.5px]', className)}>
      {items.map(([k, v], i) => (
        <div key={i} className="contents">
          <dt className="text-muted">{k}</dt>
          <dd className="min-w-0 break-words">{v ?? '—'}</dd>
        </div>
      ))}
    </dl>
  )
}

export function Mono({ children, className }: { children: ReactNode; className?: string }) {
  return <span className={cx('font-mono text-xs', className)}>{children}</span>
}

export function ProgressBar({ value, className }: { value: number | null | undefined; className?: string }) {
  const v = Math.max(0, Math.min(1, value ?? 0))
  return (
    <div className={cx('h-1.5 w-full overflow-hidden rounded bg-panel-2', className)}>
      <div className="h-full bg-accent transition-[width] duration-300" style={{ width: `${v * 100}%` }} />
    </div>
  )
}

export function List({ items, empty = 'None', className }: { items: ReactNode[] | undefined; empty?: ReactNode; className?: string }) {
  if (!items || items.length === 0) return <div className="text-xs text-muted">{empty}</div>
  return (
    <ul className={cx('list-disc space-y-0.5 pl-4 text-[12.5px]', className)}>
      {items.map((x, i) => (
        <li key={i}>{x}</li>
      ))}
    </ul>
  )
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [done, setDone] = useState(false)
  return (
    <Button
      size="sm"
      variant="ghost"
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(() => {
          setDone(true)
          setTimeout(() => setDone(false), 1200)
        })
      }}
    >
      {done ? 'Copied' : label}
    </Button>
  )
}
