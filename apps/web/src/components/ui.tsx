import {
  createContext,
  useContext,
  useEffect,
  useId,
  useState,
  type ButtonHTMLAttributes,
  type InputHTMLAttributes,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from 'react'
import { Link, useLocation } from 'react-router-dom'
import { navItemFor } from '../nav'
import { rovingIndex } from '../lib/keyboard'
import { Check, Copy, Inbox, Search, X, type LucideIcon } from 'lucide-react'
import { errorHelp, errorText, splitProblems } from '../lib/api'

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(' ')
}

/* ------------------------------------------------------------------ Button */
type Variant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'outline'
const variantCls: Record<Variant, string> = {
  primary: 'bg-accent text-accent-fg hover:brightness-110 active:brightness-95 border border-transparent shadow-xs',
  secondary: 'bg-panel text-fg hover:bg-panel-2 border border-line-strong shadow-xs',
  outline: 'bg-transparent text-fg hover:bg-panel-2 border border-line-strong',
  ghost: 'bg-transparent text-muted hover:text-fg hover:bg-panel-2 border border-transparent',
  danger: 'bg-danger text-danger-fg hover:brightness-110 border border-transparent shadow-xs',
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
        'inline-flex items-center justify-center gap-1.5 rounded-md font-medium whitespace-nowrap transition-[background-color,filter,color] disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer [&_svg]:shrink-0',
        size === 'sm' ? 'h-7 px-2.5 text-xs [&_svg]:size-3.5' : 'h-8 px-3 text-[13px] [&_svg]:size-4',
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
    <section className={cx('min-w-0 rounded-lg border border-line bg-panel shadow-xs', className)}>
      {(title || actions) && (
        <header className="flex min-h-11 items-center justify-between gap-2 border-b border-line px-4 py-2">
          <div className="min-w-0">
            {title && <h2 className="truncate text-[13px] font-semibold">{title}</h2>}
            {subtitle && <div className="truncate text-xs text-muted">{subtitle}</div>}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-1.5">{actions}</div>}
        </header>
      )}
      {/* a padding class from the caller replaces the default rather than competing with it */}
      <div className={cx(!/(^|\s)p-/.test(bodyClassName ?? '') && 'p-4', bodyClassName)}>{children}</div>
    </section>
  )
}

export function Stat({ label, value, hint, to, icon: Icon }: { label: string; value: ReactNode; hint?: ReactNode; to?: string; icon?: LucideIcon }) {
  const body = (
    <div
      className={cx(
        'h-full rounded-lg border border-line bg-panel px-4 py-3 shadow-xs transition-[border-color,box-shadow]',
        to && 'hover:border-accent/50 hover:shadow-sm',
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="truncate text-xs font-medium text-muted">{label}</div>
        {Icon && <Icon className="size-4 shrink-0 text-muted/70" aria-hidden />}
      </div>
      <div className="mt-1 text-2xl leading-tight font-semibold tracking-tight tabular-nums">{value}</div>
      {hint && <div className="mt-0.5 truncate text-xs text-muted">{hint}</div>}
    </div>
  )
  return to ? (
    <Link to={to} className="block h-full rounded-lg">
      {body}
    </Link>
  ) : (
    body
  )
}

/* ------------------------------------------------------------------- Badge */
type Tone = 'neutral' | 'ok' | 'warn' | 'danger' | 'info' | 'accent' | 'muted'
const toneCls: Record<Tone, string> = {
  neutral: 'bg-panel-2 text-fg border-line',
  ok: 'bg-ok/12 text-ok border-ok/30',
  warn: 'bg-warn/12 text-warn border-warn/30',
  danger: 'bg-danger/12 text-danger border-danger/30',
  info: 'bg-info/10 text-info border-info/30',
  accent: 'bg-accent/12 text-accent border-accent/30',
  muted: 'bg-transparent text-muted border-line',
}

export function Badge({ tone = 'neutral', children, className, title }: { tone?: Tone; children: ReactNode; className?: string; title?: string }) {
  return (
    <span
      title={title}
      className={cx(
        'inline-flex items-center gap-1 rounded-md border px-1.5 py-px text-[11px] font-medium whitespace-nowrap leading-4',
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
  'w-full rounded-md border border-line-strong bg-panel px-2.5 py-1 text-[13px] text-fg shadow-xs placeholder:text-muted/70 transition-[border-color,box-shadow] hover:border-muted/50 focus:border-accent focus:outline-none focus:ring-3 focus:ring-accent/20 disabled:opacity-60'

/** base field classes; an explicit width in className replaces the default w-full */
const fieldBase = (className?: string) => (/(^|\s)w-/.test(className ?? '') ? fieldCls.replace(/^w-full /, '') : fieldCls)

/**
 * A Field's label names the controls inside it for assistive technology: Input, Select and Textarea read the label's
 * id from this context and use it as aria-labelledby unless they are given their own name.
 */
const FieldLabelCtx = createContext<string | undefined>(undefined)

function useFieldName(rest: { id?: string; 'aria-label'?: string; 'aria-labelledby'?: string }) {
  const labelId = useContext(FieldLabelCtx)
  return rest['aria-label'] || rest['aria-labelledby'] || !labelId ? {} : { 'aria-labelledby': labelId }
}

export function Input({ className, ...rest }: InputHTMLAttributes<HTMLInputElement>) {
  const name = useFieldName(rest)
  return <input {...name} {...rest} className={cx(fieldBase(className), 'h-8', className)} />
}

/** A search box with a leading icon and a clear button. */
export function SearchInput({
  value,
  onChange,
  placeholder = 'Search…',
  className,
  autoFocus,
}: {
  value: string
  onChange: (v: string) => void
  placeholder?: string
  className?: string
  autoFocus?: boolean
}) {
  return (
    <div className={cx('relative', className)}>
      <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted" aria-hidden />
      <input
        type="search"
        value={value}
        autoFocus={autoFocus}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => e.key === 'Escape' && value && (e.stopPropagation(), onChange(''))}
        placeholder={placeholder}
        aria-label={placeholder}
        className={cx(fieldCls, 'h-8 pr-8 pl-8 [&::-webkit-search-cancel-button]:hidden')}
      />
      {value && (
        <button
          type="button"
          onClick={() => onChange('')}
          aria-label="Clear search"
          className="absolute top-1/2 right-1.5 grid size-5 -translate-y-1/2 cursor-pointer place-items-center rounded text-muted hover:bg-panel-2 hover:text-fg"
        >
          <X className="size-3.5" />
        </button>
      )}
    </div>
  )
}

/**
 * Arrow-key movement for a row of options (WAI-ARIA tabs and radio-group patterns): ←/→ (and ↑/↓), Home and End move
 * focus to the neighbouring option and select it. The row is a single Tab stop: only the selected option has tabIndex 0.
 */
function rovingKeys<T>(e: ReactKeyboardEvent<HTMLElement>, ids: T[], cur: T, select: (v: T) => void) {
  const j = rovingIndex(e.key, ids.indexOf(cur), ids.length)
  if (j === null) return
  e.preventDefault()
  select(ids[j])
  const buttons = e.currentTarget.querySelectorAll<HTMLElement>('[role=tab],[role=radio]')
  buttons[j]?.focus()
}

/** A small set of mutually exclusive options, e.g. a Grid / Table view switch. */
export function Segmented<T extends string>({
  value,
  onChange,
  options,
  label,
}: {
  value: T
  onChange: (v: T) => void
  options: { value: T; label: ReactNode; icon?: LucideIcon }[]
  label?: string
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      onKeyDown={(e) => rovingKeys(e, options.map((o) => o.value), value, onChange)}
      className="inline-flex h-8 items-center gap-0.5 rounded-md border border-line bg-panel-2 p-0.5"
    >
      {options.map((o) => {
        const Icon = o.icon
        const on = o.value === value
        return (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={on}
            tabIndex={on ? 0 : -1}
            onClick={() => onChange(o.value)}
            className={cx(
              'inline-flex h-full cursor-pointer items-center gap-1.5 rounded px-2.5 text-xs font-medium transition-colors',
              on ? 'bg-panel text-fg shadow-xs' : 'text-muted hover:text-fg',
            )}
          >
            {Icon && <Icon className="size-3.5" aria-hidden />}
            {o.label}
          </button>
        )
      })}
    </div>
  )
}

export function Textarea({ className, mono, ...rest }: TextareaHTMLAttributes<HTMLTextAreaElement> & { mono?: boolean }) {
  const name = useFieldName(rest)
  return <textarea {...name} {...rest} className={cx(fieldBase(className), mono && 'font-mono text-xs', className)} />
}

export function Select({ className, children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  const name = useFieldName(rest)
  return (
    <select {...name} {...rest} className={cx(fieldBase(className), 'h-8 pr-6', className)}>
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
  const labelId = useId()
  return (
    <div className={cx('space-y-1', className)}>
      <div id={labelId} className="flex items-baseline gap-1 text-xs font-medium text-fg">
        {label}
        {required && <span className="text-danger">*</span>}
      </div>
      <FieldLabelCtx.Provider value={labelId}>{children}</FieldLabelCtx.Provider>
      {hint && !error && <div className="text-[11px] leading-snug text-muted">{hint}</div>}
      {error && <div className="text-[11px] text-danger">{error}</div>}
    </div>
  )
}

/* -------------------------------------------------------------------- Tabs */
interface TabsCtx {
  value: string
  set: (v: string) => void
  base: string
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
  const base = useId()
  const cur = value ?? inner
  const set = (v: string) => {
    setInner(v)
    onChange?.(v)
  }
  const shown = tabs.filter((t) => !t.hidden)
  return (
    <TabsContext.Provider value={{ value: cur, set, base }}>
      <div className={className}>
        <div
          role="tablist"
          onKeyDown={(e) => rovingKeys(e, shown.map((t) => t.id), cur, set)}
          className="mb-4 flex flex-wrap gap-1 border-b border-line"
        >
          {shown.map((t) => (
              <button
                key={t.id}
                id={`${base}-tab-${t.id}`}
                role="tab"
                type="button"
                aria-selected={cur === t.id}
                aria-controls={`${base}-panel-${t.id}`}
                tabIndex={cur === t.id ? 0 : -1}
                onClick={() => set(t.id)}
                className={cx(
                  '-mb-px cursor-pointer rounded-t-md border-b-2 px-3 py-2 text-[13px] font-medium transition-colors',
                  cur === t.id ? 'border-accent text-fg' : 'border-transparent text-muted hover:border-line-strong hover:text-fg',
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
    <div role="tabpanel" id={ctx ? `${ctx.base}-panel-${id}` : undefined} aria-labelledby={ctx ? `${ctx.base}-tab-${id}` : undefined} hidden={!active}>
      {children}
    </div>
  )
}

/* ------------------------------------------------------------------- Table */
export function Table({ children, className, maxHeight }: { children: ReactNode; className?: string; maxHeight?: number | string }) {
  return (
    <div className={cx('overflow-auto rounded-lg border border-line bg-panel', className)} style={maxHeight ? { maxHeight } : undefined}>
      <table className="w-full border-collapse text-[12.5px]">{children}</table>
    </div>
  )
}
export function Th({ children, className, onClick }: { children?: ReactNode; className?: string; onClick?: () => void }) {
  return (
    <th
      onClick={onClick}
      className={cx(
        'sticky top-0 z-[1] border-b border-line bg-panel-2 px-3 py-2 text-left text-[11px] font-semibold uppercase tracking-wide text-muted whitespace-nowrap',
        onClick && 'cursor-pointer hover:text-fg',
        className,
      )}
    >
      {children}
    </th>
  )
}
/** `num`: a number — monospace, never wrapped (1.0e-8 would otherwise break at the minus sign), aligned digits. */
export function Td({ children, className, mono, num, colSpan, title }: { children?: ReactNode; className?: string; mono?: boolean; num?: boolean; colSpan?: number; title?: string }) {
  return (
    <td colSpan={colSpan} title={title} className={cx('border-b border-line/70 px-3 py-1.5 align-top', (mono || num) && 'font-mono text-xs', num && 'whitespace-nowrap tabular-nums', className)}>
      {children}
    </td>
  )
}
export function Tr({ children, className, onClick, selected }: { children: ReactNode; className?: string; onClick?: () => void; selected?: boolean }) {
  return (
    <tr onClick={onClick} className={cx('transition-colors hover:bg-panel-2/60 [&:last-child>td]:border-b-0', onClick && 'cursor-pointer hover:bg-panel-2', selected && 'bg-accent/10', className)}>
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
    <div
      className="fixed inset-0 z-50 flex animate-fade-in items-start justify-center overflow-y-auto bg-black/40 p-6 pt-[8vh] backdrop-blur-[2px]"
      onMouseDown={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        className={cx('w-full animate-pop-in rounded-xl border border-line bg-panel shadow-lg', wide ? 'max-w-4xl' : 'max-w-lg')}
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-line px-5 py-3">
          <h2 className="text-sm font-semibold">{title}</h2>
          <button
            type="button"
            onClick={onClose}
            className="-mr-1.5 grid size-7 cursor-pointer place-items-center rounded-md text-muted hover:bg-panel-2 hover:text-fg"
            aria-label="Close"
          >
            <X className="size-4" />
          </button>
        </div>
        <div className="max-h-[70vh] overflow-y-auto p-5">{children}</div>
        {footer && <div className="flex justify-end gap-2 rounded-b-xl border-t border-line bg-panel-2/50 px-5 py-3">{footer}</div>}
      </div>
    </div>
  )
}

/* --------------------------------------------------------- States & layout */
/** `pageTitle`: the empty state is the whole page (404), so its title is the page's h1. */
export function EmptyState({ title, children, action, icon: Icon = Inbox, pageTitle }: { title: ReactNode; children?: ReactNode; action?: ReactNode; icon?: LucideIcon; pageTitle?: boolean }) {
  const Title = pageTitle ? 'h1' : 'div'
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-line-strong bg-panel/50 px-6 py-10 text-center">
      <div className="mb-3 grid size-10 place-items-center rounded-full bg-panel-2 text-muted">
        <Icon className="size-5" aria-hidden />
      </div>
      <Title className="text-[13px] font-semibold">{title}</Title>
      {children && <div className="mt-1 max-w-xl text-xs text-muted">{children}</div>}
      {action && <div className="mt-3">{action}</div>}
    </div>
  )
}

export function ErrorBox({ error, title, className }: { error: unknown; title?: string; className?: string }) {
  if (!error) return null
  const help = errorHelp(error)
  return (
    <div role="alert" className={cx('rounded-md border border-danger/40 bg-danger/8 px-3 py-2 text-xs text-danger', className)}>
      {(title || help) && <div className="mb-0.5 font-semibold">{title ?? help?.title}</div>}
      {help && (
        <div className="mb-1 leading-relaxed text-fg">
          {title && <span className="font-medium">{help.title}. </span>}
          {help.hint}{' '}
          {help.settings && (
            <Link to="/settings" className="font-medium text-accent underline underline-offset-2">
              Open Settings
            </Link>
          )}
        </div>
      )}
      <div className="font-mono break-words whitespace-pre-wrap">{errorText(error)}</div>
    </div>
  )
}

/**
 * An engine's error message, with input-validation problems listed one per line. "InputValidationError: " (the
 * Python exception name the job record keeps) is shown as the title "Invalid input".
 */
export function ProblemBox({ message, title = 'Error', className }: { message: string; title?: string; className?: string }) {
  const invalid = /^InputValidationError: /.test(message)
  const split = splitProblems(message.replace(/^InputValidationError: /, ''))
  const problems = split.problems
  // "invalid input for numerical.quad" under an "Invalid input" title would say it twice
  const heading = problems.length ? split.heading.replace(/^invalid input for (\S+)$/, 'Check these inputs to $1') : split.heading
  return (
    <div role="alert" className={cx('max-h-56 overflow-auto rounded-md border border-danger/40 bg-danger/8 px-3 py-2 text-xs text-danger', className)}>
      <div className="font-semibold">{invalid || /^invalid input for /.test(split.heading) ? 'Invalid input' : title}</div>
      <div className={cx('mt-0.5', problems.length === 0 && 'font-mono whitespace-pre-wrap break-words')}>{problems.length ? `${heading}:` : heading}</div>
      {problems.length > 0 && (
        <ul className="mt-1 list-disc space-y-0.5 pl-4 font-mono">
          {problems.map((p, i) => (
            <li key={i}>{p}</li>
          ))}
        </ul>
      )}
    </div>
  )
}

export function Notice({ tone = 'info', children, className }: { tone?: 'info' | 'warn' | 'ok'; children: ReactNode; className?: string }) {
  const cls = tone === 'warn' ? 'border-warn/40 bg-warn/8' : tone === 'ok' ? 'border-ok/40 bg-ok/8' : 'border-accent/35 bg-accent/6'
  return <div className={cx('rounded-md border px-3 py-2 text-xs leading-relaxed', cls, className)}>{children}</div>
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 py-6 text-xs text-muted">
      <Spinner className="h-3.5 w-3.5" /> {label}
    </div>
  )
}

export function PageHeader({ title, subtitle, actions, icon }: { title: ReactNode; subtitle?: ReactNode; actions?: ReactNode; icon?: LucideIcon | null }) {
  // pages get their section's icon unless they pass their own (or null for none)
  const loc = useLocation()
  const Icon = icon === null ? undefined : (icon ?? navItemFor(loc.pathname)?.item.icon)
  return (
    <div className="mb-5 flex flex-wrap items-start justify-between gap-3">
      <div className="flex min-w-0 items-start gap-3">
        {Icon && (
          <div className="mt-0.5 grid size-9 shrink-0 place-items-center rounded-lg border border-accent/20 bg-accent/10 text-accent">
            <Icon className="size-[18px]" aria-hidden />
          </div>
        )}
        <div className="min-w-0">
          <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
          {subtitle && <p className="mt-1 max-w-4xl text-[13px] leading-relaxed text-muted">{subtitle}</p>}
        </div>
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
    <div className={cx('h-1.5 w-full overflow-hidden rounded-full bg-panel-2', className)}>
      <div className="h-full rounded-full bg-accent transition-[width] duration-300" style={{ width: `${v * 100}%` }} />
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
      {done ? <Check /> : <Copy />}
      {done ? 'Copied' : label}
    </Button>
  )
}
