import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { Dict, JsonSchema } from '../lib/types'
import { titleCase } from '../lib/format'
import { DatasetPicker } from './DatasetPicker'
import { Button, Checkbox, Field, Input, Select, Textarea, cx } from './ui'

/* ------------------------------------------------------------- schema utils */

export function resolveRef(s: JsonSchema | undefined, root: JsonSchema, depth = 0): JsonSchema {
  if (!s) return {}
  if (s.$ref && depth < 20) {
    const m = /^#\/(\$defs|definitions)\/(.+)$/.exec(s.$ref)
    const target = m ? (m[1] === '$defs' ? root.$defs : root.definitions)?.[decodeURIComponent(m[2])] : undefined
    const { $ref: _omit, ...rest } = s
    void _omit
    return resolveRef({ ...(target ?? {}), ...rest }, root, depth + 1)
  }
  if (s.allOf && s.allOf.length === 1 && !s.properties) {
    const { allOf, ...rest } = s
    return { ...resolveRef(allOf[0], root, depth + 1), ...rest }
  }
  return s
}

export type FieldKind = 'enum' | 'boolean' | 'integer' | 'number' | 'string' | 'multienum' | 'json'

export interface NormField {
  schema: JsonSchema
  kind: FieldKind
  nullable: boolean
  options?: unknown[]
}

const isNullSchema = (s: JsonSchema) => s.type === 'null' || (Array.isArray(s.type) && s.type.length === 1 && s.type[0] === 'null')

export function normalize(raw: JsonSchema, root: JsonSchema): NormField {
  let s = resolveRef(raw, root)
  let nullable = false
  const variants = s.anyOf ?? s.oneOf
  if (variants) {
    const resolved = variants.map((v) => resolveRef(v, root))
    const nonNull = resolved.filter((v) => !isNullSchema(v))
    nullable = nonNull.length < resolved.length
    if (nonNull.length === 1) {
      s = { ...nonNull[0], title: s.title ?? nonNull[0].title, description: s.description ?? nonNull[0].description, default: s.default }
    } else if (nonNull.length > 1 && nonNull.every((v) => v.const !== undefined || v.enum)) {
      const opts = nonNull.flatMap((v) => (v.enum ? v.enum : [v.const]))
      return { schema: s, kind: 'enum', nullable, options: opts }
    } else {
      return { schema: s, kind: 'json', nullable }
    }
  }
  if (Array.isArray(s.type)) {
    const t = s.type.filter((x) => x !== 'null')
    nullable = nullable || t.length < s.type.length
    s = { ...s, type: t.length === 1 ? t[0] : t }
    if (t.length !== 1) return { schema: s, kind: 'json', nullable }
  }
  if (s.enum) return { schema: s, kind: 'enum', nullable, options: s.enum }
  if (s.const !== undefined) return { schema: s, kind: 'enum', nullable, options: [s.const] }
  switch (s.type) {
    case 'boolean':
      return { schema: s, kind: 'boolean', nullable }
    case 'integer':
      return { schema: s, kind: 'integer', nullable }
    case 'number':
      return { schema: s, kind: 'number', nullable }
    case 'string':
      return { schema: s, kind: 'string', nullable }
    case 'array': {
      const it = typeof s.items === 'object' ? resolveRef(s.items, root) : undefined
      if (it?.enum && !s.prefixItems) return { schema: s, kind: 'multienum', nullable, options: it.enum }
      return { schema: s, kind: 'json', nullable }
    }
    default:
      return { schema: s, kind: 'json', nullable }
  }
}

export function typeLabel(raw: JsonSchema, root: JsonSchema, depth = 0): string {
  const s = resolveRef(raw, root)
  if (depth > 3) return 'any'
  const variants = s.anyOf ?? s.oneOf
  if (variants) return variants.map((v) => typeLabel(v, root, depth + 1)).join(' | ')
  if (s.enum) return s.enum.map((e) => JSON.stringify(e)).join(' | ')
  if (s.type === 'array') {
    if (s.prefixItems) return `[${s.prefixItems.map((p) => typeLabel(p, root, depth + 1)).join(', ')}]`
    const it = typeof s.items === 'object' ? typeLabel(s.items, root, depth + 1) : 'any'
    return `${it}[]`
  }
  if (s.type === 'object') {
    if (s.properties) {
      const keys = Object.keys(s.properties)
      return `{${keys.slice(0, 5).join(', ')}${keys.length > 5 ? ', …' : ''}}`
    }
    if (typeof s.additionalProperties === 'object') return `{string: ${typeLabel(s.additionalProperties, root, depth + 1)}}`
    return 'object'
  }
  if (Array.isArray(s.type)) return s.type.join(' | ')
  return s.type ?? (s.title ? s.title : 'any')
}

/** Build a JSON skeleton for a nested object/array schema to help users start typing. */
function skeleton(raw: JsonSchema, root: JsonSchema, depth = 0): unknown {
  const n = normalize(raw, root)
  const s = n.schema
  if (s.default !== undefined && s.default !== null) return s.default
  if (depth > 3) return null
  switch (n.kind) {
    case 'enum':
      return n.options?.[0] ?? null
    case 'boolean':
      return false
    case 'integer':
    case 'number':
      return 0
    case 'string':
      return ''
    case 'multienum':
      return []
    default:
      break
  }
  if (s.type === 'array') return s.prefixItems ? s.prefixItems.map((p) => skeleton(p, root, depth + 1)) : []
  if (s.type === 'object' && s.properties) {
    const out: Dict = {}
    for (const k of s.required ?? Object.keys(s.properties)) out[k] = skeleton(s.properties[k], root, depth + 1)
    return out
  }
  if (s.type === 'object') return {}
  return null
}

/** Defaults from schema (pydantic defaults), plus the first option for required enums. */
export function schemaDefaults(schema: JsonSchema | undefined): Dict {
  if (!schema?.properties) return {}
  const out: Dict = {}
  const req = new Set(schema.required ?? [])
  for (const [k, raw] of Object.entries(schema.properties)) {
    const n = normalize(raw, schema)
    const d = raw.default !== undefined ? raw.default : n.schema.default
    if (d !== undefined && d !== null) out[k] = structuredClone(d)
    else if (req.has(k) && n.kind === 'enum' && n.options?.length) out[k] = n.options[0]
  }
  return out
}

/** Client-side checks; the server remains the authority (POST /engines/{id}/validate). */
export function validateValue(schema: JsonSchema | undefined, value: Dict): Record<string, string> {
  const errs: Record<string, string> = {}
  if (!schema?.properties) return errs
  for (const k of schema.required ?? []) {
    if (value[k] === undefined || value[k] === '') errs[k] = 'required'
  }
  for (const [k, raw] of Object.entries(schema.properties)) {
    const v = value[k]
    if (v === undefined || v === null || errs[k]) continue
    const n = normalize(raw, schema)
    const s = n.schema
    if ((n.kind === 'number' || n.kind === 'integer') && typeof v === 'number') {
      if (n.kind === 'integer' && !Number.isInteger(v)) errs[k] = 'must be an integer'
      else if (s.minimum !== undefined && v < s.minimum) errs[k] = `must be ≥ ${s.minimum}`
      else if (s.maximum !== undefined && v > s.maximum) errs[k] = `must be ≤ ${s.maximum}`
      else if (s.exclusiveMinimum !== undefined && v <= s.exclusiveMinimum) errs[k] = `must be > ${s.exclusiveMinimum}`
      else if (s.exclusiveMaximum !== undefined && v >= s.exclusiveMaximum) errs[k] = `must be < ${s.exclusiveMaximum}`
    }
    if (n.kind === 'string' && typeof v === 'string') {
      if (s.minLength !== undefined && v.length < s.minLength) errs[k] = `at least ${s.minLength} characters`
      if (s.maxLength !== undefined && v.length > s.maxLength) errs[k] = `at most ${s.maxLength} characters`
    }
  }
  return errs
}

const isRef = (v: unknown) => typeof v === 'object' && v !== null && !Array.isArray(v) && Object.keys(v).length === 1 && '$ref' in v

/* ------------------------------------------------------------------ fields */

function NumberField({ value, onChange, integer, placeholder, onError }: { value: unknown; onChange: (v: number | undefined) => void; integer: boolean; placeholder?: string; onError: (e: string | null) => void }) {
  const [text, setText] = useState(value === undefined || value === null ? '' : String(value))
  const last = useRef(value)
  useEffect(() => {
    if (value !== last.current) {
      last.current = value
      setText(value === undefined || value === null ? '' : String(value))
    }
  }, [value])
  return (
    <Input
      inputMode="decimal"
      className="font-mono"
      value={text}
      placeholder={placeholder}
      onChange={(e) => {
        const t = e.target.value
        setText(t)
        if (t.trim() === '') {
          last.current = undefined
          onError(null)
          onChange(undefined)
          return
        }
        const n = Number(t)
        if (!Number.isFinite(n) || (integer && !Number.isInteger(n))) {
          onError(integer ? 'enter an integer' : 'enter a number')
          return
        }
        onError(null)
        last.current = n
        onChange(n)
      }}
    />
  )
}

function JsonField({
  value,
  onChange,
  onError,
  placeholder,
  rows = 3,
}: {
  value: unknown
  onChange: (v: unknown) => void
  onError: (e: string | null) => void
  placeholder?: string
  rows?: number
}) {
  const fmt = (v: unknown) => (v === undefined ? '' : JSON.stringify(v, null, v && typeof v === 'object' && JSON.stringify(v).length > 70 ? 2 : undefined))
  const [text, setText] = useState(fmt(value))
  const last = useRef(JSON.stringify(value))
  useEffect(() => {
    const s = JSON.stringify(value)
    if (s !== last.current) {
      last.current = s
      setText(fmt(value))
      onError(null)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value])
  const big = text.length > 20000
  return (
    <Textarea
      mono
      spellCheck={false}
      rows={Math.min(14, Math.max(rows, text.split('\n').length))}
      value={big ? text.slice(0, 20000) + '\n…' : text}
      readOnly={big}
      placeholder={placeholder}
      onChange={(e) => {
        const t = e.target.value
        setText(t)
        if (t.trim() === '') {
          last.current = undefined as unknown as string
          onError(null)
          onChange(undefined)
          return
        }
        try {
          const v = JSON.parse(t) as unknown
          last.current = JSON.stringify(v)
          onError(null)
          onChange(v)
        } catch (err) {
          onError(`invalid JSON: ${(err as Error).message}`)
        }
      }}
    />
  )
}

export interface SchemaFormProps {
  schema: JsonSchema
  value: Dict
  onChange: (v: Dict) => void
  /** reports combined client-side errors (required, bounds, JSON syntax) */
  onErrors?: (errors: Record<string, string>) => void
  datasetRefs?: boolean
  hidden?: string[]
  /** extra controls rendered next to a JSON field label, e.g. upstream output pickers */
  extraFieldAction?: (name: string, set: (v: unknown) => void) => ReactNode
  columns?: 1 | 2
}

export function SchemaForm({ schema, value, onChange, onErrors, datasetRefs = true, hidden, extraFieldAction, columns = 2 }: SchemaFormProps) {
  const [jsonErrs, setJsonErrs] = useState<Record<string, string>>({})
  const [picker, setPicker] = useState<string | null>(null)
  const props = schema.properties ?? {}
  const required = useMemo(() => new Set(schema.required ?? []), [schema])
  const valueRef = useRef(value)
  valueRef.current = value

  const set = useCallback(
    (k: string, v: unknown) => {
      const next = { ...valueRef.current }
      if (v === undefined) delete next[k]
      else next[k] = v
      onChange(next)
    },
    [onChange],
  )
  const setErr = useCallback((k: string, e: string | null) => {
    setJsonErrs((prev) => {
      if ((prev[k] ?? null) === e) return prev
      const n = { ...prev }
      if (e) n[k] = e
      else delete n[k]
      return n
    })
  }, [])

  const errors = useMemo(() => ({ ...validateValue(schema, value), ...jsonErrs }), [schema, value, jsonErrs])
  const errKey = JSON.stringify(errors)
  useEffect(() => {
    onErrors?.(errors)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [errKey])

  const entries = Object.entries(props).filter(([k]) => !hidden?.includes(k))
  if (entries.length === 0) return <div className="text-xs text-muted">This algorithm takes no inputs.</div>

  return (
    <>
      <div className={cx('grid gap-x-4 gap-y-3', columns === 2 && 'md:grid-cols-2')}>
        {entries.map(([k, raw]) => {
          const n = normalize(raw, schema)
          const s = n.schema
          const label = (
            <span className="inline-flex items-center gap-1.5">
              <span>{raw.title ?? s.title ?? titleCase(k)}</span>
              {required.has(k) && <span className="text-danger">*</span>}
              <span className="font-mono text-[10px] font-normal text-muted">{k}</span>
            </span>
          )
          const desc = raw.description ?? s.description
          const tl = typeLabel(raw, schema)
          const hint = (
            <>
              {desc && <span>{desc} </span>}
              <span className="font-mono text-[10px] opacity-80">
                {tl}
                {n.nullable ? ' | null' : ''}
                {s.minimum !== undefined ? ` · ≥${s.minimum}` : ''}
                {s.exclusiveMinimum !== undefined ? ` · >${s.exclusiveMinimum}` : ''}
                {s.maximum !== undefined ? ` · ≤${s.maximum}` : ''}
                {s.exclusiveMaximum !== undefined ? ` · <${s.exclusiveMaximum}` : ''}
              </span>
            </>
          )
          const v = value[k]
          const err = errors[k]
          const wide = n.kind === 'json' || n.kind === 'multienum'
          let control: ReactNode
          if (isRef(v) && n.kind !== 'json') {
            control = (
              <div className="flex items-center gap-2">
                <code className="min-w-0 flex-1 truncate rounded border border-accent/40 bg-accent/8 px-2 py-1 font-mono text-xs">{JSON.stringify(v)}</code>
                <Button size="sm" variant="ghost" onClick={() => set(k, undefined)}>
                  clear
                </Button>
              </div>
            )
          } else
            switch (n.kind) {
              case 'enum':
                control = (
                  <Select
                    value={v === undefined || v === null ? '' : JSON.stringify(v)}
                    onChange={(e) => set(k, e.target.value === '' ? undefined : JSON.parse(e.target.value))}
                  >
                    {(!required.has(k) || v === undefined) && <option value="">{required.has(k) ? '— select —' : '(default / none)'}</option>}
                    {n.options?.map((o) => (
                      <option key={JSON.stringify(o)} value={JSON.stringify(o)}>
                        {String(o)}
                      </option>
                    ))}
                  </Select>
                )
                break
              case 'boolean':
                control = <Checkbox label={v === undefined ? 'unset (default)' : v ? 'true' : 'false'} checked={!!v} onChange={(b) => set(k, b)} />
                break
              case 'integer':
              case 'number':
                control = (
                  <NumberField
                    value={v}
                    integer={n.kind === 'integer'}
                    placeholder={n.nullable ? 'null (leave empty)' : undefined}
                    onChange={(x) => set(k, x)}
                    onError={(e) => setErr(k, e)}
                  />
                )
                break
              case 'string': {
                const long = /text|query|sparql|document|question|code|content|statement/i.test(k) || (s.maxLength ?? 0) > 300
                const mono = /expr|equation|formula|function|rhs|sparql|query|pattern|latex|code/i.test(k + (desc ?? ''))
                control = long ? (
                  <Textarea rows={3} mono={mono} value={typeof v === 'string' ? v : ''} onChange={(e) => set(k, e.target.value === '' ? undefined : e.target.value)} />
                ) : (
                  <Input
                    className={mono ? 'font-mono' : undefined}
                    value={typeof v === 'string' ? v : v === undefined || v === null ? '' : String(v)}
                    placeholder={n.nullable ? 'null (leave empty)' : (s.examples?.[0] as string | undefined)}
                    onChange={(e) => set(k, e.target.value === '' ? undefined : e.target.value)}
                  />
                )
                break
              }
              case 'multienum': {
                const arr = Array.isArray(v) ? (v as unknown[]) : []
                control = (
                  <div className="flex flex-wrap gap-x-3 gap-y-1">
                    {n.options?.map((o) => (
                      <Checkbox
                        key={String(o)}
                        label={<span className="font-mono text-xs">{String(o)}</span>}
                        checked={arr.includes(o)}
                        onChange={(b) => set(k, b ? [...arr, o] : arr.filter((x) => x !== o))}
                      />
                    ))}
                  </div>
                )
                break
              }
              default: {
                let ph: string | undefined
                try {
                  ph = JSON.stringify(skeleton(raw, schema))
                } catch {
                  ph = undefined
                }
                control = <JsonField value={v} onChange={(x) => set(k, x)} onError={(e) => setErr(k, e)} placeholder={ph ? `e.g. ${ph}` : 'JSON value'} />
              }
            }
          const actions = (
            <span className="ml-auto inline-flex gap-1">
              {datasetRefs && (n.kind === 'json' || n.kind === 'string' || n.kind === 'number') && (
                <button type="button" className="cursor-pointer text-[11px] font-normal text-accent hover:underline" onClick={() => setPicker(k)} title="Insert a {&quot;$ref&quot;: &quot;dataset:…&quot;} reference">
                  + dataset ref
                </button>
              )}
              {extraFieldAction?.(k, (x) => set(k, x))}
              {n.kind === 'json' && v === undefined && (
                <button
                  type="button"
                  className="cursor-pointer text-[11px] font-normal text-muted hover:text-fg"
                  onClick={() => set(k, skeleton(raw, schema))}
                  title="Insert a skeleton value derived from the schema"
                >
                  skeleton
                </button>
              )}
            </span>
          )
          return (
            <Field
              key={k}
              className={cx(wide && columns === 2 && 'md:col-span-2')}
              label={
                <span className="flex w-full items-center gap-2">
                  {label}
                  {actions}
                </span>
              }
              hint={hint}
              error={err}
            >
              <div data-field={k} role="group" aria-label={k}>
                {control}
              </div>
            </Field>
          )
        })}
      </div>
      <DatasetPicker
        open={picker !== null}
        onClose={() => setPicker(null)}
        onPick={(ref) => {
          if (picker) set(picker, { $ref: ref })
        }}
      />
    </>
  )
}
