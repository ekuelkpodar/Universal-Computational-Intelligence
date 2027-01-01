import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { get, post, splitProblems } from '../lib/api'
import { useAlgorithm, useEngines } from '../lib/queries'
import type { Dict, Job, JsonSchema } from '../lib/types'
import { JobView } from './JobView'
import { SchemaForm, schemaDefaults } from './SchemaForm'
import { Badge, Button, Card, Checkbox, EmptyState, ErrorBox, Field, Input, Loading, Notice, Select, StatusBadge, Textarea, cx } from './ui'

export interface RunAlgorithmProps {
  engineId?: string
  algorithmId?: string
  /** restrict the engine selector to these engines (in this order) */
  engineIds?: string[]
  /** restrict algorithms per engine (ids) */
  algorithmFilter?: (engineId: string, algorithmId: string) => boolean
  lockEngine?: boolean
  /** initial inputs keyed by "engine.algorithm" (merged over schema defaults) */
  presets?: Record<string, Dict>
  /** compute preset inputs from the algorithm's schema (e.g. inject the lab's current graph) */
  presetFn?: (engineId: string, algorithmId: string, schema: JsonSchema) => Dict | undefined
  initialInputs?: Dict
  onFinished?: (job: Job) => void
  onSubmitted?: (job: Job) => void
  title?: ReactNode
  /** render the JobView below the form (default true) */
  showJob?: boolean
  className?: string
  extraActions?: ReactNode
  /** preselect an experiment so runs are recorded under it */
  experimentId?: string
}

interface ValidateResp {
  valid: boolean
  error?: string
  resources?: Dict
}

export function RunAlgorithm({
  engineId,
  algorithmId,
  engineIds,
  algorithmFilter,
  lockEngine,
  presets,
  presetFn,
  initialInputs,
  onFinished,
  onSubmitted,
  title = 'Run algorithm',
  showJob = true,
  className,
  extraActions,
  experimentId,
}: RunAlgorithmProps) {
  const engines = useEngines()
  const [eng, setEng] = useState(engineId ?? '')
  const [alg, setAlg] = useState(algorithmId ?? '')
  const [value, setValue] = useState<Dict>({})
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [raw, setRaw] = useState(false)
  const [rawText, setRawText] = useState('{}')
  const [rawErr, setRawErr] = useState<string | null>(null)
  const [opts, setOpts] = useState<{ seed: string; timeout: string; useCache: boolean; experiment: string; priority: string }>({
    seed: '',
    timeout: '',
    useCache: true,
    experiment: experimentId ?? '',
    priority: '5',
  })
  const [showOpts, setShowOpts] = useState(!!experimentId)
  const [jobIds, setJobIds] = useState<string[]>([])
  const [current, setCurrent] = useState<string | null>(null)
  const [approved, setApproved] = useState(false)
  const initialized = useRef<string>('')

  useEffect(() => {
    if (engineId) setEng(engineId)
  }, [engineId])
  useEffect(() => {
    if (algorithmId) setAlg(algorithmId)
  }, [algorithmId])

  const engineList = useMemo(() => {
    const all = engines.data ?? []
    if (!engineIds) return [...all].sort((a, b) => a.number - b.number)
    return engineIds.map((id) => all.find((e) => e.id === id)).filter((e): e is NonNullable<typeof e> => !!e)
  }, [engines.data, engineIds])

  const engine = engineList.find((e) => e.id === eng)
  const algs = useMemo(() => (engine?.algorithms ?? []).filter((a) => !algorithmFilter || algorithmFilter(engine!.id, a.id)), [engine, algorithmFilter])

  // pick defaults when lists arrive
  useEffect(() => {
    if (!eng && engineList.length) setEng(engineList[0].id)
  }, [eng, engineList])
  useEffect(() => {
    if (engine && (!alg || !algs.some((a) => a.id === alg)) && algs.length) setAlg(algs[0].id)
  }, [engine, alg, algs])

  const detail = useAlgorithm(eng || undefined, alg || undefined)
  const schema = detail.data?.input_schema

  // reset form when the algorithm changes
  useEffect(() => {
    if (!schema || !detail.data) return
    const key = `${eng}.${alg}`
    if (initialized.current === key) return
    initialized.current = key
    setApproved(false)
    const preset = {
      ...(presetFn?.(eng, alg, schema) ?? {}),
      ...(presets?.[key] ?? (key === `${engineId}.${algorithmId}` ? initialInputs : undefined) ?? {}),
    }
    const v = { ...schemaDefaults(schema), ...preset }
    setValue(v)
    setRawText(JSON.stringify(v, null, 2))
    setRawErr(null)
  }, [schema, detail.data, eng, alg, presets, presetFn, initialInputs, engineId, algorithmId])

  const experiments = useQuery({
    queryKey: ['experiments', ''],
    queryFn: () => get<{ id: string; name: string }[]>('/experiments'),
    enabled: showOpts,
  })

  const payload = () => {
    const body: Dict = { algorithm_id: alg, inputs: value, use_cache: opts.useCache, priority: Number(opts.priority) || 5 }
    if (opts.seed.trim() !== '') body.seed = Number(opts.seed)
    if (opts.timeout.trim() !== '') body.timeout_s = Number(opts.timeout)
    if (opts.experiment) body.experiment_id = opts.experiment
    if (approved && algMeta?.approval_required) body.approvals = [algMeta.approval_required]
    return body
  }

  const validate = useMutation({
    mutationFn: () => post<ValidateResp>(`/engines/${encodeURIComponent(eng)}/validate`, payload()),
  })
  const run = useMutation({
    mutationFn: () => post<Job>(`/engines/${encodeURIComponent(eng)}/execute`, payload()),
    onSuccess: (job) => {
      setJobIds((ids) => [job.id, ...ids.filter((i) => i !== job.id)].slice(0, 20))
      setCurrent(job.id)
      onSubmitted?.(job)
    },
  })

  const setRawMode = (on: boolean) => {
    if (on) setRawText(JSON.stringify(value, null, 2))
    setRaw(on)
  }

  const algMeta = algs.find((a) => a.id === alg)
  const clientErrors = Object.keys(errors).length + (raw && rawErr ? 1 : 0)
  const needsApproval = !!algMeta?.approval_required && !approved
  const unavailable = algMeta && (!algMeta.available || algMeta.status === 'planned')

  if (engines.isLoading) return <Loading label="Loading engine registry…" />
  if (engines.error) return <ErrorBox error={engines.error} title="Engine registry unavailable" />
  if (!engineList.length)
    return (
      <EmptyState title="No matching engines are registered">
        {engineIds ? `This launcher looks for: ${engineIds.join(', ')}. They will appear here once registered.` : 'The engine registry is empty.'}
      </EmptyState>
    )

  return (
    <div className={cx('space-y-3', className)}>
      <Card
        title={title}
        actions={
          <>
            {extraActions}
            <Checkbox label="raw JSON" checked={raw} onChange={setRawMode} />
          </>
        }
      >
        <div className="grid gap-3 md:grid-cols-2">
          <Field label="Engine">
            <Select value={eng} disabled={lockEngine} onChange={(e) => { setEng(e.target.value); setAlg('') }}>
              {engineList.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.number}. {e.name} ({e.id}){e.enabled ? '' : ' — disabled'}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Algorithm">
            <Select value={alg} onChange={(e) => setAlg(e.target.value)}>
              {algs.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.id} — {a.status}
                  {a.available ? '' : ' (unavailable)'}
                </option>
              ))}
            </Select>
          </Field>
        </div>

        {algMeta && (
          <div className="mt-3 space-y-1.5 rounded border border-line bg-panel-2/60 p-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-semibold">{algMeta.name}</span>
              <StatusBadge status={algMeta.status} />
              {!algMeta.available && <Badge tone="danger">missing: {algMeta.missing.join(', ') || 'dependency'}</Badge>}
              {algMeta.complexity && <Badge tone="muted">{algMeta.complexity}</Badge>}
              <Badge tone="muted">{algMeta.backend}</Badge>
              {!algMeta.deterministic && <Badge tone="muted">stochastic (set a seed)</Badge>}
              {algMeta.long_running && <Badge tone="warn">long-running</Badge>}
              {algMeta.approval_required && <Badge tone="warn">needs approval: {algMeta.approval_required}</Badge>}
              {engine && !engine.enabled && <Badge tone="danger">engine disabled</Badge>}
            </div>
            <div className="text-muted">{algMeta.description}</div>
            {algMeta.assumptions.length > 0 && (
              <div>
                <span className="font-medium">Assumptions: </span>
                <span className="text-muted">{algMeta.assumptions.join(' · ')}</span>
              </div>
            )}
          </div>
        )}

        <div className="mt-3">
          {detail.isLoading && <Loading label="Loading input schema…" />}
          <ErrorBox error={detail.error} />
          {schema &&
            (raw ? (
              <Field label="Inputs (JSON object)" error={rawErr}>
                <Textarea
                  mono
                  rows={Math.min(24, Math.max(8, rawText.split('\n').length))}
                  value={rawText}
                  spellCheck={false}
                  onChange={(e) => {
                    setRawText(e.target.value)
                    try {
                      const v = JSON.parse(e.target.value) as unknown
                      if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new Error('must be a JSON object')
                      setValue(v as Dict)
                      setRawErr(null)
                    } catch (err) {
                      setRawErr((err as Error).message)
                    }
                  }}
                />
              </Field>
            ) : (
              <SchemaForm schema={schema} value={value} onChange={setValue} onErrors={setErrors} />
            ))}
        </div>

        <div className="mt-3">
          <button type="button" className="cursor-pointer text-xs text-muted hover:text-fg" onClick={() => setShowOpts(!showOpts)}>
            {showOpts ? '▾' : '▸'} Execution options (seed, timeout, cache, experiment)
          </button>
          {showOpts && (
            <div className="mt-2 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <Field label="Seed" hint="reproducible randomness">
                <Input className="font-mono" value={opts.seed} onChange={(e) => setOpts({ ...opts, seed: e.target.value.replace(/[^0-9]/g, '') })} placeholder="none" />
              </Field>
              <Field label="Timeout (s)">
                <Input className="font-mono" value={opts.timeout} onChange={(e) => setOpts({ ...opts, timeout: e.target.value.replace(/[^0-9.]/g, '') })} placeholder="server default" />
              </Field>
              <Field label="Priority" hint="0 (high) – 9">
                <Select value={opts.priority} onChange={(e) => setOpts({ ...opts, priority: e.target.value })}>
                  {Array.from({ length: 10 }, (_, i) => (
                    <option key={i} value={String(i)}>
                      {i}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Experiment">
                <Select value={opts.experiment} onChange={(e) => setOpts({ ...opts, experiment: e.target.value })}>
                  <option value="">— none —</option>
                  {experiments.data?.map((x) => (
                    <option key={x.id} value={x.id}>
                      {x.name}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Cache">
                <Checkbox label="reuse cached result" checked={opts.useCache} onChange={(b) => setOpts({ ...opts, useCache: b })} />
              </Field>
            </div>
          )}
        </div>

        {algMeta?.approval_required && (
          <Notice tone="warn" className="mt-3">
            This algorithm opens a live, read-only connection to an external system. It runs only if an administrator has
            put the endpoint on the server's allow-list, and only when you approve this run (the approval is audited and
            covers this run only).
            <div className="mt-2">
              <Checkbox label={`I approve this ${algMeta.approval_required.replace('_', ' ')} for this run`} checked={approved} onChange={setApproved} />
            </div>
          </Notice>
        )}

        <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-line pt-3">
          <Button variant="outline" onClick={() => validate.mutate()} loading={validate.isPending} disabled={!alg || !schema}>
            Validate
          </Button>
          <Button variant="primary" onClick={() => run.mutate()} loading={run.isPending} disabled={!alg || !schema || !!unavailable || needsApproval}>
            Run
          </Button>
          {clientErrors > 0 && <span className="text-xs text-warn">{clientErrors === 1 ? '1 field needs attention' : `${clientErrors} fields need attention`} — the server checks again on submit</span>}
          {unavailable && <span className="text-xs text-danger">This algorithm is not executable in this installation.</span>}
          {validate.data && (
            <span className={cx('text-xs', validate.data.valid ? 'text-ok' : 'text-danger')}>
              {validate.data.valid ? '✓ inputs valid' : '✕ invalid'}
              {validate.data.resources && (
                <span className="ml-2 font-mono text-muted">
                  est. {String(validate.data.resources.cpu_cores ?? '?')} CPU · {String(validate.data.resources.memory_mb ?? '?')} MB
                  {validate.data.resources.complexity ? ` · ${String(validate.data.resources.complexity)}` : ''}
                </span>
              )}
            </span>
          )}
        </div>
        {validate.data && !validate.data.valid && validate.data.error && <ValidationProblems message={validate.data.error} />}
        {validate.data && !validate.data.valid && JSON.stringify(payload()).includes('"$ref"') && (
          <div className="mt-1 text-xs text-warn">
            Note: the validate endpoint does not resolve dataset/node <code>$ref</code> references (execution does), so a type error on a referenced field may be spurious — try Run.
          </div>
        )}
        <ErrorBox error={validate.error} className="mt-2" />
        <ErrorBox error={run.error} className="mt-2" title="Submission failed" />
      </Card>

      {showJob && jobIds.length > 1 && (
        <div className="flex flex-wrap items-center gap-1 text-xs">
          <span className="text-muted">Runs this session:</span>
          {jobIds.map((id) => (
            <button
              key={id}
              type="button"
              onClick={() => setCurrent(id)}
              className={cx('cursor-pointer rounded border px-1.5 font-mono', id === current ? 'border-accent text-fg' : 'border-line text-muted hover:text-fg')}
            >
              {id.slice(-6)}
            </button>
          ))}
        </div>
      )}
      {showJob && current && <JobView key={current} jobId={current} onFinished={onFinished} />}
      {!showJob && current && <Notice>Submitted job {current}</Notice>}
    </div>
  )
}

/** The server's validation verdict, one problem per line. */
function ValidationProblems({ message }: { message: string }) {
  const { heading, problems } = splitProblems(message)
  return (
    <div role="alert" className="mt-2 max-h-48 overflow-auto rounded-md border border-danger/40 bg-danger/8 px-3 py-2 text-xs text-danger">
      <div className="font-semibold">{problems.length ? `${heading}:` : heading}</div>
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
