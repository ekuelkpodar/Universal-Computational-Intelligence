import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { resolveTargets, useEngines, type LauncherTarget } from '../lib/queries'
import type { Dict, Job, JsonSchema } from '../lib/types'
import { RunAlgorithm } from './RunAlgorithm'
import { Badge, Card, EmptyState, ErrorBox, Input, Loading, StatusBadge, cx } from './ui'

/**
 * Curated launcher: shows algorithms from the live registry that match a laboratory's targets.
 * Engines that are not (yet) registered are listed as such instead of being faked.
 */
export function LabLauncher({
  targets,
  presets,
  presetFn,
  onFinished,
  title = 'Launchers',
  initial,
  footer,
  formTitle,
  resetKey,
}: {
  /** changing it re-creates the form so presets are re-applied */
  resetKey?: string
  targets: LauncherTarget[]
  presets?: Record<string, Dict>
  presetFn?: (engineId: string, algorithmId: string, schema: JsonSchema) => Dict | undefined
  onFinished?: (job: Job, key: string) => void
  title?: ReactNode
  initial?: string
  footer?: ReactNode
  formTitle?: ReactNode
}) {
  const engines = useEngines()
  const { found, missing } = useMemo(() => resolveTargets(engines.data, targets), [engines.data, targets])
  const [sel, setSel] = useState<string | null>(initial ?? null)
  const [filter, setFilter] = useState('')

  useEffect(() => {
    if (sel || !found.length) return
    const first = found[0]
    const a = first.algorithms.find((x) => x.available) ?? first.algorithms[0]
    if (a) setSel(`${first.engine.id}.${a.id}`)
  }, [found, sel])

  if (engines.isLoading) return <Loading label="Loading engine registry…" />
  if (engines.error) return <ErrorBox error={engines.error} />

  const [selEngine, selAlg] = sel ? [sel.slice(0, sel.indexOf('.')), sel.slice(sel.indexOf('.') + 1)] : [undefined, undefined]

  return (
    <div className="grid gap-3 lg:grid-cols-[260px_minmax(0,1fr)]">
      <Card title={title} bodyClassName="p-2">
        {found.length > 3 && <Input className="mb-2 h-7" placeholder="filter…" value={filter} onChange={(e) => setFilter(e.target.value)} />}
        <div className="max-h-[70vh] space-y-3 overflow-y-auto">
          {found.map(({ engine, algorithms }) => (
            <div key={engine.id}>
              <Link to={`/engines/${engine.id}`} className="mb-1 flex items-center justify-between px-1 text-[11px] font-semibold uppercase tracking-wide text-muted hover:text-accent">
                <span>{engine.name}</span>
                {!engine.enabled && <Badge tone="danger">disabled</Badge>}
              </Link>
              {algorithms
                .filter((a) => !filter || a.id.includes(filter.toLowerCase()) || a.name.toLowerCase().includes(filter.toLowerCase()))
                .map((a) => {
                  const key = `${engine.id}.${a.id}`
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setSel(key)}
                      title={a.description}
                      className={cx(
                        'flex w-full cursor-pointer items-center justify-between gap-1 rounded px-1.5 py-1 text-left text-xs',
                        sel === key ? 'bg-accent/15 text-fg' : 'text-muted hover:bg-panel-2 hover:text-fg',
                        !a.available && 'opacity-60',
                      )}
                    >
                      <span className="truncate font-mono">{a.id}</span>
                      {a.status !== 'implemented' && <StatusBadge status={a.status} />}
                    </button>
                  )
                })}
            </div>
          ))}
          {missing.length > 0 && (
            <div className="rounded border border-dashed border-line p-2 text-[11px] text-muted">
              Not registered in this installation: {missing.map((m) => <code key={m} className="mr-1 font-mono">{m}</code>)}
            </div>
          )}
        </div>
      </Card>
      <div className="min-w-0 space-y-3">
        {found.length === 0 ? (
          <EmptyState title="None of this laboratory's engines are registered yet">
            Looking for: {targets.map((t) => t.engine).join(', ')}. Engines are added to the registry continuously; they will appear here automatically.
          </EmptyState>
        ) : selEngine && selAlg ? (
          <RunAlgorithm
            key={`${sel}|${resetKey ?? ''}`}
            engineId={selEngine}
            algorithmId={selAlg}
            lockEngine
            presets={presets}
            presetFn={presetFn}
            title={formTitle ?? `${selEngine}.${selAlg}`}
            onFinished={onFinished ? (j) => onFinished(j, sel!) : undefined}
          />
        ) : null}
        {footer}
      </div>
    </div>
  )
}
