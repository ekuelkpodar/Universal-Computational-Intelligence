import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useDatasets } from '../lib/queries'
import type { Dataset } from '../lib/types'
import { Badge, Button, Dialog, EmptyState, ErrorBox, Input, Loading, Select, cx } from './ui'

export type RefMode = 'column' | 'columns' | 'table'

export function datasetRef(id: string, mode: RefMode, cols: string[]): string {
  if (mode === 'table' || cols.length === 0) return `dataset:${id}`
  if (mode === 'column') return `dataset:${id}#${cols[0]}`
  return `dataset:${id}#${cols.join(',')}`
}

/**
 * Pick a registered dataset (and optionally columns) and return a `{"$ref": "dataset:<id>#<col>"}` reference string.
 * The backend resolves: dataset:<id> → {column: values}, #col → list, #c1,c2 → rows.
 */
export function DatasetPicker({
  open,
  onClose,
  onPick,
  defaultMode = 'column',
}: {
  open: boolean
  onClose: () => void
  onPick: (ref: string, ds: Dataset, cols: string[]) => void
  defaultMode?: RefMode
}) {
  const [search, setSearch] = useState('')
  const { data, isLoading, error } = useDatasets(search || undefined)
  const [dsId, setDsId] = useState<string>('')
  const [mode, setMode] = useState<RefMode>(defaultMode)
  const [cols, setCols] = useState<string[]>([])
  const ds = data?.find((d) => d.id === dsId)
  const columns = ds?.schema?.map((c) => c.name) ?? ds?.profile?.columns?.map((c) => c.name) ?? []

  const toggle = (c: string) => {
    if (mode === 'column') setCols([c])
    else setCols(cols.includes(c) ? cols.filter((x) => x !== c) : [...cols, c])
  }
  const ref = ds ? datasetRef(ds.id, mode, cols) : ''
  const canPick = !!ds && (mode === 'table' || cols.length > 0)

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Insert dataset reference"
      wide
      footer={
        <>
          <span className="mr-auto self-center font-mono text-xs text-muted">{ref ? JSON.stringify({ $ref: ref }) : ''}</span>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={!canPick}
            onClick={() => {
              if (ds) onPick(ref, ds, cols)
              onClose()
            }}
          >
            Insert reference
          </Button>
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="space-y-2">
          <Input placeholder="Search datasets…" value={search} onChange={(e) => setSearch(e.target.value)} />
          {isLoading && <Loading />}
          <ErrorBox error={error} />
          {data && data.length === 0 && (
            <EmptyState title="No datasets registered">
              Upload one in the <Link className="text-accent underline" to="/datasets" onClick={onClose}>Dataset Workspace</Link>.
            </EmptyState>
          )}
          <div className="max-h-72 space-y-1 overflow-y-auto">
            {data?.map((d) => (
              <button
                type="button"
                key={d.id}
                onClick={() => {
                  setDsId(d.id)
                  setCols([])
                }}
                className={cx(
                  'block w-full cursor-pointer rounded border px-2 py-1.5 text-left text-xs',
                  d.id === dsId ? 'border-accent bg-accent/10' : 'border-line hover:bg-panel-2',
                )}
              >
                <div className="font-medium">{d.name}</div>
                <div className="font-mono text-[11px] text-muted">
                  {d.id} · v{d.version ?? 1} · {d.dimensions?.join('×') ?? d.modality}
                </div>
              </button>
            ))}
          </div>
        </div>
        <div className="space-y-2">
          {!ds ? (
            <div className="text-xs text-muted">Select a dataset to choose columns.</div>
          ) : (
            <>
              <Select value={mode} onChange={(e) => { setMode(e.target.value as RefMode); setCols([]) }}>
                <option value="column">Single column → list of values</option>
                <option value="columns">Several columns → list of rows</option>
                <option value="table">Whole table → {'{column: values}'}</option>
              </Select>
              {mode !== 'table' && (
                <div className="flex max-h-64 flex-wrap gap-1 overflow-y-auto">
                  {columns.map((c) => {
                    const kind = ds.schema?.find((s) => s.name === c)?.kind
                    return (
                      <button
                        type="button"
                        key={c}
                        onClick={() => toggle(c)}
                        className={cx(
                          'cursor-pointer rounded border px-2 py-0.5 font-mono text-xs',
                          cols.includes(c) ? 'border-accent bg-accent/15 text-fg' : 'border-line text-muted hover:text-fg',
                        )}
                      >
                        {c}
                        {kind && <Badge tone="muted" className="ml-1">{kind}</Badge>}
                      </button>
                    )
                  })}
                </div>
              )}
              {mode === 'columns' && cols.length > 0 && <div className="text-[11px] text-muted">Order: {cols.join(', ')}</div>}
            </>
          )}
        </div>
      </div>
    </Dialog>
  )
}
