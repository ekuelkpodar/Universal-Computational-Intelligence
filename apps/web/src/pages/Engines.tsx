import { useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { useEngines } from '../lib/queries'
import type { EngineMeta } from '../lib/types'
import { ArrowRight, Boxes, FilterX, LayoutGrid, Rows3 } from 'lucide-react'
import { loadJSON, saveJSON } from '../lib/settings'
import { Badge, Button, Checkbox, EmptyState, ErrorBox, Loading, PageHeader, SearchInput, Segmented, Select, StatusBadge, Table, Td, Th, Tr } from '../components/ui'

function uniq(xs: string[]) {
  return [...new Set(xs)].sort((a, b) => a.localeCompare(b))
}

export default function Engines() {
  const { data, isLoading, error } = useEngines()
  const [sp, setSp] = useSearchParams()
  const nav = useNavigate()
  const [view, setViewState] = useState<'grid' | 'table'>(() => loadJSON('ucip.engines.view', 'grid'))
  const setView = (v: 'grid' | 'table') => {
    setViewState(v)
    saveJSON('ucip.engines.view', v)
  }
  const f = {
    q: sp.get('q') ?? '',
    subsystem: sp.get('subsystem') ?? '',
    domain: sp.get('domain') ?? '',
    status: sp.get('status') ?? '',
    modality: sp.get('modality') ?? '',
    available: sp.get('available') === '1',
  }
  const set = (k: string, v: string) => {
    const n = new URLSearchParams(sp)
    if (v) n.set(k, v)
    else n.delete(k)
    setSp(n, { replace: true })
  }

  const engines = data ?? []
  const opts = useMemo(
    () => ({
      subsystem: uniq(engines.map((e) => e.subsystem)),
      domain: uniq(engines.flatMap((e) => e.domains)),
      status: uniq(engines.map((e) => e.status)),
      modality: uniq(engines.flatMap((e) => e.data_modalities)),
    }),
    [engines],
  )

  const filtered = engines
    .filter((e) => {
      if (f.subsystem && e.subsystem !== f.subsystem) return false
      if (f.domain && !e.domains.includes(f.domain)) return false
      if (f.status && e.status !== f.status) return false
      if (f.modality && !e.data_modalities.includes(f.modality)) return false
      if (f.available && !(e.n_available ?? e.algorithms.filter((a) => a.available).length)) return false
      if (f.q) {
        const q = f.q.toLowerCase()
        const hay = [e.id, e.name, e.description, ...e.capabilities, ...e.algorithms.map((a) => a.id + ' ' + a.name)].join(' ').toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
    .sort((a, b) => a.number - b.number)

  const avail = (e: EngineMeta) => e.n_available ?? e.algorithms.filter((a) => a.available).length

  return (
    <div>
      <PageHeader
        icon={Boxes}
        title="Engine Explorer"
        subtitle="Every computational engine, fetched live from the registry. Status labels are honest maturity markers: implemented, experimental, partial, optional, external, planned."
        actions={
          <Segmented
            label="View"
            value={view}
            onChange={setView}
            options={[
              { value: 'grid', label: 'Grid', icon: LayoutGrid },
              { value: 'table', label: 'Table', icon: Rows3 },
            ]}
          />
        }
      />
      <div className="mb-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-6">
        <SearchInput className="lg:col-span-2" placeholder="Search engines, capabilities, algorithms…" value={f.q} onChange={(v) => set('q', v)} />
        {(['subsystem', 'domain', 'status', 'modality'] as const).map((k) => (
          <Select key={k} aria-label={`Filter by ${k}`} value={f[k]} onChange={(e) => set(k, e.target.value)}>
            <option value="">All {k === 'modality' ? 'modalities' : k === 'status' ? 'statuses' : `${k}s`}</option>
            {opts[k].map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </Select>
        ))}
      </div>
      <div className="mb-4 flex flex-wrap items-center gap-4 text-xs text-muted">
        <Checkbox label="With available algorithms only" checked={f.available} onChange={(b) => set('available', b ? '1' : '')} />
        <span className="tabular-nums">
          Showing <span className="font-medium text-fg">{filtered.length}</span> of {engines.length} engines
        </span>
        {[...sp.keys()].length > 0 && (
          <Button size="sm" variant="ghost" onClick={() => setSp(new URLSearchParams(), { replace: true })}>
            <FilterX /> Clear filters
          </Button>
        )}
      </div>
      {isLoading && <Loading />}
      <ErrorBox error={error} />
      {data && filtered.length === 0 && (
        <EmptyState
          icon={FilterX}
          title="No engines match these filters"
          action={
            <Button size="sm" onClick={() => setSp(new URLSearchParams(), { replace: true })}>
              Clear filters
            </Button>
          }
        >
          Try a broader search, or search for a capability such as “regression” or “centrality”.
        </EmptyState>
      )}
      {view === 'grid' ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((e) => (
            <Link
              key={e.id}
              to={`/engines/${e.id}`}
              className="group flex min-w-0 flex-col rounded-lg border border-line bg-panel p-4 shadow-xs transition-[border-color,box-shadow] hover:border-accent/50 hover:shadow-sm"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="truncate text-[14px] font-semibold group-hover:text-accent">{e.name}</span>
                  </div>
                  <div className="mt-0.5 flex flex-wrap items-center gap-x-1.5 text-[11px] text-muted">
                    <span className="font-mono">#{e.number}</span>
                    <span aria-hidden>·</span>
                    <span className="font-mono">{e.id}</span>
                    <span aria-hidden>·</span>
                    <span className="truncate">{e.subsystem.replace(/-/g, ' ')}</span>
                  </div>
                </div>
                <div className="flex shrink-0 flex-col items-end gap-1">
                  <StatusBadge status={e.status} />
                  {!e.enabled && <Badge tone="danger">disabled</Badge>}
                </div>
              </div>
              <p className="mt-2.5 line-clamp-3 text-xs leading-relaxed text-muted">{e.description}</p>
              <div className="mt-3 mb-4 flex flex-wrap gap-1">
                {e.data_modalities.slice(0, 4).map((m) => (
                  <Badge key={m} tone="muted">
                    {m}
                  </Badge>
                ))}
              </div>
              <div className="mt-auto flex items-center justify-between gap-2 border-t border-line pt-3 text-[11px] text-muted">
                <span>
                  <span className="font-semibold text-fg tabular-nums">{avail(e)}</span>/{e.algorithms.length} algorithms available
                  {e.planned.length > 0 && <> · {e.planned.length} planned</>}
                </span>
                <span className="inline-flex items-center gap-1 font-medium text-accent opacity-0 transition-opacity group-hover:opacity-100">
                  Open <ArrowRight className="size-3" aria-hidden />
                </span>
              </div>
            </Link>
          ))}
        </div>
      ) : (
        <Table>
          <thead>
            <tr>
              <Th>#</Th>
              <Th>Engine</Th>
              <Th>Subsystem</Th>
              <Th>Status</Th>
              <Th>Algorithms</Th>
              <Th>Domains</Th>
              <Th>Modalities</Th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((e) => (
              <Tr key={e.id} onClick={() => nav(`/engines/${e.id}`)}>
                <Td mono>{e.number}</Td>
                <Td>
                  <div className="font-medium">{e.name}</div>
                  <div className="font-mono text-[11px] text-muted">{e.id}</div>
                </Td>
                <Td className="text-xs">{e.subsystem}</Td>
                <Td>
                  <StatusBadge status={e.status} /> {!e.enabled && <Badge tone="danger">disabled</Badge>}
                </Td>
                <Td mono>
                  {avail(e)}/{e.algorithms.length}
                </Td>
                <Td className="text-xs text-muted">{e.domains.join(', ')}</Td>
                <Td className="text-xs text-muted">{e.data_modalities.join(', ')}</Td>
              </Tr>
            ))}
          </tbody>
        </Table>
      )}
    </div>
  )
}
