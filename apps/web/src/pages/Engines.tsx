import { useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { useEngines } from '../lib/queries'
import type { EngineMeta } from '../lib/types'
import { Badge, Button, Checkbox, EmptyState, ErrorBox, Input, Loading, PageHeader, Select, StatusBadge, Table, Td, Th, Tr } from '../components/ui'

function uniq(xs: string[]) {
  return [...new Set(xs)].sort((a, b) => a.localeCompare(b))
}

export default function Engines() {
  const { data, isLoading, error } = useEngines()
  const [sp, setSp] = useSearchParams()
  const nav = useNavigate()
  const [view, setView] = useState<'grid' | 'table'>('grid')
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
        title="Engine Explorer"
        subtitle="All registered computational engines, fetched live from the registry. Status labels are honest maturity markers: implemented, experimental, partial, optional, external, planned."
        actions={
          <div className="flex gap-1">
            <Button size="sm" variant={view === 'grid' ? 'primary' : 'outline'} onClick={() => setView('grid')}>
              Grid
            </Button>
            <Button size="sm" variant={view === 'table' ? 'primary' : 'outline'} onClick={() => setView('table')}>
              Table
            </Button>
          </div>
        }
      />
      <div className="mb-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-6">
        <Input className="lg:col-span-2" placeholder="Search engines, capabilities, algorithms…" value={f.q} onChange={(e) => set('q', e.target.value)} />
        {(['subsystem', 'domain', 'status', 'modality'] as const).map((k) => (
          <Select key={k} value={f[k]} onChange={(e) => set(k, e.target.value)}>
            <option value="">All {k === 'modality' ? 'modalities' : k === 'status' ? 'statuses' : `${k}s`}</option>
            {opts[k].map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </Select>
        ))}
      </div>
      <div className="mb-3 flex items-center gap-4 text-xs text-muted">
        <Checkbox label="with available algorithms only" checked={f.available} onChange={(b) => set('available', b ? '1' : '')} />
        <span>
          {filtered.length} of {engines.length} engines
        </span>
      </div>
      {isLoading && <Loading />}
      <ErrorBox error={error} />
      {data && filtered.length === 0 && <EmptyState title="No engines match these filters">Clear the filters or search for a capability.</EmptyState>}
      {view === 'grid' ? (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((e) => (
            <Link key={e.id} to={`/engines/${e.id}`} className="group flex flex-col rounded-md border border-line bg-panel p-3 transition-colors hover:border-accent/60">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[11px] text-muted">#{e.number}</span>
                    <span className="truncate font-semibold group-hover:text-accent">{e.name}</span>
                  </div>
                  <div className="font-mono text-[11px] text-muted">
                    {e.id} · v{e.version} · {e.subsystem}
                  </div>
                </div>
                <div className="flex shrink-0 flex-col items-end gap-1">
                  <StatusBadge status={e.status} />
                  {!e.enabled && <Badge tone="danger">disabled</Badge>}
                </div>
              </div>
              <p className="mt-2 line-clamp-3 text-xs text-muted">{e.description}</p>
              <div className="mt-2 flex flex-wrap gap-1">
                {e.data_modalities.slice(0, 4).map((m) => (
                  <Badge key={m} tone="muted">
                    {m}
                  </Badge>
                ))}
              </div>
              <div className="mt-auto flex items-center justify-between pt-2 text-[11px] text-muted">
                <span>
                  <span className="font-mono text-fg">{avail(e)}</span>/{e.algorithms.length} algorithms available
                </span>
                {e.planned.length > 0 && <span>{e.planned.length} planned</span>}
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
