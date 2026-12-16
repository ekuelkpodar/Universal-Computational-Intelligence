import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { get } from '../lib/api'
import { Badge, EmptyState, ErrorBox, Input, Loading, PageHeader } from '../components/ui'

export interface DomainSummary {
  id: string
  name: string
  version: string
  description: string
  disciplines: string[]
  supported_engines: string[]
  available_engines: string[]
  n_workflows: number
  n_datasets: number
  disclaimers: string[]
}

export default function Domains() {
  const [search, setSearch] = useState('')
  const q = useQuery({ queryKey: ['domains'], queryFn: () => get<DomainSummary[]>('/domains') })
  const s = search.toLowerCase()
  const list = (q.data ?? []).filter(
    (d) => !s || d.name.toLowerCase().includes(s) || d.description.toLowerCase().includes(s) || d.disciplines.some((x) => x.toLowerCase().includes(s)),
  )
  return (
    <div>
      <PageHeader
        title="Domain Marketplace"
        subtitle="Domain plugins package an ontology, units, constraints, example datasets and ready-made workflows on top of the shared engines. Plugins never ship their own engines."
      />
      <div className="mb-3 flex gap-2">
        <Input className="max-w-md" placeholder="Search domains, disciplines…" value={search} onChange={(e) => setSearch(e.target.value)} />
        <span className="self-center whitespace-nowrap text-xs text-muted">{list.length} domains</span>
      </div>
      {q.isLoading && <Loading />}
      <ErrorBox error={q.error} />
      {q.data && q.data.length === 0 && (
        <EmptyState title="No domain plugins installed">
          Add a directory with a <code>domain.json</code> manifest under the repository <code>domains/</code> folder (or a path in <code>UCIP_DOMAINS_PATH</code>) and restart the API.
          Load errors, if any, are listed under Administration.
        </EmptyState>
      )}
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {list.map((d) => {
          const missing = d.supported_engines.filter((e) => !d.available_engines.includes(e))
          return (
            <Link
              key={d.id}
              to={`/domains/${d.id}`}
              className="flex flex-col rounded-md border border-line bg-panel p-3 transition-colors hover:border-accent/60"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="font-semibold">{d.name}</div>
                  <div className="font-mono text-[10px] text-muted">
                    {d.id} · v{d.version}
                  </div>
                </div>
                <div className="flex gap-1">
                  <Badge tone="muted">{d.n_workflows} workflows</Badge>
                  <Badge tone="muted">{d.n_datasets} datasets</Badge>
                </div>
              </div>
              <p className="mt-1.5 line-clamp-3 text-xs text-muted">{d.description}</p>
              <div className="mt-2 flex flex-wrap gap-1">
                {d.disciplines.map((x) => (
                  <Badge key={x}>{x}</Badge>
                ))}
              </div>
              <div className="mt-auto pt-2 text-[11px] text-muted">
                Engines: {d.available_engines.length}/{d.supported_engines.length} available
                {missing.length > 0 && <span className="text-warn"> · missing {missing.join(', ')}</span>}
              </div>
            </Link>
          )
        })}
      </div>
    </div>
  )
}
