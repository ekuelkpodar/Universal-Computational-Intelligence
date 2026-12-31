import { useRef, useState } from 'react'
import { UploadCloud } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '../lib/api'
import { fmtBytes, fmtPct, fmtTime } from '../lib/format'
import { useDatasets } from '../lib/queries'
import type { Dataset } from '../lib/types'
import { Badge, Button, Card, cx, EmptyState, ErrorBox, Field, Input, Loading, PageHeader, SearchInput, Select, Table, Td, Th, Tr } from '../components/ui'

const FORMATS = ['', 'csv', 'tsv', 'json', 'parquet', 'xlsx', 'edgelist', 'graphml', 'gml', 'ttl', 'npy']

export default function Datasets() {
  const [search, setSearch] = useState('')
  const q = useDatasets(search || undefined)
  const nav = useNavigate()
  const qc = useQueryClient()
  const [file, setFile] = useState<File | null>(null)
  const [drag, setDrag] = useState(false)
  const [meta, setMeta] = useState({ name: '', description: '', format: '', license: 'unspecified', domain: '' })
  const input = useRef<HTMLInputElement>(null)

  const upload = useMutation({
    mutationFn: () => {
      const fd = new FormData()
      fd.append('file', file!)
      if (meta.name) fd.append('name', meta.name)
      fd.append('description', meta.description)
      if (meta.format) fd.append('format', meta.format)
      fd.append('license', meta.license || 'unspecified')
      if (meta.domain) fd.append('domain', meta.domain)
      return api<Dataset>('/datasets', { method: 'POST', form: fd })
    },
    onSuccess: (d) => {
      void qc.invalidateQueries({ queryKey: ['datasets'] })
      void qc.invalidateQueries({ queryKey: ['overview'] })
      setFile(null)
      setMeta({ name: '', description: '', format: '', license: 'unspecified', domain: '' })
      nav(`/datasets/${d.id}`)
    },
  })

  const pick = (f: File | undefined | null) => {
    if (!f) return
    setFile(f)
    if (!meta.name) setMeta((m) => ({ ...m, name: f.name.replace(/\.[^.]+$/, '') }))
  }

  return (
    <div>
      <PageHeader
        title="Dataset Workspace"
        subtitle="Upload, profile, transform and version datasets. Uploaded data is content-hashed; transformations are declarative and produce new versions with lineage."
      />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="min-w-0 space-y-3">
          <SearchInput placeholder="Search datasets by name or description…" value={search} onChange={setSearch} />
          {q.isLoading && <Loading />}
          <ErrorBox error={q.error} />
          {q.data && q.data.length === 0 && (
            <EmptyState title={search ? 'No datasets match' : 'No datasets yet'}>
              Drop a CSV, TSV, JSON, Parquet or edge-list file onto the upload panel to register your first dataset.
            </EmptyState>
          )}
          {q.data && q.data.length > 0 && (
            <Table>
              <thead>
                <tr>
                  <Th>Name</Th>
                  <Th>Modality</Th>
                  <Th>Shape</Th>
                  <Th>Version</Th>
                  <Th>Completeness</Th>
                  <Th>Size</Th>
                  <Th>License</Th>
                  <Th>Created</Th>
                </tr>
              </thead>
              <tbody>
                {q.data.map((d) => (
                  <Tr key={d.id} onClick={() => nav(`/datasets/${d.id}`)}>
                    <Td>
                      <div className="font-medium">{d.name}</div>
                      <div className="font-mono text-[11px] text-muted">{d.id}</div>
                    </Td>
                    <Td>
                      <Badge tone="muted">{d.modality ?? '—'}</Badge> <span className="text-[11px] text-muted">{d.format}</span>
                    </Td>
                    <Td mono>{d.dimensions?.join(' × ') ?? '—'}</Td>
                    <Td mono>
                      v{d.version ?? 1}
                      {d.parent_id && <span className="text-muted"> (derived)</span>}
                    </Td>
                    <Td mono>{fmtPct(d.quality?.completeness)}</Td>
                    <Td mono>{fmtBytes(d.size_bytes)}</Td>
                    <Td className="text-xs">{d.license}</Td>
                    <Td className="text-xs text-muted">{fmtTime(d.created_at ?? (d.provenance?.ingested_at as string | undefined))}</Td>
                  </Tr>
                ))}
              </tbody>
            </Table>
          )}
        </div>
        <Card title="Upload dataset">
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDrag(true)
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDrag(false)
              pick(e.dataTransfer.files?.[0])
            }}
            onClick={() => input.current?.click()}
            className={cx(
              'flex cursor-pointer flex-col items-center justify-center rounded border-2 border-dashed px-4 py-6 text-center text-xs transition-colors',
              drag ? 'border-accent bg-accent/8' : 'border-line hover:border-accent/50',
            )}
          >
            <input ref={input} type="file" className="hidden" data-testid="dataset-file" onChange={(e) => pick(e.target.files?.[0])} />
            {file ? (
              <>
                <div className="font-mono text-fg">{file.name}</div>
                <div className="text-muted">{fmtBytes(file.size)} — click to choose another</div>
              </>
            ) : (
              <>
                <UploadCloud className="mx-auto mb-1.5 size-6 text-muted" aria-hidden />
                <div className="font-medium text-fg">Drop a file here or click to browse</div>
                <div className="mt-1 text-muted">CSV · TSV · JSON · Parquet · Excel · edge lists · GraphML · Turtle</div>
              </>
            )}
          </div>
          <div className="mt-3 space-y-2">
            <Field label="Name">
              <Input value={meta.name} onChange={(e) => setMeta({ ...meta, name: e.target.value })} />
            </Field>
            <Field label="Description">
              <Input value={meta.description} onChange={(e) => setMeta({ ...meta, description: e.target.value })} />
            </Field>
            <div className="grid grid-cols-2 gap-2">
              <Field label="Format" hint="auto-detected if empty">
                <Select value={meta.format} onChange={(e) => setMeta({ ...meta, format: e.target.value })}>
                  {FORMATS.map((f) => (
                    <option key={f} value={f}>
                      {f || 'auto'}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="License">
                <Input value={meta.license} onChange={(e) => setMeta({ ...meta, license: e.target.value })} />
              </Field>
            </div>
            <Field label="Domain">
              <Input value={meta.domain} placeholder="optional, e.g. epidemiology" onChange={(e) => setMeta({ ...meta, domain: e.target.value })} />
            </Field>
            <Button variant="primary" className="w-full" disabled={!file} loading={upload.isPending} onClick={() => upload.mutate()}>
              Upload & profile
            </Button>
            <ErrorBox error={upload.error} title="Upload failed" />
          </div>
        </Card>
      </div>
    </div>
  )
}
