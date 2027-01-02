import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { get } from '../lib/api'
import { fmtDuration, fmtTime } from '../lib/format'
import { useEngines } from '../lib/queries'
import type { Job } from '../lib/types'
import { Badge, Button, EmptyState, ErrorBox, Loading, PageHeader, Select, StatusBadge, Table, Td, Th, Tr } from '../components/ui'

const STATUSES = ['queued', 'running', 'succeeded', 'failed', 'cancelled', 'timed_out']

export default function Jobs() {
  const [status, setStatus] = useState('')
  const [engine, setEngine] = useState('')
  const engines = useEngines()
  const nav = useNavigate()
  const q = useQuery({
    queryKey: ['jobs', status, engine],
    queryFn: () => get<Job[]>('/jobs', { status, engine_id: engine, limit: 300 }),
    refetchInterval: (query) => (query.state.data?.some((j) => j.status === 'running' || j.status === 'queued') ? 2000 : 10_000),
  })
  return (
    <div>
      <PageHeader title="Jobs" subtitle="Every engine execution is a job: queued, run in an isolated worker, validated, and recorded with provenance." />
      <div className="mb-3 flex flex-wrap gap-2">
        <Select className="w-44" aria-label="Filter by status" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">All statuses</option>
          {STATUSES.map((s) => (
            <option key={s}>{s}</option>
          ))}
        </Select>
        <Select className="w-56" aria-label="Filter by engine" value={engine} onChange={(e) => setEngine(e.target.value)}>
          <option value="">All engines</option>
          {engines.data?.map((e) => (
            <option key={e.id} value={e.id}>
              {e.name}
            </option>
          ))}
        </Select>
        <span className="self-center text-xs text-muted">{q.data?.length ?? 0} jobs</span>
      </div>
      {q.isLoading && <Loading />}
      <ErrorBox error={q.error} />
      {q.data && q.data.length === 0 &&
        (status || engine ? (
          <EmptyState
            title="No jobs match these filters"
            action={<Button onClick={() => { setStatus(''); setEngine('') }}>Clear filters</Button>}
          />
        ) : (
          <EmptyState title="No jobs yet" action={<Button variant="primary" onClick={() => nav('/engines')}>Run an algorithm</Button>}>
            Every run from the Engine Explorer, a laboratory or a workflow is listed here with its inputs, result and provenance.
          </EmptyState>
        ))}
      {q.data && q.data.length > 0 && (
        <Table>
          <thead>
            <tr>
              <Th>Status</Th>
              <Th>Engine · algorithm</Th>
              <Th>Job ID</Th>
              <Th>Validation</Th>
              <Th>Warnings</Th>
              <Th>Duration</Th>
              <Th>Owner</Th>
              <Th>Created</Th>
            </tr>
          </thead>
          <tbody>
            {q.data.map((j) => (
              <Tr key={j.id} onClick={() => nav(`/jobs/${j.id}`)}>
                <Td>
                  <StatusBadge status={j.status} />
                </Td>
                <Td mono>
                  {j.engine_id}.{j.algorithm_id}
                </Td>
                <Td mono className="text-muted">
                  {j.id}
                  {j.parent && <div className="text-[10px]">parent {j.parent}</div>}
                </Td>
                <Td>{j.result?.validation?.state ? <StatusBadge status={j.result.validation.state} /> : '—'}</Td>
                <Td>{j.result?.warnings?.length ? <Badge tone="warn">{j.result.warnings.length}</Badge> : '—'}</Td>
                <Td mono>{fmtDuration(j.runtime_s)}</Td>
                <Td className="text-xs">{j.owner ?? '—'}</Td>
                <Td className="text-xs text-muted">{fmtTime(j.created_at)}</Td>
              </Tr>
            ))}
          </tbody>
        </Table>
      )}
    </div>
  )
}
