import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { get, post } from '../lib/api'
import { fmtTime } from '../lib/format'
import {
  Badge,
  Button,
  Dialog,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  Loading,
  PageHeader,
  Table,
  Td,
  Textarea,
  Th,
  Tr,
} from '../components/ui'

export interface ExperimentDoc {
  id: string
  name: string
  description: string
  definition: Record<string, unknown>
  tags: string[]
  status: string
  owner?: string | null
  created_at?: string
  updated_at?: string
  n_runs?: number
}

export default function Experiments() {
  const [search, setSearch] = useState('')
  const [open, setOpen] = useState(false)
  const nav = useNavigate()
  const q = useQuery({ queryKey: ['experiments', search], queryFn: () => get<ExperimentDoc[]>('/experiments', { search: search || undefined }) })
  return (
    <div>
      <PageHeader
        title="Experiment Registry"
        subtitle="Group related executions under a named experiment, compare their parameters and metrics, and re-run them to check reproducibility."
        actions={
          <Button variant="primary" onClick={() => setOpen(true)}>
            New experiment
          </Button>
        }
      />
      <div className="mb-3 flex gap-2">
        <Input className="w-72" placeholder="Search name, description, tags…" value={search} onChange={(e) => setSearch(e.target.value)} />
        <span className="self-center text-xs text-muted">{q.data?.length ?? 0} experiments</span>
      </div>
      {q.isLoading && <Loading />}
      <ErrorBox error={q.error} />
      {q.data && q.data.length === 0 && (
        <EmptyState
          title={search ? 'No experiments match' : 'No experiments yet'}
          action={
            <Button variant="primary" onClick={() => setOpen(true)}>
              Create an experiment
            </Button>
          }
        >
          Create an experiment, then choose it under “Execution options → Experiment” when running any algorithm; the runs will be recorded here.
        </EmptyState>
      )}
      {q.data && q.data.length > 0 && (
        <Table>
          <thead>
            <tr>
              <Th>Name</Th>
              <Th>ID</Th>
              <Th>Runs</Th>
              <Th>Tags</Th>
              <Th>Status</Th>
              <Th>Owner</Th>
              <Th>Created</Th>
            </tr>
          </thead>
          <tbody>
            {q.data.map((x) => (
              <Tr key={x.id} onClick={() => nav(`/experiments/${x.id}`)}>
                <Td>
                  <div className="font-medium">{x.name}</div>
                  {x.description && <div className="max-w-xl truncate text-xs text-muted">{x.description}</div>}
                </Td>
                <Td mono className="text-muted">
                  {x.id}
                </Td>
                <Td mono>{x.n_runs ?? '—'}</Td>
                <Td>
                  <div className="flex flex-wrap gap-1">
                    {x.tags.map((t) => (
                      <Badge key={t} tone="muted">
                        {t}
                      </Badge>
                    ))}
                  </div>
                </Td>
                <Td>
                  <Badge>{x.status}</Badge>
                </Td>
                <Td className="text-xs">{x.owner ?? '—'}</Td>
                <Td className="text-xs text-muted">{fmtTime(x.created_at)}</Td>
              </Tr>
            ))}
          </tbody>
        </Table>
      )}
      <CreateExperiment open={open} onClose={() => setOpen(false)} onCreated={(id) => nav(`/experiments/${id}`)} />
    </div>
  )
}

function CreateExperiment({ open, onClose, onCreated }: { open: boolean; onClose: () => void; onCreated: (id: string) => void }) {
  const qc = useQueryClient()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [tags, setTags] = useState('')
  const [definition, setDefinition] = useState('{\n  "hypothesis": "",\n  "design": ""\n}')
  const [defErr, setDefErr] = useState<string | null>(null)
  const m = useMutation({
    mutationFn: () => {
      let def: unknown = {}
      try {
        def = definition.trim() ? JSON.parse(definition) : {}
      } catch (e) {
        throw new Error(`Definition is not valid JSON: ${(e as Error).message}`)
      }
      return post<ExperimentDoc>('/experiments', {
        name,
        description,
        definition: def,
        tags: tags
          .split(',')
          .map((t) => t.trim())
          .filter(Boolean),
      })
    },
    onSuccess: (d) => {
      void qc.invalidateQueries({ queryKey: ['experiments'] })
      onClose()
      onCreated(d.id)
    },
  })
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="New experiment"
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={!name.trim() || !!defErr} loading={m.isPending} onClick={() => m.mutate()}>
            Create
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <Field label="Name" required>
          <Input value={name} onChange={(e) => setName(e.target.value)} autoFocus />
        </Field>
        <Field label="Description">
          <Textarea rows={2} value={description} onChange={(e) => setDescription(e.target.value)} />
        </Field>
        <Field label="Tags" hint="Comma-separated">
          <Input value={tags} onChange={(e) => setTags(e.target.value)} />
        </Field>
        <Field label="Definition (JSON)" hint="Free-form design record: hypothesis, factors, controls, metrics…" error={defErr}>
          <Textarea
            mono
            rows={6}
            value={definition}
            onChange={(e) => {
              setDefinition(e.target.value)
              try {
                if (e.target.value.trim()) JSON.parse(e.target.value)
                setDefErr(null)
              } catch (err) {
                setDefErr((err as Error).message)
              }
            }}
          />
        </Field>
        <ErrorBox error={m.error} />
      </div>
    </Dialog>
  )
}
