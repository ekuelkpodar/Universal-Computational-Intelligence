import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ApiError, del, get, post } from '../lib/api'
import { fmtBytes, fmtTime } from '../lib/format'
import { useEngines } from '../lib/queries'
import type { Dict } from '../lib/types'
import {
  Badge,
  Button,
  Card,
  CopyButton,
  Dialog,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  KV,
  Loading,
  Mono,
  Notice,
  PageHeader,
  Select,
  TabPanel,
  Table,
  Tabs,
  Td,
  Th,
  Tr,
} from '../components/ui'

interface AdminSettings {
  isolation: string
  max_workers: number
  default_timeout_s: number
  default_memory_mb: number
  max_memory_mb?: number
  worker_threads?: number
  settings_persisted?: boolean
  max_upload_bytes: number
  rate_limit: { per_s: number; burst: number }
  ucip_home: string
  engines: { id: string; enabled: boolean }[]
  domain_load_errors: Record<string, string>
  engine_load_errors: Record<string, string> | string[]
  external_integrations: Record<string, unknown>
}
interface KeyMeta {
  id: string
  name: string
  role: string
  created_at?: string
  revoked?: boolean
  last_used?: string | null
  [k: string]: unknown
}
interface AuditEntry {
  id: string
  actor: string
  action: string
  target: string
  detail: unknown
  ts: string
}

export default function Admin() {
  const settings = useQuery({ queryKey: ['admin-settings'], queryFn: () => get<AdminSettings>('/admin/settings'), retry: false })
  const forbidden = settings.error instanceof ApiError && (settings.error.status === 401 || settings.error.status === 403)
  return (
    <div>
      <PageHeader title="Administration" subtitle="Engine availability, API keys, execution defaults, audit log and integration status. Requires the admin role when auth is enabled." />
      {forbidden ? (
        <Notice tone="warn">
          This API key does not have the <b>admin</b> role ({(settings.error as ApiError).message}). Set an admin key under Settings.
        </Notice>
      ) : (
        <Tabs
          tabs={[
            { id: 'engines', label: 'Engines' },
            { id: 'keys', label: 'API keys' },
            { id: 'settings', label: 'Execution settings' },
            { id: 'audit', label: 'Audit log' },
            { id: 'system', label: 'Integrations & errors' },
          ]}
        >
          <TabPanel id="engines">
            <EnginesAdmin settings={settings.data} loading={settings.isLoading} error={settings.error} />
          </TabPanel>
          <TabPanel id="keys">
            <KeysAdmin />
          </TabPanel>
          <TabPanel id="settings">{settings.data ? <SettingsAdmin s={settings.data} /> : <Loading />}</TabPanel>
          <TabPanel id="audit">
            <AuditLog />
          </TabPanel>
          <TabPanel id="system">{settings.data ? <SystemInfo s={settings.data} /> : <Loading />}</TabPanel>
        </Tabs>
      )}
    </div>
  )
}

function EnginesAdmin({ settings, loading, error }: { settings: AdminSettings | undefined; loading: boolean; error: unknown }) {
  const qc = useQueryClient()
  const engines = useEngines()
  const toggle = useMutation({
    mutationFn: ({ id, enabled }: { id: string; enabled: boolean }) => post(`/engines/${encodeURIComponent(id)}/enabled`, { enabled }),
    onSettled: () => {
      void qc.invalidateQueries({ queryKey: ['admin-settings'] })
      void qc.invalidateQueries({ queryKey: ['engines'] })
    },
  })
  if (loading) return <Loading />
  if (error) return <ErrorBox error={error} />
  if (!settings) return null
  const meta = Object.fromEntries((engines.data ?? []).map((e) => [e.id, e]))
  const nOff = settings.engines.filter((e) => !e.enabled).length
  return (
    <div>
      <div className="mb-2 text-xs text-muted">
        {settings.engines.length} engines registered · {nOff} disabled. Disabled engines reject new executions.
      </div>
      <ErrorBox error={toggle.error} className="mb-2" />
      <Table>
        <thead>
          <tr>
            <Th>Engine</Th>
            <Th>Status</Th>
            <Th>Algorithms</Th>
            <Th>Enabled</Th>
          </tr>
        </thead>
        <tbody>
          {settings.engines.map((e) => {
            const m = meta[e.id]
            const busy = toggle.isPending && toggle.variables?.id === e.id
            return (
              <Tr key={e.id}>
                <Td>
                  <div className="font-medium">{m?.name ?? e.id}</div>
                  <Mono className="text-muted">{e.id}</Mono>
                </Td>
                <Td>{m ? <Badge>{m.status}</Badge> : '—'}</Td>
                <Td mono>{m?.n_algorithms ?? m?.algorithms?.length ?? '—'}</Td>
                <Td>
                  <label className="inline-flex cursor-pointer items-center gap-2 text-xs">
                    <input
                      type="checkbox"
                      role="switch"
                      checked={e.enabled}
                      disabled={busy}
                      onChange={(ev) => toggle.mutate({ id: e.id, enabled: ev.target.checked })}
                      className="accent-[var(--accent)]"
                    />
                    {e.enabled ? <Badge tone="ok">enabled</Badge> : <Badge tone="danger">disabled</Badge>}
                  </label>
                </Td>
              </Tr>
            )
          })}
        </tbody>
      </Table>
    </div>
  )
}

function KeysAdmin() {
  const qc = useQueryClient()
  const q = useQuery({ queryKey: ['admin-keys'], queryFn: () => get<{ auth_enabled: boolean; keys: KeyMeta[]; env_keys: number }>('/admin/keys') })
  const [name, setName] = useState('')
  const [role, setRole] = useState('researcher')
  const [created, setCreated] = useState<(KeyMeta & { api_key: string; note?: string }) | null>(null)
  const create = useMutation({
    mutationFn: () => post<KeyMeta & { api_key: string; note?: string }>('/admin/keys', { name, role }),
    onSuccess: (d) => {
      setCreated(d)
      setName('')
      void qc.invalidateQueries({ queryKey: ['admin-keys'] })
      void qc.invalidateQueries({ queryKey: ['health'] })
    },
  })
  const revoke = useMutation({
    mutationFn: (id: string) => del(`/admin/keys/${encodeURIComponent(id)}`),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['admin-keys'] }),
  })
  if (q.isLoading) return <Loading />
  if (q.error) return <ErrorBox error={q.error} />
  const d = q.data!
  return (
    <div className="space-y-3">
      <Notice tone={d.auth_enabled ? 'ok' : 'warn'}>
        {d.auth_enabled
          ? `Authentication is enabled (${d.keys.length} stored keys, ${d.env_keys} from UCIP_API_KEYS).`
          : 'Authentication is disabled: no API keys are configured, so every request runs as a local admin. Creating a key enables authentication — save an admin key in Settings first or you will lose access from this browser.'}
      </Notice>
      <Card title="Create API key">
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault()
            if (name.trim()) create.mutate()
          }}
        >
          <Field label="Name">
            <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. ci-runner" />
          </Field>
          <Field label="Role">
            <Select value={role} onChange={(e) => setRole(e.target.value)}>
              <option value="viewer">viewer — read only</option>
              <option value="researcher">researcher — run & register</option>
              <option value="admin">admin — everything</option>
            </Select>
          </Field>
          <Button type="submit" variant="primary" loading={create.isPending} disabled={!name.trim()}>
            Create key
          </Button>
        </form>
        <ErrorBox error={create.error} className="mt-2" />
      </Card>
      {d.keys.length === 0 ? (
        <EmptyState title="No stored API keys" />
      ) : (
        <Table>
          <thead>
            <tr>
              <Th>Name</Th>
              <Th>ID</Th>
              <Th>Role</Th>
              <Th>Created</Th>
              <Th>State</Th>
              <Th />
            </tr>
          </thead>
          <tbody>
            {d.keys.map((k) => (
              <Tr key={k.id}>
                <Td>{k.name}</Td>
                <Td mono className="text-muted">
                  {k.id}
                </Td>
                <Td>
                  <Badge tone={k.role === 'admin' ? 'accent' : 'neutral'}>{k.role}</Badge>
                </Td>
                <Td className="text-xs text-muted">{fmtTime(k.created_at)}</Td>
                <Td>{k.revoked ? <Badge tone="danger">revoked</Badge> : <Badge tone="ok">active</Badge>}</Td>
                <Td>
                  {!k.revoked && (
                    <Button
                      size="sm"
                      variant="danger"
                      loading={revoke.isPending && revoke.variables === k.id}
                      onClick={() => {
                        if (window.confirm(`Revoke key “${k.name}”? Clients using it will be rejected.`)) revoke.mutate(k.id)
                      }}
                    >
                      Revoke
                    </Button>
                  )}
                </Td>
              </Tr>
            ))}
          </tbody>
        </Table>
      )}
      <ErrorBox error={revoke.error} />
      <Dialog open={!!created} onClose={() => setCreated(null)} title="API key created" footer={<Button onClick={() => setCreated(null)}>I have stored it</Button>}>
        {created && (
          <div className="space-y-2">
            <Notice tone="warn">{created.note ?? 'Store this key now; it cannot be retrieved later.'}</Notice>
            <div className="flex items-center gap-2 rounded border border-line bg-panel-2 p-2">
              <code className="flex-1 break-all font-mono text-xs" data-testid="new-api-key">
                {created.api_key}
              </code>
              <CopyButton text={created.api_key} />
            </div>
            <KV
              items={[
                ['Name', created.name],
                ['Role', created.role],
                ['ID', <Mono key="id">{created.id}</Mono>],
              ]}
            />
          </div>
        )}
      </Dialog>
    </div>
  )
}

function SettingsAdmin({ s }: { s: AdminSettings }) {
  const qc = useQueryClient()
  const [timeout, setTimeoutS] = useState(String(s.default_timeout_s))
  const [memory, setMemory] = useState(String(s.default_memory_mb))
  useEffect(() => {
    setTimeoutS(String(s.default_timeout_s))
    setMemory(String(s.default_memory_mb))
  }, [s.default_timeout_s, s.default_memory_mb])
  const save = useMutation({
    mutationFn: () => post<AdminSettings>('/admin/settings', { default_timeout_s: Number(timeout), default_memory_mb: Number(memory) }),
    onSuccess: (d) => qc.setQueryData(['admin-settings'], d),
  })
  const invalid = !(Number(timeout) > 0) || !(Number(memory) > 0)
  return (
    <div className="grid gap-3 lg:grid-cols-2">
      <Card title="Execution defaults" subtitle="Applied to jobs that do not set their own timeout / memory budget. Saved in the store and kept across API restarts.">
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Default timeout (s)" hint="1 – 86400">
            <Input type="number" min={1} max={86400} value={timeout} onChange={(e) => setTimeoutS(e.target.value)} />
          </Field>
          <Field label="Default memory budget (MB)" hint="64 – server maximum; above each worker's baseline (enforced in process isolation)">
            <Input type="number" min={64} value={memory} onChange={(e) => setMemory(e.target.value)} />
          </Field>
        </div>
        <div className="mt-3 flex items-center gap-2">
          <Button variant="primary" onClick={() => save.mutate()} loading={save.isPending} disabled={invalid}>
            Save
          </Button>
          {save.isSuccess && <Badge tone="ok">saved</Badge>}
        </div>
        <ErrorBox error={save.error} className="mt-2" />
      </Card>
      <Card title="Runtime configuration (read-only)" subtitle="Set through environment variables when starting the API.">
        <KV
          items={[
            ['Isolation', s.isolation],
            ['Max workers', String(s.max_workers)],
            ['Max memory budget per job', s.max_memory_mb ? `${s.max_memory_mb} MB` : '–'],
            ['Numeric threads per worker', s.worker_threads ? String(s.worker_threads) : '–'],
            ['Max upload size', fmtBytes(s.max_upload_bytes)],
            ['Rate limit', `${s.rate_limit.per_s}/s, burst ${s.rate_limit.burst}`],
            ['UCIP_HOME', <Mono key="h">{s.ucip_home}</Mono>],
          ]}
        />
      </Card>
    </div>
  )
}

function AuditLog() {
  const [limit, setLimit] = useState(200)
  const [filter, setFilter] = useState('')
  const q = useQuery({ queryKey: ['audit', limit], queryFn: () => get<AuditEntry[]>('/admin/audit', { limit }), refetchInterval: 10_000 })
  const f = filter.toLowerCase()
  const rows = (q.data ?? []).filter((a) => !f || `${a.actor} ${a.action} ${a.target} ${JSON.stringify(a.detail)}`.toLowerCase().includes(f))
  return (
    <div>
      <div className="mb-2 flex gap-2">
        <Input className="w-72" placeholder="Filter actor, action, target…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <Select className="w-32" value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
          {[100, 200, 500, 1000].map((n) => (
            <option key={n} value={n}>
              last {n}
            </option>
          ))}
        </Select>
        <span className="self-center text-xs text-muted">{rows.length} entries</span>
      </div>
      {q.isLoading && <Loading />}
      <ErrorBox error={q.error} />
      {q.data && rows.length === 0 && <EmptyState title="No audit entries" />}
      {rows.length > 0 && (
        <Table maxHeight={640}>
          <thead>
            <tr>
              <Th>Time</Th>
              <Th>Actor</Th>
              <Th>Action</Th>
              <Th>Target</Th>
              <Th>Detail</Th>
            </tr>
          </thead>
          <tbody>
            {rows.map((a) => (
              <Tr key={a.id}>
                <Td className="whitespace-nowrap text-xs text-muted">{fmtTime(a.ts)}</Td>
                <Td className="text-xs">{a.actor}</Td>
                <Td>
                  <Badge tone="muted">{a.action}</Badge>
                </Td>
                <Td mono>{a.target || '—'}</Td>
                <Td mono className="max-w-lg break-all text-[11px] text-muted">
                  {a.detail == null ? '' : typeof a.detail === 'object' ? JSON.stringify(a.detail) : String(a.detail)}
                </Td>
              </Tr>
            ))}
          </tbody>
        </Table>
      )}
    </div>
  )
}

function ErrorsTable({ errors, empty }: { errors: Record<string, string> | string[]; empty: string }) {
  const entries: [string, string][] = Array.isArray(errors) ? errors.map((e, i) => [String(i + 1), String(e)]) : Object.entries(errors as Dict).map(([k, v]) => [k, String(v)])
  if (!entries.length) return <div className="text-xs text-ok">{empty}</div>
  return (
    <Table>
      <tbody>
        {entries.map(([k, v]) => (
          <Tr key={k}>
            <Td mono>{k}</Td>
            <Td mono className="break-all text-[11px] text-danger">
              {v}
            </Td>
          </Tr>
        ))}
      </tbody>
    </Table>
  )
}

function SystemInfo({ s }: { s: AdminSettings }) {
  return (
    <div className="grid gap-3 lg:grid-cols-2">
      <Card title="External integrations">
        <KV
          items={Object.entries(s.external_integrations).map(([k, v]) => [
            k,
            typeof v === 'boolean' ? <Badge key={k} tone={v ? 'ok' : 'muted'}>{v ? 'configured' : 'not configured'}</Badge> : String(v),
          ])}
        />
      </Card>
      <Card title="Engine load errors">
        <ErrorsTable errors={s.engine_load_errors ?? {}} empty="All engine modules loaded." />
      </Card>
      <Card title="Domain plugin load errors" className="lg:col-span-2">
        <ErrorsTable errors={s.domain_load_errors ?? {}} empty="All domain plugins loaded." />
      </Card>
    </div>
  )
}
