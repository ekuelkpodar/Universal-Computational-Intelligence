import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { API_BASE, get } from '../lib/api'
import { useHealth } from '../lib/queries'
import { settings, useApiKey, useTheme } from '../lib/settings'
import { Badge, Button, Card, ErrorBox, Field, Input, KV, Loading, Mono, Notice, PageHeader } from '../components/ui'

export default function Settings() {
  const key = useApiKey()
  const theme = useTheme()
  const health = useHealth()
  const qc = useQueryClient()
  const [draft, setDraft] = useState(key)
  const [show, setShow] = useState(false)
  const test = useMutation({
    mutationFn: async () => {
      await get('/jobs', { limit: 1 })
      let admin = false
      try {
        await get('/admin/settings')
        admin = true
      } catch {
        admin = false
      }
      return { admin }
    },
  })
  const dirty = draft.trim() !== key
  return (
    <div>
      <PageHeader title="Settings" subtitle="Browser-local preferences for this workbench. Nothing here is sent anywhere except the API key, which is attached to API requests." />
      <div className="grid gap-3 lg:grid-cols-2">
        <Card title="API key">
          <Field
            label="Key"
            hint="Stored in this browser's localStorage and sent as “Authorization: Bearer …”. Live job streams (SSE) pass it as ?api_key= because EventSource cannot set headers."
          >
            <div className="flex gap-1">
              <Input
                type={show ? 'text' : 'password'}
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder={health.data?.auth_enabled ? 'required: paste your key' : 'not required in local-development mode'}
                className="font-mono"
                autoComplete="off"
                data-testid="api-key-input"
              />
              <Button variant="ghost" onClick={() => setShow(!show)}>
                {show ? 'Hide' : 'Show'}
              </Button>
            </div>
          </Field>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <Button
              variant="primary"
              disabled={!dirty}
              onClick={() => {
                settings.setApiKey(draft)
                test.reset()
                void qc.invalidateQueries()
              }}
            >
              Save
            </Button>
            <Button
              variant="outline"
              disabled={!key}
              onClick={() => {
                settings.setApiKey('')
                setDraft('')
                test.reset()
                void qc.invalidateQueries()
              }}
            >
              Clear
            </Button>
            <Button onClick={() => test.mutate()} loading={test.isPending} disabled={dirty}>
              Test access
            </Button>
            {key ? <Badge tone="ok">key saved</Badge> : <Badge tone="muted">no key</Badge>}
          </div>
          {dirty && <div className="mt-1 text-xs text-muted">Save before testing.</div>}
          {test.data && (
            <Notice tone="ok" className="mt-2">
              Authenticated. {test.data.admin ? 'This key has the admin role.' : 'This key can read and run (admin endpoints are not available to it).'}
            </Notice>
          )}
          <ErrorBox error={test.error} title="Access check failed" className="mt-2" />
        </Card>
        <Card title="Appearance">
          <div className="flex gap-2" role="radiogroup" aria-label="Theme">
            {(['dark', 'light'] as const).map((t) => (
              <Button key={t} variant={theme === t ? 'primary' : 'outline'} onClick={() => settings.setTheme(t)} aria-checked={theme === t} role="radio">
                {t === 'dark' ? 'Dark' : 'Light'}
              </Button>
            ))}
          </div>
          <div className="mt-2 text-xs text-muted">Saved in localStorage (“ucip.theme”). Also available from the top bar.</div>
        </Card>
        <Card title="Server">
          {health.isLoading && <Loading />}
          <ErrorBox error={health.error} title="API unreachable" />
          {health.data && (
            <KV
              items={[
                ['API base', <Mono key="b">{API_BASE}</Mono>],
                ['Status', <Badge key="s" tone={health.data.status === 'ok' ? 'ok' : 'warn'}>{health.data.status}</Badge>],
                ['Version', health.data.version],
                ['Mode', health.data.mode],
                ['Auth', health.data.auth_enabled ? 'API keys required' : 'disabled (no keys configured)'],
                ['Isolation', health.data.isolation],
                ['Engines', String(health.data.engines)],
                [
                  'API docs',
                  <a key="d" className="text-accent hover:underline" href="/docs" target="_blank" rel="noreferrer">
                    /docs (OpenAPI)
                  </a>,
                ],
              ]}
            />
          )}
        </Card>
        <Card title="Local data">
          <div className="text-xs text-muted">Workflow templates saved in this browser are stored under “ucip.workflowTemplates”.</div>
          <Button
            className="mt-2"
            variant="danger"
            size="sm"
            onClick={() => {
              if (window.confirm('Delete all workflow templates stored in this browser?')) localStorage.removeItem('ucip.workflowTemplates')
            }}
          >
            Delete local workflow templates
          </Button>
        </Card>
      </div>
    </div>
  )
}
