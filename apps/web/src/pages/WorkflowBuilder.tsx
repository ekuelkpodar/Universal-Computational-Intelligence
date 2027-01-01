import { memo, useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Background,
  Controls,
  Handle,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  addEdge,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Connection,
  type Edge,
  type Node,
  type NodeProps,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { errorText, get, post } from '../lib/api'
import { fmtTime } from '../lib/format'
import { useAlgorithm, useEngines } from '../lib/queries'
import { useTheme } from '../lib/settings'
import type { Dict } from '../lib/types'
import {
  NODE_ID_RE,
  errorsByNode,
  takePendingWorkflow,
  templates,
  uniqueNodeId,
  type NodeRunState,
  type ValidationResp,
  type WfNodeDef,
  type WorkflowDef,
  type WorkflowDoc,
  type WorkflowRun,
} from '../lib/workflow'
import { JobView } from '../components/JobView'
import { JsonBlock, JsonTree } from '../components/JsonTree'
import { SchemaForm, schemaDefaults } from '../components/SchemaForm'
import { Badge, Button, Card, Checkbox, cx, Dialog, ErrorBox, Field, Input, Loading, Notice, SearchInput, Select, StatusBadge, TabPanel, Tabs, Textarea } from '../components/ui'

type WfNodeData = { def: WfNodeDef; run?: NodeRunState; errors?: string[] }
type WfNode = Node<WfNodeData, 'ucip'>

const statusRing: Record<string, string> = {
  succeeded: 'border-ok',
  failed: 'border-danger',
  timed_out: 'border-warn',
  running: 'border-accent',
  awaiting_approval: 'border-warn',
  skipped: 'border-line opacity-60',
  blocked: 'border-line opacity-60',
  cancelled: 'border-line opacity-60',
  pending: 'border-line',
}

const UcipNode = memo(function UcipNode({ data, selected }: NodeProps<WfNode>) {
  const d = data.def
  const st = data.run?.status
  return (
    <div
      className={cx(
        'min-w-44 max-w-60 rounded-md border-2 bg-panel px-2.5 py-1.5 text-left shadow-sm',
        st ? statusRing[st] ?? 'border-line' : data.errors?.length ? 'border-danger' : 'border-line',
        selected && 'ring-2 ring-accent/60',
      )}
    >
      <Handle type="target" position={Position.Left} className="!h-2.5 !w-2.5 !bg-muted" />
      <div className="flex items-center justify-between gap-1.5">
        <span className="truncate text-[12px] font-semibold text-fg">{d.label || d.id}</span>
        {st && <StatusBadge status={st} />}
      </div>
      <div className="truncate font-mono text-[10px] text-muted">
        {d.type === 'engine' ? `${d.engine_id ?? '?'}.${d.algorithm_id ?? '?'}` : d.type === 'approval' ? 'approval gate' : `sub-workflow ${d.workflow_id ?? '?'}`}
      </div>
      <div className="mt-0.5 flex flex-wrap gap-1">
        {d.sweep && Object.keys(d.sweep).length > 0 && <Badge tone="accent">sweep</Badge>}
        {d.condition && <Badge tone="info">if</Badge>}
        {d.validation_required && <Badge tone="muted">validated</Badge>}
        {data.errors?.length ? <Badge tone="danger">{data.errors.length} error</Badge> : null}
      </div>
      <Handle type="source" position={Position.Right} className="!h-2.5 !w-2.5 !bg-accent" />
    </div>
  )
})

const nodeTypes = { ucip: UcipNode }

/** Layered auto-layout (column = dependency depth) for nodes without stored positions. */
function autoPositions(def: WorkflowDef): Record<string, { x: number; y: number }> {
  const byId = Object.fromEntries(def.nodes.map((n) => [n.id, n]))
  const depth: Record<string, number> = {}
  const level = (id: string, seen: Set<string>): number => {
    if (depth[id] !== undefined) return depth[id]
    if (seen.has(id) || !byId[id]) return 0
    seen.add(id)
    const deps = byId[id].depends_on ?? []
    depth[id] = deps.length ? 1 + Math.max(...deps.map((d) => level(d, seen))) : 0
    return depth[id]
  }
  const rows: Record<number, number> = {}
  const out: Record<string, { x: number; y: number }> = {}
  for (const n of def.nodes) {
    const l = level(n.id, new Set())
    const r = (rows[l] = (rows[l] ?? -1) + 1)
    out[n.id] = { x: 40 + l * 250, y: 40 + r * 110 }
  }
  return out
}

function defToFlow(def: WorkflowDef): { nodes: WfNode[]; edges: Edge[] } {
  const auto = autoPositions(def)
  const nodes: WfNode[] = def.nodes.map((n) => ({
    id: n.id,
    type: 'ucip',
    position: n.position ?? auto[n.id],
    data: { def: { ...n, type: n.type ?? 'engine', inputs: n.inputs ?? {}, depends_on: n.depends_on ?? [] } },
  }))
  const edges: Edge[] = def.nodes.flatMap((n) => (n.depends_on ?? []).map((d) => ({ id: `${d}->${n.id}`, source: d, target: n.id, animated: false })))
  return { nodes, edges }
}

function flowToDef(meta: { id?: string; name: string; description: string; seed: number | null; tags: string[] }, nodes: WfNode[], edges: Edge[]): WorkflowDef {
  return {
    ...(meta.id ? { id: meta.id } : {}),
    name: meta.name || 'Untitled workflow',
    description: meta.description,
    seed: meta.seed,
    tags: meta.tags,
    nodes: nodes.map((n) => {
      const d = { ...n.data.def }
      d.depends_on = edges.filter((e) => e.target === n.id).map((e) => e.source)
      d.position = { x: Math.round(n.position.x), y: Math.round(n.position.y) }
      if (!d.sweep || Object.keys(d.sweep).length === 0) delete d.sweep
      if (!d.condition) delete d.condition
      return d
    }),
  }
}

/* --------------------------------------------------------------- palette */

function Palette({ onAdd }: { onAdd: (kind: string, engine?: string, alg?: string) => void }) {
  const engines = useEngines()
  const [q, setQ] = useState('')
  const [open, setOpen] = useState<string | null>(null)
  const drag = (e: DragEvent, payload: Dict) => {
    e.dataTransfer.setData('application/ucip-node', JSON.stringify(payload))
    e.dataTransfer.effectAllowed = 'move'
  }
  const ql = q.toLowerCase()
  return (
    <div className="flex h-full flex-col">
      <SearchInput className="mb-2" placeholder="Search algorithms…" value={q} onChange={setQ} />
      <div className="mb-2 flex gap-1">
        <button type="button" draggable onDragStart={(e) => drag(e, { kind: 'approval' })} onClick={() => onAdd('approval')} className="flex-1 cursor-grab rounded border border-warn/50 bg-warn/8 px-1.5 py-1 text-[11px]">
          ⏸ approval gate
        </button>
        <button type="button" draggable onDragStart={(e) => drag(e, { kind: 'subworkflow' })} onClick={() => onAdd('subworkflow')} className="flex-1 cursor-grab rounded border border-line bg-panel-2 px-1.5 py-1 text-[11px]">
          ⧉ sub-workflow
        </button>
      </div>
      <div className="min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
        {engines.isLoading && <Loading />}
        {[...(engines.data ?? [])]
          .sort((a, b) => a.number - b.number)
          .map((e) => {
            const algs = e.algorithms.filter((a) => !ql || a.id.includes(ql) || e.id.includes(ql) || a.name.toLowerCase().includes(ql))
            if (!algs.length) return null
            const expanded = !!ql || open === e.id
            return (
              <div key={e.id}>
                <button type="button" className="flex w-full cursor-pointer items-center justify-between rounded px-1 py-0.5 text-left text-[11px] font-semibold text-muted hover:text-fg" onClick={() => setOpen(open === e.id ? null : e.id)}>
                  <span className="truncate">{e.name}</span>
                  <span className="font-mono font-normal">{algs.length}</span>
                </button>
                {expanded &&
                  algs.map((a) => (
                    <div
                      key={a.id}
                      draggable={a.available}
                      onDragStart={(ev) => drag(ev, { kind: 'engine', engine: e.id, alg: a.id })}
                      onDoubleClick={() => a.available && onAdd('engine', e.id, a.id)}
                      title={`${a.description}\n(drag onto the canvas or double-click)`}
                      className={cx('ml-1 flex cursor-grab items-center justify-between rounded border border-transparent px-1.5 py-0.5 font-mono text-[11px] hover:border-line hover:bg-panel-2', !a.available && 'cursor-not-allowed opacity-50')}
                    >
                      <span className="truncate">{a.id}</span>
                      <button type="button" className="cursor-pointer text-accent" disabled={!a.available} onClick={() => onAdd('engine', e.id, a.id)} aria-label={`add ${e.id}.${a.id}`}>
                        +
                      </button>
                    </div>
                  ))}
              </div>
            )
          })}
      </div>
    </div>
  )
}

/* --------------------------------------------------------- node config */

function RefPicker({ upstream, onPick }: { upstream: string[]; onPick: (ref: string) => void }) {
  const [open, setOpen] = useState(false)
  const [node, setNode] = useState(upstream[0] ?? '')
  const [path, setPath] = useState('')
  if (!upstream.length) return null
  return (
    <>
      <button type="button" className="cursor-pointer text-[11px] font-normal text-accent hover:underline" onClick={() => setOpen(true)}>
        ← upstream
      </button>
      <Dialog
        open={open}
        onClose={() => setOpen(false)}
        title="Reference an upstream node output"
        footer={
          <Button variant="primary" disabled={!node || !path} onClick={() => { onPick(`node:${node}.outputs.${path}`); setOpen(false) }}>
            Insert reference
          </Button>
        }
      >
        <div className="space-y-2">
          <Field label="Upstream node">
            <Select value={node} onChange={(e) => setNode(e.target.value)}>
              {upstream.map((u) => <option key={u}>{u}</option>)}
            </Select>
          </Field>
          <Field label="Output path" hint="dot path into the node's outputs, e.g. value, y.x, pareto_front.0">
            <Input className="font-mono" value={path} onChange={(e) => setPath(e.target.value)} />
          </Field>
          <code className="block font-mono text-xs text-muted">{JSON.stringify({ $ref: `node:${node}.outputs.${path}` })}</code>
        </div>
      </Dialog>
    </>
  )
}

function NodeConfig({
  node,
  allIds,
  upstream,
  onChange,
  onRename,
  onDelete,
  workflows,
}: {
  node: WfNode
  allIds: string[]
  upstream: string[]
  onChange: (def: WfNodeDef) => void
  onRename: (newId: string) => void
  onDelete: () => void
  workflows: { id: string; name: string }[]
}) {
  const d = node.data.def
  const engines = useEngines()
  const alg = useAlgorithm(d.type === 'engine' ? (d.engine_id ?? undefined) : undefined, d.type === 'engine' ? (d.algorithm_id ?? undefined) : undefined)
  const [idText, setIdText] = useState(d.id)
  const [sweepText, setSweepText] = useState(() => Object.entries(d.sweep ?? {}).map(([k, v]) => `${k} = ${v.map((x) => JSON.stringify(x)).join(', ')}`).join('\n'))
  const [condText, setCondText] = useState(d.condition ? JSON.stringify(d.condition.bindings) : '{}')
  const [condErr, setCondErr] = useState<string | null>(null)
  useEffect(() => setIdText(d.id), [d.id])
  const eng = engines.data?.find((e) => e.id === d.engine_id)
  const extra = useCallback((_name: string, set: (v: unknown) => void) => <RefPicker upstream={upstream} onPick={(r) => set({ $ref: r })} />, [upstream])

  const applySweep = (text: string) => {
    setSweepText(text)
    const sw: Record<string, unknown[]> = {}
    for (const line of text.split('\n')) {
      const m = /^\s*([A-Za-z_][\w]*)\s*=\s*(.+)$/.exec(line)
      if (!m) continue
      sw[m[1]] = m[2].split(',').map((s) => s.trim()).filter(Boolean).map((s) => {
        try {
          return JSON.parse(s) as unknown
        } catch {
          return s
        }
      })
    }
    onChange({ ...d, sweep: Object.keys(sw).length ? sw : null })
  }

  return (
    <div className="space-y-3">
      <div className="flex items-end gap-2">
        <Field label="Node id" className="flex-1" error={idText !== d.id && (!NODE_ID_RE.test(idText) || allIds.includes(idText)) ? 'letters, digits, _ or -; must be unique' : undefined}>
          <Input className="font-mono" value={idText} onChange={(e) => setIdText(e.target.value)} onBlur={() => idText !== d.id && NODE_ID_RE.test(idText) && !allIds.includes(idText) && onRename(idText)} />
        </Field>
        <Button size="sm" variant="danger" onClick={onDelete}>
          Delete
        </Button>
      </div>
      <Field label="Label">
        <Input value={d.label ?? ''} onChange={(e) => onChange({ ...d, label: e.target.value || null })} />
      </Field>
      {d.type === 'engine' && (
        <>
          <div className="grid grid-cols-2 gap-2">
            <Field label="Engine">
              <Select value={d.engine_id ?? ''} onChange={(e) => onChange({ ...d, engine_id: e.target.value, algorithm_id: engines.data?.find((x) => x.id === e.target.value)?.algorithms[0]?.id ?? null, inputs: {} })}>
                {engines.data?.map((e) => <option key={e.id} value={e.id}>{e.id}</option>)}
              </Select>
            </Field>
            <Field label="Algorithm">
              <Select value={d.algorithm_id ?? ''} onChange={(e) => onChange({ ...d, algorithm_id: e.target.value, inputs: {} })}>
                {eng?.algorithms.map((a) => <option key={a.id} value={a.id}>{a.id}</option>)}
              </Select>
            </Field>
          </div>
          {alg.isLoading && <Loading />}
          <ErrorBox error={alg.error} />
          {alg.data && (
            <div>
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-semibold">Inputs</span>
                <Button size="sm" variant="ghost" onClick={() => onChange({ ...d, inputs: { ...schemaDefaults(alg.data!.input_schema), ...d.inputs } })}>
                  fill defaults
                </Button>
              </div>
              <SchemaForm schema={alg.data.input_schema} value={d.inputs} onChange={(v) => onChange({ ...d, inputs: v })} columns={1} extraFieldAction={extra} />
            </div>
          )}
          <Field label="Parameter sweep" hint="one parameter per line: name = v1, v2, v3 (cartesian product of all lines)">
            <Textarea mono rows={3} value={sweepText} onChange={(e) => applySweep(e.target.value)} placeholder="beta = 0.1, 0.2, 0.3" />
          </Field>
          <div className="grid grid-cols-3 gap-2">
            <Field label="Retries">
              <Input className="font-mono" value={String(d.retry?.max_attempts ?? 1)} onChange={(e) => onChange({ ...d, retry: { ...(d.retry ?? {}), max_attempts: Math.min(5, Math.max(1, Number(e.target.value) || 1)) } })} />
            </Field>
            <Field label="Timeout (s)">
              <Input className="font-mono" value={d.timeout_s ?? ''} onChange={(e) => onChange({ ...d, timeout_s: e.target.value ? Number(e.target.value) : null })} />
            </Field>
            <Field label="Seed">
              <Input className="font-mono" value={d.seed ?? ''} onChange={(e) => onChange({ ...d, seed: e.target.value ? Number(e.target.value) : null })} />
            </Field>
          </div>
          <Checkbox label="fail node if scientific validation fails" checked={!!d.validation_required} onChange={(b) => onChange({ ...d, validation_required: b })} />
        </>
      )}
      {d.type === 'subworkflow' && (
        <Field label="Sub-workflow">
          <Select value={d.workflow_id ?? ''} onChange={(e) => onChange({ ...d, workflow_id: e.target.value || null })}>
            <option value="">— select saved workflow —</option>
            {workflows.map((w) => <option key={w.id} value={w.id}>{w.name} ({w.id})</option>)}
          </Select>
        </Field>
      )}
      {d.type === 'approval' && <Notice tone="warn">Execution pauses here until a person approves or rejects in the run view.</Notice>}
      <details className="rounded border border-line p-2">
        <summary className="cursor-pointer text-xs font-semibold">Condition (run only if…)</summary>
        <div className="mt-2 space-y-2">
          <Field label="Expression" hint="safe comparison, e.g. r2 > 0.9">
            <Input className="font-mono" value={d.condition?.expression ?? ''} onChange={(e) => onChange({ ...d, condition: e.target.value ? { expression: e.target.value, bindings: d.condition?.bindings ?? {} } : null })} />
          </Field>
          <Field label="Bindings (JSON: variable → node:<id>.<path>)" error={condErr}>
            <Textarea
              mono
              rows={2}
              value={condText}
              onChange={(e) => {
                setCondText(e.target.value)
                try {
                  const b = JSON.parse(e.target.value) as Record<string, string>
                  setCondErr(null)
                  if (d.condition) onChange({ ...d, condition: { ...d.condition, bindings: b } })
                } catch (err) {
                  setCondErr((err as Error).message)
                }
              }}
            />
          </Field>
        </div>
      </details>
      {node.data.errors && node.data.errors.length > 0 && (
        <Notice tone="warn">
          <ul className="list-disc pl-4 text-danger">
            {node.data.errors.map((e, i) => <li key={i}>{e}</li>)}
          </ul>
        </Notice>
      )}
    </div>
  )
}

/* ------------------------------------------------------------ run panel */

function NodeRunPanel({ id, state, onApprove }: { id: string; state: NodeRunState; onApprove: (ok: boolean) => void }) {
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2 text-xs">
        <span className="font-mono">{id}</span> <StatusBadge status={state.status} />
        {state.attempts && state.attempts > 1 && <Badge tone="warn">{state.attempts} attempts</Badge>}
      </div>
      {state.status === 'awaiting_approval' && (
        <div className="flex gap-2">
          <Button variant="primary" size="sm" onClick={() => onApprove(true)}>
            Approve
          </Button>
          <Button variant="danger" size="sm" onClick={() => onApprove(false)}>
            Reject
          </Button>
        </div>
      )}
      {state.reason && <div className="text-xs text-muted">{state.reason}</div>}
      {state.error && <pre className="max-h-40 overflow-auto rounded border border-danger/40 bg-danger/8 p-2 font-mono text-xs whitespace-pre-wrap text-danger">{state.error}</pre>}
      {state.job_ids && (
        <div className="text-xs">
          Sweep jobs:{' '}
          {state.job_ids.map((j) => (
            <Link key={j} to={`/jobs/${j}`} className="mr-1 font-mono text-accent">
              {j.slice(-6)}
            </Link>
          ))}
        </div>
      )}
      {state.job_id ? <JobView key={state.job_id} jobId={state.job_id} compact /> : state.result ? <JsonTree value={state.result} /> : null}
    </div>
  )
}

/* ------------------------------------------------------------------ page */

function Builder() {
  const { id: routeId } = useParams()
  const nav = useNavigate()
  const qc = useQueryClient()
  const theme = useTheme()
  const rf = useReactFlow()
  const wrapper = useRef<HTMLDivElement>(null)
  const [nodes, setNodes, onNodesChange] = useNodesState<WfNode>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([])
  const [meta, setMeta] = useState<{ id?: string; name: string; description: string; seed: number | null; tags: string[]; version?: number }>({ name: 'Untitled workflow', description: '', seed: 0, tags: [] })
  const [selected, setSelected] = useState<string | null>(null)
  const [validation, setValidation] = useState<ValidationResp | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [runId, setRunId] = useState<string | null>(null)
  const [jsonOpen, setJsonOpen] = useState(false)
  const [sideTab, setSideTab] = useState('node')
  const loadedFor = useRef<string | null>(null)

  const doc = useQuery({
    queryKey: ['workflow', routeId],
    queryFn: () => get<WorkflowDoc>(`/workflows/${routeId}`),
    enabled: !!routeId && routeId !== 'new',
  })
  const wfList = useQuery({ queryKey: ['workflows'], queryFn: () => get<{ id: string; name: string }[]>('/workflows') })

  const load = useCallback(
    (def: WorkflowDef) => {
      const f = defToFlow(def)
      setNodes(f.nodes)
      setEdges(f.edges)
      setMeta({ id: def.id, name: def.name, description: def.description ?? '', seed: def.seed ?? 0, tags: def.tags ?? [], version: def.version })
      setValidation(null)
      setSelected(null)
      setTimeout(() => rf.fitView({ padding: 0.2, maxZoom: 1 }), 50)
    },
    [rf, setEdges, setNodes],
  )

  useEffect(() => {
    if (routeId === 'new' && loadedFor.current !== 'new') {
      loadedFor.current = 'new'
      const pending = takePendingWorkflow()
      if (pending) load(pending)
    } else if (doc.data && loadedFor.current !== doc.data.id + ':' + doc.data.version) {
      loadedFor.current = doc.data.id + ':' + doc.data.version
      load({ ...doc.data.definition, id: doc.data.id })
    }
  }, [routeId, doc.data, load])

  const run = useQuery({
    queryKey: ['workflow-run', runId],
    queryFn: () => get<WorkflowRun>(`/workflow-runs/${runId}`),
    enabled: !!runId,
    refetchInterval: (q) => (q.state.data && !['queued', 'running', 'resuming'].includes(q.state.data.status) ? false : 1000),
  })

  // decorate nodes with run state & validation errors
  const errs = useMemo(() => errorsByNode(validation?.errors ?? [], nodes.map((n) => n.id)), [validation, nodes])
  const viewNodes = useMemo(
    () => nodes.map((n) => ({ ...n, data: { ...n.data, run: run.data?.nodes?.[n.id], errors: errs[n.id] } })),
    [nodes, run.data, errs],
  )
  const viewEdges = useMemo(
    () => edges.map((e) => ({ ...e, animated: run.data?.nodes?.[e.target]?.status === 'running' || run.data?.nodes?.[e.source]?.status === 'running' })),
    [edges, run.data],
  )

  const ids = nodes.map((n) => n.id)
  const addNode = useCallback(
    (kind: string, engine?: string, alg?: string, pos?: { x: number; y: number }) => {
      setNodes((ns) => {
        const id = uniqueNodeId(kind === 'engine' ? (alg ?? 'node') : kind, ns.map((n) => n.id))
        const def: WfNodeDef = { id, type: kind as WfNodeDef['type'], engine_id: engine ?? null, algorithm_id: alg ?? null, inputs: {}, depends_on: [], label: kind === 'approval' ? 'Approval' : null }
        const position = pos ?? { x: 80 + (ns.length % 4) * 250, y: 80 + Math.floor(ns.length / 4) * 130 }
        setSelected(id)
        setSideTab('node')
        return [...ns, { id, type: 'ucip', position, data: { def } }]
      })
      if (kind === 'engine' && engine && alg) {
        // prefill schema defaults
        void get<{ input_schema: import('../lib/types').JsonSchema }>(`/engines/${engine}/algorithms/${alg}`)
          .then((d) => setNodes((ns) => ns.map((n) => (n.data.def.engine_id === engine && n.data.def.algorithm_id === alg && Object.keys(n.data.def.inputs).length === 0 ? { ...n, data: { ...n.data, def: { ...n.data.def, inputs: schemaDefaults(d.input_schema) } } } : n))))
          .catch(() => undefined)
      }
    },
    [setNodes],
  )

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    const raw = e.dataTransfer.getData('application/ucip-node')
    if (!raw) return
    const p = JSON.parse(raw) as { kind: string; engine?: string; alg?: string }
    addNode(p.kind, p.engine, p.alg, rf.screenToFlowPosition({ x: e.clientX, y: e.clientY }))
  }

  const onConnect = useCallback((c: Connection) => setEdges((es) => addEdge({ ...c, id: `${c.source}->${c.target}` }, es)), [setEdges])

  const def = () => flowToDef(meta, nodes, edges)
  const updateDef = (id: string, d: WfNodeDef) => setNodes((ns) => ns.map((n) => (n.id === id ? { ...n, data: { ...n.data, def: d } } : n)))
  const rename = (oldId: string, newId: string) => {
    const re = new RegExp(`node:${oldId}([.\\"])`, 'g')
    setNodes((ns) =>
      ns.map((n) => {
        const d = JSON.parse(JSON.stringify(n.data.def).replace(re, `node:${newId}$1`)) as WfNodeDef
        if (n.id === oldId) return { ...n, id: newId, data: { ...n.data, def: { ...d, id: newId } } }
        return { ...n, data: { ...n.data, def: d } }
      }),
    )
    setEdges((es) => es.map((e) => ({ ...e, source: e.source === oldId ? newId : e.source, target: e.target === oldId ? newId : e.target, id: `${e.source === oldId ? newId : e.source}->${e.target === oldId ? newId : e.target}` })))
    setSelected(newId)
  }
  const remove = (id: string) => {
    setNodes((ns) => ns.filter((n) => n.id !== id))
    setEdges((es) => es.filter((e) => e.source !== id && e.target !== id))
    setSelected(null)
  }

  const act = async (label: string, fn: () => Promise<void>) => {
    setBusy(label)
    setErr(null)
    setNotice(null)
    try {
      await fn()
    } catch (e) {
      setErr(errorText(e))
    } finally {
      setBusy(null)
    }
  }

  const validate = () => act('validate', async () => {
    const v = await post<ValidationResp>('/workflows/validate', def())
    setValidation(v)
    setSideTab('validation')
  })
  const save = () => act('save', async () => {
    const d = await post<WorkflowDoc>('/workflows', def())
    setValidation(d.validation ?? null)
    setMeta((m) => ({ ...m, id: d.id, version: d.version }))
    void qc.invalidateQueries({ queryKey: ['workflows'] })
    loadedFor.current = d.id + ':' + d.version
    qc.setQueryData(['workflow', d.id], { ...d, runs: doc.data?.runs ?? [] })
    void qc.invalidateQueries({ queryKey: ['workflow', d.id] })
    setNotice(`Saved ${d.id} as version ${d.version}${d.validation && !d.validation.valid ? ' (with validation errors)' : ''}`)
    if (routeId !== d.id) nav(`/workflows/${d.id}`, { replace: true })
  })
  const execute = () => act('execute', async () => {
    const d = await post<WorkflowDoc>('/workflows', def())
    setMeta((m) => ({ ...m, id: d.id, version: d.version }))
    loadedFor.current = d.id + ':' + d.version
    if (d.validation && !d.validation.valid) {
      setValidation(d.validation)
      setSideTab('validation')
      throw new Error('workflow is invalid — fix the highlighted nodes')
    }
    const r = await post<{ run_id: string }>(`/workflows/${d.id}/execute`)
    setRunId(r.run_id)
    setSideTab('run')
    void qc.invalidateQueries({ queryKey: ['workflow', d.id] })
    if (routeId !== d.id) nav(`/workflows/${d.id}`, { replace: true })
  })
  const approve = (nodeId: string, ok: boolean) => act('approve', async () => {
    await post(`/workflow-runs/${runId}/resume`, { approvals: { [nodeId]: ok } })
    await qc.invalidateQueries({ queryKey: ['workflow-run', runId] })
    setTimeout(() => void qc.invalidateQueries({ queryKey: ['workflow-run', runId] }), 600)
  })
  const replay = () => act('replay', async () => {
    // replays run in the background; the run view polls until the comparison is available
    const r = await post<{ run_id: string; replay_of: string; status: string }>(`/workflow-runs/${runId}/replay`)
    setRunId(r.run_id)
    setNotice(`Replay ${r.run_id} started without cache; the badge shows whether outputs match once it finishes`)
    void qc.invalidateQueries({ queryKey: ['workflow', meta.id] })
  })

  const sel = viewNodes.find((n) => n.id === selected)
  const upstream = sel ? edges.filter((e) => e.target === sel.id).map((e) => e.source) : []
  const otherIds = ids.filter((i) => i !== selected)

  return (
    <div className="flex h-[calc(100vh-5.5rem)] min-h-[560px] flex-col">
      <h1 className="sr-only">Workflow Builder: {meta.name}</h1>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <Link to="/workflows" className="text-xs text-muted hover:text-accent">
          Workflows /
        </Link>
        <Input className="h-7 w-64 font-medium" value={meta.name} onChange={(e) => setMeta({ ...meta, name: e.target.value })} aria-label="Workflow name" />
        {meta.id && <span className="font-mono text-[11px] text-muted">{meta.id}</span>}
        {meta.version && <Badge>v{meta.version}</Badge>}
        <div className="ml-auto flex flex-wrap gap-1.5">
          <Button size="sm" variant="outline" loading={busy === 'validate'} onClick={() => void validate()} disabled={!nodes.length}>
            Validate
          </Button>
          <Button size="sm" variant="outline" loading={busy === 'save'} onClick={() => void save()} disabled={!nodes.length}>
            Save
          </Button>
          <Button size="sm" variant="primary" loading={busy === 'execute'} onClick={() => void execute()} disabled={!nodes.length}>
            Save & execute
          </Button>
          <Button size="sm" variant="ghost" onClick={() => { templates.save({ name: meta.name, saved_at: new Date().toISOString(), definition: { ...def(), id: undefined } }); setNotice(`Template “${meta.name}” saved in this browser`) }} disabled={!nodes.length}>
            Save as template
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setJsonOpen(true)}>
            JSON
          </Button>
        </div>
      </div>
      {(err || notice) && (
        <div className="mb-2">
          <ErrorBox error={err} />
          {notice && <Notice tone="ok">{notice}</Notice>}
        </div>
      )}
      {doc.isLoading && <Loading />}
      <ErrorBox error={doc.error} />
      <div className="grid min-h-0 flex-1 gap-2 lg:grid-cols-[220px_minmax(0,1fr)_380px]">
        <Card title="Palette" className="flex min-h-0 flex-col" bodyClassName="min-h-0 flex-1 p-2">
          <Palette onAdd={(k, e, a) => addNode(k, e, a)} />
        </Card>
        <div ref={wrapper} className="relative min-h-[420px] overflow-hidden rounded-md border border-line bg-panel" onDragOver={(e) => { e.preventDefault(); e.dataTransfer.dropEffect = 'move' }} onDrop={onDrop}>
          <ReactFlow
            nodes={viewNodes}
            edges={viewEdges}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            onNodeClick={(_, n) => { setSelected(n.id); setSideTab(run.data ? 'run' : 'node') }}
            onPaneClick={() => setSelected(null)}
            colorMode={theme}
            fitView
            fitViewOptions={{ padding: 0.2, maxZoom: 1 }}
            deleteKeyCode={['Delete']}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={16} size={1} />
            <Controls showInteractive={false} />
            <MiniMap pannable zoomable className="!bg-panel" />
          </ReactFlow>
          {nodes.length === 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-muted">
              Drag algorithms from the palette (or click +) — connect node handles to declare dependencies.
            </div>
          )}
        </div>
        <Card className="flex min-h-0 flex-col" bodyClassName="min-h-0 flex-1 overflow-y-auto">
          <Tabs
            value={sideTab}
            onChange={setSideTab}
            tabs={[
              { id: 'node', label: 'Node' },
              { id: 'validation', label: validation ? (validation.valid ? 'Valid ✓' : `Errors (${validation.errors.length})`) : 'Validation' },
              { id: 'run', label: run.data ? `Run · ${run.data.status}` : 'Run' },
              { id: 'meta', label: 'Workflow' },
            ]}
          >
            <TabPanel id="node">
              {sel ? (
                <NodeConfig
                  key={sel.id}
                  node={sel}
                  allIds={otherIds}
                  upstream={upstream}
                  onChange={(d) => updateDef(sel.id, d)}
                  onRename={(n) => rename(sel.id, n)}
                  onDelete={() => remove(sel.id)}
                  workflows={(wfList.data ?? []).filter((w) => w.id !== meta.id)}
                />
              ) : (
                <div className="text-xs text-muted">Select a node to configure its inputs, sweep, condition and retry policy.</div>
              )}
            </TabPanel>
            <TabPanel id="validation">
              {!validation ? (
                <div className="text-xs text-muted">Click Validate to check structure (cycles, unknown references), engine availability and required inputs.</div>
              ) : (
                <div className="space-y-2 text-xs">
                  <div>{validation.valid ? <Badge tone="ok">valid</Badge> : <Badge tone="danger">invalid</Badge>}</div>
                  {validation.errors.length > 0 && (
                    <ul className="list-disc space-y-0.5 pl-4 text-danger">
                      {validation.errors.map((e, i) => <li key={i}>{e}</li>)}
                    </ul>
                  )}
                  {validation.warnings.length > 0 && (
                    <ul className="list-disc space-y-0.5 pl-4 text-warn">
                      {validation.warnings.map((e, i) => <li key={i}>{e}</li>)}
                    </ul>
                  )}
                  {validation.order.length > 0 && (
                    <div>
                      <span className="text-muted">Execution order: </span>
                      <span className="font-mono">{validation.order.join(' → ')}</span>
                    </div>
                  )}
                </div>
              )}
            </TabPanel>
            <TabPanel id="run">
              {!runId ? (
                <div className="text-xs text-muted">Execute the workflow (or pick a past run in the Workflow tab) to watch node status live.</div>
              ) : run.isLoading ? (
                <Loading />
              ) : run.data ? (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-mono">{run.data.id}</span> <StatusBadge status={run.data.status} />
                    {run.data.replay_of && (['queued', 'running'].includes(run.data.status)
                      ? <Badge>replay of {run.data.replay_of.slice(-6)} · comparing…</Badge>
                      : <Badge tone={run.data.reproduced ? 'ok' : 'warn'}>replay of {run.data.replay_of.slice(-6)} · {run.data.reproduced ? 'reproduced' : 'differs'}</Badge>)}
                    <Button size="sm" variant="outline" className="ml-auto" loading={busy === 'replay'} disabled={['queued', 'running', 'resuming'].includes(run.data.status)} onClick={() => void replay()} title="re-execute without cache and compare output hashes">
                      Replay
                    </Button>
                  </div>
                  <div className="space-y-1">
                    {Object.entries(run.data.nodes).map(([nid, st]) => (
                      <button key={nid} type="button" onClick={() => setSelected(nid)} className={cx('flex w-full cursor-pointer items-center justify-between rounded border px-2 py-1 text-xs', selected === nid ? 'border-accent' : 'border-line hover:bg-panel-2')}>
                        <span className="font-mono">{nid}</span>
                        <StatusBadge status={st.status} />
                      </button>
                    ))}
                  </div>
                  {selected && run.data.nodes[selected] && <NodeRunPanel id={selected} state={run.data.nodes[selected]} onApprove={(ok) => void approve(selected, ok)} />}
                </div>
              ) : (
                <ErrorBox error={run.error} />
              )}
            </TabPanel>
            <TabPanel id="meta">
              <div className="space-y-3">
                <Field label="Description">
                  <Textarea rows={2} value={meta.description} onChange={(e) => setMeta({ ...meta, description: e.target.value })} />
                </Field>
                <div className="grid grid-cols-2 gap-2">
                  <Field label="Default seed">
                    <Input className="font-mono" value={meta.seed ?? ''} onChange={(e) => setMeta({ ...meta, seed: e.target.value === '' ? null : Number(e.target.value) })} />
                  </Field>
                  <Field label="Tags (comma)">
                    <Input value={meta.tags.join(', ')} onChange={(e) => setMeta({ ...meta, tags: e.target.value.split(',').map((s) => s.trim()).filter(Boolean) })} />
                  </Field>
                </div>
                {doc.data && (
                  <>
                    <div>
                      <div className="mb-1 text-xs font-semibold">Runs</div>
                      {(doc.data.runs ?? []).length === 0 && <div className="text-xs text-muted">No runs yet.</div>}
                      {(doc.data.runs ?? []).map((r) => (
                        <button key={r.id} type="button" onClick={() => { setRunId(r.id); setSideTab('run') }} className="flex w-full cursor-pointer items-center justify-between rounded px-1 py-0.5 text-xs hover:bg-panel-2">
                          <span className="font-mono">{r.id}</span>
                          <span className="flex items-center gap-1">
                            <Badge tone="muted">v{r.workflow_version}</Badge>
                            <StatusBadge status={r.status} />
                          </span>
                        </button>
                      ))}
                    </div>
                    <div>
                      <div className="mb-1 text-xs font-semibold">Version history</div>
                      <div className="text-xs">
                        <div className="flex justify-between px-1">
                          <span>v{doc.data.version} (current)</span>
                          <span className="text-muted">{fmtTime(doc.data.updated_at)}</span>
                        </div>
                        {[...(doc.data.history ?? [])].reverse().map((h) => (
                          <div key={h.version} className="flex items-center justify-between px-1">
                            <span>
                              v{h.version} · {h.nodes.length} nodes
                            </span>
                            <Button size="sm" variant="ghost" onClick={() => load({ ...h, id: doc.data!.id })}>
                              load into canvas
                            </Button>
                          </div>
                        ))}
                      </div>
                    </div>
                  </>
                )}
              </div>
            </TabPanel>
          </Tabs>
        </Card>
      </div>
      <Dialog open={jsonOpen} onClose={() => setJsonOpen(false)} title="Workflow definition (JSON)" wide>
        <JsonBlock value={def()} maxHeight={520} />
      </Dialog>
    </div>
  )
}

export default function WorkflowBuilder() {
  return (
    <ReactFlowProvider>
      <Builder />
    </ReactFlowProvider>
  )
}
