import type { Dict } from './types'
import { loadJSON, saveJSON } from './settings'

export interface WfNodeDef {
  id: string
  type: 'engine' | 'approval' | 'subworkflow'
  engine_id?: string | null
  algorithm_id?: string | null
  inputs: Dict
  parameters?: Dict
  depends_on: string[]
  condition?: { expression: string; bindings: Record<string, string> } | null
  sweep?: Record<string, unknown[]> | null
  retry?: { max_attempts: number; retry_on?: string[] }
  timeout_s?: number | null
  seed?: number | null
  validation_required?: boolean
  workflow_id?: string | null
  label?: string | null
  position?: { x: number; y: number } | null
}

export interface WorkflowDef {
  id?: string
  name: string
  description: string
  version?: number
  nodes: WfNodeDef[]
  seed?: number | null
  tags?: string[]
}

export interface WorkflowDoc {
  id: string
  name: string
  definition: WorkflowDef
  history?: WorkflowDef[]
  owner?: string | null
  version: number
  runs?: { id: string; status: string; workflow_version: number; started_at?: string; ended_at?: string; reproduced?: boolean }[]
  validation?: ValidationResp
  created_at?: string
  updated_at?: string
}

export interface ValidationResp {
  valid: boolean
  errors: string[]
  warnings: string[]
  order: string[]
}

export interface NodeRunState {
  status: string
  job_id?: string
  job_ids?: string[]
  result?: { outputs?: Dict; [k: string]: unknown } | null
  error?: string | null
  reason?: string
  label?: string
  started_at?: string
  ended_at?: string
  attempts?: number
  subrun?: string
}

export interface WorkflowRun {
  id: string
  workflow_id: string
  workflow_version: number
  status: string
  nodes: Record<string, NodeRunState>
  approvals: Record<string, unknown>
  started_at?: string
  ended_at?: string
  outputs_hash?: string
  replay_of?: string
  reproduced?: boolean
}

export const NODE_ID_RE = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/

export function uniqueNodeId(base: string, existing: string[]): string {
  let b = base.replace(/[^A-Za-z0-9_-]/g, '_')
  if (!/^[A-Za-z]/.test(b)) b = `n_${b}`
  b = b.slice(0, 56)
  let i = 1
  let id = b
  while (existing.includes(id)) id = `${b}_${++i}`
  return id
}

/** Map validation error strings ("<node>: …") to nodes. */
export function errorsByNode(errors: string[], ids: string[]): Record<string, string[]> {
  const out: Record<string, string[]> = {}
  for (const e of errors) {
    const id = ids.find((n) => e.startsWith(`${n}:`) || e.includes(`'${n}'`))
    if (id) (out[id] ??= []).push(e)
  }
  return out
}

/* --------------------------------------------------------- local templates */
export interface Template {
  name: string
  saved_at: string
  definition: WorkflowDef
}
const TKEY = 'ucip.workflowTemplates'
export const templates = {
  list: () => loadJSON<Template[]>(TKEY, []),
  save: (t: Template) => saveJSON(TKEY, [t, ...templates.list().filter((x) => x.name !== t.name)].slice(0, 50)),
  remove: (name: string) => saveJSON(TKEY, templates.list().filter((x) => x.name !== name)),
}

/** Pending definition handed to the builder (imports, templates, domain workflows). */
const PKEY = 'ucip.workflowPending'
export function setPendingWorkflow(def: WorkflowDef) {
  try {
    sessionStorage.setItem(PKEY, JSON.stringify(def))
  } catch {
    /* ignore */
  }
}
export function takePendingWorkflow(): WorkflowDef | null {
  try {
    const raw = sessionStorage.getItem(PKEY)
    sessionStorage.removeItem(PKEY)
    return raw ? (JSON.parse(raw) as WorkflowDef) : null
  } catch {
    return null
  }
}

/** Built-in study workflows (mirrors examples/workflows/*.json; validated by the backend tests). */
export const builtinStudies: WorkflowDef[] = [
  {
    name: 'Structural change early-warning study (synthetic)',
    description: 'M5 flagship study: frozen calibration on held-out families, seeds and windows. Synthetic data only.',
    tags: ['study', 'synthetic'],
    nodes: [
      {
        id: 'study',
        type: 'engine',
        engine_id: 'resilience',
        algorithm_id: 'structural_change_study',
        inputs: {},
        parameters: { calibration_seeds: [0, 1], test_seeds: [100, 101], false_alarm_budget_per_day: 0.05, warning_window: 10 },
        depends_on: [],
      },
    ],
  },
]
