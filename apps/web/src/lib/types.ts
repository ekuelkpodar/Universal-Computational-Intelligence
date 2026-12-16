export type Json = null | boolean | number | string | Json[] | { [k: string]: Json }
export type Dict = Record<string, unknown>

export type ImplStatus = 'implemented' | 'experimental' | 'partial' | 'optional' | 'external' | 'planned'
export type JobStatus =
  | 'pending'
  | 'queued'
  | 'running'
  | 'succeeded'
  | 'failed'
  | 'cancelled'
  | 'timed_out'
  | 'awaiting_approval'
  | 'skipped'

export const TERMINAL: ReadonlySet<string> = new Set(['succeeded', 'failed', 'cancelled', 'timed_out'])

export interface Health {
  status: string
  version: string
  auth_enabled: boolean
  mode: string
  isolation: string
  engines: number
}

export interface AlgorithmMeta {
  id: string
  name: string
  description: string
  capabilities: string[]
  status: ImplStatus
  backend: string
  requires: string[]
  available: boolean
  missing: string[]
  assumptions: string[]
  references: string[]
  complexity: string | null
  deterministic: boolean
  long_running: boolean
  approval_required?: string | null
}

export interface AlgorithmDetail extends AlgorithmMeta {
  input_schema: JsonSchema
  parameter_schema?: JsonSchema
  output_schema?: JsonSchema
  resources?: Dict
}

export interface EngineMeta {
  id: string
  number: number
  name: string
  version: string
  description: string
  subsystem: string
  domains: string[]
  capabilities: string[]
  algorithms: AlgorithmMeta[]
  primary_packages: string[]
  optional_packages: string[]
  data_modalities: string[]
  assumptions: string[]
  limitations: string[]
  planned: string[]
  status: ImplStatus
  license: string
  benchmark: string | null
  enabled: boolean
  n_algorithms?: number
  n_available?: number
}

export interface EngineDetail extends EngineMeta {
  health?: Dict
  documentation?: string | null
}

export interface UncertaintyEstimate {
  quantity: string
  estimate?: number | number[] | null
  lower?: number | number[] | null
  upper?: number | number[] | null
  std?: number | number[] | null
  level?: number | null
  kind: string
  source?: string
  method?: string
  interpretation?: string
}

export interface ValidationCheck {
  name?: string
  passed?: boolean
  detail?: unknown
  severity?: string
  [k: string]: unknown
}

export interface EngineResult {
  execution_id: string
  engine_id: string
  algorithm_id: string
  status: JobStatus
  outputs: Dict
  parameters?: Dict
  dataset_refs?: string[]
  warnings: string[]
  errors: string[]
  assumptions: string[]
  duration_s: number | null
  resource_usage?: Dict
  validation: { state: string; checks: ValidationCheck[]; messages?: string[] }
  uncertainty: UncertaintyEstimate[]
  visualizations: VizSpec[]
  artifacts?: Dict[]
  provenance?: Dict | null
  cached?: boolean
}

export interface Job {
  id: string
  engine_id: string
  algorithm_id: string
  status: JobStatus
  progress: number | null
  message: string | null
  error: string | null
  result: EngineResult | null
  request?: { inputs?: Dict; parameters?: Dict; seed?: number | null; experiment_id?: string | null; use_cache?: boolean; timeout_s?: number | null }
  owner?: string
  priority?: number
  experiment_id?: string | null
  created_at?: string
  started_at?: string | null
  ended_at?: string | null
  runtime_s?: number | null
  parent?: string | null
}

export type VizSpec =
  | { kind: 'plotly'; title?: string; figure: { data: Dict[]; layout?: Dict } }
  | {
      kind: 'network'
      title?: string
      nodes: { id: string | number; label?: string; group?: string | number | null; value?: number | null }[]
      edges: { source: string | number; target: string | number; weight?: number | null }[]
      directed?: boolean
      truncated?: boolean
    }
  | { kind: 'table'; title?: string; columns: string[]; rows: unknown[][] }
  | { kind: 'latex'; title?: string; expressions: string[] }
  | { kind: string; title?: string; [k: string]: unknown }

export interface JsonSchema {
  type?: string | string[]
  title?: string
  description?: string
  default?: unknown
  enum?: unknown[]
  const?: unknown
  anyOf?: JsonSchema[]
  oneOf?: JsonSchema[]
  allOf?: JsonSchema[]
  $ref?: string
  $defs?: Record<string, JsonSchema>
  definitions?: Record<string, JsonSchema>
  properties?: Record<string, JsonSchema>
  required?: string[]
  items?: JsonSchema | boolean
  prefixItems?: JsonSchema[]
  additionalProperties?: JsonSchema | boolean
  minimum?: number
  maximum?: number
  exclusiveMinimum?: number
  exclusiveMaximum?: number
  minItems?: number
  maxItems?: number
  minLength?: number
  maxLength?: number
  pattern?: string
  format?: string
  examples?: unknown[]
}

export interface DatasetColumnProfile {
  name: string
  dtype?: string
  kind?: string
  missing?: number
  missing_frac?: number
  unique?: number
  mean?: number
  std?: number
  min?: number
  max?: number
  median?: number
  skew?: number
  outliers_iqr?: number
  histogram?: { counts: number[]; edges: number[] }
  top_values?: Record<string, number>
  monotonic?: boolean
  [k: string]: unknown
}

export interface Dataset {
  id: string
  name: string
  description?: string
  source?: string
  license?: string
  domain?: string | null
  modality?: string
  format?: string
  schema?: { name: string; dtype?: string; kind?: string; unit?: string | null }[]
  dimensions?: number[]
  units?: Record<string, string>
  content_hash?: string
  size_bytes?: number
  version?: number
  parent_id?: string | null
  owner?: string | null
  access?: string
  missingness?: Record<string, number>
  quality?: { completeness?: number; duplicate_rows?: number; leakage_warnings?: unknown[] }
  transformations?: unknown[]
  provenance?: Dict
  created_at?: string
  profile?: {
    n_rows?: number
    n_columns?: number
    columns?: DatasetColumnProfile[]
    numeric_columns?: string[]
    correlation?: { columns: string[]; matrix: (number | null)[][] } | null
    duplicate_rows?: number
    completeness?: number
    potential_leakage?: unknown[]
    modality_hints?: string[]
    [k: string]: unknown
  }
}

export interface Overview {
  engines: number
  enabled_engines: number
  algorithms: number
  available_algorithms: number
  engine_load_errors: Record<string, string>
  jobs: Record<string, number>
  experiments: number
  datasets: number
  models: number
  hypotheses: number
  workflows: number
  workflow_runs: number
  research_projects: number
  recent_findings: { id: string; statement: string; status: string }[]
  job_stats: Record<string, number | string>
  resources?: ResourceSnapshot
}

export interface ResourceSnapshot {
  cpu_count?: number
  load_avg?: Record<string, number>
  cpu_utilization_est?: number
  memory?: { total_bytes?: number; available_bytes?: number; used_fraction?: number }
  process?: Dict
  gpus?: Dict[]
  storage?: { ucip_home?: string; used_by_ucip_bytes?: number; disk_free_bytes?: number; disk_total_bytes?: number }
}
