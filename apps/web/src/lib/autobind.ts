import type { Dataset, Dict, JsonSchema } from './types'
import { normalize, resolveRef } from '../components/SchemaForm'

/**
 * Heuristically bind a dataset to an algorithm's inputs using `{"$ref": "dataset:<id>#<col>"}` references:
 * - object fields whose values are arrays (e.g. `data: {column: values}`) → one ref per numeric column
 * - array fields named like the dataset's columns → that column
 * Nothing is bound when the shape is ambiguous; the user can always use "+ dataset ref" in the form.
 */
export function autoBind(schema: JsonSchema | undefined, ds: Dataset, target?: string): Dict {
  const out: Dict = {}
  if (!schema?.properties) return out
  const cols = ds.schema ?? []
  const numeric = cols.filter((c) => c.kind === 'numeric').map((c) => c.name)
  const colNames = new Set(cols.map((c) => c.name))
  for (const [k, raw] of Object.entries(schema.properties)) {
    const n = normalize(raw, schema)
    const s = n.schema
    if (s.type === 'object' && typeof s.additionalProperties === 'object') {
      const ap = resolveRef(s.additionalProperties, schema)
      if (ap.type === 'array' || ap.anyOf?.some((x) => x.type === 'array')) {
        const use = numeric.filter((c) => c !== target)
        if (use.length) out[k] = Object.fromEntries(use.map((c) => [c, { $ref: `dataset:${ds.id}#${c}` }]))
      }
    } else if (s.type === 'array' && colNames.has(k)) {
      out[k] = { $ref: `dataset:${ds.id}#${k}` }
    } else if (s.type === 'array' && target && /^(y|target|response|outcome)$/i.test(k)) {
      out[k] = { $ref: `dataset:${ds.id}#${target}` }
    } else if (s.type === 'string' && target && /^(target|target_column|response|outcome)$/i.test(k)) {
      out[k] = target
    } else if (/^(dataset_id|dataset)$/.test(k) && s.type === 'string') {
      out[k] = ds.id
    }
  }
  return out
}
