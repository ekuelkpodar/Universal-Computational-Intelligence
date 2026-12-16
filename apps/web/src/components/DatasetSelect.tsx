import { Link } from 'react-router-dom'
import { useDatasets } from '../lib/queries'
import type { Dataset } from '../lib/types'
import { Select } from './ui'

export function DatasetSelect({ value, onChange, className, placeholder = '— no dataset —' }: { value: string; onChange: (id: string, ds?: Dataset) => void; className?: string; placeholder?: string }) {
  const q = useDatasets()
  if (q.data && q.data.length === 0)
    return (
      <div className="text-xs text-muted">
        No datasets registered. <Link to="/datasets" className="text-accent underline">Upload one</Link>.
      </div>
    )
  return (
    <Select className={className} value={value} onChange={(e) => onChange(e.target.value, q.data?.find((d) => d.id === e.target.value))}>
      <option value="">{placeholder}</option>
      {q.data?.map((d) => (
        <option key={d.id} value={d.id}>
          {d.name} · v{d.version ?? 1} · {d.dimensions?.join('×') ?? d.modality}
        </option>
      ))}
    </Select>
  )
}
