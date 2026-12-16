import { Link, useParams } from 'react-router-dom'
import { JobView } from '../components/JobView'
import { PageHeader } from '../components/ui'

export default function JobPage() {
  const { id } = useParams()
  return (
    <div>
      <div className="mb-1 text-xs text-muted">
        <Link to="/jobs" className="hover:text-accent">
          Jobs
        </Link>{' '}
        / {id}
      </div>
      <PageHeader title={<span className="font-mono">{id}</span>} subtitle="Live progress, scientific validation, uncertainty, visualizations, outputs and provenance." />
      {id && <JobView jobId={id} />}
    </div>
  )
}
