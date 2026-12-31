import type { LucideIcon } from 'lucide-react'
import { navItemFor } from '../nav'
import { useQuery } from '@tanstack/react-query'
import { Link, useNavigate } from 'react-router-dom'
import { get } from '../lib/api'
import { fmtDuration, fmtTime } from '../lib/format'
import type { Job, Overview as OverviewT } from '../lib/types'
import { Badge, StatusBadge } from '../components/ui'

/** Plain-language tasks, each pointing at the laboratory that does it. */
const TASKS: { icon?: LucideIcon; title: string; text: string; example: string; to: string }[] = [
  { title: 'Work with equations', text: 'Simplify, differentiate, integrate, solve and plot.', example: 'd/dx of x² sin(x)', to: '/labs/math' },
  { title: 'Simulate a system', text: 'Run models over time: ODEs, queues, agents, epidemics.', example: 'A predator–prey model', to: '/labs/simulation' },
  { title: 'Analyse data', text: 'Describe data, test hypotheses, fit regressions.', example: 'Is group A different from B?', to: '/labs/statistics' },
  { title: 'Find cause and effect', text: 'Estimate treatment effects and discover causal graphs.', example: 'Did training raise pay?', to: '/labs/causal' },
  { title: 'Optimise a decision', text: 'Linear, integer and nonlinear optimisation.', example: 'Cheapest production plan', to: '/labs/optimization' },
  { title: 'Analyse a network', text: 'Centrality, communities, paths and spreading.', example: 'Who is most connected?', to: '/labs/network' },
  { title: 'Discover equations', text: 'Recover governing equations from measurements.', example: 'What law fits this data?', to: '/labs/discovery' },
  { title: 'Chain steps together', text: 'Build a reusable workflow from several engines.', example: 'Fit → simulate → report', to: '/workflows' },
]

const STEPS: { n: number; title: string; text: string }[] = [
  { n: 1, title: 'Pick a task', text: 'Start from a laboratory above, or choose any of the 40 engines in the Engine Explorer.' },
  { n: 2, title: 'Fill in a form', text: 'Every input is checked before anything runs, with plain error messages when something is off.' },
  { n: 3, title: 'Get a checked result', text: 'Results come with validation checks, uncertainty, assumptions and charts, never just a number.' },
  { n: 4, title: 'Reproduce and share', text: 'Each run is a recorded job with full provenance that can be re-run and compared exactly.' },
]

/** Figures from docs/EXTERNAL_VALIDATION.md (each is a published reference the engines are scored against). */
const CHECKS: { value: string; label: string; source: string }[] = [
  { value: '58', label: 'statistical datasets', source: 'NIST certified values' },
  { value: '96', label: 'optimisation problems', source: 'Netlib LP and MIPLIB 2017' },
  { value: '4,298', label: 'logic instances', source: 'SATLIB published answers' },
  { value: '100,000', label: 'forecasting series', source: 'M4 competition results' },
]

function SectionTitle({ kicker, title, text }: { kicker: string; title: string; text?: string }) {
  return (
    <div className="mb-4">
      <div className="text-[11px] font-semibold uppercase tracking-[0.12em] text-accent">{kicker}</div>
      <h2 className="mt-1 text-xl font-semibold tracking-tight">{title}</h2>
      {text && <p className="mt-1 max-w-3xl text-sm text-muted">{text}</p>}
    </div>
  )
}

export default function Home() {
  const ov = useQuery({ queryKey: ['overview'], queryFn: () => get<OverviewT>('/overview'), refetchInterval: 10_000 })
  const jobs = useQuery({ queryKey: ['jobs', 'recent', 5], queryFn: () => get<Job[]>('/jobs', { limit: 5 }), refetchInterval: 10_000 })
  const nav = useNavigate()
  const o = ov.data

  return (
    <div className="mx-auto max-w-6xl space-y-12 pb-12">
      {/* Hero */}
      <section className="relative overflow-hidden rounded-2xl border border-line bg-panel px-6 py-10 sm:px-10">
        <div
          aria-hidden
          className="pointer-events-none absolute -top-24 -right-24 h-72 w-72 rounded-full opacity-20 blur-3xl"
          style={{ background: 'var(--accent)' }}
        />
        <div className="relative max-w-3xl">
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <Badge tone="accent">Applied Insight</Badge>
            <Badge tone="warn" title="See docs/IMPLEMENTATION_STATUS.md">research software · v0.1</Badge>
          </div>
          <h1 className="text-3xl font-semibold leading-tight tracking-tight sm:text-4xl">
            Scientific computing you can <span className="text-accent">check</span>.
          </h1>
          <p className="mt-4 text-base leading-relaxed text-muted">
            UCIP puts 40 computational engines behind one simple interface: mathematics, simulation, statistics, causal
            inference, optimisation, networks, forecasting and more. Ask a question, fill in a form, and get an answer that
            shows how it was checked and how to reproduce it.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link to="/labs/math" className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-accent-fg shadow-sm hover:opacity-90">
              Run your first calculation →
            </Link>
            <Link to="/engines" className="rounded-lg border border-line bg-panel px-4 py-2 text-sm font-medium hover:border-accent/60">
              Browse all {o?.engines ?? 40} engines
            </Link>
            <Link to="/datasets" className="rounded-lg px-4 py-2 text-sm font-medium text-muted hover:text-fg">
              Upload a dataset
            </Link>
          </div>
        </div>
      </section>

      {/* Tasks */}
      <section>
        <SectionTitle kicker="Start here" title="What would you like to do?" text="Each card opens a laboratory with ready-made examples. No code needed." />
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {TASKS.map((t) => (
            <Link
              key={t.to}
              to={t.to}
              className="group flex flex-col rounded-xl border border-line bg-panel p-4 transition hover:-translate-y-0.5 hover:border-accent/60 hover:shadow-md"
            >
              <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-lg bg-accent/12 text-accent">
                {(() => {
                  const Icon = t.icon ?? navItemFor(t.to)?.item.icon
                  return Icon ? <Icon className="size-[18px]" aria-hidden /> : null
                })()}
              </div>
              <div className="text-sm font-semibold">{t.title}</div>
              <div className="mt-1 flex-1 text-[13px] leading-snug text-muted">{t.text}</div>
              <div className="mt-3 flex items-center justify-between text-xs">
                <span className="truncate text-muted italic">e.g. {t.example}</span>
                <span className="text-accent opacity-0 transition group-hover:opacity-100">Open →</span>
              </div>
            </Link>
          ))}
        </div>
      </section>

      {/* How it works */}
      <section>
        <SectionTitle kicker="How it works" title="From question to verified answer in four steps" />
        <ol className="grid gap-3 md:grid-cols-4">
          {STEPS.map((s) => (
            <li key={s.n} className="rounded-xl border border-line bg-panel p-4">
              <div className="flex h-7 w-7 items-center justify-center rounded-full bg-accent text-xs font-bold text-accent-fg">{s.n}</div>
              <div className="mt-3 text-sm font-semibold">{s.title}</div>
              <p className="mt-1 text-[13px] leading-snug text-muted">{s.text}</p>
            </li>
          ))}
        </ol>
      </section>

      {/* Trust */}
      <section className="rounded-2xl border border-line bg-panel-2 p-6 sm:p-8">
        <SectionTitle
          kicker="Why you can trust the results"
          title="Tested against published answers, not just our own"
          text="Engines are scored against reference datasets with known correct answers. Weak spots are reported, not hidden; the full report is in docs/EXTERNAL_VALIDATION.md."
        />
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {CHECKS.map((c) => (
            <div key={c.label} className="rounded-xl border border-line bg-panel p-4">
              <div className="font-mono text-2xl font-semibold tabular-nums">{c.value}</div>
              <div className="mt-0.5 text-sm">{c.label}</div>
              <div className="mt-1 text-xs text-muted">{c.source}</div>
            </div>
          ))}
        </div>
        <ul className="mt-5 grid gap-2 text-[13px] text-muted sm:grid-cols-3">
          <li>✓ Every result lists its validation checks and assumptions.</li>
          <li>✓ Status labels are honest: implemented, partial, optional or planned.</li>
          <li>✓ Untrusted expressions are parsed safely, never executed.</li>
        </ul>
      </section>

      {/* Live status */}
      <section>
        <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
          <SectionTitle kicker="Your workspace" title="Live status" />
          <Link to="/dashboard" className="mb-4 text-sm text-accent hover:underline">
            Open the full dashboard →
          </Link>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {[
            { label: 'Engines available', value: o ? `${o.enabled_engines}` : '—', to: '/engines' },
            { label: 'Algorithms ready', value: o ? `${o.available_algorithms}` : '—', to: '/engines' },
            { label: 'Jobs run', value: o ? `${o.jobs.total ?? 0}` : '—', to: '/jobs' },
            { label: 'Datasets', value: o ? `${o.datasets}` : '—', to: '/datasets' },
          ].map((s) => (
            <Link key={s.label} to={s.to} className="rounded-xl border border-line bg-panel p-4 hover:border-accent/60">
              <div className="text-xs text-muted">{s.label}</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{s.value}</div>
            </Link>
          ))}
        </div>
        <div className="mt-3 overflow-hidden rounded-xl border border-line bg-panel">
          <div className="border-b border-line px-4 py-2.5 text-sm font-semibold">Recent runs</div>
          {jobs.data && jobs.data.length > 0 ? (
            <ul className="divide-y divide-line">
              {jobs.data.map((j) => (
                <li
                  key={j.id}
                  className="flex cursor-pointer flex-wrap items-center gap-3 px-4 py-2.5 text-[13px] hover:bg-panel-2"
                  onClick={() => nav(`/jobs/${j.id}`)}
                >
                  <StatusBadge status={j.status} />
                  <span className="font-mono">
                    {j.engine_id}.{j.algorithm_id}
                  </span>
                  {j.result?.validation?.state && <StatusBadge status={j.result.validation.state} />}
                  <span className="ml-auto text-xs text-muted">
                    {fmtDuration(j.runtime_s)} · {fmtTime(j.created_at)}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="px-4 py-6 text-center text-[13px] text-muted">
              Nothing has run yet. Pick a task above to start, and your runs will appear here.
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
