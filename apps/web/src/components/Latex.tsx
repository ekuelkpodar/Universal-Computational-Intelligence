import { useEffect, useState } from 'react'
import { cx } from './ui'

type Render = (expr: string, display: boolean) => string
let loader: Promise<Render> | null = null
const loadKatex = () => (loader ??= import('../lib/katex').then((m) => m.renderTex))

/** KaTeX rendering (lazy-loaded); falls back to monospace source while loading. */
export function Latex({ expr, display = true, className }: { expr: string; display?: boolean; className?: string }) {
  const [html, setHtml] = useState<string | null>(null)
  useEffect(() => {
    let alive = true
    void loadKatex().then((r) => alive && setHtml(r(expr, display)))
    return () => {
      alive = false
    }
  }, [expr, display])
  if (html === null) return <code className={cx('font-mono text-xs', className)}>{expr}</code>
  return <span className={cx(display ? 'block overflow-x-auto py-1' : 'inline', className)} dangerouslySetInnerHTML={{ __html: html }} />
}
