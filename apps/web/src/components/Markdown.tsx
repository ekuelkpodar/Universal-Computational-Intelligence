import { useMemo } from 'react'
import { Marked, type Tokens } from 'marked'
import { cx } from './ui'

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

const md = new Marked({
  gfm: true,
  breaks: false,
  renderer: {
    // Raw HTML in markdown is shown as text, never injected.
    html(token: Tokens.HTML | Tokens.Tag) {
      return esc(token.text)
    },
    link(token: Tokens.Link) {
      const href = /^(https?:|mailto:|\/|#)/i.test(token.href) ? token.href : '#'
      return `<a href="${esc(href)}" target="_blank" rel="noreferrer noopener">${esc(token.text)}</a>`
    },
    image(token: Tokens.Image) {
      return `<span class="text-muted">[image: ${esc(token.text || token.href)}]</span>`
    },
  },
})

export function Markdown({ source, className }: { source: string; className?: string }) {
  const html = useMemo(() => {
    try {
      return md.parse(source, { async: false }) as string
    } catch {
      return `<pre>${esc(source)}</pre>`
    }
  }, [source])
  return <div className={cx('prose-ucip', className)} dangerouslySetInnerHTML={{ __html: html }} />
}
