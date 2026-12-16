import katex from 'katex'
import 'katex/dist/katex.min.css'

export function renderTex(expr: string, display: boolean): string {
  return katex.renderToString(expr, { throwOnError: false, displayMode: display, strict: 'ignore', trust: false, output: 'htmlAndMathml' })
}
