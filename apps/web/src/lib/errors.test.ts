import { describe, expect, it } from 'vitest'
import { ApiError, errorHelp, errorText } from './api'

describe('plain-language request errors', () => {
  it('explains an unreachable server, including proxy and gateway answers', () => {
    for (const status of [0, 502, 503, 504]) {
      const h = errorHelp(new ApiError(status, 'x', null))
      expect(h?.title).toBe('The UCIP server is not responding')
      expect(h?.settings).toBeFalsy()
    }
  })
  it('sends missing or insufficient keys to Settings', () => {
    expect(errorHelp(new ApiError(401, 'x', null))).toMatchObject({ title: 'An API key is needed', settings: true })
    expect(errorHelp(new ApiError(403, 'x', null))).toMatchObject({ title: 'Not permitted', settings: true })
  })
  it('leaves the API message alone when it is the best explanation', () => {
    expect(errorHelp(new ApiError(422, 'lower must be < upper', null))).toBeNull()
    expect(errorHelp(new ApiError(500, 'internal', null))).toBeNull()
    expect(errorHelp(new Error('plain'))).toBeNull()
    expect(errorText(new ApiError(422, 'lower must be < upper', null))).toBe('lower must be < upper (HTTP 422)')
  })
})

describe('validation message split', () => {
  it('lists each problem under the heading', async () => {
    const { splitProblems } = await import('./api')
    expect(splitProblems('invalid input for numerical.quad: 2 problems: lower: Field required; upper: Field required')).toEqual({
      heading: 'invalid input for numerical.quad',
      problems: ['lower: Field required', 'upper: Field required'],
    })
    expect(splitProblems('invalid input for signal_processing.spectrum: signal[2]: Input should be a valid number').problems).toEqual([
      'signal[2]: Input should be a valid number',
    ])
  })
  it('keeps semicolons inside a message and the overflow note', async () => {
    const { splitProblems } = await import('./api')
    const r = splitProblems('invalid input for a.b: 3 problems: x: must be a; or b; y: bad; and 1 more')
    expect(r.problems).toEqual(['x: must be a; or b', 'y: bad', 'and 1 more'])
  })
  it('passes other messages through', async () => {
    const { splitProblems } = await import('./api')
    expect(splitProblems('expression could not be parsed')).toEqual({ heading: 'expression could not be parsed', problems: [] })
  })
})
