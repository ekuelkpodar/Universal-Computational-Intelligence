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
