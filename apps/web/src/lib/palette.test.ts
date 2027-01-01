import { describe, expect, it } from 'vitest'
import { rovingIndex } from './keyboard'
import { score, type Scored } from './search'

// Shortened from the live registry's search text for the graph engine and its centrality algorithm: the engine's
// capability list mentions pagerank far into its text; the algorithm names it among its own capabilities.
const engine: Scored = {
  section: 'Engines',
  label: 'Graph Engine',
  hay: 'graph engine graph networks structural equivalence neighbourhood similarity role discovery structural roles pagerank betweenness',
}
const algorithm: Scored = {
  section: 'Algorithms',
  label: 'Centrality',
  hay: 'centrality centrality centrality pagerank betweenness closeness eigenvector centrality katz centrality graph engine degree, betweenness',
}
const words = (q: string) => q.toLowerCase().split(/\s+/).filter(Boolean)

describe('palette ranking', () => {
  it('requires every word', () => {
    expect(score(algorithm, words('pagerank zebra'))).toBe(0)
    expect(score(algorithm, words('pagerank katz'))).toBeGreaterThan(0)
  })
  it('puts the algorithm first when neither label matches', () => {
    expect(score(algorithm, words('pagerank'))).toBeGreaterThan(score(engine, words('pagerank')))
    expect(score(algorithm, words('betweenness'))).toBeGreaterThan(score(engine, words('betweenness')))
  })
  it('puts a label match first', () => {
    expect(score(engine, words('graph'))).toBeGreaterThan(score(algorithm, words('graph')))
    expect(score(algorithm, words('centrality'))).toBeGreaterThan(score(engine, words('centrality')))
  })
  it('matches everything on an empty query', () => {
    expect(score(engine, [])).toBe(1)
  })
})

describe('arrow-key movement', () => {
  it('moves and wraps', () => {
    expect(rovingIndex('ArrowRight', 0, 3)).toBe(1)
    expect(rovingIndex('ArrowRight', 2, 3)).toBe(0)
    expect(rovingIndex('ArrowLeft', 0, 3)).toBe(2)
    expect(rovingIndex('ArrowDown', 1, 3)).toBe(2)
    expect(rovingIndex('ArrowUp', 1, 3)).toBe(0)
  })
  it('jumps to the ends', () => {
    expect(rovingIndex('Home', 2, 3)).toBe(0)
    expect(rovingIndex('End', 0, 3)).toBe(2)
  })
  it('handles no selection and ignores other keys', () => {
    expect(rovingIndex('ArrowRight', -1, 3)).toBe(0)
    expect(rovingIndex('ArrowLeft', -1, 3)).toBe(2)
    expect(rovingIndex('Enter', 0, 3)).toBeNull()
    expect(rovingIndex('ArrowRight', 0, 0)).toBeNull()
  })
})
