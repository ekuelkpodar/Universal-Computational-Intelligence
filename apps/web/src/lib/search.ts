/** Ranking for the command palette. Kept free of React so it can be unit-tested. */
export interface Scored {
  section: 'Recent' | 'Actions' | 'Pages' | 'Engines' | 'Algorithms'
  label: string
  /** lower-cased text the query is matched against */
  hay: string
}

/**
 * Every query word must appear; earlier and label matches rank higher. On otherwise equal evidence with no label
 * match, an algorithm outranks its engine: "pagerank" should open the algorithm that computes it, not the engine
 * whose capability list merely mentions it.
 */
export function score(e: Scored, words: string[]): number {
  if (words.length === 0) return 1
  const label = e.label.toLowerCase()
  let s = 0
  let labelHit = false
  for (const w of words) {
    const i = e.hay.indexOf(w)
    if (i < 0) return 0
    if (label.includes(w)) labelHit = true
    s += label.startsWith(w) ? 30 : label.includes(w) ? 15 : 5
    s -= Math.min(i, 40) / 10
  }
  return s + (!labelHit && e.section === 'Algorithms' ? 5 : 0)
}
