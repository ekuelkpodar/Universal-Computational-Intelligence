/**
 * The option a key moves to in a row of options (WAI-ARIA tabs and radio-group patterns): ←/↑ previous, →/↓ next,
 * wrapping at the ends; Home first; End last. Returns null for any other key or an empty row.
 * `i` is the current option's index (-1 if none is selected: → then goes to the first, ← to the last).
 */
export function rovingIndex(key: string, i: number, n: number): number | null {
  if (n <= 0) return null
  if (i < 0) i = ['ArrowLeft', 'ArrowUp'].includes(key) ? n : -1 // nothing selected: ← lands on the last option
  const next = ({ ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: n - 1 } as Record<string, number>)[key]
  if (next === undefined) return null
  return ((next % n) + n) % n
}
