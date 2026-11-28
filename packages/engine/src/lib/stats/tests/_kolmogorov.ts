// The null distributions of Kolmogorov-Smirnov statistics, following scipy.stats: the exact two-sided one-sample
// distribution (numerics/special's kolmogn) as a number, and the exact two-sample distribution by counting lattice
// paths through the band the statistic allows.

import { gcdOf } from '../../base/index.ts'
import { kolmogn as kolmognValue } from '../../numerics/special/index.ts'
import { item } from '../../tensor/index.ts'

const clip = (p: number): number => Math.min(1, Math.max(0, p))

/** The two-sided one-sample Kolmogorov distribution: P(D_n >= x) (`sf`) or P(D_n <= x). */
export function kolmogn(n: number, x: number, sf: boolean): number {
  return item(kolmognValue(n, x, sf))
}

/**
 * The exact null tail of the two-sample Kolmogorov-Smirnov statistic for sizes n1, n2: P(D >= d) (two-sided) or P(D+ >=
 * d) (one-sided), by the probability mass of a random lattice path from (0, 0) to (n1, n2) that leaves the band the
 * statistic allows. Returns the rounded statistic h / lcm as scipy does.
 */
export function ks2Exact(n1: number, n2: number, d: number, twoSided: boolean): { d: number; p: number } {
  const g = gcdOf(n1, n2)
  const lcm = (n1 / g) * n2
  const h = Math.round(d * lcm)
  const dr = h / lcm
  if (h === 0) return { d: dr, p: 1 }
  const a = n2 / g
  const b = n1 / g
  // Probability of reaching (x, y) while staying inside: |x a - y b| < h (two-sided) or x a - y b < h (one-sided).
  const inside = (x: number, y: number): boolean => {
    const s = x * a - y * b
    return twoSided ? Math.abs(s) < h : s < h
  }
  // Mass that first leaves the band is accumulated directly, so small tail probabilities keep their accuracy.
  let out = 0
  let prev = new Float64Array(n2 + 1)
  prev[0] = 1
  for (let y = 1; y <= n2; y++) {
    const incoming = (prev[y - 1] ?? 0) * ((n2 - y + 1) / (n1 + n2 - y + 1))
    if (inside(0, y)) prev[y] = incoming
    else out += incoming
  }
  for (let x = 1; x <= n1; x++) {
    const cur = new Float64Array(n2 + 1)
    for (let y = 0; y <= n2; y++) {
      const rest = n1 + n2 - x - y + 1
      let incoming = (prev[y] ?? 0) * ((n1 - x + 1) / rest)
      if (y > 0) incoming += (cur[y - 1] ?? 0) * ((n2 - y + 1) / rest)
      if (inside(x, y)) cur[y] = incoming
      else out += incoming
    }
    prev = cur
  }
  return { d: dr, p: clip(out) }
}
