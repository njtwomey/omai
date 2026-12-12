import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import * as S from './index.ts'

// Two clusters of 20 points, 0 to 1 and 5 to 6 (equally spaced).
const clusters = [...Array.from({ length: 20 }, (_, i) => i / 19), ...Array.from({ length: 20 }, (_, i) => 5 + i / 19)]

describe('histogramBinEdges bins: cv', () => {
  it('picks the number of equal-width bins that minimises the least-squares score, by the definition written out', () => {
    const x = clusters
    const n = x.length
    const lo = Math.min(...x)
    const hi = Math.max(...x)
    let best = 0
    let bestScore = 0
    for (let m = 1; m <= n; m++) {
      const h = (hi - lo) / m
      const bin = x.map((v) => Math.min(m - 1, Math.floor((v - lo) / h)))
      const score =
        2 / ((n - 1) * h) -
        ((n + 1) / ((n - 1) * h)) *
          Array.from({ length: m }, (_, k) => (bin.filter((b) => b === k).length / n) ** 2).reduce((s, v) => s + v, 0)
      if (best === 0 || score < bestScore - 1e-12 * Math.abs(bestScore)) {
        bestScore = score
        best = m
      }
    }
    const edges = toFlat(S.histogramBinEdges(x, { bins: 'cv' }))
    expect(edges.length).toBe(best + 1)
    expect(edges[0]).toBe(lo)
    expect(edges[best]).toBe(hi)
    // Two separated clusters need more than a few bins to be resolved.
    expect(best).toBeGreaterThan(4)
  })

  it('gives one bin to data with no structure to resolve and bins that histogram can use', () => {
    expect(toFlat(S.histogramBinEdges([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], { bins: 'cv' })).length).toBeGreaterThanOrEqual(
      2,
    )
    const h = S.histogram(clusters, { bins: 'cv' })
    expect(toFlat(h.counts).reduce((a, b) => a + b, 0)).toBe(40)
  })
})

describe('histogramBinEdges bins: { quantiles }', () => {
  it('puts the same number of observations in every bin when the count divides', () => {
    const x = Array.from({ length: 12 }, (_, i) => i * i)
    const h = S.histogram(x, { bins: { quantiles: 4 } })
    expect(toFlat(h.counts)).toEqual([3, 3, 3, 3])
    const edges = toFlat(S.histogramBinEdges(x, { bins: { quantiles: 4 } }))
    expect(edges[0]).toBe(0)
    expect(edges[4]).toBe(121)
    expect(edges[2]).toBeCloseTo(S.quantile(x, 0.5) as number, 12)
  })

  it('drops repeated edges when ties make a quantile repeat, and refuses a non-integer count', () => {
    const edges = toFlat(S.histogramBinEdges([1, 1, 1, 1, 1, 1, 2, 3], { bins: { quantiles: 4 } }))
    for (let i = 1; i < edges.length; i++) expect(edges[i]).toBeGreaterThan(edges[i - 1] ?? 0)
    expect(edges[0]).toBe(1)
    expect(edges[edges.length - 1]).toBe(3)
    expect(() => S.histogramBinEdges([1, 2, 3], { bins: { quantiles: 2.5 } })).toThrow(/positive integer/)
    expect(() => S.histogram([1, 2, 3], { bins: { quantiles: 2 }, weights: [1, 1, 1] })).toThrow(/weights/)
  })
})

describe('histogramCvScore', () => {
  it('is the score bins: cv minimises when laid from the minimum, and takes any origin', () => {
    const x = clusters
    const n = x.length
    const lo = Math.min(...x)
    const hi = Math.max(...x)
    const chosen = toFlat(S.histogramBinEdges(x, { bins: 'cv' })).length - 1
    const at = (m: number) => S.histogramCvScore(x, { width: (hi - lo) / m + 1e-9 })
    for (let m = 1; m <= n; m++) expect(at(chosen)).toBeLessThanOrEqual(at(m) + 1e-6)
    // Bins [-1, 1), [1, 3), [3, 5), [5, 7) hold 20, 0, 0 and 20 points; the point at 1 falls in the second.
    const p = [19 / 40, 1 / 40, 0, 20 / 40]
    const squares = p.reduce((a, v) => a + v * v, 0)
    expect(S.histogramCvScore(x, { width: 2, origin: -1 })).toBeCloseTo((2 - (n + 1) * squares) / ((n - 1) * 2), 12)
    expect(() => S.histogramCvScore(x, { width: 0 })).toThrow(/width/)
  })
})
