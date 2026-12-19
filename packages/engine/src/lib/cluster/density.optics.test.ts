// OPTICS and the mean-shift bandwidth on data with many equal distances (a grid, repeated points) and a scatter: the places where a
// selection of the k-th smallest distance of a row can break ties in a way that matters. The ordering is checked against the
// definition of the core distance and of the reachability, the bandwidth against the mean of the sorted distances, and the
// estimator's session against itself read at different times.
import { describe, expect, it } from 'vitest'
import { distanceMatrix } from '../distances/index.ts'
import type { Fitted } from '../estimator/estimator.ts'
import { key, normal } from '../random/index.ts'
import { fromStorage, toFlat } from '../tensor/index.ts'
import { stateToJson } from '../trace/index.ts'
import { estimateBandwidth, optics, opticsOrdering } from './density.ts'

/** A grid of integer points with repeated rows (many equal distances) and a scatter of normal points. */
function points(seed: number): number[][] {
  const grid = Array.from({ length: 36 }, (_, i) => [i % 6, Math.floor(i / 6)])
  const repeats = [grid[0], grid[0], grid[7], grid[7], grid[7], grid[20]] as number[][]
  const g = toFlat(normal(key(seed), [14, 2]))
  const scatter = Array.from({ length: 14 }, (_, i) => [2.5 + 2 * (g[2 * i] ?? 0), 2.5 + 2 * (g[2 * i + 1] ?? 0)])
  return [...grid, ...repeats, ...scatter]
}

const X = points(7)
const n = X.length
const { data: D } = distanceMatrix(X)

/** The sorted distances from row i to every row, itself included. */
const sortedRow = (i: number): number[] => Array.from(D.slice(i * n, (i + 1) * n)).sort((a, b) => a - b)

describe('OPTICS', () => {
  it.each([1, 4, 5, n])(
    'the core distance is the distance to the %i-th nearest row, the row itself counted',
    (minSamples) => {
      const o = opticsOrdering(X, { minSamples })
      for (let i = 0; i < n; i++) expect(o.coreDistances[i]).toBe(sortedRow(i)[minSamples - 1])
    },
  )

  it('the ordering visits every row once, and a reached row has the reachability of its predecessor', () => {
    const o = opticsOrdering(X, { minSamples: 5 })
    expect([...o.ordering].sort((a, b) => a - b)).toEqual(Array.from({ length: n }, (_, i) => i))
    expect(o.reachability[o.ordering[0] as number]).toBe(Number.POSITIVE_INFINITY)
    for (const p of o.ordering) {
      const q = o.predecessor[p] as number
      if (q < 0) continue
      expect(o.reachability[p]).toBeCloseTo(Math.max(o.coreDistances[q] as number, D[q * n + p] as number), 12)
    }
  })

  it('a bounded radius leaves the rows with no neighbour inside it unreached and without a core distance', () => {
    const o = opticsOrdering(X, { minSamples: 3, maxEps: 1.5 })
    for (let i = 0; i < n; i++) {
      const inside = sortedRow(i).filter((d) => d <= 1.5).length
      expect(Number.isFinite(o.coreDistances[i] as number)).toBe(inside >= 3)
    }
  })

  it('takes a precomputed matrix as it takes the points', () => {
    const own = opticsOrdering(X, { minSamples: 6 })
    const given = opticsOrdering(fromStorage(D, [n, n], 'float64'), { minSamples: 6, metric: 'precomputed' })
    expect(given.coreDistances).toEqual(own.coreDistances)
  })

  it.each([
    ['plain', { minSamples: 4, eps: 1.2 }],
    ['bounded', { minSamples: 4, eps: 1.2, maxEps: 1.5 }],
    ['manhattan', { minSamples: 4, eps: 1.6, metric: 'manhattan' as const }],
  ])(
    'a session read at earlier steps gives the same fitted value after it has moved on (%s), and its head is the fit',
    (_, hyper) => {
      const est = optics.with(hyper)
      const s = est.session({ x: X }, { key: key(0), logs: 'all' })
      s.advance({ steps: 12 })
      const at = (t: number): unknown => stateToJson(s.fittedAt(t).params as never)
      const at5 = at(5)
      const at12 = at(12)
      s.advance({ steps: 60 })
      expect(at(5)).toEqual(at5)
      expect(at(12)).toEqual(at12)
      const fit: Fitted = est.fit({ x: X })
      expect(at(s.t)).toEqual(stateToJson(fit.params as never))
      expect(at(s.t)).toEqual(at(s.t))
    },
  )
})

describe('the mean-shift bandwidth', () => {
  it.each([0.05, 0.1, 0.3, 0.5, 0.9, 1])(
    'at quantile %s is the mean of the k-th smallest distances of the rows',
    (q) => {
      const k = Math.max(1, Math.floor(n * q))
      let total = 0
      for (let i = 0; i < n; i++) total += sortedRow(i)[k - 1] as number
      expect(estimateBandwidth(X, q)).toBeCloseTo(total / n, 12)
    },
  )
})
