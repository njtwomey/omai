import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { distanceMatrix } from '../distances/index.ts'
import { fromStorage } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { agglomerativeAlgorithm, type Linkage, lanceWilliams, linkageMatrix, type Merge } from './hierarchical.ts'

const LINKAGES: readonly Linkage[] = ['single', 'complete', 'average', 'weighted', 'ward', 'centroid', 'median']

/**
 * The generic algorithm as plainly as it can be written: every merge scans the upper triangle of the matrix for the first
 * strictly lowest distance (the lowest row, then the lowest column) and writes the Lance-Williams update into a fresh copy
 * of the matrix. The algorithm of the library keeps its matrix and the row minima instead; the merges must be the same.
 */
function reference(data: ArrayLike<number>, n: number, linkage: Linkage): Merge[] {
  let dist = Float64Array.from(data)
  const ids = Array.from({ length: n }, (_, i) => i)
  const sizes = Array.from({ length: n }, () => 1)
  const merges: Merge[] = []
  while (merges.length < n - 1) {
    let bi = -1
    let bj = -1
    let best = Number.POSITIVE_INFINITY
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (ids[i] === -1 || ids[j] === -1) continue
        const v = dist[i * n + j] ?? 0
        if (v < best) {
          best = v
          bi = i
          bj = j
        }
      }
    }
    if (bi < 0) break
    const next = Float64Array.from(dist)
    for (let k = 0; k < n; k++) {
      if (k === bi || k === bj || ids[k] === -1) continue
      const v = lanceWilliams(
        linkage,
        dist[k * n + bi] ?? 0,
        dist[k * n + bj] ?? 0,
        best,
        sizes[bi] ?? 1,
        sizes[bj] ?? 1,
        sizes[k] ?? 1,
      )
      next[k * n + bi] = v
      next[bi * n + k] = v
    }
    const a = ids[bi] ?? 0
    const b = ids[bj] ?? 0
    merges.push([Math.min(a, b), Math.max(a, b), best, (sizes[bi] ?? 1) + (sizes[bj] ?? 1)])
    ids[bi] = n + merges.length - 1
    ids[bj] = -1
    sizes[bi] = (sizes[bi] ?? 1) + (sizes[bj] ?? 1)
    dist = next
  }
  return merges
}

// Small integer coordinates, so that many distances are equal and the choice among equal pairs matters.
const points = fc
  .tuple(fc.integer({ min: 2, max: 16 }), fc.integer({ min: 1, max: 3 }), fc.integer({ min: 1, max: 5 }))
  .chain(([n, d, range]) =>
    fc.array(fc.array(fc.integer({ min: 0, max: range }), { minLength: d, maxLength: d }), {
      minLength: n,
      maxLength: n,
    }),
  )

describe('agglomerative clustering against the plain scan', () => {
  it('the merges of every linkage on points with equal distances are those of the scan of the whole matrix', () => {
    fc.assert(
      fc.property(points, fc.constantFrom(...LINKAGES), (x, linkage) => {
        const { n, data } = distanceMatrix(x, 'euclidean')
        expect(linkageMatrix(x, linkage)).toEqual(reference(data, n, linkage))
      }),
      { numRuns: 120 },
    )
  })

  it('the merges on a precomputed matrix that is not symmetric and has equal, zero and non-finite entries are those of the scan', () => {
    const matrix = fc.integer({ min: 2, max: 9 }).chain((n) =>
      fc.tuple(
        fc.constant(n),
        fc.array(
          fc.oneof(
            { weight: 8, arbitrary: fc.integer({ min: 0, max: 4 }) },
            { weight: 1, arbitrary: fc.constant(Number.NaN) },
            { weight: 1, arbitrary: fc.constant(Number.POSITIVE_INFINITY) },
          ),
          {
            minLength: n * n,
            maxLength: n * n,
          },
        ),
      ),
    )
    fc.assert(
      fc.property(matrix, fc.constantFrom(...LINKAGES), ([n, entries], linkage) => {
        const data = Float64Array.from(entries)
        const t = fromStorage(data, [n, n], 'float64')
        const state = runAlgorithm(agglomerativeAlgorithm(t, { linkage, metric: 'precomputed' }), { maxSteps: n }).state
        // Once no pair has a finite distance the library goes on with merges the scan does not make: the ones before it are compared.
        const expected = reference(data, n, linkage)
        expect(state.merges.slice(0, expected.length)).toEqual(expected)
      }),
      { numRuns: 120 },
    )
  })
})
