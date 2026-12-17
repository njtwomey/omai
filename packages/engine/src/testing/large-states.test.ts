// A list that grows with the data is never spread into a call: past about 125,000 values the call overflows the stack.
// Each end test is given a state of that size.

import { describe, expect, it } from 'vitest'
import { cofAlgorithm, knnAlgorithm, lofAlgorithm } from '../lib/anomaly/index.ts'
import { cfrAlgorithm, kuhnPoker, mccfrAlgorithm, sampledShapleyAlgorithm } from '../lib/games/index.ts'
import { umapAlgorithm } from '../lib/manifold/index.ts'
import { zeros } from '../lib/tensor/index.ts'
import { divergedIfNotFinite } from '../lib/trace/index.ts'
import { patchExtractor } from '../lib/vision/index.ts'

const MANY = 200_000
const points = [[0], [1], [2], [3]]

/** The verdict of an algorithm's end test on a state holding only what the test reads. */
function verdict<S>(algorithm: { readonly done?: (s: S, t: number) => unknown }, state: unknown): unknown {
  return algorithm.done?.(state as S, 1)
}

describe('an end test on a large state', () => {
  const rows = Array.from({ length: MANY }, () => new Float64Array(2))
  const ones = Array.from({ length: MANY }, () => 1)

  it('takes a list of rows whole, and finds the one that is not finite', () => {
    expect(divergedIfNotFinite(rows)).toBeUndefined()
    expect(divergedIfNotFinite([...rows, Float64Array.of(0, Number.NaN)])).toBe('diverged')
    expect(divergedIfNotFinite([[1, 2], [3]], 4, [5])).toBeUndefined()
  })

  it.each([
    ['cfr', () => verdict(cfrAlgorithm(kuhnPoker()), { regrets: rows })],
    ['mccfr', () => verdict(mccfrAlgorithm(kuhnPoker()), { regrets: rows })],
    [
      'sampled Shapley',
      () => {
        const sampled = sampledShapleyAlgorithm(3, (s) => s.length, { samples: 4 })
        return verdict(sampled, { t: 1, draws: ones.map((v) => [v]) })
      },
    ],
    ['lof', () => verdict(lofAlgorithm(points, { nNeighbors: 2 }), { stage: 3, lof: ones })],
    ['cof', () => verdict(cofAlgorithm(points, { nNeighbors: 2 }), { stage: 3, acDist: ones })],
    ['knn', () => verdict(knnAlgorithm(points, { nNeighbors: 2 }), { stage: 2, scores: ones })],
    [
      'umap',
      () => {
        const layout = umapAlgorithm(
          [
            [0, 1],
            [1, 0],
          ],
          [
            [0, 0],
            [1, 1],
          ],
          { nEpochs: 5, a: 1.9, b: 0.8 },
        )
        return verdict(layout, { y: ones.map(() => [0, 0]) })
      },
    ],
  ] as const)('%s gives a verdict', (_name, run) => {
    expect(run).not.toThrow()
  })
})

describe('the patches of a large image', () => {
  it('are all cut', () => {
    const images = zeros([1, 400, 400])
    const patches = patchExtractor({ patchSize: [2, 2] })
      .fit({ x: images })
      .transform(images)
    expect(patches.shape).toEqual([399 * 399, 2, 2])
  })
})
