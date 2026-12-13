import { describe, expect, it } from 'vitest'
import { epochsPerSource, temperatureWeights, unimaxWeights } from '../data/samplers.ts'
import { maximalMarginalRelevance } from './mmr.ts'

const similarity = [
  [1, 0.9, 0.1],
  [0.9, 1, 0.2],
  [0.1, 0.2, 1],
]

describe('maximalMarginalRelevance', () => {
  it('trades relevance against similarity to what is chosen', () => {
    const { order, gains } = maximalMarginalRelevance([0.9, 0.8, 0.3], similarity)
    expect(order).toEqual([0, 2, 1])
    expect(gains).toEqual([0.45, expect.closeTo(0.1, 12), expect.closeTo(-0.05, 12)])
  })

  it('sorts by relevance at lambda 1, and respects k and candidates', () => {
    expect(maximalMarginalRelevance([0.3, 0.8, 0.9], similarity, { lambda: 1 }).order).toEqual([2, 1, 0])
    expect(maximalMarginalRelevance([0.9, 0.8, 0.3], similarity, { k: 2, candidates: [1, 2] }).order).toEqual([1, 2])
  })
})

describe('mixture sampling weights', () => {
  it('flattens with temperature and tends to equal shares', () => {
    expect(Array.from(temperatureWeights([100, 10, 1], 1).data)[0]).toBeCloseTo(100 / 111, 12)
    for (const w of temperatureWeights([100, 10, 1], 1e9).data) expect(w).toBeCloseTo(1 / 3, 8)
  })

  it('never repeats a source more than the cap', () => {
    const w = unimaxWeights([100, 10, 1], 60, 2)
    expect(Array.from(w.data)).toEqual([38 / 60, 20 / 60, 2 / 60])
    expect(Array.from(epochsPerSource(w, [100, 10, 1], 60).data)).toEqual([0.38, 2, 2])
  })
})
