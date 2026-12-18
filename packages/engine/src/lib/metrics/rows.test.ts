import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import {
  accuracyScore,
  brierScoreLoss,
  logLoss,
  meanSquaredError,
  ndcgScore,
  r2Score,
  rootMeanSquaredError,
  rowTerms,
} from './index.ts'

describe('the terms of the rows of a metric', () => {
  it('gives each squared error, over outputs, and ranks the worst row', () => {
    expect(toFlat(rowTerms(meanSquaredError, [1, 2, 3], [1, 4, 2]))).toEqual([0, 4, 1])
    const two = rowTerms(
      meanSquaredError,
      [
        [0, 0],
        [1, 1],
      ],
      [
        [1, 3],
        [1, 1],
      ],
    )
    expect(toFlat(two)).toEqual([5, 0])
  })

  it('gives each log loss and Brier score, though one row shows one class only', () => {
    const y = ['b', 'a', 'b']
    const p = [
      [0.2, 0.8],
      [0.6, 0.4],
      [0.9, 0.1],
    ]
    const losses = toFlat(rowTerms(logLoss, y, p))
    for (const [i, v] of [0.8, 0.6, 0.1].entries()) expect(losses[i]).toBeCloseTo(-Math.log(v), 12)
    // A label 0 alone must still be scored against the probability of 1.
    const brier = toFlat(rowTerms(brierScoreLoss, [0, 1, 0], [0.3, 0.3, 1]))
    for (const [i, v] of [0.09, 0.49, 1].entries()) expect(brier[i]).toBeCloseTo(v, 12)
  })

  it('says which labels were right, and weighs the rows where the metric does', () => {
    expect(toFlat(rowTerms(accuracyScore, [0, 1, 2], [0, 2, 2]))).toEqual([1, 0, 1])
    expect(toFlat(rowTerms(meanSquaredError, [0, 0], [1, 2], { sampleWeight: [3, 1] }))).toEqual([1, 4])
  })

  it('gives each query its NDCG', () => {
    const terms = toFlat(
      rowTerms(
        ndcgScore,
        [
          [1, 0],
          [1, 0],
        ],
        [
          [2, 1],
          [1, 2],
        ],
      ),
    )
    expect(terms[0]).toBeCloseTo(1, 12)
    expect(terms[1]).toBeCloseTo(1 / Math.log2(3), 12)
  })

  it('refuses a metric that is not an average of its rows', () => {
    expect(() => rowTerms(rootMeanSquaredError, [0, 0], [1, 3])).toThrow(/not the average/)
    expect(() => rowTerms(r2Score, [1, 2, 3], [1, 2, 4])).toThrow()
    expect(() => rowTerms(meanSquaredError, [1, 2], [1])).toThrow(/one prediction per row/)
  })
})
