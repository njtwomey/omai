import { describe, expect, it } from 'vitest'
import { kNeighboursClassifier, kNeighboursRegressor } from './neighbours.ts'

// More neighbours than rows is an error at the end of a fit, as in scikit-learn (review P2-13); before, the fit used
// every row without a word.
const x = [[0], [1], [2], [3], [4]]

describe('nNeighbors above the rows', () => {
  it('throws at the end of the fit, naming the option and the rows', () => {
    expect(() => kNeighboursClassifier({ nNeighbors: 10 }).fit({ x, y: [0, 0, 1, 1, 1] })).toThrow(
      /nNeighbors = 10 is more than the 5 rows/,
    )
    expect(() => kNeighboursRegressor({ nNeighbors: 6 }).fit({ x, y: [0, 1, 2, 3, 4] })).toThrow(/nNeighbors = 6/)
  })

  it('accepts k equal to the rows', () => {
    expect(
      kNeighboursRegressor({ nNeighbors: 5 })
        .fit({ x, y: [0, 1, 2, 3, 4] })
        .predict([[2]]).shape,
    ).toEqual([1])
  })
})
