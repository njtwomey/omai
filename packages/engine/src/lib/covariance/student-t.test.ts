import { describe, expect, it } from 'vitest'
import { key, normal as noise } from '../random/index.ts'
import { add, concat, type Tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { multivariateStudentTAlgorithm } from './student-t.ts'

describe('EM for the multivariate t', () => {
  const clean = noise(key(9), [200, 2])
  const outliers = add(noise(key(10), [10, 2]), 12)
  const x = concat([clean, outliers as Tensor], 0) as Tensor

  it('never loses likelihood and gives far points little weight', () => {
    const algorithm = multivariateStudentTAlgorithm(x)
    let state = algorithm.init(key(0))
    let last = state.logLikelihood
    for (let k = 0; k < 40; k++) {
      state = runAlgorithm(algorithm, { maxSteps: 1, start: { state, step: k } }).state
      expect(state.logLikelihood).toBeGreaterThanOrEqual(last - 1e-9)
      last = state.logLikelihood
    }
    expect(state.df).toBeLessThan(3)
    expect(Math.max(...state.weights.slice(200))).toBeLessThan(0.05)
    expect(Math.hypot(...state.location)).toBeLessThan(0.3)
    expect(state.scatter).toHaveLength(2)
  })
})
