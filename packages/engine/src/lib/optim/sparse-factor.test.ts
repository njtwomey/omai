import { describe, expect, it } from 'vitest'
import { runAlgorithm } from '../trace/index.ts'
import { lassoCoordinateDescentAlgorithm, lassoCoordinateDescentGramAlgorithm } from './sparse.ts'

// With the identity as dictionary every coordinate is separate: x_j = soft(y_j, lambda f_j) / (1 + l2 f_j).
const y = [3, 0.5, -2]
const factor = [1, 2, 0.25]
const lambda = 1
const l2 = 0.5
const soft = (v: number, t: number): number => Math.sign(v) * Math.max(Math.abs(v) - t, 0)
const expected = y.map((v, j) => soft(v, lambda * (factor[j] ?? 1)) / (1 + l2 * (factor[j] ?? 1)))
const identity = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
]

describe('coordinate descent with penalty factors', () => {
  it('soft-thresholds each coordinate at lambda f_j and shrinks by 1 + l2 f_j (residual form)', () => {
    const alg = lassoCoordinateDescentAlgorithm(identity, y, lambda, { l2, penaltyFactor: factor, tol: 1e-12 })
    const s = runAlgorithm(alg, { maxSteps: 50 })
    expect(s.status).toBe('converged')
    Array.from(s.state.x).forEach((v, j) => {
      expect(v).toBeCloseTo(expected[j] ?? Number.NaN, 12)
    })
  })
  it('does the same on the Gram form, with the same objective', () => {
    const alg = lassoCoordinateDescentGramAlgorithm(identity, y, 3 * 3 + 0.25 + 4, lambda, {
      l2,
      penaltyFactor: factor,
      tol: 1e-12,
    })
    const s = runAlgorithm(alg, { maxSteps: 50 })
    Array.from(s.state.x).forEach((v, j) => {
      expect(v).toBeCloseTo(expected[j] ?? Number.NaN, 12)
    })
    const direct = runAlgorithm(lassoCoordinateDescentAlgorithm(identity, y, lambda, { l2, penaltyFactor: factor }), {
      maxSteps: 50,
    })
    expect(s.state.objective).toBeCloseTo(direct.state.objective, 10)
  })
  it('refuses factors that are not positive and finite, or of the wrong length', () => {
    expect(() => lassoCoordinateDescentAlgorithm(identity, y, 1, { penaltyFactor: [1, 0, 1] })).toThrow(/positive/)
    expect(() => lassoCoordinateDescentAlgorithm(identity, y, 1, { penaltyFactor: [1, 1] })).toThrow(
      /2 penalty factors for 3/,
    )
  })
})
