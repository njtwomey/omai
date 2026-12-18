import { describe, expect, it } from 'vitest'
import { toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { perplexityCalibrationAlgorithm } from './perplexity.ts'
import { conditionalProbabilities } from './tsne.ts'

/** Squared distances of 30 points on a curved line, one row per point. */
const rows = Array.from({ length: 30 }, (_, i) =>
  Array.from({ length: 30 }, (_, j) => (i - j) ** 2 / 9 + (Math.sin(i) - Math.sin(j)) ** 2),
)

describe('perplexityCalibrationAlgorithm', () => {
  it('ends where conditionalProbabilities does, row by row', () => {
    const reference = conditionalProbabilities(rows, 8)
    for (const i of [0, 7, 29]) {
      const run = runAlgorithm(perplexityCalibrationAlgorithm(rows[i] as number[], 8, { self: i }), { maxSteps: 100 })
      expect(run.status).toBe('converged')
      expect(run.state.beta).toBeCloseTo(reference.beta[i] as number, 12)
      const p = toFlat(run.state.p)
      for (const [j, v] of (reference.p[i] ?? []).entries()) expect(p[j]).toBeCloseTo(v, 12)
      expect(run.state.entropy).toBeCloseTo(3, 4)
      expect(p[i]).toBe(0)
    }
  })

  it('refuses a perplexity that no row can have', () => {
    expect(() => perplexityCalibrationAlgorithm([1, 2, 3], 3)).toThrow(/perplexity/)
    expect(() => perplexityCalibrationAlgorithm([1, 2, 3], 0.5)).toThrow(/perplexity/)
  })
})
