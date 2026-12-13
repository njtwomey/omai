import { describe, expect, it } from 'vitest'
import { multiplicativeWeights, rockPaperScissors } from './index.ts'

describe('optimistic multiplicative weights', () => {
  const start = [
    [0.6, 0.2, 0.2],
    [0.2, 0.6, 0.2],
  ]
  const options = { iterations: 6000, learningRate: 0.1, initialStrategies: start }
  const distance = (strategies: readonly (readonly number[])[]) =>
    Math.max(...strategies.flat().map((p) => Math.abs(p - 1 / 3)))

  it('brings the last strategies to the equilibrium, where the plain rule moves them away', () => {
    const optimistic = multiplicativeWeights(rockPaperScissors(), { ...options, optimistic: true })
    const plain = multiplicativeWeights(rockPaperScissors(), options)
    expect(distance(optimistic.current)).toBeLessThan(1e-3)
    expect(distance(plain.current)).toBeGreaterThan(0.3)
  })
})
