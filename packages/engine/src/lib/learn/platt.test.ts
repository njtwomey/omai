import { describe, expect, it } from 'vitest'
import { linearModel } from '../linear/index.ts'
import { plattScaling } from './calibration.ts'

const scores = [-2.1, -1.4, -0.9, -0.3, 0.1, 0.4, 0.9, 1.3, 1.8, 2.2]
const labels = [0, 0, 1, 0, 0, 1, 1, 0, 1, 1]
const weights = [0.02, 0.01, 0.03, 0.02, 0.01, 0.02, 0.01, 0.03, 0.02, 0.01]

describe('plattScaling targets', () => {
  it('fits the plain maximum likelihood of the labels, as an unpenalised logistic regression does', () => {
    const map = plattScaling(scores, labels, { weights, targets: 'labels' })
    const glm = linearModel({ family: 'binomial', solver: 'irls', tol: 1e-14, maxIterations: 200 }).fit({
      x: scores.map((s) => [s]),
      y: labels,
      weights,
    })
    expect(map.params.a).toBeCloseTo(-(glm.params.coef[0] as number), 10)
    expect(map.params.b).toBeCloseTo(-glm.params.intercept, 10)
  })

  it('does not depend on the scale of the weights, where the smoothed targets do', () => {
    const scaled = weights.map((w) => 1000 * w)
    const plain = plattScaling(scores, labels, { weights, targets: 'labels' })
    expect(plattScaling(scores, labels, { weights: scaled, targets: 'labels' }).params.a).toBeCloseTo(
      plain.params.a,
      10,
    )
    const smoothed = plattScaling(scores, labels, { weights })
    expect(Math.abs(plattScaling(scores, labels, { weights: scaled }).params.a - smoothed.params.a)).toBeGreaterThan(
      0.1,
    )
  })

  it("keeps Platt's smoothed targets by default", () => {
    expect(plattScaling(scores, labels, { targets: 'platt' }).params).toEqual(plattScaling(scores, labels).params)
  })
})
