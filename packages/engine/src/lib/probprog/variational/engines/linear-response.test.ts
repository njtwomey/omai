// The linear-response covariance against references that do not use it: the exact covariance of Gaussian targets (the mean-field fit has
// variances 1 / P_ii, linear response gives the covariance itself), the grid-quadrature standard deviations of a logistic regression, and
// the refusal at a point that is not a maximum of the objective.
import { describe, expect, it } from 'vitest'
import { multivariateNormal, normal } from '../../../dists/index.ts'
import { adam } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import { mul, square, sub, tensor, toArray, toFlat } from '../../../tensor/index.ts'
import { potentialEnergy } from '../../density.ts'
import { logisticRegression } from '../../models/glm.ts'
import { gridTruth } from '../../models/truth.ts'
import { factor, type Model, sample } from '../../primitives.ts'
import { autoNormal } from '../guides/guides.ts'
import { dadvi, dadviFit, dadviProblem } from './dadvi.ts'
import { gaussianFitOf, linearResponseCovariance } from './linear-response.ts'
import { svi } from './svi.ts'

const gaussian =
  (covariance: number[][]): Model =>
  () => {
    sample('x', multivariateNormal(tensor(covariance.map(() => 0)), { covariance: tensor(covariance) }))
  }
const RHO = 0.95
const strong = gaussian([
  [1, RHO],
  [RHO, 1],
])
const three = [
  [1, 0.9, 0.3],
  [0.9, 1, 0.5],
  [0.3, 0.5, 2],
]

describe('on a correlated Gaussian target', () => {
  it('has a mean-field fit with sd sqrt(1 - rho^2) and a linear-response covariance equal to the exact one to 1e-6', () => {
    for (const family of ['meanField', 'fullRank'] as const) {
      const fit = dadvi(strong, { key: key(0), draws: 40, matchMoments: true, family, gradTol: 1e-11 })
      const lr = linearResponseCovariance(strong, fit)
      if (family === 'meanField') for (const v of toFlat(lr.guideSd)) expect(v).toBeCloseTo(Math.sqrt(1 - RHO * RHO), 8)
      const c = toFlat(lr.covariance)
      for (const [got, want] of [
        [c[0], 1],
        [c[1], RHO],
        [c[2], RHO],
        [c[3], 1],
      ] as const)
        expect(Math.abs((got ?? Number.NaN) - want), family).toBeLessThan(1e-6)
      expect(lr.gradNorm).toBeLessThan(1e-7)
    }
    // The diagnostic says what the correction did: a mean-field sd of 0.312 is multiplied by 1 / sqrt(1 - rho^2) = 3.2.
    const fit = dadvi(strong, { key: key(0), draws: 40, matchMoments: true, gradTol: 1e-11 })
    const lr = linearResponseCovariance(strong, fit)
    expect(toFlat(lr.sdRatio)[0]).toBeCloseTo(1 / Math.sqrt(1 - RHO * RHO), 6)
    expect(lr.maxChange).toBeCloseTo(1 / Math.sqrt(1 - RHO * RHO) - 1, 6)
    expect(lr.interpretation).toMatch(/times the fitted Gaussian's/)
  })

  it('is exact in three dimensions with unequal variances, to 1e-6', () => {
    const model = gaussian(three)
    const fit = dadvi(model, { key: key(1), draws: 40, matchMoments: true, gradTol: 1e-11 })
    const c = toArray(linearResponseCovariance(model, fit).covariance) as number[][]
    for (const [i, row] of three.entries())
      for (const [j, want] of row.entries())
        expect(Math.abs((c[i]?.[j] ?? Number.NaN) - want), `${i}${j}`).toBeLessThan(1e-6)
  })

  it('is within 3% on plain random draws (S = 200), and closer than the mean-field fit', () => {
    const model = gaussian(three)
    const fit = dadvi(model, { key: key(2), draws: 200, gradTol: 1e-10 })
    const lr = linearResponseCovariance(model, fit)
    const exact = [1, 1, Math.SQRT2]
    toFlat(lr.sd).forEach((v, i) => {
      expect(Math.abs(v / (exact[i] as number) - 1), `sd ${i}`).toBeLessThan(0.03)
      expect(Math.abs(v - (exact[i] as number))).toBeLessThan(
        Math.abs((toFlat(lr.guideSd)[i] as number) - (exact[i] as number)),
      )
    })
  })

  it('corrects a stochastic mean-field fit exactly, from where the fit is (a Gaussian target has the same block structure at any point)', () => {
    const r = svi(strong, undefined, {
      key: key(0),
      numSteps: 1500,
      guide: autoNormal(strong),
      optimiser: adam({ learningRate: 0.02 }),
      average: 300,
    })
    const fit = gaussianFitOf(strong, r.params, { key: key(3), draws: 50, matchMoments: true })
    const lr = linearResponseCovariance(strong, fit)
    // The fit is a mean-field one, with an sd near sqrt(1 - rho^2); the correction is the exact covariance.
    expect(Math.abs((toFlat(lr.guideSd)[0] as number) - Math.sqrt(1 - RHO * RHO))).toBeLessThan(0.05)
    const c = toFlat(lr.covariance)
    expect(Math.abs((c[1] as number) - RHO)).toBeLessThan(1e-6)
    expect(Math.abs((c[0] as number) - 1)).toBeLessThan(1e-6)
  })
})

describe('on a logistic regression', () => {
  // The standard deviations of the weights of `logisticRegression` at `generate(key(0), 50)` from a grid quadrature of the posterior with 31
  // points per axis and one refinement (`gridTruth`, 23 s; the test below recomputes it): independent of any variational code.
  const truthSd = [0.3454, 0.3723, 0.3157]
  const data = logisticRegression.generate(key(0), 50)
  const program = logisticRegression.program(data)

  it('has linear-response standard deviations within 2% of the quadrature, closer than the mean-field fit', () => {
    const fit = dadvi(program, { key: key(1), draws: 200, gradTol: 1e-9 })
    const lr = linearResponseCovariance(program, fit)
    toFlat(lr.sd).forEach((v, i) => {
      const want = truthSd[i] as number
      expect(Math.abs(v / want - 1), `w[${i}]`).toBeLessThan(0.02)
      expect(Math.abs(v - want), `w[${i}] against the fit`).toBeLessThan(
        Math.abs((toFlat(lr.guideSd)[i] as number) - want),
      )
    })
  })

  it('recomputes the grid truth the stored standard deviations come from (slow: 31 points per axis, one refinement)', {
    timeout: 240_000,
  }, () => {
    const truth = gridTruth(program, { points: 31, maxRefinements: 1 })
    ;['w[0]', 'w[1]', 'w[2]'].forEach((name, i) => {
      expect(truth.marginals[name]?.sd).toBeCloseTo(truthSd[i] as number, 3)
    })
  })
})

// The double well: log p(x) = -x^2 / 50 - 4 (x^2 - 1)^2, whose second derivative at 0 is +16, so a narrow Gaussian centred there has a
// Hessian of the objective that is not negative definite and the correction has nothing to invert.
describe('at a point that is not a maximum', () => {
  it('refuses, naming the problem, at the top of a double well', () => {
    const wells: Model = () => {
      const x = sample('x', normal(0, 5))
      factor('wells', mul(square(sub(square(x), 1)), -4))
    }
    const p = dadviProblem(potentialEnergy(wells, undefined), { key: key(0), draws: 10 })
    const fit = dadviFit(
      p,
      p.pack(tensor([0]), tensor([1e-3])),
      { gradNorm: 0, iterations: 0, converged: false },
      { draws: 0, key: key(1) },
    )
    expect(() => linearResponseCovariance(wells, fit)).toThrow(/not positive definite/)
  })
})
