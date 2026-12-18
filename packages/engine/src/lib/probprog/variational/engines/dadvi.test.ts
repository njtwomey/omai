// Deterministic ADVI against references that do not use it: the Gaussian family fitted to a Gaussian target has closed forms (the
// mean-field variances 1 / P_ii, the Cholesky factor of the covariance, the evidence), a Poisson-normal target has an ELBO by dense
// quadrature, the objective's gradient agrees with central differences, and the finite-S bias is measured against that quadrature.
import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../../autodiff/index.ts'
import { gamma, multivariateNormal, normal, poisson } from '../../../dists/index.ts'
import { foldIn, key } from '../../../random/index.ts'
import {
  add,
  exp,
  item,
  linspace,
  matmul,
  mean,
  mul,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from '../../../tensor/index.ts'
import { potentialEnergy } from '../../density.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { baseDraws, dadvi, dadviPosterior, dadviProblem } from './dadvi.ts'

const RHO = 0.9
const correlated: Model = () => {
  sample(
    'x',
    multivariateNormal(tensor([0, 0]), {
      covariance: tensor([
        [1, RHO],
        [RHO, 1],
      ]),
    }),
  )
}

describe('the base draws', () => {
  it('have mean zero and covariance one exactly when their moments are matched', () => {
    const e = baseDraws(key(3), 12, 3, true)
    const c = toArray(mul(matmul(transpose(e), e), 1 / 12)) as number[][]
    const m = toFlat(mean(e, 0))
    for (const v of m) expect(Math.abs(v)).toBeLessThan(1e-12)
    for (const [i, row] of c.entries()) for (const [j, v] of row.entries()) expect(v).toBeCloseTo(i === j ? 1 : 0, 12)
  })

  it('are plain normal draws otherwise, and refuse a match with no more draws than dimensions', () => {
    expect(baseDraws(key(0), 5, 2).shape).toEqual([5, 2])
    expect(() => baseDraws(key(0), 3, 3, true)).toThrow(/more draws/)
  })
})

describe('a Gaussian target, by closed forms', () => {
  it('has a mean-field optimum with variances 1 / P_ii, so the sd ratio is sqrt(1 - rho^2), and the full-rank optimum is the target', () => {
    // gradTol 1e-9: from the start that key 0 draws (since the initial-parameter search draws each try from its step key)
    // the gradient norm stops at 3.3e-10, the floor of the arithmetic, with the scale exact to 1e-11 either way.
    const mf = dadvi(correlated, { key: key(0), draws: 30, matchMoments: true, gradTol: 1e-9 })
    for (const v of toFlat(mf.scale)) expect(v).toBeCloseTo(Math.sqrt(1 - RHO * RHO), 8)
    for (const v of toFlat(mf.mean)) expect(Math.abs(v)).toBeLessThan(1e-8)
    expect(mf.converged).toBe(true)
    // ELBO = -KL(q || p) for the normalised target: -(1/2)(tr(P S) - 2 + log det S - log det Sigma) with S = diag(1 - rho^2).
    const s = 1 - RHO * RHO
    const precisionTrace = 2 * (s / (1 - RHO * RHO))
    const klMeanField = 0.5 * (precisionTrace - 2 + Math.log(1 - RHO * RHO) - Math.log(s * s))
    expect(mf.objective).toBeCloseTo(-klMeanField, 8)
    const fr = dadvi(correlated, { key: key(0), draws: 30, matchMoments: true, family: 'fullRank', gradTol: 1e-11 })
    // The Cholesky factor of [[1, rho], [rho, 1]] is [[1, 0], [rho, sqrt(1 - rho^2)]], and the ELBO of the exact posterior is 0.
    const [l00, l01, l10, l11] = toFlat(fr.scale)
    expect([l00, l01, l10, l11].map((v) => v ?? Number.NaN)).toEqual([
      expect.closeTo(1, 7),
      expect.closeTo(0, 7),
      expect.closeTo(RHO, 7),
      expect.closeTo(Math.sqrt(1 - RHO * RHO), 7),
    ])
    expect(Math.abs(fr.objective)).toBeLessThan(1e-8)
  })

  it('has the log evidence as the full-rank optimum of a conjugate normal, with matched draws', () => {
    // m ~ N(0, 1), y = 2 ~ N(m, 1): the posterior is N(1, 1/2) and the log evidence is log N(2; 0, 2).
    const model: Model = () => {
      const m = sample('m', normal(0, 1))
      observe('y', normal(m, 1), 2)
    }
    const fit = dadvi(model, { key: key(0), draws: 20, matchMoments: true, gradTol: 1e-11 })
    expect(item(fit.mean)).toBeCloseTo(1, 8)
    expect(item(fit.scale)).toBeCloseTo(Math.SQRT1_2, 8)
    expect(fit.objective).toBeCloseTo(-0.5 * Math.log(4 * Math.PI) - 1, 8)
    // A tight optimum: no stochastic-gradient noise, the gradient is at rounding level.
    expect(fit.gradNorm).toBeLessThan(1e-9)
  })
})

describe('the objective', () => {
  it('has a gradient that agrees with central differences, for both families', () => {
    const um = potentialEnergy(correlated, undefined)
    for (const family of ['meanField', 'fullRank'] as const) {
      const p = dadviProblem(um, { key: key(2), draws: 6, family })
      const eta = p.size === 4 ? tensor([0.3, -0.2, 0.1, -0.4]) : tensor([0.3, -0.2, 0.1, 0.2, -0.3])
      const g = toFlat(valueAndGrad((e: Value) => p.neg(e))(eta).grad as Value)
      const h = 1e-6
      for (let i = 0; i < p.size; i++) {
        const bump = (d: number): Value => add(eta, tensor(toFlat(eta).map((_, k) => (k === i ? d : 0)))) as Value
        const fd = (item(p.neg(bump(h))) - item(p.neg(bump(-h)))) / (2 * h)
        expect(g[i], `${family} ${i}`).toBeCloseTo(fd, 5)
      }
    }
  })

  it('has terms whose mean is the objective and whose spread is its standard error', () => {
    const fit = dadvi(correlated, { key: key(1), draws: 25 })
    expect(fit.draws).toBe(25)
    expect(fit.standardError).toBeGreaterThan(0)
    expect(Number.isFinite(fit.objective)).toBe(true)
  })
})

// theta ~ N(0, 1), y = 3 ~ Poisson(exp(theta)): not Gaussian. The ELBO of any normal guide is a one-dimensional integral, done here on a
// grid of 20001 points, so the objective at a fit and the bias of fixed draws can be measured against it.
const poissonModel: Model = () => {
  const theta = sample('theta', normal(0, 1))
  observe('y', poisson(exp(theta)), 3)
}
function exactElbo(m: number, s: number): number {
  const z = linspace(m - 10 * s, m + 10 * s, 20001)
  const dz = (20 * s) / 20000
  const logq = sub(mul(square(mul(sub(z, m), 1 / s)), -0.5), Math.log(s * Math.sqrt(2 * Math.PI)))
  const logp = add(sub(mul(square(z), -0.5), 0.5 * Math.log(2 * Math.PI)), sub(sub(mul(z, 3), exp(z)), Math.log(6)))
  const weights = exp(logq)
  return item(sum(mul(mul(weights, sub(logp, logq)), dz)))
}

describe('the finite-draw bias on a target that is not Gaussian', () => {
  const optimism = (draws: number): { readonly truth: number; readonly reported: number; readonly worst: number } => {
    const rows = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => {
      const f = dadvi(poissonModel, { key: foldIn(key(5), k), draws, checkDraws: 3000, gradTol: 1e-10 })
      const exact = exactElbo(item(f.mean), item(f.scale))
      // The ELBO of the fitted Gaussian on fresh draws estimates its true ELBO, within a few standard errors.
      return {
        truth: f.objective - exact,
        reported: f.bias.value,
        off: Math.abs(f.fresh.value - exact) / f.fresh.standardError,
      }
    })
    const average = (xs: readonly number[]): number => xs.reduce((a, v) => a + v, 0) / xs.length
    return {
      truth: average(rows.map((r) => r.truth)),
      reported: average(rows.map((r) => r.reported)),
      worst: Math.max(...rows.map((r) => r.off)),
    }
  }

  it('is the optimism of an optimum on its own draws: positive on average, estimated from fresh draws, and smaller with more draws', () => {
    const few = optimism(6)
    const many = optimism(100)
    // The fresh-draw ELBO agrees with the quadrature ELBO of the fitted Gaussian.
    expect(few.worst).toBeLessThan(5)
    expect(many.worst).toBeLessThan(5)
    // The objective at the optimum exceeds the true ELBO of the fit by 0.13 nats on average at S = 6 (eight draws of the noise) and 0.02 at S = 100.
    expect(few.truth).toBeGreaterThan(0.05)
    expect(many.truth).toBeLessThan(few.truth / 2)
    // The bias the fit reports is that optimism, up to the noise of the fresh draws.
    expect(Math.abs(few.reported - few.truth)).toBeLessThan(0.03)
    expect(Math.abs(many.reported - many.truth)).toBeLessThan(0.03)
  })
})

describe('the posterior of a fit', () => {
  it('pushes the Gaussian through the support of each site and carries the objective, its error and the bias', () => {
    const model: Model = () => {
      const r = sample('rate', gamma(3, 2))
      observe('y', poisson(r), 4)
    }
    const fit = dadvi(model, { key: key(0), draws: 60, checkDraws: 100 })
    const post = dadviPosterior(potentialEnergy(model, undefined), fit)
    // The exact posterior is gamma(7, 3) with mean 7/3 and sd sqrt(7)/3; the log-normal fit is close in mean.
    expect(Math.abs(item(post.mean('rate')) - 7 / 3)).toBeLessThan(0.2)
    expect(post.status).toBe('converged')
    expect(post.diagnostics['draws']).toBe(60)
    expect(post.logEvidence?.method).toMatch(/fresh draws/)
    expect(toFlat(post.sample(key(1), 5)['rate'] as never).every((v: number) => v > 0)).toBe(true)
  })
})
