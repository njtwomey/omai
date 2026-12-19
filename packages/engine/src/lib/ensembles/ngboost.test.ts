import { describe, expect, it } from 'vitest'
import { laplace, normal, poisson } from '../dists/index.ts'
import { Generator, key, keyFromPath } from '../random/index.ts'
import { full, linspace, stack, toFlat } from '../tensor/index.ts'
import { type NgboostDist, type NgboostScore, ngboost, ngboostDerivatives } from './ngboost.ts'

/** The trapezoid rule of values on a grid. */
function trapezoid(xs: ArrayLike<number>, fs: ArrayLike<number>): number {
  let total = 0
  for (let i = 1; i < xs.length; i++)
    total += (((xs[i] ?? 0) - (xs[i - 1] ?? 0)) * ((fs[i] ?? 0) + (fs[i - 1] ?? 0))) / 2
  return total
}

const grid = (lo: number, hi: number, n: number): number[] => Array.from(toFlat(linspace(lo, hi, n)))

/** One row of parameters repeated for every target of a grid. */
const repeated = (theta: readonly number[], n: number) =>
  stack(
    theta.map((v) => full([n], v)),
    1,
  )

const PARAMS: Record<NgboostDist, number[]> = {
  normal: [0.3, -0.4],
  laplace: [0.3, -0.4],
  lognormal: [0.3, -0.4],
  poisson: [0.7],
}
/** Targets inside each family's support, away from the Laplace kink. */
const TARGETS: Record<NgboostDist, number[]> = {
  normal: [-1.1, 0.2, 1.9],
  laplace: [-1.1, 0.2, 1.9],
  lognormal: [0.4, 1.3, 3.5],
  poisson: [0, 2, 5],
}
const COMBINATIONS: [NgboostDist, NgboostScore][] = [
  ['normal', 'logScore'],
  ['normal', 'crps'],
  ['laplace', 'logScore'],
  ['laplace', 'crps'],
  ['lognormal', 'logScore'],
  ['poisson', 'logScore'],
]

/** The score of one row, from ngboostDerivatives. */
const scoreAt = (dist: NgboostDist, score: NgboostScore, theta: number[], y: number): number =>
  toFlat(ngboostDerivatives(dist, score, [theta], [y]).score)[0] ?? Number.NaN

describe('ngboostDerivatives', () => {
  it('scores the log score as the negative log likelihood written out', () => {
    const [mu, s] = [0.3, -0.4]
    const sigma = Math.exp(s)
    const normalNll = (y: number): number => s + 0.5 * Math.log(2 * Math.PI) + 0.5 * ((y - mu) / sigma) ** 2
    const laplaceNll = (y: number): number => s + Math.log(2) + Math.abs(y - mu) / sigma
    const lognormalNll = (y: number): number => Math.log(y) + normalNll(Math.log(y))
    const factorial = (y: number): number =>
      Array.from({ length: y }, (_, i) => Math.log(i + 1)).reduce((a, b) => a + b, 0)
    const poissonNll = (y: number): number => Math.exp(0.7) - y * 0.7 + factorial(y)
    for (const y of TARGETS.normal) expect(scoreAt('normal', 'logScore', [mu, s], y)).toBeCloseTo(normalNll(y), 12)
    for (const y of TARGETS.laplace) expect(scoreAt('laplace', 'logScore', [mu, s], y)).toBeCloseTo(laplaceNll(y), 12)
    for (const y of TARGETS.lognormal)
      expect(scoreAt('lognormal', 'logScore', [mu, s], y)).toBeCloseTo(lognormalNll(y), 12)
    for (const y of TARGETS.poisson) expect(scoreAt('poisson', 'logScore', [0.7], y)).toBeCloseTo(poissonNll(y), 10)
  })

  it('has the gradient of the score with respect to every internal parameter', () => {
    const h = 1e-5
    for (const [dist, score] of COMBINATIONS)
      for (const y of TARGETS[dist]) {
        const theta = PARAMS[dist]
        const got = toFlat(ngboostDerivatives(dist, score, [theta], [y]).gradient)
        theta.forEach((_, j) => {
          const up = theta.map((v, i) => (i === j ? v + h : v))
          const down = theta.map((v, i) => (i === j ? v - h : v))
          const slope = (scoreAt(dist, score, up, y) - scoreAt(dist, score, down, y)) / (2 * h)
          expect(got[j]).toBeCloseTo(slope, 6)
        })
      }
  })

  it('has the Fisher information of the log score as the expected squared gradient, with no cross term', () => {
    const [mu, s] = [PARAMS.normal[0] ?? 0, PARAMS.normal[1] ?? 0]
    const sigma = Math.exp(s)
    // The expectation over y of each family, by the trapezoid rule on the density, in two pieces split at the location
    // where the gradient of the Laplace jumps, each piece stopping a hair short of it (the sign of zero is zero; for the
    // log-normal the pieces are those of u = log y).
    const pieces = (span: number, density: (t: number[]) => number[], toY: (t: number[]) => number[]) =>
      [grid(mu - span * sigma, mu - 1e-9, 4001), grid(mu + 1e-9, mu + span * sigma, 4001)].map((t) => ({
        axis: t,
        ys: toY(t),
        weights: density(t),
      }))
    const densityOf =
      (law: (loc: number, scale: number) => { prob(x: number[]): unknown }) =>
      (t: number[]): number[] =>
        Array.from(toFlat(law(mu, sigma).prob(t) as never))
    const checks: { dist: NgboostDist; parts: ReturnType<typeof pieces> }[] = [
      { dist: 'normal', parts: pieces(10, densityOf(normal), (t) => t) },
      { dist: 'laplace', parts: pieces(30, densityOf(laplace), (t) => t) },
      { dist: 'lognormal', parts: pieces(10, densityOf(normal), (t) => t.map(Math.exp)) },
    ]
    for (const { dist, parts } of checks) {
      const fisher = (a: number, b: number): number =>
        parts.reduce((total, part) => {
          const d = ngboostDerivatives(dist, 'logScore', repeated(PARAMS[dist], part.ys.length), part.ys)
          const g = toFlat(d.gradient)
          return (
            total +
            trapezoid(
              part.axis,
              part.weights.map((p, i) => p * (g[2 * i + a] ?? 0) * (g[2 * i + b] ?? 0)),
            )
          )
        }, 0)
      const metric = toFlat(ngboostDerivatives(dist, 'logScore', [PARAMS[dist]], [TARGETS[dist][0] ?? 1]).metric)
      expect(fisher(0, 0)).toBeCloseTo(metric[0] ?? Number.NaN, 4)
      expect(fisher(1, 1)).toBeCloseTo(metric[1] ?? Number.NaN, 4)
      expect(Math.abs(fisher(0, 1))).toBeLessThan(1e-6)
    }
    // The Poisson: a sum over the counts.
    const counts = Array.from(toFlat(linspace(0, 80, 81)))
    const pmf = Array.from(toFlat(poisson(Math.exp(0.7)).prob(counts)))
    const d = ngboostDerivatives('poisson', 'logScore', repeated(PARAMS.poisson, 81), counts)
    const g = toFlat(d.gradient)
    const fisher = pmf.reduce((a, p, i) => a + p * (g[i] ?? 0) ** 2, 0)
    expect(fisher).toBeCloseTo(toFlat(d.metric)[0] ?? Number.NaN, 10)
  })

  it('has the CRPS as the integral of the squared difference of the distribution function and the step at y', () => {
    const [mu, s] = [0.3, -0.4]
    const sigma = Math.exp(s)
    const families = { normal: normal(mu, sigma), laplace: laplace(mu, sigma) }
    for (const dist of ['normal', 'laplace'] as const)
      for (const y of [-1.1, 0.2, 1.9]) {
        const span = dist === 'normal' ? 12 : 40
        const [lo, hi] = [mu - span * sigma, mu + span * sigma]
        const below = grid(lo, y, 8001)
        const above = grid(y, hi, 8001)
        const f = (t: number[]): number[] => Array.from(toFlat(families[dist].cdf(t)))
        const integral =
          trapezoid(
            below,
            f(below).map((v) => v * v),
          ) +
          trapezoid(
            above,
            f(above).map((v) => (1 - v) ** 2),
          )
        expect(scoreAt(dist, 'crps', [mu, s], y)).toBeCloseTo(integral, 5)
      }
  })

  it('has the CRPS metric as twice the integral of the squared derivative of the distribution function', () => {
    const [mu, s] = [0.3, -0.4]
    const h = 1e-5
    const cdfAt = (dist: 'normal' | 'laplace', theta: number[], t: number[]): number[] =>
      Array.from(toFlat((dist === 'normal' ? normal : laplace)(theta[0] ?? 0, Math.exp(theta[1] ?? 0)).cdf(t)))
    for (const dist of ['normal', 'laplace'] as const) {
      const span = dist === 'normal' ? 12 : 20
      const sigma = Math.exp(s)
      const t = grid(mu - span * sigma, mu + span * sigma, 16001)
      const slopes = [0, 1].map((j) => {
        const up = cdfAt(dist, [mu + (j === 0 ? h : 0), s + (j === 1 ? h : 0)], t)
        const down = cdfAt(dist, [mu - (j === 0 ? h : 0), s - (j === 1 ? h : 0)], t)
        return up.map((v, i) => (v - (down[i] ?? 0)) / (2 * h))
      })
      const metric = toFlat(ngboostDerivatives(dist, 'crps', [[mu, s]], [0.2]).metric)
      const integral = (a: number, b: number): number =>
        2 *
        trapezoid(
          t,
          t.map((_, i) => (slopes[a]?.[i] ?? 0) * (slopes[b]?.[i] ?? 0)),
        )
      expect(integral(0, 0)).toBeCloseTo(metric[0] ?? Number.NaN, 4)
      expect(integral(1, 1)).toBeCloseTo(metric[1] ?? Number.NaN, 4)
      expect(Math.abs(integral(0, 1))).toBeLessThan(1e-6)
    }
  })

  it('divides the gradient by the metric for the natural gradient, and refuses what it cannot do', () => {
    const d = ngboostDerivatives('normal', 'logScore', [[0, 0]], [2])
    // Natural gradient of the normal: (mu - y, (1 - z^2) / 2) at sigma 1, y 2: (-2, -1.5).
    expect(Array.from(toFlat(d.natural))).toEqual([-2, -1.5])
    expect(Array.from(toFlat(d.natural))).toEqual(
      Array.from(toFlat(d.gradient), (g, i) => g / (toFlat(d.metric)[i] ?? 1)),
    )
    expect(() => ngboostDerivatives('poisson', 'crps', [[0]], [1])).toThrow(/crps/)
    expect(() => ngboostDerivatives('normal', 'logScore', [[0]], [1])).toThrow(/parameters must be/)
    expect(() => ngboostDerivatives('normal', 'logScore', [[0, 0]], [1, 2])).toThrow(/parameters must be/)
  })
})

describe('ngboost', () => {
  // A funnel: the mean is 2 sin x and the spread 0.15 + 0.35 x grows along x.
  const n = 150
  const g = new Generator(keyFromPath(3, 1))
  const u = toFlat(g.uniform([n]))
  const e = toFlat(g.normal([n]))
  const x = Array.from(u, (v) => [5 * v])
  const y = x.map(([a = 0], i) => 2 * Math.sin(a) + (0.15 + 0.35 * a) * (e[i] ?? 0))
  const meanScore = (p: number[], targets: number[]): number => {
    let total = 0
    targets.forEach((t, i) => {
      const [m, s] = [p[2 * i] ?? 0, p[2 * i + 1] ?? 0]
      total += s + 0.5 * ((t - m) / Math.exp(s)) ** 2
    })
    return total / targets.length
  }
  // The score of the marginal fit every row starts from: log sigma + 1/2 for the maximum likelihood normal.
  const mean = y.reduce((a, b) => a + b, 0) / n
  const start = Math.log(Math.sqrt(y.reduce((a, b) => a + (b - mean) ** 2, 0) / n)) + 0.5
  const fit = (options: Parameters<typeof ngboost>[0] = {}, k = 0) =>
    ngboost({ nEstimators: 40, learningRate: 0.1, ...options }).fit({ x, y }, { key: keyFromPath(0, k) })

  it('learns where the spread grows and brings the training score well below the marginal fit', () => {
    const fitted = fit()
    const end = meanScore(Array.from(toFlat(fitted.parameters(x))), y)
    expect(end).toBeLessThan(start - 0.3)
    expect(fitted.scalings.length).toBe(40)
    expect(fitted.scalings.every((rho) => rho > 0 && rho <= 1)).toBe(true)
    const p = Array.from(toFlat(fitted.parameters([[0.5], [4.5]])))
    // The log scale at x = 4.5 is far above the log scale at x = 0.5 (the true ratio of spreads is 5).
    expect(Math.exp((p[3] ?? 0) - (p[1] ?? 0))).toBeGreaterThan(3)
    // The predicted mean follows 2 sin x.
    expect(p[0]).toBeGreaterThan(0.3)
    expect(p[2]).toBeLessThan(-0.8)
  })

  it('reaches a lower score with the natural gradient than with the ordinary gradient', () => {
    const natural = meanScore(Array.from(toFlat(fit({ natural: true, nEstimators: 100 }).parameters(x))), y)
    const ordinary = meanScore(Array.from(toFlat(fit({ natural: false, nEstimators: 100 }).parameters(x))), y)
    expect(natural).toBeLessThan(ordinary - 0.1)
  })

  it('gives the parameters after every round in one pass, and the first rounds of a longer fit are the shorter fit', () => {
    const long = fit({ nEstimators: 12 })
    const short = fit({ nEstimators: 5 })
    const staged = long.staged(x)
    expect(staged.length).toBe(12)
    expect(Array.from(toFlat(staged[11] ?? full([1], 0)))).toEqual(Array.from(toFlat(long.parameters(x))))
    expect(Array.from(toFlat(staged[4] ?? full([1], 0)))).toEqual(Array.from(toFlat(short.parameters(x))))
    expect(Array.from(long.scalings.slice(0, 5))).toEqual(Array.from(short.scalings))
  })

  it('describes each row by a distribution with the predicted mean and the fitted spread', () => {
    const fitted = fit({ nEstimators: 10 })
    const query = [[0.5], [2.5], [4.5]]
    const dist = fitted.predictDistribution(query)
    expect(dist.batchShape).toEqual([3])
    expect(Array.from(toFlat(dist.mean()))).toEqual(Array.from(toFlat(fitted.predict(query))))
    const p = toFlat(fitted.parameters(query))
    expect(Array.from(toFlat(dist.stddev()))[1]).toBeCloseTo(Math.exp(p[3] ?? 0), 12)
    expect(Array.from(toFlat(fitted.predictDist(query).mean()))).toEqual(Array.from(toFlat(dist.mean())))
    // A revived model answers the same.
    const again = ngboost({ nEstimators: 10, learningRate: 0.1 }).revive(fitted.params)
    expect(Array.from(toFlat(again.predict(query)))).toEqual(Array.from(toFlat(fitted.predict(query))))
  })

  it('fits a random minibatch of the rows each round, deterministically for a key', () => {
    const a = fit({ minibatchFrac: 0.5, nEstimators: 15 }, 3)
    const b = fit({ minibatchFrac: 0.5, nEstimators: 15 }, 3)
    const full1 = fit({ nEstimators: 15 }, 3)
    expect(Array.from(toFlat(a.parameters(x)))).toEqual(Array.from(toFlat(b.parameters(x))))
    expect(Array.from(toFlat(a.parameters(x)))).not.toEqual(Array.from(toFlat(full1.parameters(x))))
    expect(meanScore(Array.from(toFlat(a.parameters(x))), y)).toBeLessThan(start)
  })

  it('boosts the CRPS of the normal and the Laplace, the log scores of the log-normal and the Poisson', () => {
    const crps = fit({ score: 'crps', nEstimators: 30 })
    expect(meanScore(Array.from(toFlat(crps.parameters(x))), y)).toBeLessThan(start - 0.3)
    const lap = fit({ dist: 'laplace', nEstimators: 30 })
    expect(toFlat(lap.parameters(x)).length).toBe(2 * n)
    const positive = y.map((v) => Math.exp(v / 2))
    const logn = ngboost({ dist: 'lognormal', nEstimators: 30, learningRate: 0.1 }).fit(
      { x, y: positive },
      { key: key(1) },
    )
    const lp = toFlat(logn.parameters([[1], [4]]))
    // Large x has a larger spread of the log.
    expect(Math.exp(lp[3] ?? 0)).toBeGreaterThan(Math.exp(lp[1] ?? 0))
    const counts = x.map(([a = 0], i) => Math.max(0, Math.round(Math.exp(0.4 * a) + (e[i] ?? 0))))
    const pois = ngboost({ dist: 'poisson', nEstimators: 30, learningRate: 0.1 }).fit({ x, y: counts }, { key: key(2) })
    const rates = toFlat(pois.predict([[0.2], [4.5]]))
    // The mean rate rises with x, as exp(0.4 x) does.
    expect(rates[1]).toBeGreaterThan((rates[0] ?? 0) * 2)
    expect(Number.isFinite(toFlat(pois.predictDistribution([[1]]).logProb([2]))[0])).toBe(true)
  })

  it('stops at the first round its line search cannot lower the loss, and keeps no empty round', () => {
    // Two distinct inputs: the loss stops falling once each group has its own parameters.
    const x = Array.from({ length: 30 }, (_, i) => [i % 2])
    const y = x.map(([a = 0], i) => a + 0.3 * Math.sin(i))
    const model = ngboost({ nEstimators: 400, learningRate: 0.3 })
    const session = model.session({ x, y }, { key: key(0), mode: 'eager' })
    // The line search finding no scale is NGBoost's own stop test: converged (the end-status rule of pass 3).
    expect(session.status).toBe('converged')
    const fitted = model.fit({ x, y }, { key: key(0) })
    expect(fitted.scalings.length).toBeGreaterThan(10)
    expect(fitted.scalings.length).toBeLessThan(400)
    expect(fitted.scalings.every((rho) => rho > 0)).toBe(true)
    expect(fitted.staged([[0], [1]])).toHaveLength(fitted.scalings.length)
  })

  it('keeps no round at all when the marginal fit cannot be improved', () => {
    const x = Array.from({ length: 10 }, () => [1])
    const y = x.map((_, i) => Math.sin(i))
    const fitted = ngboost({ nEstimators: 5 }).fit({ x, y }, { key: key(0) })
    expect(fitted.scalings).toEqual([])
    expect(toFlat(fitted.predict([[1]]))[0]).toBeCloseTo(y.reduce((a, b) => a + b, 0) / 10, 12)
    const query = fitted.withObservables({ predict: { 'query/stages': true } }).query([[1]])
    expect(query.observed['query/stages']?.shape).toEqual([1, 0, 2])
  })

  it('refuses targets outside the family and a score the family has no form for', () => {
    expect(() => ngboost({ dist: 'poisson', score: 'crps' })).toThrow(/crps/)
    expect(() => ngboost({ dist: 'lognormal' }).fit({ x, y }, { key: key(0) })).toThrow(/positive/)
    expect(() => ngboost({ dist: 'poisson' }).fit({ x, y }, { key: key(0) })).toThrow(/non-negative integers/)
    expect(() => ngboost().fit({ x, y: y.map(() => 1) }, { key: key(0) })).toThrow(/no spread/)
  })
})
