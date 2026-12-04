import { describe, expect, it } from 'vitest'
import { kalmanFilter, rtsSmoother } from '../../dynamics/filtering/index.ts'
import { key, normal } from '../../random/index.ts'
import { add, eye, item, matmul, mul, toArray, transpose } from '../../tensor/index.ts'
import * as P from '../index.ts'

/** A random symmetric positive-definite matrix, with correlations between its entries. */
function spd(seed: number, n: number): number[][] {
  const a = normal(key(seed), [n, n])
  return toArray(add(mul(matmul(a, transpose(a)), 1 / (2 * n)), mul(eye(n), 0.1))) as number[][]
}

const gaussian = (seed: number, rows: number, cols: number, scale: number): number[][] =>
  toArray(mul(normal(key(seed), [rows, cols]), scale)) as number[][]

/** A random system with full noise covariances (correlated noise becomes within-slice arcs when unrolled). */
function randomSystem(seed: number, n: number, m: number, transition?: number[][]): P.LinearDynamicalSystem {
  return P.linearDynamicalSystem({
    transition: transition ?? gaussian(seed, n, n, 0.6),
    observation: gaussian(seed + 1, m, n, 1),
    transitionCovariance: spd(seed + 2, n),
    observationCovariance: spd(seed + 3, m),
    initialMean: (gaussian(seed + 4, 1, n, 1)[0] ?? []) as number[],
    initialCovariance: spd(seed + 5, n),
  })
}

const observationsOf = (seed: number, T: number, m: number): number[][] => gaussian(seed, T, m, 1.5)

const near = (a: number, b: number, tol: number): boolean => Math.abs(a - b) <= tol * (1 + Math.abs(b))

describe('the smoothing posterior of a linear dynamical system (Kalman filter and RTS smoother)', () => {
  const cases: [string, number, number, number, number[][] | undefined][] = [
    ['a scalar state', 1, 1, 12, undefined],
    ['two states, one reading', 2, 1, 10, undefined],
    ['two states, two readings with correlated noise', 2, 2, 8, undefined],
    ['three states, two readings', 3, 2, 6, undefined],
    [
      'a singular transition',
      2,
      2,
      7,
      [
        [1, 1],
        [0, 0],
      ],
    ],
  ]
  for (const [name, n, m, T, transition] of cases) {
    it(`equals the conditioning of the unrolled network (${name})`, () => {
      const lds = randomSystem(10 * n + m, n, m, transition)
      const y = observationsOf(7, T, m)
      const post = P.ldsPosterior(lds, y)
      const evidence: Record<string, number> = {}
      for (const [t, row] of y.entries()) for (const [j, v] of row.entries()) evidence[`y${j}_${t}`] = v
      const query = Array.from({ length: T * n }, (_, k) => `x${k % n}_${Math.floor(k / n)}`)
      const dense = P.linearGaussianPosterior(P.ldsToLinearGaussian(lds, T), query, evidence)
      expect(post.means.length).toBe(T)
      expect(post.covariances.length).toBe(T)
      for (let t = 0; t < T; t++)
        for (let i = 0; i < n; i++) {
          expect(
            near(post.means[t]?.[i] ?? Number.NaN, dense.mean[t * n + i] ?? Number.NaN, 1e-10),
            `mean ${t} ${i}`,
          ).toBe(true)
          for (let k = 0; k < n; k++)
            expect(
              near(
                post.covariances[t]?.[i]?.[k] ?? Number.NaN,
                dense.covariance[t * n + i]?.[t * n + k] ?? Number.NaN,
                1e-10,
              ),
              `covariance ${t} ${i} ${k}`,
            ).toBe(true)
        }
      expect(near(post.logLikelihood, dense.logMass, 1e-10)).toBe(true)
    })
  }

  it('equals the information-form conditioning of the unrolled network, with the evidence from Bayes rule', () => {
    // Independent of the factor product: the precision of the network, conditioned on y, then log p(y) = log p(x*, y) - log p(x* | y).
    const n = 2
    const m = 1
    const T = 25
    const lds = randomSystem(31, n, m)
    const y = observationsOf(3, T, m)
    const g = P.ldsToLinearGaussian(lds, T)
    const evidence: Record<string, number> = {}
    for (const [t, row] of y.entries()) for (const [j, v] of row.entries()) evidence[`y${j}_${t}`] = v
    const cond = P.gmrfConditional(P.gmrfFromLinearGaussian(g), evidence)
    const cov = P.gmrfCovariance(cond)
    const at = (i: number, t: number): number => cond.variables.indexOf(`x${i}_${t}`)
    const post = P.ldsPosterior(lds, y)
    for (let t = 0; t < T; t++)
      for (let i = 0; i < n; i++) {
        expect(near(post.means[t]?.[i] ?? Number.NaN, cond.mean[at(i, t)] ?? Number.NaN, 1e-9)).toBe(true)
        for (let k = 0; k < n; k++)
          expect(near(post.covariances[t]?.[i]?.[k] ?? Number.NaN, cov[at(i, t)]?.[at(k, t)] ?? Number.NaN, 1e-9)).toBe(
            true,
          )
      }
    const star: Record<string, number> = { ...evidence }
    for (const [k, v] of cond.variables.entries()) star[v] = cond.mean[k] ?? 0
    const bayes = P.linearGaussianLogLikelihood(g, [star]) - P.gmrfLogDensity(cond, star)
    expect(near(post.logLikelihood, bayes, 1e-9)).toBe(true)
  })

  it('follows the filter and smoother of dynamics/filtering when the prior is the stationary distribution', () => {
    // x_0 ~ N(0, 1) is the stationary law of x_t = 0.9 x_(t-1) + N(0, 0.19), so the filter's prediction from x_(-1) ~ N(0, 1) is the prior.
    const lds = P.linearDynamicalSystem({
      transition: [[0.9]],
      observation: [[2]],
      transitionCovariance: [[0.19]],
      observationCovariance: [[0.5]],
      initialMean: [0],
      initialCovariance: [[1]],
    })
    const T = 300
    const y = P.ldsSample(lds, key(5), T).observations
    const model = { F: [[0.9]], H: [[2]], Q: [[0.19]], R: [[0.5]], x0: [0], P0: [[1]] }
    const filtered = kalmanFilter(model, y)
    const smoothed = rtsSmoother(model, filtered)
    const post = P.ldsPosterior(lds, y)
    const means = toArray(smoothed.means) as number[][]
    const covariances = toArray(smoothed.covariances) as number[][][]
    for (let t = 0; t < T; t++) {
      expect(near(post.means[t]?.[0] ?? Number.NaN, means[t]?.[0] ?? Number.NaN, 1e-9)).toBe(true)
      expect(near(post.covariances[t]?.[0]?.[0] ?? Number.NaN, covariances[t]?.[0]?.[0] ?? Number.NaN, 1e-9)).toBe(true)
    }
    expect(near(post.logLikelihood, item(filtered.logLikelihood), 1e-9)).toBe(true)
  })

  it('is linear in the length: a thousand steps of a two-state system', () => {
    const lds = randomSystem(51, 2, 1)
    const T = 1000
    const post = P.ldsPosterior(lds, observationsOf(9, T, 1))
    expect(post.means.length).toBe(T)
    expect(post.covariances.every((c) => c.length === 2 && c.every((r) => r.every(Number.isFinite)))).toBe(true)
    expect(Number.isFinite(post.logLikelihood)).toBe(true)
  })

  it('returns nothing for no observations, and rejects an observation of the wrong size', () => {
    const lds = randomSystem(61, 2, 2)
    expect(P.ldsPosterior(lds, [])).toEqual({ means: [], covariances: [], logLikelihood: 0 })
    expect(() => P.ldsPosterior(lds, [[1, 2], [3]])).toThrow(/observation 1 has 1 values, expected 2/)
  })
})
