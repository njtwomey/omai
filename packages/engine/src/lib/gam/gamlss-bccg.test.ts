/**
 * The Box-Cox Cole-Green family in `gamlssExtended` on growth-chart-style planted data (a median curve with a pubertal
 * rise, a scale that changes with age and a constant power): the Newton and conjugate-gradient fits converge, agree with
 * each other and recover the centile curves of the truth, for the identity and the log link of the median; the
 * conjugate-gradient cycle does not fall off a cliff on a draw where it once did. The samples are small, so each fit
 * takes about a second.
 */

import { describe, expect, it } from 'vitest'
import { boxCoxColeGreen, families } from '../dists/index.ts'
import { key, uniform } from '../random/index.ts'
import { add, arange, mul, tensor, toFlat } from '../tensor/index.ts'
import { extendedModel, fitGamlss, GAMLSS_DEFAULTS, predictExtended, s } from './index.ts'

const logistic = (t: number): number => 1 / (1 + Math.exp(-t))
const mu = (a: number): number => 3.4 + 8.6 * (1 - Math.exp(-a)) + 2.1 * a + 22 * logistic((a - 13) / 1.5)
const sigma = (a: number): number => 0.1 + 0.08 * logistic((a - 9) / 2)
const nu = (a: number): number => 1 - 2 * logistic((a - 9) / 2.5)
const logMu = (a: number): number => 2.2 + 0.5 * Math.sin(a / 3) + 0.05 * a

const LEVELS = tensor([0.03, 0.5, 0.97])
const AGES = Array.from(toFlat(add(arange(18), 0.5)))
const GRID = AGES.map((a) => [a])

type Truth = { mu: (a: number) => number; sigma: (a: number) => number; nu: (a: number) => number }

/** The 3rd, 50th and 97th centile of each row of parameters, as rows of three. */
const centilesOf = (m: ArrayLike<number>, sg: ArrayLike<number>, n: ArrayLike<number>): number[][] =>
  Array.from(m, (_, i) => Array.from(toFlat(boxCoxColeGreen(m[i] ?? 1, sg[i] ?? 1, n[i] ?? 0).ppf(LEVELS))))

const N = 300
const SEED = 4

const simulate = (truth: Truth, n: number, seed: number): { x: number[][]; y: number[] } => {
  const ages = Array.from(toFlat(mul(uniform(key(seed), [n]), 18))).sort((a, b) => a - b)
  const u = uniform(key(seed + 100), [n])
  const y = boxCoxColeGreen(tensor(ages.map(truth.mu)), tensor(ages.map(truth.sigma)), tensor(ages.map(truth.nu))).ppf(
    u,
  )
  return { x: ages.map((a) => [a]), y: Array.from(toFlat(y)) }
}

/** The root mean square over the grid of the relative difference of the centile at each of the three levels. */
const centileError = (fitted: number[][], truth: number[][]): number[] =>
  [0, 1, 2].map((k) => {
    let sum = 0
    fitted.forEach((row, i) => {
      sum += ((row[k] ?? 0) / (truth[i]?.[k] ?? 1) - 1) ** 2
    })
    return Math.sqrt(sum / fitted.length)
  })

describe.each([
  ['bccg', { mu, sigma, nu }],
  ['bccgLog', { mu: (a: number) => Math.exp(logMu(a)), sigma, nu }],
] as const)('gamlssExtended(%s) on planted growth-chart data', (name, truth) => {
  const { x, y } = simulate(truth, N, SEED)
  // The power is one number: with a smooth power the likelihood is flat in it where the data say little, and the fits
  // there are slow and differ between the algorithms without any of them being wrong.
  const model = extendedModel(x, y, families.gamlssExtended(name), [[s(0, { k: 8 })], [s(0, { k: 4 })], []])
  const target = centilesOf(AGES.map(truth.mu), AGES.map(truth.sigma), AGES.map(truth.nu))
  const fits = (['newton', 'cg'] as const).map((mode) => {
    const fit = fitGamlss(model, { ...GAMLSS_DEFAULTS, mode })
    const p = predictExtended(model, fit, GRID).parameters
    return { mode, fit, centiles: centilesOf(p[0] ?? [], p[1] ?? [], p[2] ?? []) }
  })

  it.each(fits)('converges and recovers the 3rd, 50th and 97th centile curves in $mode mode', ({ fit, centiles }) => {
    expect(fit.converged).toBe(true)
    for (const e of centileError(centiles, target)) expect(e).toBeLessThan(0.15)
  })

  it('reaches the same penalised deviance in both modes, with centile curves that agree', () => {
    const [newton, cg] = fits
    const best = Math.min(newton?.fit.globalDeviance ?? 0, cg?.fit.globalDeviance ?? 0)
    for (const f of fits) expect((f.fit.globalDeviance - best) / best).toBeLessThan(0.005)
    for (const e of centileError(cg?.centiles ?? [], newton?.centiles ?? [])) expect(e).toBeLessThan(0.04)
  })

  it('is calibrated: about half of the responses fall below the fitted median', () => {
    const fit = fits[0]?.fit
    const p = fit === undefined ? [] : predictExtended(model, fit, x).parameters
    const d = boxCoxColeGreen(
      tensor(Array.from(p[0] ?? [])),
      tensor(Array.from(p[1] ?? [])),
      tensor(Array.from(p[2] ?? [])),
    )
    const u = Array.from(toFlat(d.cdf(tensor(y))))
    const below = u.filter((v) => v < 0.5).length / u.length
    expect(Math.abs(below - 0.5)).toBeLessThan(0.1)
  })
})

describe('the classical cg algorithm with a smooth power', () => {
  // On this draw the smoothing parameters that the early cycles chose from a poor working model sent the fit off a cliff (a
  // deviance of 37368 where the Newton fit has 1465, and the log-likelihood of the constant model is far below both).
  const { x, y } = simulate({ mu, sigma, nu }, 250, 10)
  const model = extendedModel(x, y, families.gamlssExtended('bccg'), [
    [s(0, { k: 6 })],
    [s(0, { k: 4 })],
    [s(0, { k: 3 })],
  ])
  const constant = extendedModel(x, y, families.gamlssExtended('bccg'), [[], [], []])

  it('ends below the deviance of the constant model, not at a collapsed fit', () => {
    const cg = fitGamlss(model, { ...GAMLSS_DEFAULTS, mode: 'cg' })
    const flat = fitGamlss(constant, { ...GAMLSS_DEFAULTS, mode: 'newton' })
    expect(cg.globalDeviance).toBeLessThan(flat.globalDeviance)
  })
})

describe('the start and the guard of the Box-Cox family', () => {
  it('starts at the log-normal limit: the geometric mean and a power of zero', () => {
    const family = families.gamlssExtended('bccg')
    const start = family.start(Float64Array.from([4, 9, 16, 25]), Float64Array.from([1, 1, 1, 1]))
    expect(start[0]).toBeCloseTo((4 * 9 * 16 * 25) ** 0.25, 10)
    expect(start[2]).toBe(0)
  })

  it('gives a log-likelihood of minus infinity, not an exception, where a trial step makes mu non-positive', () => {
    const family = families.gamlssExtended('bccg')
    const y = Float64Array.from([5, 6])
    const w = Float64Array.from([1, 1])
    const scale = Float64Array.from([-2, -2])
    const power = Float64Array.from([0.1, 0.1])
    const bad = family.derivatives(y, w, [Float64Array.from([-1, 2]), scale, power], [], 2)
    expect(bad.logLik).toBe(Number.NEGATIVE_INFINITY)
    const good = family.derivatives(y, w, [Float64Array.from([5, 6]), scale, power], [], 2)
    expect(Number.isFinite(good.logLik)).toBe(true)
  })
})
