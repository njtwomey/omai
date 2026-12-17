import { describe, expect, test } from 'vitest'
import { key, normal, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { decode, encode, evaluate, gradientOf, layoutOf, mstep, startOf } from './_markov-switching.ts'
import * as T from './index.ts'

/** A series whose level moves by 3 and whose noise doubles with a sticky two-state chain, with an AR(1) about it. */
function simulate(n: number): { y: number[]; regimes: number[] } {
  const z = toFlat(normal(key(3), [n]))
  const u = toFlat(uniform(key(4), [n]))
  let regime = 0
  let about = 0
  const regimes: number[] = []
  const y = Array.from(z, (e, t) => {
    if ((u[t] ?? 0) < 0.06) regime = 1 - regime
    regimes.push(regime)
    about = 0.5 * about + 0.6 * e * (1 + regime)
    return about + 3 * regime
  })
  return { y, regimes }
}

const short = simulate(120).y
const all = { mean: true, coefficients: true, variance: true }
const configurations = [
  [true, 2, all],
  [false, 2, all],
  [true, 2, { mean: true, coefficients: false, variance: false }],
  [false, 1, { mean: false, coefficients: false, variance: true }],
  [true, 0, { mean: true, coefficients: false, variance: false }],
] as const

describe('the likelihood of a switching autoregression', () => {
  test.each(configurations)('has the exact gradient (centred %s, order %s)', (centred, p, switching) => {
    const layout = layoutOf(short, 2, p, centred, switching)
    const x = encode(layout, startOf(layout, short)).map((v, i) => v + 0.1 * Math.sin(i + 1))
    const loglik = (at: number[]): number => evaluate(layout, decode(layout, at)).logLikelihood
    const exact = gradientOf(layout, evaluate(layout, decode(layout, x)))
    exact.forEach((g, i) => {
      const step = (h: number): number[] => x.map((v, j) => (i === j ? v + h : v))
      expect(g).toBeCloseTo((loglik(step(1e-5)) - loglik(step(-1e-5))) / 2e-5, 5)
    })
  })

  test.each(configurations)('never falls under EM, which ends where the gradient vanishes (%s, %s)', (c, p, s) => {
    const layout = layoutOf(short, 2, p, c, s)
    let parameters = startOf(layout, short)
    let last = Number.NEGATIVE_INFINITY
    let slope = Number.POSITIVE_INFINITY
    // EM crawls where the model is wrong for the series (a level that moves, fitted by the variance alone).
    for (let i = 0; i < 2000 && slope > 1e-4; i++) {
      const at = evaluate(layout, parameters)
      expect(at.logLikelihood).toBeGreaterThan(last - 1e-9)
      last = at.logLikelihood
      slope = Math.max(...gradientOf(layout, at).map((g) => Math.abs(g) / layout.T))
      parameters = mstep(layout, at)
    }
    expect(slope).toBeLessThan(1e-4)
  })
})

describe('markovSwitchingForecaster', () => {
  const { y, regimes } = simulate(400)
  const fitted = T.markovSwitchingForecaster({ order: 1, switchingVariance: true }).fit({ x: y })

  test('finds the regimes it was simulated with', () => {
    const { means, variances, coefficients, transition, path, durations, converged } = fitted.params
    expect(converged).toBe(true)
    expect(means[0]).toBeCloseTo(0, 0)
    expect(means[1]).toBeCloseTo(3, 0)
    expect(Math.sqrt(variances[0] ?? 0)).toBeCloseTo(0.6, 1)
    expect(Math.sqrt(variances[1] ?? 0)).toBeCloseTo(1.2, 1)
    expect(coefficients[0]?.[0]).toBeCloseTo(0.5, 1)
    expect(transition[0]?.[0]).toBeGreaterThan(0.85)
    expect(durations[0]).toBeGreaterThan(7)
    const agree = path.filter((r, t) => r === regimes[t + 1]).length / path.length
    expect(agree).toBeGreaterThan(0.9)
    const regimesOf = fitted.regimes()
    expect(regimesOf.path).toEqual(path)
    expect(regimesOf.smoothed.shape).toEqual([399, 2])
  })

  test('forecasts the mean and spread of every path the regimes can take (against simulation)', () => {
    const p = fitted.params
    const paths = 40000
    const h = 4
    const u = toFlat(uniform(key(7), [paths, h + 1]))
    const z = toFlat(normal(key(8), [paths, h]))
    const values = Array.from({ length: h }, () => new Float64Array(paths))
    const last = y.at(-1) ?? 0
    for (let i = 0; i < paths; i++) {
      let s = (u[i * (h + 1)] ?? 0) < (p.filtered.at(-1)?.[0] ?? 0) ? 0 : 1
      let about = last - (p.means[s] ?? 0)
      for (let k = 0; k < h; k++) {
        s = (u[i * (h + 1) + k + 1] ?? 0) < (p.transition[s]?.[0] ?? 0) ? 0 : 1
        about = (p.coefficients[s]?.[0] ?? 0) * about + Math.sqrt(p.variances[s] ?? 0) * (z[i * h + k] ?? 0)
        ;(values[k] as Float64Array)[i] = (p.means[s] ?? 0) + about
      }
    }
    const f = fitted.forecast(h)
    const spread = toFlat(f.interval?.upper ?? f.mean).map((v, k) => (v - (toFlat(f.mean)[k] ?? 0)) / 1.959964)
    values.forEach((v, k) => {
      const mean = v.reduce((a, b) => a + b, 0) / paths
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / paths)
      expect(toFlat(f.mean)[k]).toBeCloseTo(mean, 1)
      expect(spread[k]).toBeCloseTo(sd, 1)
    })
    expect(f.probabilities.shape).toEqual([h, 2])
  })

  test('steps one iteration at a time and records the parameters and probabilities at each', () => {
    const watched = T.markovSwitchingForecaster().withObservables({ fit: 'all' }).fit({ x: short })
    const logLikelihood = toFlat(watched.observed['solver/logLikelihood'].values)
    expect(logLikelihood.length).toBeGreaterThan(3)
    expect(logLikelihood.at(-1)).toBeCloseTo(watched.params.logLikelihood, 6)
    const means = watched.observed['markov/means'].values.at(-1)
    expect(means && toFlat(means)).toEqual(watched.params.means)
    expect(watched.observed['markov/smoothed'].values.at(-1)?.shape).toEqual([120, 2])
    const session = T.markovSwitchingForecaster().session({ x: short })
    expect(session.advance({ steps: 2 }).t).toBe(2)
    expect(session.advance().status).toBe('converged')
  })

  test('fits with any smooth solver, to the same likelihood', () => {
    const em = T.markovSwitchingForecaster().fit({ x: short }).params.logLikelihood
    const bfgs = T.markovSwitchingForecaster({ solver: { kind: 'bfgs' } }).fit({ x: short }).params.logLikelihood
    expect(bfgs).toBeCloseTo(em, 3)
  })

  test('starts where it is told', () => {
    const { params } = fitted
    const algorithm = T.markovSwitchingAlgorithm(y, { order: 1, switchingVariance: true, start: params })
    // At the fitted parameters there is nothing left to gain.
    expect(algorithm.init(key(0)).objective * 399).toBeCloseTo(-params.logLikelihood, 8)
  })

  test('refuses what it cannot fit', () => {
    expect(() => T.markovSwitchingForecaster({ switchingMean: false }).fit({ x: short })).toThrow(/differ/)
    expect(() => T.markovSwitchingForecaster({ regimes: 3, order: 6 }).fit({ x: short })).toThrow(/states/)
    expect(() => T.markovSwitchingForecaster({ order: 4 }).fit({ x: short.slice(0, 8) })).toThrow(/too few/)
  })
})
