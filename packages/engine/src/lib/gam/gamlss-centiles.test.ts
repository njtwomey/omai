/**
 * GAMLSS centile curves and the generalised Akaike criterion: the centiles of a normal fit are the fitted mean plus the
 * normal quantile times the fitted scale, the centiles of a Box-Cox Cole-Green fit are the quantiles of the family at
 * the fitted parameters and track the centiles of the CDC chart the data were drawn from, the criterion is the deviance
 * plus k times the effective degrees of freedom and prefers a smooth scale on data whose spread grows, and the
 * Rigby-Stasinopoulos cycles log their smoothing parameters one by one.
 */

import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { growthCurves } from '../datasets/index.ts'
import { boxCoxColeGreen, families } from '../dists/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { key, normal } from '../random/index.ts'
import { arange, item, tensor, toArray, toFlat } from '../tensor/index.ts'
import { policies, recorder, runAlgorithm, tensorSeries } from '../trace/index.ts'
import {
  centiles,
  extendedModel,
  fitGamlss,
  GAMLSS_DEFAULTS,
  gaic,
  gamlssAlgorithm,
  predictExtended,
  s,
} from './index.ts'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))

describe('centiles and gaic of a normal fit', () => {
  const n = 100
  const x = Array.from(toFlat(arange(n)), (i) => [(i + 0.5) / n])
  const z = flat(normal(key(3), [n]))
  // The spread grows fivefold across the range.
  const y = x.map((r, i) => Math.sin(2 * Math.PI * (r[0] ?? 0)) + Math.exp(-1.6 + 1.6 * (r[0] ?? 0)) * (z[i] ?? 0))
  const family = families.gamlssExtended('normal')
  const smooth = extendedModel(x, y, family, [[s(0, { k: 8 })], [s(0, { k: 4 })]])
  const constant = extendedModel(x, y, family, [[s(0, { k: 8 })], []])
  const fit = fitGamlss(smooth)
  const flatFit = fitGamlss(constant)
  const grid = [[0.1], [0.4], [0.7], [0.95]]

  it('are the fitted mean plus the normal quantile times the fitted scale', () => {
    const levels = [0.025, 0.5, 0.9]
    const got = toArray(centiles(smooth, fit, grid, levels)) as number[][]
    const [mu, sigma] = predictExtended(smooth, fit, grid).parameters
    expect(got.length).toBe(4)
    got.forEach((row, i) => {
      levels.forEach((p, j) => {
        expect(row[j]).toBeCloseTo((mu?.[i] ?? 0) + item(ndtri(p)) * (sigma?.[i] ?? 0), 10)
      })
    })
    // The fitted spread grows with x, so the band between two centiles widens.
    const width = got.map((row) => (row[2] ?? 0) - (row[0] ?? 0))
    expect(width[3]).toBeGreaterThan(2 * (width[0] ?? 0))
    expect(() => centiles(smooth, fit, grid, [1])).toThrow(/not in/)
  })

  it('has a criterion that is the deviance plus k times the effective degrees of freedom', () => {
    for (const k of [0, 2, Math.log(n)]) expect(gaic(fit, k)).toBeCloseTo(fit.globalDeviance + k * fit.state.edf, 10)
    expect(gaic(fit, 0)).toBeCloseTo(-2 * fit.state.logLik, 10)
    expect(gaic(fit)).toBe(gaic(fit, 2))
    // A model with more flexibility fits better (smaller deviance) and costs more degrees of freedom.
    expect(fit.state.edf).toBeGreaterThan(flatFit.state.edf)
    expect(fit.globalDeviance).toBeLessThan(flatFit.globalDeviance)
  })

  it('prefers the smooth scale by AIC when the spread grows', () => {
    expect(gaic(fit, 2)).toBeLessThan(gaic(flatFit, 2))
  })
})

describe('centiles of a Box-Cox Cole-Green fit to a CDC growth chart sample', () => {
  const { data, truth } = generate(growthCurves, { knobs: { n: 150, measure: 'stature', sex: 'female' }, key: key(1) })
  const ages = flat(data.x).map((a) => [a / 12])
  const y = flat(data.y)
  const model = extendedModel(ages, y, families.gamlssExtended('bccg'), [[s(0, { k: 6 })], [s(0, { k: 3 })], []])
  const fit = fitGamlss(model, { ...GAMLSS_DEFAULTS, method: 'fixed', sp: [1, 1], maxIterations: 60 })
  const grid = [[3], [8], [14], [19]]
  const levels = [0.03, 0.5, 0.97]

  it('are the quantiles of the family at the fitted parameters', () => {
    const got = toArray(centiles(model, fit, grid, levels)) as number[][]
    const [m, sg, nu] = predictExtended(model, fit, grid).parameters
    got.forEach((row, i) => {
      const want = flat(boxCoxColeGreen(m?.[i] ?? 1, sg?.[i] ?? 1, nu?.[i] ?? 0).ppf(tensor(levels)))
      row.forEach((v, j) => {
        expect(v).toBeCloseTo(want[j] ?? 0, 8)
      })
    })
  })

  it('follow the centile curves of the chart the sample was drawn from', () => {
    const got = toArray(centiles(model, fit, grid, levels)) as number[][]
    levels.forEach((p, j) => {
      const want = flat(truth.quantile?.(tensor(grid.map((r) => [(r[0] ?? 0) * 12])), p) ?? tensor([]))
      got.forEach((row, i) => {
        expect(Math.abs((row[j] ?? 0) / (want[i] ?? 1) - 1)).toBeLessThan(0.08)
      })
    })
    // Centiles are ordered at every age.
    for (const row of got) expect(row[0]).toBeLessThan(row[1] ?? 0)
  })
})

describe('local maximum likelihood in the Rigby-Stasinopoulos cycles', () => {
  const n = 60
  const x = Array.from(toFlat(arange(n)), (i) => [(i + 0.5) / n])
  const z = flat(normal(key(5), [n]))
  // The mean is a sine and the log spread is a straight line, so the scale's smooth should be penalised to a line.
  const y = x.map((r, i) => Math.sin(2 * Math.PI * (r[0] ?? 0)) + Math.exp(-1.4 + 1.2 * (r[0] ?? 0)) * (z[i] ?? 0))
  const model = extendedModel(x, y, families.gamlssExtended('normal'), [[s(0, { k: 7 })], [s(0, { k: 4 })]])

  it('chooses the smoothing parameters of each block on every cycle and ends where the joint choice does', () => {
    const rec = recorder()
    const alg = gamlssAlgorithm(model, { ...GAMLSS_DEFAULTS, mode: 'rs' })
    const run = runAlgorithm(alg, { maxSteps: 100, tracer: rec, policy: policies.teaching })
    expect(run.state.converged).toBe(true)
    const cycles = tensorSeries(rec.run(), 'extended/logLambda').map((e) => flat(tensor(e.values as number[])))
    expect(cycles.length).toBe(run.state.iteration)
    // The first cycle moves the mean's parameter off its start, and the last two cycles agree.
    const first = cycles[0] ?? []
    const last = cycles.at(-1) ?? []
    const before = cycles.at(-2) ?? []
    expect(first.length).toBe(2)
    expect(Math.abs((first[0] ?? 0) - (last[0] ?? 0))).toBeGreaterThan(0)
    last.forEach((v, r) => {
      expect(Math.abs(v - (before[r] ?? 0))).toBeLessThan(0.05)
    })
    // The mean's smoothing parameter agrees with the joint (Laplace) choice, and both penalise the scale's wiggle away.
    const joint = fitGamlss(model)
    expect(Math.abs((last[0] ?? 0) - (joint.state.logLambda[0] ?? 0))).toBeLessThan(1.5)
    expect(last[1]).toBeGreaterThan(5)
    expect(joint.state.logLambda[1]).toBeGreaterThan(5)
  })
})
