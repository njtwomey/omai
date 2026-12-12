import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { survivalData } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { aft, aftData, concordanceIndex, coxData, coxLoss, coxLossPlan, coxPh } from '../survival/index.ts'
import { tensor, toFlat } from '../tensor/index.ts'
import { gradientBoostingSurvival } from './gradient-boosting.ts'

const planted = (n: number, features: number, seed: number) => {
  const { data } = generate(survivalData, { knobs: { n, features, shape: 1.5, censoring: 0.03 }, key: key(seed) })
  const y = toFlat(data.y)
  return {
    x: data.x,
    y: data.y,
    time: y.filter((_, i) => i % 2 === 0),
    event: y.filter((_, i) => i % 2 === 1),
  }
}

// One binary covariate: both the tree and the model of the likelihood depend on it through two numbers only.
const binary = () => {
  const d = planted(80, 1, 4)
  const x = toFlat(d.x).map((v) => (v > 0 ? 1 : 0))
  return { x: x.map((v) => [v]), flat: x, time: d.time, event: d.event, y: d.y }
}

describe('gradientBoostingSurvival with the Cox loss', () => {
  it('reaches the Cox maximum-likelihood coefficient of a binary covariate', () => {
    const d = binary()
    const fitted = gradientBoostingSurvival({ nEstimators: 80, learningRate: 0.5, maxDepth: 1, minSamplesLeaf: 1 }).fit(
      {
        x: d.x,
        y: d.y,
      },
    )
    const scores = toFlat(fitted.predict([[0], [1]]))
    const reference = coxPh(coxData(d.time, d.event, d.x), { ties: 'breslow' })
    expect((scores[1] ?? 0) - (scores[0] ?? 0)).toBeCloseTo(reference.beta[0] ?? Number.NaN, 3)
  })

  it('lowers the partial-likelihood loss and ranks a planted cohort', () => {
    const d = planted(100, 2, 7)
    const fitted = gradientBoostingSurvival({ nEstimators: 25, maxDepth: 2, minSamplesLeaf: 5 }).fit({ x: d.x, y: d.y })
    const risk = toFlat(fitted.predict(d.x))
    const plan = coxLossPlan(d.time, d.event)
    const before = toFlat(coxLoss(tensor(risk.map(() => 0)), plan))[0] ?? Number.NaN
    const after = toFlat(coxLoss(tensor(risk), plan))[0] ?? Number.NaN
    expect(after).toBeLessThan(before - 0.05)
    expect(concordanceIndex(d.time, d.event, risk).concordance).toBeGreaterThan(0.6)
    expect(fitted.score?.({ x: d.x, y: d.y })).toBeCloseTo(concordanceIndex(d.time, d.event, risk).concordance, 12)
  })

  it('predicts survival curves from the Breslow baseline of the final scores', () => {
    const d = planted(60, 2, 9)
    const fitted = gradientBoostingSurvival({ nEstimators: 10, maxDepth: 2 }).fit({ x: d.x, y: d.y })
    const times = [1e-6, 2, 5, 10, 1000]
    const curves = toFlat(fitted.predictSurvival?.(d.x, times) ?? tensor([]))
    expect(curves.length).toBe(60 * 5)
    for (let i = 0; i < 60; i++) {
      expect(curves[i * 5]).toBe(1)
      for (let j = 1; j < 5; j++) expect(curves[i * 5 + j]).toBeLessThanOrEqual((curves[i * 5 + j - 1] ?? 0) + 1e-15)
    }
    // A higher score means a lower survival at every time.
    const risk = toFlat(fitted.predict(d.x))
    const high = risk.indexOf(Math.max(...risk))
    const low = risk.indexOf(Math.min(...risk))
    expect(curves[high * 5 + 3]).toBeLessThanOrEqual(curves[low * 5 + 3] ?? 0)
  })
})

describe('gradientBoostingSurvival with an accelerated-failure-time loss', () => {
  it('reaches the maximum-likelihood locations of a binary covariate at the fitted scale', () => {
    const d = binary()
    const reference = aft(aftData(d.time, d.event, d.x), { distribution: 'lognormal' })
    const fitted = gradientBoostingSurvival({
      loss: 'aft_normal',
      sigma: reference.scale,
      nEstimators: 80,
      learningRate: 0.5,
      maxDepth: 1,
      minSamplesLeaf: 1,
    }).fit({ x: d.x, y: d.y })
    // The median of a log-normal time is exp(location).
    const median = toFlat(fitted.predict([[0], [1]]))
    expect(Math.log(median[0] ?? 1)).toBeCloseTo(reference.intercept, 3)
    expect(Math.log(median[1] ?? 1)).toBeCloseTo(reference.intercept + (reference.beta[0] ?? 0), 3)
  })

  for (const loss of ['aft_normal', 'aft_logistic', 'aft_extreme'] as const) {
    it(`has survival one half at the median time (${loss})`, () => {
      const d = planted(50, 2, 3)
      const fitted = gradientBoostingSurvival({ loss, nEstimators: 8, maxDepth: 2 }).fit({ x: d.x, y: d.y })
      const medians = toFlat(fitted.predict(d.x))
      const s = fitted.predictSurvival
      for (const i of [0, 7, 30]) {
        const row = [toFlat(d.x).slice(i * 2, i * 2 + 2)]
        expect(toFlat(s?.(row, [medians[i] ?? 1]) ?? tensor([]))[0]).toBeCloseTo(0.5, 10)
      }
    })
  }
})

describe('gradientBoostingSurvival validation', () => {
  it('needs a target of time and event and a positive scale', () => {
    const d = planted(20, 1, 1)
    expect(() => gradientBoostingSurvival().fit({ x: d.x, y: d.time })).toThrow(/targets \[n, 2\]/)
    expect(() => gradientBoostingSurvival({ loss: 'aft_normal', sigma: 0 }).fit({ x: d.x, y: d.y })).toThrow(/sigma/)
  })
})

describe('mean leaves and the stage before the first', () => {
  const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
  const y = [
    [9, 1],
    [8, 0],
    [7, 1],
    [6, 1],
    [4, 0],
    [3, 1],
    [2, 1],
    [1, 1],
  ]

  it('sets each leaf to the mean martingale residual, not a Newton step', () => {
    const one = { nEstimators: 1, maxDepth: 1, learningRate: 1 }
    const fit = gradientBoostingSurvival({ ...one, leaves: 'mean' }).fit({ x, y })
    // With learning rate one the score of a row is the value of its leaf.
    const scores = toFlat(fit.decisionFunction(x))
    // The martingale residuals at score zero: the event indicator less the Breslow cumulative hazard at the row's time.
    const residual = y.map(([time = 0, event = 0]) => {
      let hazard = 0
      for (const [s = 0, d = 0] of y) if (d === 1 && s <= time) hazard += 1 / y.filter(([r = 0]) => r >= s).length
      return event - hazard
    })
    for (const value of new Set(scores)) {
      const rows = scores.flatMap((s, i) => (s === value ? [i] : []))
      expect(value).toBeCloseTo(rows.reduce((a, i) => a + (residual[i] ?? 0), 0) / rows.length, 10)
    }
    const newton = toFlat(gradientBoostingSurvival(one).fit({ x, y }).decisionFunction(x))
    expect(scores).not.toEqual(newton)
    // The mean of the residuals over all rows is zero, so the leaf means balance.
    expect(scores.reduce((a, v) => a + v, 0)).toBeCloseTo(0, 10)
  })

  it('gives the initial constant as row zero when asked', () => {
    const fit = gradientBoostingSurvival({ nEstimators: 3, maxDepth: 1 }).fit({ x, y })
    const staged = fit.stagedDecisionFunction(x, { includeInit: true })
    expect(staged).toHaveLength(4)
    expect(Array.from(staged[0] ?? [])).toEqual(x.map(() => 0))
    expect(Array.from(staged[3] ?? [])).toEqual(toFlat(fit.decisionFunction(x)))
    expect(fit.stagedDecisionFunction(x)).toEqual(staged.slice(1))
  })
})
