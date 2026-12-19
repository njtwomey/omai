import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../autodiff/index.ts'
import { generate } from '../data/index.ts'
import { survivalData } from '../datasets/index.ts'
import { linearModel } from '../linear/index.ts'
import { key } from '../random/index.ts'
import { tensor, toFlat, type Value } from '../tensor/index.ts'
import {
  discreteHazard,
  discreteHazardProblem,
  hazardAndSurvival,
  type PersonPeriodRow,
  personPeriod,
} from './person-period.ts'

const logit = (h: number): number => Math.log(h / (1 - h))

describe('personPeriod', () => {
  const breaks = [0, 1, 2, 3]
  const time = [2.5, 1.2, 0.4, 5]
  const event = [1, 0, 1, 0]
  const summary = (rows: readonly PersonPeriodRow[]): number[][] =>
    rows.map((r) => [r.subject, r.interval, r.y, r.weight])

  it('has a row per interval entered with the event in the last, and keeps the interval of a censoring', () => {
    expect(summary(personPeriod(time, event, undefined, breaks))).toEqual([
      [0, 0, 0, 1],
      [0, 1, 0, 1],
      [0, 2, 1, 1],
      [1, 0, 0, 1],
      [1, 1, 0, 1],
      [2, 0, 1, 1],
      // Past the last break: every interval, none with an event.
      [3, 0, 0, 1],
      [3, 1, 0, 1],
      [3, 2, 0, 1],
    ])
  })

  it('drops or half-weights the interval of a censoring', () => {
    expect(
      summary(personPeriod(time, event, undefined, breaks, { censoredRow: 'drop' })).filter((r) => r[0] === 1),
    ).toEqual([[1, 0, 0, 1]])
    expect(
      summary(personPeriod(time, event, undefined, breaks, { censoredRow: 'half' })).filter((r) => r[0] === 1),
    ).toEqual([
      [1, 0, 0, 1],
      [1, 1, 0, 0.5],
    ])
  })

  it('carries the covariates and refuses bad breaks and shapes', () => {
    const rows = personPeriod(
      [0.5, 1.5],
      [1, 1],
      [
        [7, 8],
        [9, 10],
      ],
      [0, 1, 2],
    )
    expect(rows.map((r) => [...r.x])).toEqual([
      [7, 8],
      [9, 10],
      [9, 10],
    ])
    expect(() => personPeriod([1], [1], undefined, [0, 0])).toThrow(/increase/)
    expect(() => personPeriod([1, 2], [1, 1], [[1]], [0, 3])).toThrow(/covariate rows/)
  })
})

describe('discreteHazard without covariates', () => {
  // Interval 0: 6 at risk, 2 events, 1 censored in it; interval 1: 3 at risk, 1 event; interval 2: 2 at risk, 1 event.
  const time = [0.5, 0.7, 0.9, 1.5, 1.8, 2.5, 2.2, 3.5, 3.1]
  const event = [1, 1, 0, 1, 0, 1, 0, 0, 0]

  it('is the logit of the life-table hazard d / n', () => {
    const rows = personPeriod(time, event, undefined, [0, 1, 2, 3])
    const fit = discreteHazard(rows, { intervalRidge: 0 })
    expect(fit.converged).toBe(true)
    // At risk: 9 (2 events), 6 (1 event), 4 (1 event, 1 censored in it).
    for (const [k, h] of [2 / 9, 1 / 6, 1 / 4].entries()) expect(fit.alpha[k]).toBeCloseTo(logit(h), 6)
  })

  it('is the complementary log-log of the life-table hazard under the other link', () => {
    const rows = personPeriod(time, event, undefined, [0, 1, 2, 3])
    const fit = discreteHazard(rows, { link: 'cloglog', intervalRidge: 0 })
    for (const [k, h] of [2 / 9, 1 / 6, 1 / 4].entries())
      expect(fit.alpha[k]).toBeCloseTo(Math.log(-Math.log(1 - h)), 6)
  })

  it('divides the events by the actuarial number at risk when a censored interval has half weight', () => {
    const rows = personPeriod(time, event, undefined, [0, 1, 2, 3], { censoredRow: 'half' })
    const fit = discreteHazard(rows, { intervalRidge: 0 })
    // Interval 0 has one censoring (0.9), interval 1 one (1.8), interval 2 none among those entering with the event row.
    expect(fit.alpha[0]).toBeCloseTo(logit(2 / 8.5), 6)
    expect(fit.alpha[1]).toBeCloseTo(logit(1 / 5.5), 6)
  })

  it('keeps an interval without events finite and its hazard near zero', () => {
    const rows = personPeriod([0.5, 1.5, 2.5], [1, 0, 0], undefined, [0, 1, 2, 3])
    const fit = discreteHazard(rows)
    const { hazard, survival } = hazardAndSurvival(fit, [])
    expect(Number.isFinite(fit.alpha[2])).toBe(true)
    expect(hazard[2]).toBeLessThan(1e-4)
    expect(survival[1]).toBeCloseTo((1 - (hazard[0] ?? 0)) * (1 - (hazard[1] ?? 0)), 14)
  })
})

describe('discreteHazard with covariates', () => {
  const { data } = generate(survivalData, { knobs: { n: 120, features: 2, shape: 1.5 }, key: key(5) })
  const y = toFlat(data.y)
  const time = y.filter((_, i) => i % 2 === 0)
  const event = y.filter((_, i) => i % 2 === 1)
  const breaks = [0, 3, 6, 9, 12]
  const rows = personPeriod(time, event, data.x, breaks)

  it('stops where the gradient of its objective is zero, for both links', () => {
    for (const link of ['logit', 'cloglog'] as const) {
      const options = { link, ridge: 0.01 }
      const fit = discreteHazard(rows, options)
      expect(fit.converged).toBe(true)
      const problem = discreteHazardProblem(rows, options)
      const g = toFlat(valueAndGrad(problem.objective)(tensor([...fit.alpha, ...fit.beta])).grad as Value)
      expect(Math.max(...g.map(Math.abs))).toBeLessThan(1e-7)
    }
  })

  it('agrees with the binomial linear model on interval indicators and the covariates', () => {
    const fit = discreteHazard(rows, { intervalRidge: 0 })
    const intervals = breaks.length - 1
    const design = rows.map((r) => [...Array.from({ length: intervals }, (_, k) => (k === r.interval ? 1 : 0)), ...r.x])
    const reference = linearModel({ family: 'binomial', alpha: 0, fitIntercept: false, maxIterations: 100 }).fit({
      x: design,
      y: rows.map((r) => r.y),
    })
    const coef = [...reference.params.coef]
    for (const [j, c] of [...fit.alpha, ...fit.beta].entries()) expect(c).toBeCloseTo(coef[j] ?? Number.NaN, 4)
  })

  it('shrinks the covariate coefficients with the ridge but not the interval effects', () => {
    const plain = discreteHazard(rows)
    const shrunk = discreteHazard(rows, { ridge: 1 })
    expect(Math.hypot(...shrunk.beta)).toBeLessThan(Math.hypot(...plain.beta))
    expect(shrunk.alpha.length).toBe(4)
  })
})
