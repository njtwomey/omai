import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { survivalData } from '../datasets/index.ts'
import { key } from '../random/index.ts'
import { take } from '../tensor/index.ts'
import { coxData, coxPh } from './cox.ts'
import { coxRegression } from './cox-regression.ts'

// Two covariates, ten subjects, two of them censored.
const data = {
  x: [
    [0.1, 1],
    [0.8, 0],
    [0.3, 1],
    [1.5, 0],
    [1.1, 1],
    [2, 0],
    [0.4, 0],
    [1.7, 1],
    [0.9, 0],
    [1.3, 1],
  ],
  time: [5, 2, 6, 1, 3, 1.5, 7, 2.5, 4, 3.5],
  event: [1, 1, 0, 1, 1, 1, 1, 0, 1, 1],
}

describe('coxRegression solver slot', () => {
  it('takes a solver named by its kind alone, its other knobs at their defaults, and finds the same optimum', () => {
    const newton = coxRegression().fit(data).params.coef
    const lbfgs = coxRegression({ solver: { kind: 'lbfgs' } }).fit(data).params.coef
    for (const [j, c] of newton.entries()) expect(lbfgs[j]).toBeCloseTo(c, 4)
  })

  it('counts the steps of its solver as its iterations, as coxPh does, not the objective evaluations', () => {
    for (const solver of [{ kind: 'newton' }, { kind: 'bfgs' }]) {
      const est = coxRegression({ solver })
      const s = est.session(data, { key: key(0) })
      s.advance()
      expect(est.fit(data).params.iterations, solver.kind).toBe(s.t)
    }
    const ph = coxPh(coxData(data.time, data.event, data.x))
    expect(coxRegression().fit(data).params.iterations).toBe(ph.iterations)
  })

  it('takes one through with as well', () => {
    const bfgs = coxRegression().with({ solver: { kind: 'bfgs' } })
    expect(bfgs.fit(data).params.coef.length).toBe(2)
  })

  it('shows the solver completed in its hyperparameters, as the session completes its configuration', () => {
    expect(coxRegression({ solver: { kind: 'lbfgs' } }).hyper.solver).toMatchObject({ kind: 'lbfgs', memory: 10 })
    expect(coxRegression().with({ solver: { kind: 'bfgs' } }).hyper.solver).toMatchObject({
      kind: 'bfgs',
      damped: false,
    })
  })
})

describe('coxRegression on late entry, against the truth of survivalData', () => {
  // A constant hazard of 0.1 at covariates zero, entries uniform on [0, 8]: the baseline cumulative hazard is 0.1 t.
  const { data, truth } = generate(survivalData, {
    knobs: { n: 1500, features: 2, shape: 1, entry: 8, censoring: 0.05 },
    key: key(1),
  })
  const time = take(data.y, 0, 1)
  const event = take(data.y, 1, 1)
  const entry = take(data.y, 2, 1)
  const at = (f: ReturnType<ReturnType<typeof coxRegression>['fit']>, t: number): number => {
    const b = f.params.baseline[0]
    return b?.cumulativeHazard[b.time.findLastIndex((s) => s <= t)] ?? Number.NaN
  }

  it('recovers the coefficients and the baseline hazard when told the entry times, and not without them', () => {
    const told = coxRegression().fit({ x: data.x, time, event, entry })
    const naive = coxRegression().fit({ x: data.x, time, event })
    for (const [j, b] of (truth.extra?.coefficients ?? []).entries()) {
      expect(Math.abs((told.params.coef[j] ?? 0) - b)).toBeLessThan(0.1)
    }
    const h5 = truth.extra?.baselineCumulativeHazard?.(5) ?? Number.NaN
    expect(h5).toBeCloseTo(0.5, 12)
    expect(Math.abs(at(told, 5) - h5)).toBeLessThan(0.05)
    // assumed watched from time 0, the early risk sets are too large and the hazard comes out far too low
    expect(at(naive, 5)).toBeLessThan(0.6 * h5)
  })
})
