import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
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
