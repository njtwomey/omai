/** A logistic fit reads what its solver did, step by step, through its typed channels. */

import { describe, expect, it } from 'vitest'
import { smoothSolverConfig } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { policies, recorder, startRun } from '../trace/index.ts'
import { linearModel, multinomial, negativeBinomialRegression } from './index.ts'

const x = toArray(normal(key(1), [60, 3])) as number[][]
const noise = toArray(normal(key(4), [60])) as number[]
const y = x.map(([a = 0, b = 0], i) => (2 * a - b + 0.7 * (noise[i] as number) > 0 ? 1 : 0))
const data = { x, y }
const hyper = { family: 'binomial', alpha: 0.01 } as const

describe('linearModel, logistic', () => {
  it('reads the step halvings and gradient norms of IRLS', () => {
    const fitted = linearModel(hyper)
      .withObservables({ fit: { 'solver/halvings': true, 'solver/gradNorm': true } })
      .fit(data)
    const { steps } = fitted.observed['solver/gradNorm']
    expect(steps.shape[0]).toBe(fitted.params.iterations)
    expect(toFlat(fitted.observed['solver/halvings'].steps)).toEqual(toFlat(steps))
    const norms = toFlat(fitted.observed['solver/gradNorm'].values)
    expect(norms.at(-1)).toBeLessThan(1e-10)
    expect(norms.at(-1)).toBeLessThan(norms[0] as number)
  })

  it('reads the line searches and the Hessian shift of Newton', () => {
    const fitted = linearModel({ ...hyper, solver: smoothSolverConfig({ kind: 'newton' }) })
      .withObservables({ fit: { 'solver/lineSearch': true, 'solver/hessianShift': true } })
      .fit(data)
    const searches = fitted.observed['solver/lineSearch'].values
    expect(searches).toHaveLength(fitted.params.iterations)
    expect(searches[0]?.trials.length).toBeGreaterThan(0)
    expect(toFlat(fitted.observed['solver/hessianShift'].values)).toHaveLength(fitted.params.iterations)
  })

  it('records nothing and changes nothing when off', () => {
    const off = linearModel(hyper).fit(data)
    const on = linearModel(hyper).withObservables({ fit: 'all' }).fit(data)
    // Off, the tape has the runs and how they ended, and no records.
    expect(off.run.events.filter((e) => e.type === 'metric' || e.type === 'tensor')).toEqual([])
    expect(off.params).toEqual(on.params)
    // A caller's run sees the solver's own run under the fit's, as before.
    const rec = recorder()
    linearModel(hyper).fit(data, {
      parent: startRun(rec, { name: 'caller', seed: null, config: {} }),
      inner: policies.debug,
    })
    const names = new Set(rec.events.flatMap((e) => (e.type === 'metric' ? [e.name] : [])))
    expect([...names].sort()).toEqual(['change', 'halvings', 'objective'])
  })
})

describe('multinomial, on the slot', () => {
  it('declares the records only in a run that asks for them', () => {
    const paths = (model: ReturnType<typeof multinomial>): string[] =>
      Object.keys(model.session(data, { key: key(2) }).contract).filter((p) => p.startsWith('solver/'))
    expect(paths(multinomial())).toEqual([
      'solver/objective',
      'solver/gradient',
      'solver/gradNorm',
      'solver/step',
      'solver/coefficients',
      'solver/lr',
    ])
    const asked = multinomial().withObservables({ fit: { 'solver/hessianShift': true } })
    expect(paths(asked as ReturnType<typeof multinomial>)).toContain('solver/hessianShift')
  })

  it('reads the line searches of its solver', () => {
    const fitted = multinomial({ alpha: 0.1 })
      .withObservables({ fit: { 'solver/lineSearch': true, 'solver/evaluations': true } })
      .fit(data)
    expect(fitted.observed['solver/lineSearch'].values[0]?.success).toBe(true)
    expect(toFlat(fitted.observed['solver/evaluations'].values).at(-1)).toBeGreaterThan(1)
  })

  it('writes none of them when off', () => {
    const events = multinomial({ alpha: 0.1 }).fit(data).run.events
    expect(events.map((e) => e.type)).toEqual(['run', 'end'])
  })
})

describe('linearModel, the coefficients at each solver step', () => {
  const counts = x.map(([a = 0, b = 0], i) =>
    Math.max(0, Math.round(Math.exp(0.5 * a - 0.2 * b + 0.3 * (noise[i] as number)))),
  )
  const continuous = x.map(([a = 0, b = 0], i) => 2 * a - b + 0.1 * (noise[i] as number))
  const gaussian = { family: 'gaussian', alpha: 0.05 } as const

  const cases: readonly (readonly [string, Parameters<typeof linearModel>[0], readonly number[]])[] = [
    ['IRLS', hyper, y],
    ['IRLS without an intercept', { ...hyper, fitIntercept: false }, y],
    ['Newton', { ...hyper, solver: smoothSolverConfig({ kind: 'newton' }) }, y],
    ['L-BFGS', { ...hyper, solver: smoothSolverConfig({ kind: 'lbfgs' }) }, y],
    ['gradient descent', { ...hyper, solver: smoothSolverConfig({ kind: 'gradientDescent' }) }, y],
    ['the elastic net', { ...hyper, l1Ratio: 0.5 }, y],
    ['a centred penalty', { ...hyper, centre: [1, -1, 0] }, y],
    ['a feature left out', { ...hyper, penaltyFactor: [1, Number.POSITIVE_INFINITY, 1] }, y],
    ['Poisson', { family: 'poisson', alpha: 0.01 }, counts],
    ['the lasso', { ...gaussian, l1Ratio: 1 }, continuous],
    ['the lasso with a free coefficient', { ...gaussian, l1Ratio: 1, penaltyFactor: [0, 1, 1] }, continuous],
    ['a direct solve', gaussian, continuous],
    ['non-negative least squares', { family: 'gaussian', alpha: 0, positive: true }, continuous],
  ]

  it.each(cases)('ends at the fitted ones: %s', (_name, given, target) => {
    const fitted = linearModel(given)
      .withObservables({ fit: { 'solver/coefficients': true, 'solver/intercept': true, 'solver/objective': true } })
      .fit({ x, y: target })
    const coefficients = fitted.observed['solver/coefficients']
    expect(toFlat(coefficients.steps)).toEqual(toFlat(fitted.observed['solver/objective'].steps))
    expect(toFlat(coefficients.values.at(-1) as Tensor)).toEqual(fitted.params.coef)
    expect(toFlat(fitted.observed['solver/intercept'].values).at(-1)).toBe(fitted.params.intercept)
  })

  it('shows the boundary moving step by step', () => {
    const fitted = linearModel(hyper)
      .withObservables({ fit: { 'solver/coefficients': true } })
      .fit(data)
    const { steps, values } = fitted.observed['solver/coefficients']
    expect(values).toHaveLength(toFlat(steps).length)
    expect(values.length).toBeGreaterThan(3)
    expect(toFlat(values[0] as Tensor)).not.toEqual(toFlat(values.at(-1) as Tensor))
  })

  it('does the same for the negative binomial at the dispersion it reports', () => {
    const over = x.map(([a = 0], i) => Math.max(0, Math.round(Math.exp(0.8 * a + 1.2 * (noise[i] as number)))))
    const fitted = negativeBinomialRegression()
      .withObservables({ fit: { 'solver/coefficients': true } })
      .fit({ x, y: over })
    expect(toFlat(fitted.observed['solver/coefficients'].values.at(-1) as Tensor)).toEqual(fitted.params.coef)
  })
})
