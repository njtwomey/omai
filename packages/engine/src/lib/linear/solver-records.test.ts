/** A logistic fit reads what its solver did, step by step, through its typed channels. */

import { describe, expect, it } from 'vitest'
import { smoothSolverConfig } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { recorder } from '../trace/index.ts'
import { linearModel, multinomial } from './index.ts'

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
    expect(off.run.events).toEqual([])
    expect(off.params).toEqual(on.params)
    // A caller's tracer sees the solver's own run, as before.
    const rec = recorder()
    linearModel(hyper).fit(data, { tracer: rec })
    const names = new Set(rec.events.flatMap((e) => (e.type === 'metric' ? [e.name] : [])))
    expect([...names].sort()).toEqual(['change', 'halvings', 'objective'])
  })
})

describe('multinomial, on the slot', () => {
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
