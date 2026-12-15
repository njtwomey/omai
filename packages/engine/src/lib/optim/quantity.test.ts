import { describe, expect, it } from 'vitest'
import { square, sub, sum, type Value } from '../tensor/index.ts'
import {
  channels,
  contractSchema,
  metricSeries,
  metricsOfQuantity,
  type Run,
  type RunEvent,
  recorder,
} from '../trace/index.ts'
import * as O from './index.ts'
import { lineSearchContract } from './line-search-algorithms.ts'
import { type SlotState, slotAlgorithm } from './slot.ts'
import { gradientContract, solverContract } from './solvers.ts'

const bowl = (x: Value): Value => sum(square(sub(x, 2)))

const channelsOf = (run: Run): { metrics: Record<string, { description: string; quantity?: string }> } =>
  (run.events.find((e): e is RunEvent => e.type === 'run') as RunEvent).channels as never

describe('the quantities the optimisers declare', () => {
  it('the vector family tags its loss, gradient norm, step and evaluation count in one place', () => {
    const rec = recorder()
    O.bfgs(bowl, [0, 0], { tracer: rec })
    const run = rec.run()
    expect(metricsOfQuantity(run, 'objective')).toEqual(['loss'])
    expect(metricsOfQuantity(run, 'stationarity')).toEqual(['gradNorm'])
    expect(metricsOfQuantity(run, 'evaluations')).toEqual(['nfev'])
    // the method's own accepted step length is a second name for the step, after the shared one
    expect(metricsOfQuantity(run, 'step')).toEqual(['step', 'alpha'])
    expect(metricsOfQuantity(run, 'change')).toEqual([])
    expect(metricsOfQuantity(run, 'evidence')).toEqual([])
    // nothing about the logged values changed: the tagged names are the series on the tape
    for (const name of ['loss', 'gradNorm', 'step', 'nfev'])
      expect(metricSeries(run, name).values.length).toBeGreaterThan(0)
    expect(channelsOf(run).metrics['gradNorm']?.description).toContain('infinity norm')
  })

  it('a method with a stop measure of its own lists it after the shared one', () => {
    const rec = recorder()
    O.lbfgsb(bowl, [0, 0], { tracer: rec })
    expect(metricsOfQuantity(rec.run(), 'stationarity')).toEqual(['gradNorm', 'projectedGradNorm'])
    const sweep = recorder()
    O.coordinateDescent(bowl, [0, 0], { tracer: sweep })
    expect(metricsOfQuantity(sweep.run(), 'change')).toEqual(['maxChange'])
  })

  it('the model on the solver slot tags its gradient norm, and says it is the Euclidean one', () => {
    const algorithm = slotAlgorithm<SlotState>({
      name: 'bowl',
      config: {},
      schema: {
        metrics: { objective: { description: 'the objective', direction: 'lower', quantity: 'objective' } },
        tensors: {},
      },
      problem: { objective: (x: Value) => sum(square(x)), x0: [3, 4] },
      solver: { kind: 'lbfgs' },
      tol: 1e-6,
      view: () => ({}),
      observe: () => ({ metrics: {} }),
    })
    expect(metricsOfQuantity(algorithm.schema ?? channels({}), 'objective')).toEqual(['objective'])
    expect(metricsOfQuantity(algorithm.schema ?? channels({}), 'stationarity')).toEqual(['gradNorm'])
    expect(metricsOfQuantity(algorithm.schema ?? channels({}), 'step')).toEqual(['step'])
    expect(algorithm.schema?.metrics['gradNorm']?.description).toContain('Euclidean norm')
  })

  it('loggedSolver, whichever of its modes, logs by the contract that tags its three paths', () => {
    const schema = contractSchema({ ...solverContract, ...gradientContract })
    expect(metricsOfQuantity(schema, 'objective')).toEqual(['solver/objective'])
    expect(metricsOfQuantity(schema, 'stationarity')).toEqual(['solver/gradNorm'])
    expect(metricsOfQuantity(schema, 'step')).toEqual(['solver/step'])
    // the learning rate is a setting of the step, not the step: it has no tag
    expect('quantity' in (schema.metrics['solver/lr'] ?? {})).toBe(false)
    expect(schema.metrics['solver/gradNorm']?.description).toContain('Euclidean norm')
  })

  it('the line searches tag the line function as their objective', () => {
    expect(metricsOfQuantity(contractSchema(lineSearchContract), 'objective')).toEqual(['ls/phi'])
  })
})
