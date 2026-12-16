/** What the integrators and filters of `dynamics` write to the tape, and where their runs end by their own count. */

import { describe, expect, it } from 'vitest'
import { add, mul, sum, tensor } from '../tensor/index.ts'
import { type EndEvent, type MetricEvent, policies, recorder, runAlgorithm, type TensorEvent } from '../trace/index.ts'
import { emAlgorithm } from './filtering/em.ts'
import { kalmanFilterAlgorithm } from './filtering/kalman.ts'
import { logisticMap, orbitAlgorithm } from './maps.ts'
import { continuationAlgorithm } from './nonlinear.ts'
import { flowAlgorithm } from './ode/flow.ts'
import { separableHamiltonian, symplecticAlgorithm } from './ode/symplectic.ts'

const series = (rec: ReturnType<typeof recorder>, name: string): number[] =>
  rec
    .run()
    .events.filter((e): e is MetricEvent => e.type === 'metric' && e.name === name)
    .map((e) => e.value)
const tensors = (rec: ReturnType<typeof recorder>, name: string): TensorEvent[] =>
  rec.run().events.filter((e): e is TensorEvent => e.type === 'tensor' && e.name === name)
const endOf = (rec: ReturnType<typeof recorder>): EndEvent => rec.run().events.at(-1) as EndEvent

const model = { F: [[1]], H: [[1]], Q: [[1]], R: [[1]], x0: [0], P0: [[1]] }
const states = { ...policies.minimal, metrics: true, tensors: true, roles: ['state' as const] }

describe('the bare integrator', () => {
  it('records the time and the state when the caller says nothing about what to log', () => {
    const rec = recorder()
    const alg = flowAlgorithm((_t, y) => mul(y, -1), [1, 2], { dt: 0.1, steps: 3 })
    runAlgorithm(alg, { maxSteps: 10, tracer: rec, policy: states })
    expect(series(rec, 't')).toHaveLength(4)
    expect(tensors(rec, 'y')[0]?.shape).toEqual([2])
  })

  it('leaves the tape to a caller that does', () => {
    const rec = recorder()
    const alg = flowAlgorithm((_t, y) => y, [1], { dt: 0.1, steps: 2, observe: () => {} })
    runAlgorithm(alg, { maxSteps: 10, tracer: rec, policy: states })
    expect(series(rec, 't')).toEqual([])
    expect(tensors(rec, 'y')).toEqual([])
  })
})

describe('runs that have their own number of steps end there', () => {
  it('the Kalman filter ends with its observations, with no innovation where one is missing', () => {
    const rec = recorder()
    const { algorithm } = kalmanFilterAlgorithm(model, [[1], [Number.NaN], [2]])
    const run = runAlgorithm(algorithm, { maxSteps: 30, tracer: rec })
    expect([run.status, run.steps]).toEqual(['completed', 3])
    expect(endOf(rec).reason).toBe('all 3 observations filtered')
    expect(series(rec, 'nis')).toHaveLength(2)
  })

  it('the orbit, the continuation and the symplectic integrator', () => {
    const orbit = runAlgorithm(orbitAlgorithm(logisticMap(3), [0.2], { n: 4, transient: 2 }).algorithm, {
      maxSteps: 30,
    })
    expect([orbit.status, orbit.steps]).toEqual(['completed', 6])
    const branch = continuationAlgorithm((x, p) => add(mul(x, x), p), [-1], -1, { steps: 3 }).algorithm
    expect(runAlgorithm(branch, { maxSteps: 30 }).steps).toBe(3)
    const sho = separableHamiltonian((q) => mul(sum(mul(q, q)), 0.5))
    const leap = runAlgorithm(symplecticAlgorithm(sho, [1], [0], [0, 1], { dt: 0.1 }).algorithm, { maxSteps: 30 })
    expect([leap.status, leap.steps]).toEqual(['completed', 10])
  })

  it('a symplectic run that blows up ends diverged', () => {
    const stiff = separableHamiltonian((q) => mul(sum(mul(q, q)), 1e200))
    const { algorithm } = symplecticAlgorithm(stiff, tensor([1]), tensor([0]), [0, 10], { dt: 1 })
    expect(runAlgorithm(algorithm, { maxSteps: 30 }).status).toBe('diverged')
  })
})

describe('the value a stop test reads', () => {
  it('EM records the relative change of its log likelihood, from the second pass', () => {
    const rec = recorder()
    const run = runAlgorithm(
      emAlgorithm(model, [[1], [2], [1.5], [1.7]], { tol: 1e-3, learn: { F: false, H: false } }),
      {
        maxSteps: 100,
        tracer: rec,
      },
    )
    expect(run.status).toBe('converged')
    expect(series(rec, 'change')).toHaveLength(run.steps - 1)
    expect(series(rec, 'change').at(-1)).toBeLessThanOrEqual(1e-3)
    expect(series(rec, 'logLikelihood').every((v) => Number.isFinite(v))).toBe(true)
  })
})
