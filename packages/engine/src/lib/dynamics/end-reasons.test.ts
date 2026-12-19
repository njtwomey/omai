/**
 * The runs of dynamics that end `completed` by their own rule (a count, a terminal event, a capture) say why
 * (observability audit D-F03): the integrator's own words for `solveIvp`, the step or sample count for the loops, the
 * horizon for a captured ray. A run that ran out of the caller's budget is still worded by the runner, and one that
 * diverged by its default.
 *
 * An end reached by the run's own count is `completed`, and `converged` is kept for a stop test that fired (D-F02).
 */

import { describe, expect, it } from 'vitest'
import { cases } from '../../testing/observables-dynamics-cases.ts'
import { add, mul, neg, sum, tensor, type Value } from '../tensor/index.ts'
import { type EndEvent, type RunStatus, recorder, runAlgorithm, session } from '../trace/index.ts'
import { celestial, control, filtering, ode } from './index.ts'
import { continuationAlgorithm } from './nonlinear.ts'

const row = (id: string): (typeof cases)[number] => {
  const found = cases.find((c) => c.id === id)
  if (found === undefined) throw new Error(`no case ${id}`)
  return found
}

/** The end event of the main run of a row of the observability table. */
function endOf(id: string): EndEvent {
  const c = row(id)
  const subject = c.subject
  if (subject.type === 'algorithm') {
    const rec = recorder()
    runAlgorithm(subject.make(), { maxSteps: c.steps, seed: 0, tracer: rec })
    return rec.run().events.at(-1) as EndEvent
  }
  if (subject.type !== 'method') throw new Error(`${id}: unexpected subject`)
  const options = {
    mode: 'eager' as const,
    steps: c.steps,
    seed: 0,
    ...(subject.config === undefined ? {} : { config: subject.config }),
  }
  return session(subject.make(), options).run().events.at(-1) as EndEvent
}

const lastStep = 'the last of 8 steps was taken'
const reasons = [
  // The integrator on a flow, and the methods built on it.
  ['flowAlgorithm', 'completed', lastStep],
  ['kuramotoAlgorithm', 'completed', lastStep],
  ['restrictedThreeBodyAlgorithm', 'completed', lastStep],
  ['mracAlgorithm', 'completed', lastStep],
  ['nBodyAlgorithm', 'completed', lastStep],
  ['nBodyAlgorithm:close', 'completed', lastStep],
  ['rlsAlgorithm', 'completed', 'the last of 4 samples was used'],
  ['conservationLawAlgorithm', 'completed', 'the end time 0.05 was reached'],
  // solveIvp passes on the message its state holds (scipy's words).
  ['solveIvpAlgorithm', 'completed', 'The solver successfully reached the end of the integration interval.'],
  ['solveIvpAlgorithm:events', 'completed', 'A termination event occurred.'],
  ['lightRayAlgorithm:captured', 'completed', 'the ray was captured: it crossed the horizon at r = 2'],
] as const satisfies readonly (readonly [string, RunStatus, string])[]

describe('a run that ends by its own rule says why', () => {
  it.each(reasons)('%s ends %s: %s', (id, status, reason) => {
    expect(endOf(id)).toMatchObject({ status, reason })
  })

  it('a ray that returns to the start radius says it escaped', () => {
    const rec = recorder()
    runAlgorithm(celestial.lightRayAlgorithm(1, 8), { maxSteps: 20000, seed: 0, tracer: rec })
    expect(rec.run().events.at(-1)).toMatchObject({
      status: 'completed',
      reason: 'the ray escaped: it returned to the start radius 1600',
    })
  })

  it('a solveIvp that gives up ends failed with the integrator’s message', () => {
    const failure = row('solveIvpAlgorithm').failure?.make()
    if (failure === undefined) throw new Error('no failure fixture')
    const rec = recorder()
    runAlgorithm(failure, { maxSteps: 30, seed: 0, tracer: rec })
    expect(rec.run().events.at(-1)).toMatchObject({ status: 'failed', reason: 'rk45: 50 consecutive step rejections' })
  })

  it('a run that runs out of the caller’s budget is worded by the runner, not by the algorithm', () => {
    const rec = recorder()
    const decay = ode.flowAlgorithm((_t, y) => neg(y), tensor([1]), { dt: 0.1, steps: 8 })
    runAlgorithm(decay, { maxSteps: 3, seed: 0, tracer: rec })
    expect(rec.run().events.at(-1)).toMatchObject({
      status: 'completed',
      steps: 3,
      reason: 'maximum number of iterations (3) reached',
    })
  })
})

const observed = 'the last of 5 observations was filtered'
// The runs that end on their own count, not on a test: each said `converged` before D-F02.
const counted = [
  ['heatAlgorithm', 'the end time 0.05 was reached'],
  ['heat1dAlgorithm', 'the end time 0.05 was reached'],
  ['wave1dAlgorithm', 'the end time 0.25 was reached'],
  ['advection1dAlgorithm', 'the end time 0.25 was reached'],
  ['fokkerPlanckAlgorithm', 'the end time 0.25 was reached'],
  ['heatFemAlgorithm', 'the end time 0.05 was reached'],
  ['spectralEtdrk4Algorithm', 'the end time 0.5 was reached'],
  ['pidLoopAlgorithm', 'the end time 0.5 was reached'],
  ['relayAutotuneAlgorithm', 'the end time 0.5 was reached'],
  ['recedingHorizonAlgorithm', 'the last of 3 steps was taken'],
  ['extendedKalmanAlgorithm', observed],
  ['unscentedKalmanAlgorithm', observed],
  ['ensembleKalmanAlgorithm', observed],
  ['bootstrapParticleAlgorithm', observed],
  ['auxiliaryParticleAlgorithm', observed],
  ['bocpdAlgorithm', 'the last of 8 observations was filtered'],
  ['peltAlgorithm', 'the last of 7 candidate ends was solved'],
  ['binarySegmentationAlgorithm', 'the number of changepoints asked for (2) was reached'],
] as const satisfies readonly (readonly [string, string])[]

describe('a run that ends on its own count is completed, not converged', () => {
  it.each(counted)('%s ends completed: %s', (id, reason) => {
    expect(endOf(id)).toMatchObject({ status: 'completed', reason })
  })

  it('binary segmentation under a penalty ends on a test: converged', () => {
    const y = [0, 0, 0, 0, 5, 5, 5, 5]
    const run = runAlgorithm(filtering.binarySegmentationAlgorithm(y, { penalty: 1 }), { maxSteps: 20 })
    expect([run.status, run.state.bkps]).toEqual(['converged', [4, 8]])
  })

  it('binary segmentation that cannot split further says so', () => {
    const rec = recorder()
    const alg = filtering.binarySegmentationAlgorithm([0, 0, 5, 5], { changepoints: 3 })
    runAlgorithm(alg, { maxSteps: 20, tracer: rec })
    expect(rec.run().events.at(-1)).toMatchObject({
      status: 'completed',
      reason: 'no segment can be split further: 1 of the 3 changepoints asked for were found',
    })
  })

  it.each(['solveBvpAlgorithm', 'keplerAlgorithm', 'pontryaginAlgorithm'])('%s stops on a test: converged', (id) => {
    expect(endOf(id).status).toBe('converged')
  })
})

describe('a run that reaches its own limit ends completed, not stopped', () => {
  it('a branch of equilibria that leaves the parameter range asked for', () => {
    const rec = recorder()
    const branch = continuationAlgorithm((x, p) => add(mul(x, x), p), [-1], -1, { steps: 40, pRange: [-1.5, -0.8] })
    runAlgorithm(branch.algorithm, { maxSteps: branch.steps, tracer: rec })
    expect(rec.run().events.at(-1)).toMatchObject({
      status: 'completed',
      steps: 5,
      reason: 'the parameter left the range asked for',
    })
  })

  it('an iLQR whose regularisation is at its maximum', () => {
    const model = {
      stateSize: 1,
      actionSize: 1,
      dynamics: (x: Value, u: Value) => add(x, u),
      cost: (x: Value, u: Value) => add(sum(mul(x, x), -1), sum(mul(u, u), -1)),
    }
    const rec = recorder()
    runAlgorithm(control.ilqrAlgorithm(model, [1], { horizon: 5, mu: 2, muMax: 1 }), { maxSteps: 30, tracer: rec })
    expect(rec.run().events.at(-1)).toMatchObject({
      status: 'completed',
      reason: 'the regularisation reached its maximum',
    })
  })
})
