import { describe, expect, it } from 'vitest'
import { rosen } from '../../../testing/optim-problems.ts'
import { log, square, sub, sum, type Value } from '../../tensor/index.ts'
import { type EndEvent, type Run, type RunEvent, recorder } from '../../trace/index.ts'
import * as O from '../index.ts'

const bowl = (x: Value): Value => sum(square(sub(x, 2)))

const endOf = (run: Run): EndEvent => run.events.find((e): e is EndEvent => e.type === 'end') as EndEvent
const configOf = (run: Run): Record<string, unknown> =>
  (run.events.find((e): e is RunEvent => e.type === 'run') as RunEvent).config as Record<string, unknown>

describe('the vector methods say why they stopped', () => {
  it('BFGS names the gradient test with its value and tolerance, and the run event holds the tolerances in force', () => {
    const rec = recorder()
    const r = O.bfgs(bowl, [0, 0], { tracer: rec })
    const end = endOf(rec.run())
    expect(end.status).toBe('converged')
    expect(end.reason).toMatch(/^gradient norm below tolerance \(\S+ against 0\.00001\)$/)
    expect(end.summary['stopTolerance']).toBe(1e-5)
    expect(end.summary['stopValue']).toBeLessThanOrEqual(1e-5)
    expect(end.summary['stopValue']).toBe(end.summary['gradNorm'])
    expect(configOf(rec.run())).toMatchObject({ gradTol: 1e-5, maxIterations: expect.any(Number) })
    // the result keeps its message
    expect(r.message).toBe('gradient norm below tolerance')
  })

  it('says the iteration budget ran out, and puts the budget on the run event', () => {
    const rec = recorder()
    const r = O.gradientDescent(rosen, [-1.2, 1], { maxIterations: 3, tracer: rec })
    expect(endOf(rec.run())).toMatchObject({
      status: 'completed',
      steps: 3,
      reason: 'maximum number of iterations (3) reached',
    })
    expect(configOf(rec.run())).toMatchObject({ maxIterations: 3 })
    expect(r.message).toBe('maximum number of iterations reached')
  })

  it('says the objective was not finite when it diverges at once', () => {
    const rec = recorder()
    O.bfgs((x) => sum(log(x as Value)), [-1], { tracer: rec })
    expect(endOf(rec.run())).toMatchObject({ status: 'diverged', steps: 0, reason: 'non-finite objective (NaN)' })
  })

  it('gives the message of a method that decides to stop on its own account', () => {
    const rec = recorder()
    O.nelderMead(rosen, [-1.2, 1], { maxEvaluations: 10, tracer: rec })
    expect(endOf(rec.run())).toMatchObject({
      status: 'failed',
      reason: 'maximum number of function evaluations reached',
    })
  })

  it('gives each tolerance a method resolved for itself', () => {
    const rec = recorder()
    O.lbfgs(bowl, [0, 0], { tracer: rec })
    expect(configOf(rec.run())).toMatchObject({ gradTol: 1e-5, ftol: 2.220446049250313e-9 })
    expect(endOf(rec.run()).reason).toMatch(/^gradient norm below tolerance/)
  })
})

describe('the programs say which way they failed', () => {
  it('the simplex says infeasible and unbounded in words', () => {
    const infeasible = recorder()
    O.linprogSimplex({ c: [1], aUb: [[1]], bUb: [-1] }, { tracer: infeasible })
    expect(endOf(infeasible.run())).toMatchObject({ status: 'failed', reason: 'the problem is infeasible' })
    const unbounded = recorder()
    O.linprogSimplex({ c: [-1], aUb: [[-1]], bUb: [1] }, { tracer: unbounded })
    expect(endOf(unbounded.run())).toMatchObject({ status: 'failed', reason: 'the problem is unbounded' })
  })
})
