import { describe, expect, it } from 'vitest'
import { rosen } from '../../../testing/optim-problems.ts'
import { log, mul, square, sub, sum, toFlat, type Value } from '../../tensor/index.ts'
import { type EndEvent, type Run, type RunEvent, recorder, runTree } from '../../trace/index.ts'
import * as O from '../index.ts'
import type { LineSearch } from '../line-search.ts'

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

describe("Newton near a minimum, where a step's decrease is below the rounding of the objective", () => {
  // The inner solves of the barrier method: t x^2 - log(x - 1), from the centre of the last t. At t = 100 the full
  // step takes the gradient from 4e-7 to 7e-13 and changes the objective (106) by one unit in the last place.
  it('takes the full step by the gradient and meets its tolerance', () => {
    const rec = recorder()
    const r = O.barrierMethod((x: Value) => sum(square(x)), [2], {
      constraints: [{ type: 'ineq', fun: (x: Value) => sub(x, 1) }],
      tracer: rec,
    })
    expect(r.status).toBe('converged')
    const [root] = runTree(rec.run())
    const third = root?.children[2]?.end
    expect(third?.status).toBe('converged')
    expect(third?.summary['gradNorm']).toBeLessThanOrEqual(1e-9)
  })
})

describe('a method that can make no further step', () => {
  // A line search that takes the given step lengths in turn and then finds nothing, so each case is exact.
  const stepsThenNothing = (...alphas: number[]): LineSearch => {
    let taken = 0
    return (phi, _start) => {
      const alpha = alphas[taken++]
      if (alpha === undefined) {
        const none = { alpha: Number.NaN, value: Number.NaN, slope: Number.NaN }
        return { ...none, success: false, evaluations: 0, gradEvaluations: 0, trials: [], message: 'nothing found' }
      }
      const p = phi.at(alpha)
      const found = { alpha, value: p.value, slope: p.slope, success: true, evaluations: 1, gradEvaluations: 1 }
      return { ...found, trials: [], message: 'taken' }
    }
  }
  // f = 5e5 (x - 1)^2 from 0: the gradient starts at 1e6 and the first direction is its negative.
  const steep = (x: Value): Value => mul(sum(square(sub(x, 1))), 5e5)
  const run = (...alphas: number[]) => {
    const rec = recorder()
    const r = O.gradientDescent(steep, [0], { lineSearch: stepsThenNothing(...alphas), tracer: rec })
    return { r, end: endOf(rec.run()) }
  }

  it('is converged when the gradient is within the tolerance relative to the start, and gives both numbers', () => {
    // x = 1 - 1e-7: a gradient of 0.1, far above 1e-5 but below 1e-5 of 1e6.
    const { r, end } = run(1e-6 * (1 - 1e-7))
    expect([r.status, r.converged]).toEqual(['converged', true])
    expect(end.reason).toMatch(/^gradient norm within the tolerance relative to the start.*\(0\.1 against 10\)$/)
    expect([end.summary['stopValue'], end.summary['stopTolerance']]).toEqual([expect.closeTo(0.1, 6), 10])
  })

  it('has completed when it moved and the gradient is still large, and failed when it never moved', () => {
    // Its own stall, short of its test: nothing outside stopped it (the end-status rule), so not 'stopped'.
    const half = run(0.5e-6)
    expect([half.r.status, half.end.status, half.end.reason]).toEqual([
      'completed',
      'completed',
      'line search failed: nothing found',
    ])
    expect(toFlat(half.r.x as Value)).toEqual([0.5])
    expect(run().r.status).toBe('failed')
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
