import { describe, expect, it } from 'vitest'
import { square, sum, type Value } from '../tensor/index.ts'
import { type EndEvent, recorder, runAlgorithm } from '../trace/index.ts'
import { milpAlgorithm } from './integer.ts'
import { expertsAlgorithm, hedgeRule } from './online-experts.ts'
import { type SlotState, slotAlgorithm } from './slot.ts'

const endAfter = (alg: Parameters<typeof runAlgorithm>[0], maxSteps: number): EndEvent => {
  const rec = recorder()
  runAlgorithm(alg, { seed: 0, maxSteps, tracer: rec })
  return rec.run().events.find((e): e is EndEvent => e.type === 'end') as EndEvent
}

describe('the reasons of the algorithms outside the vector family', () => {
  const bowl = (solver: { readonly kind: string; readonly [k: string]: unknown }) =>
    slotAlgorithm<SlotState>({
      name: 'bowl',
      config: {},
      schema: { metrics: {}, tensors: {} },
      problem: { objective: (x: Value) => sum(square(x)), x0: [3, 4] },
      solver: solver as never,
      tol: 1e-6,
      view: () => ({}),
      observe: () => ({ metrics: {} }),
    })

  it('a model on the solver slot says the gradient test, or the budget', () => {
    expect(endAfter(bowl({ kind: 'lbfgs' }), 100)).toMatchObject({
      status: 'converged',
      reason: expect.stringMatching(/^gradient norm below tolerance \(\S+ against \S+\)$/),
    })
    expect(endAfter(bowl({ kind: 'gradientDescent', step: 'fixed', learningRate: 1e-3 }), 3)).toMatchObject({
      status: 'completed',
      reason: 'maximum number of iterations (3) reached',
    })
  })

  it('an online learner says all its rounds were played', () => {
    const alg = expertsAlgorithm(hedgeRule(1), {
      losses: [
        [0, 1],
        [0, 1],
        [1, 0],
      ],
    })
    expect(endAfter(alg, 10)).toMatchObject({ status: 'completed', steps: 3, reason: 'all 3 rounds played' })
    expect(endAfter(alg, 2)).toMatchObject({
      status: 'completed',
      steps: 2,
      reason: 'maximum number of iterations (2) reached',
    })
  })

  it('branch and bound says infeasible', () => {
    const alg = milpAlgorithm({ c: [1], aUb: [[1]], bUb: [-1], integrality: [1] })
    expect(endAfter(alg, 50)).toMatchObject({ status: 'failed', reason: 'the problem is infeasible' })
  })
})
