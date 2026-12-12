import { describe, expect, it } from 'vitest'
import type { Transition } from './agent.ts'
import { fittedQIteration, predictorOf } from './off-policy.ts'

// A three-state chain: action 1 moves right and ends with reward 1 from the last state, action 0 stays.
const step = (observation: number, action: number): Transition<number, number> => ({
  observation,
  action,
  reward: observation === 2 && action === 1 ? 1 : 0,
  nextObservation: action === 1 ? Math.min(observation + 1, 2) : observation,
  terminated: observation === 2 && action === 1,
  truncated: false,
})

describe('fittedQIteration', () => {
  it('finds the greedy policy and discounted values of a small chain from a table regressor', () => {
    const transitions = [0, 1, 2].flatMap((s) => [step(s, 0), step(s, 1)])
    const fit = (x: readonly (readonly number[])[], y: readonly number[]) => (xs: readonly (readonly number[])[]) =>
      xs.map((q) => y[x.findIndex((row) => row[0] === q[0] && row[1] === q[1])] ?? 0)
    const r = fittedQIteration(transitions, { nActions: 2, features: (o, a) => [o, a], fit, gamma: 0.5 })
    expect(r.converged).toBe(true)
    expect([0, 1, 2].map((s) => r.policy(s))).toEqual([1, 1, 1])
    expect(r.q(0, 1)).toBeCloseTo(0.25, 12)
    expect(r.q(2, 1)).toBeCloseTo(1, 12)
  })
})

describe('fitted Q conveniences', () => {
  const transitions = [0, 1, 2].flatMap((s) => [step(s, 0), step(s, 1)])
  const table = (x: readonly (readonly number[])[], y: readonly number[]) => (xs: readonly (readonly number[])[]) =>
    xs.map((q) => y[x.findIndex((row) => row[0] === q[0] && row[1] === q[1])] ?? 0)

  it('tells the regressor which fit it is, and acts greedily on many observations at once', () => {
    const seen: number[] = []
    const fit = (x: readonly (readonly number[])[], y: readonly number[], iteration: number) => {
      seen.push(iteration)
      return table(x, y)
    }
    const r = fittedQIteration(transitions, { nActions: 2, features: (o, a) => [o, a], fit, gamma: 0.5 })
    expect(seen).toEqual(Array.from({ length: r.iterations }, (_, i) => i + 1))
    expect(r.policies([0, 1, 2])).toEqual([0, 1, 2].map((s) => r.policy(s)))
    expect(r.policies([])).toEqual([])
  })

  it('wraps a fitted model as a predictor', () => {
    const predictor = predictorOf({ predict: (x) => (x as number[][]).map(([a = 0]) => 2 * a) })
    expect(predictor([[1], [4]])).toEqual([2, 8])
  })
})
