import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { item, tensor, toFlat, type Value } from '../tensor/index.ts'
import * as L from './index.ts'

const envs = [
  { scores: [0], target: [1] },
  { scores: [0], target: [3] },
]

describe('groupDro', () => {
  it('weights the groups by exp(stepSize * risk) at the first call (closed form)', () => {
    const r = L.groupDro({ stepSize: 0.5, risk: L.mse })(envs)
    const a = Math.exp(0.5 * 1)
    const b = Math.exp(0.5 * 9)
    expect(r.q[0]).toBeCloseTo(a / (a + b), 12)
    expect(r.q[1]).toBeCloseTo(b / (a + b), 12)
    expect(item(r.total)).toBeCloseTo((a * 1 + b * 9) / (a + b), 12)
    expect(r.risks.map((v) => item(v))).toEqual([1, 9])
  })

  it('is the plain mean at step size zero and follows the worst group at a large one', () => {
    expect(item(L.groupDro({ stepSize: 0, risk: L.mse })(envs).total)).toBeCloseTo(5, 12)
    const worst = L.groupDro({ stepSize: 50, risk: L.mse })(envs)
    expect(worst.q[1]).toBeGreaterThan(1 - 1e-12)
    expect(item(worst.total)).toBeCloseTo(9, 9)
  })

  it('carries the weights in its state: two calls multiply the factors', () => {
    const objective = L.groupDro({ stepSize: 0.2, risk: L.mse })
    const second = objective(envs, objective(envs).state)
    const a = Math.exp(2 * 0.2 * 1)
    const b = Math.exp(2 * 0.2 * 9)
    expect(second.q[0]).toBeCloseTo(a / (a + b), 12)
    expect(second.q.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12)
  })

  it('differentiates the weighted risk with the weights held constant', () => {
    const objective = L.groupDro({ stepSize: 0.5, risk: L.mse })
    const q = objective(envs).q
    const g = grad(
      (s: Value) =>
        objective([
          { scores: s, target: [1] },
          { scores: [0], target: [3] },
        ]).total,
    )(tensor([0]))
    // The group risk is (s - 1)^2, with derivative -2 at s = 0; the weight is the one found at s = 0.
    expect(toFlat(g)[0]).toBeCloseTo((q[0] ?? 0) * -2, 12)
  })

  it('uses binary cross-entropy on logits by default', () => {
    const r = L.groupDro({ stepSize: 0 })([{ scores: [0, 0], target: [1, 0] }])
    expect(item(r.total)).toBeCloseTo(Math.log(2), 12)
  })

  it('refuses a negative step size and a state of the wrong size', () => {
    expect(() => L.groupDro({ stepSize: -1 })).toThrow(/non-negative/)
    expect(() => L.groupDro({ stepSize: 1, risk: L.mse })(envs, { q: [1] })).toThrow(/1 weights for 2/)
  })
})
