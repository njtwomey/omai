import { describe, expect, it } from 'vitest'
import { stopGradient, valueAndGrad } from '../autodiff/index.ts'
import {
  exp,
  full,
  item,
  logSoftmax,
  mean,
  mul,
  neg,
  oneHot,
  reshape,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { type GrpoTask, groupAdvantages, grpoAlgorithm } from './group-relative.ts'
import { ppoClipObjective } from './policy-gradient.ts'

const table = (values: number[]): GrpoTask => ({
  responses: values.length,
  reward: (responses) => take(tensor(values), responses),
})
const run = (task: GrpoTask, options: Parameters<typeof grpoAlgorithm>[1], steps: number, seed = 0) =>
  runAlgorithm(grpoAlgorithm(task, { ...options, steps }), { maxSteps: steps, seed })
const policyOf = (logits: Value): number[] => toFlat(exp(logSoftmax(logits)))

describe('groupAdvantages', () => {
  it('centres each group and scales it to unit spread', () => {
    const { advantages, equal } = groupAdvantages([
      [1, 0, 1, 0],
      [3, 1, 0, 0],
    ])
    expect(toFlat(equal)).toEqual([0, 0])
    const a = toFlat(advantages)
    for (const row of [a.slice(0, 4), a.slice(4)]) {
      expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(0, 12)
      expect(row.reduce((s, v) => s + v * v, 0) / 4).toBeCloseTo(1, 12)
    }
    expect(a.slice(0, 4)).toEqual([1, -1, 1, -1])
  })

  it('gives a group of equal rewards zero advantage and flags it, and can skip the scaling', () => {
    const same = groupAdvantages([
      [0.7, 0.7, 0.7],
      [1, 0, 0],
    ])
    expect(toFlat(same.equal)).toEqual([1, 0])
    expect(toFlat(same.advantages).slice(0, 3)).toEqual([0, 0, 0])
    const centred = groupAdvantages(
      [
        [4, 0],
        [1, 1],
      ],
      { standardise: false },
    )
    expect(toFlat(centred.advantages)).toEqual([2, -2, 0, 0])
    expect(() => groupAdvantages([1, 2, 3])).toThrow(/prompts, group/)
  })
})

describe('the clipped surrogate on the first, on-policy step', () => {
  it('has the plain policy gradient: minus the mean of A (one-hot of the response minus pi)', () => {
    const logits = tensor([0.3, -0.2, 0.5])
    const draws = tensor([0, 2, 2, 1, 0, 2])
    const advantages = tensor([1, -1, 0.5, 2, -0.5, 0])
    const f = valueAndGrad((th: Value): Value => {
      const lp = take(logSoftmax(th), draws)
      return neg(ppoClipObjective(lp, stopGradient(take(logSoftmax(logits), draws)), advantages, 0.2))
    })
    const g = toFlat(f(logits).grad as Value)
    const pi = exp(logSoftmax(logits))
    const sample = sub(oneHot(draws, 3), reshape(pi, [1, 3]))
    const expected = toFlat(neg(mean(mul(reshape(advantages, [6, 1]), sample), 0)))
    for (let i = 0; i < expected.length; i++) expect(g[i]).toBeCloseTo(expected[i] as number, 12)
    expect(item(sum(tensor(g)))).toBeCloseTo(0, 12)
  })
})

describe('grpoAlgorithm', () => {
  it('moves the policy to the response the verifier rewards and the reward rises', () => {
    const r = run(table([0, 1, 0, 0.2]), { learningRate: 0.2 }, 60)
    const pi = policyOf(r.state.logits)
    expect(pi[1]).toBeGreaterThan(0.85)
    expect(pi.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12)
    expect(r.state.step).toBe(60)
    expect(r.status).toBe('completed')
    const early = run(table([0, 1, 0, 0.2]), { learningRate: 0.2 }, 3)
    expect(r.state.reward).toBeGreaterThan(early.state.reward)
  })

  it('does nothing when every group agrees: no gradient, and the groups are reported as equal', () => {
    const r = run(table([0.5, 0.5, 0.5]), { initialLogits: tensor([0.2, -0.1, 0]) }, 5)
    expect(toFlat(r.state.logits)).toEqual([0.2, -0.1, 0])
    expect(r.state.equalGroups).toBe(1)
    expect(r.state.reward).toBeCloseTo(0.5, 12)
  })

  it('keeps the policy nearer the start the larger the KL weight is', () => {
    const task = table([0, 1, 0])
    const distance = (beta: number): number => {
      const r = run(task, { learningRate: 0.2, klCoefficient: beta }, 40)
      const pi = policyOf(r.state.logits)
      return pi.reduce((s, p) => s + p * Math.log(p * 3), 0)
    }
    const free = distance(0)
    const held = distance(5)
    expect(held).toBeLessThan(free)
    expect(held).toBeGreaterThan(0)
  })

  it('clips: with several epochs on one batch a tight range moves the policy less than a loose one', () => {
    const task = table([0, 1, 0])
    const moved = (clipRange: number): number => {
      const r = run(task, { learningRate: 0.1, epochs: 8, clipRange }, 1)
      return (policyOf(r.state.logits)[1] as number) - 1 / 3
    }
    expect(moved(0.01)).toBeLessThan(moved(5))
  })

  it('can be told to leave the advantages unscaled and gives the same run for the same seed', () => {
    const a = run(table([0, 1, 0]), { standardise: false, learningRate: 0.1 }, 10, 3)
    const b = run(table([0, 1, 0]), { standardise: false, learningRate: 0.1 }, 10, 3)
    expect(toFlat(a.state.logits)).toEqual(toFlat(b.state.logits))
  })

  it('refuses bad tasks and options', () => {
    expect(() => grpoAlgorithm({ responses: 1, reward: () => full([1, 1], 0) })).toThrow(/two responses/)
    expect(() => grpoAlgorithm(table([0, 1]), { groupSize: 0 })).toThrow(/groupSize/)
    expect(() => run(table([0, 1]), { initialLogits: tensor([0, 1, 2]) }, 1)).toThrow(/initialLogits/)
    const bad: GrpoTask = { responses: 2, reward: () => full([3], 0) }
    expect(() => run(bad, {}, 1)).toThrow(/rewards of shape/)
  })
})
