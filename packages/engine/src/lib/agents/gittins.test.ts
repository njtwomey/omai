import { describe, expect, it } from 'vitest'
import { bernoulliBandit } from '../environments/index.ts'
import { toFlat } from '../tensor/index.ts'
import { gittinsBernoulli, runBandit, ucb1 } from './bandits.ts'
import { gittinsIndex } from './gittins.ts'

// The published indices for a uniform prior (Gittins, Glazebrook and Weber, Multi-armed Bandit Allocation Indices).
const table = [
  { discount: 0.9, alpha: [1, 2, 1], beta: [1, 1, 2], index: [0.7029, 0.8001, 0.5001] },
  { discount: 0.95, alpha: [1], beta: [1], index: [0.7614] },
  { discount: 0.99, alpha: [1], beta: [1], index: [0.8699] },
]

describe('gittinsIndex', () => {
  it('gives the published indices', () => {
    for (const { discount, alpha, beta, index } of table)
      for (const [i, v] of (toFlat(gittinsIndex(alpha, beta, { discount })) as number[]).entries())
        expect(v).toBeCloseTo(index[i] ?? 0, 3)
  })

  it('is the posterior mean without a future, and falls to it as the arm becomes known', () => {
    expect(toFlat(gittinsIndex([3, 1], [1, 4], { discount: 0 }))).toEqual([
      expect.closeTo(0.75, 4),
      expect.closeTo(0.2, 4),
    ])
    const [a = 0, b = 0, c = 0] = toFlat(gittinsIndex([1, 10, 100], [1, 10, 100])) as number[]
    expect(a).toBeGreaterThan(b)
    expect(b).toBeGreaterThan(c)
    expect(c).toBeGreaterThan(0.5)
  })
})

describe('gittinsBernoulli', () => {
  it('pulls the arm of the largest index, and loses little on a clear bandit', () => {
    const coin = () => bernoulliBandit.create({ probs: [0.2, 0.5, 0.8] })
    const agent = gittinsBernoulli(coin(), { discount: 0.9 }).withObservables({ act: 'all' })
    const run = runBandit(coin(), agent, { pulls: 80, seed: 1 })
    const chosen = run.observed['act/indices'].values.map((v) => {
      const flat = toFlat(v) as number[]
      return flat.indexOf(Math.max(...flat))
    })
    expect(chosen).toEqual(run.actions)
    const other = runBandit(coin(), ucb1(coin()), { pulls: 80, seed: 1 })
    expect(run.regret.at(-1)).toBeLessThan(other.regret.at(-1) ?? 0)
  })
})
