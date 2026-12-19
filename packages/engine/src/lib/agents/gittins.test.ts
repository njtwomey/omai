// The Gittins index against Gittins' published tables, its defining properties, and what it is for: on two arms it earns
// what the optimal policy, computed exactly over both posteriors, earns.

import { describe, expect, it } from 'vitest'
import { bernoulliBandit } from '../environments/index.ts'
import { gittinsIndices } from '../rl/gittins.ts'
import { toFlat } from '../tensor/index.ts'
import { banditStrategies, gittinsBernoulli, runBandit, ucb1 } from './bandits.ts'

// The published indices for a uniform prior (Gittins, Glazebrook and Weber, Multi-armed Bandit Allocation Indices).
const table = [
  { discount: 0.9, alpha: [1, 2, 1], beta: [1, 1, 2], index: [0.7029, 0.8001, 0.5001] },
  { discount: 0.95, alpha: [1], beta: [1], index: [0.7614] },
  { discount: 0.99, alpha: [1], beta: [1], index: [0.8699] },
]

describe('gittinsIndex', () => {
  it('gives the published indices', () => {
    for (const { discount, alpha, beta, index } of table)
      for (const [i, v] of (toFlat(gittinsIndices(alpha, beta, { discount })) as number[]).entries())
        expect(v).toBeCloseTo(index[i] ?? 0, 3)
  })

  it('gives the published table for a uniform prior at discount 0.9', () => {
    // Gittins, Glazebrook and Weber (2011), in ten-thousandths: rows are successes + 1, columns failures + 1.
    const published = [
      [7029, 5001, 3796, 3021, 2488],
      [8001, 6346, 5163, 4342, 3720],
      [8452, 7072, 6010, 5184, 4561],
      [8723, 7539, 6579, 5809, 5179],
    ]
    for (const [i, row] of published.entries()) {
      const found = toFlat(
        gittinsIndices(
          row.map(() => i + 1),
          row.map((_, j) => j + 1),
        ),
      )
      // In ten-thousandths, as printed.
      for (const [j, x] of found.entries()) expect(Math.abs(x * 1e4 - (row[j] ?? 0))).toBeLessThan(0.6)
    }
  })

  it('is the posterior mean without a future, and falls to it as the arm becomes known', () => {
    expect(toFlat(gittinsIndices([3, 1], [1, 4], { discount: 0 }))).toEqual([
      expect.closeTo(0.75, 4),
      expect.closeTo(0.2, 4),
    ])
    const [a = 0, b = 0, c = 0] = toFlat(gittinsIndices([1, 10, 100], [1, 10, 100])) as number[]
    expect(a).toBeGreaterThan(b)
    expect(b).toBeGreaterThan(c)
    expect(c).toBeGreaterThan(0.5)
  })

  it('is at least the posterior mean, and grows with the discount towards 1', () => {
    const values = [0.1, 0.5, 0.9, 0.99].map((discount) => toFlat(gittinsIndices([2], [3], { discount }))[0] ?? 0)
    expect(values[0]).toBeGreaterThan(0.4)
    expect(values[0]).toBeLessThan(0.43)
    expect([...values].sort((x, y) => x - y)).toEqual(values)
    expect(values[3]).toBeLessThan(1)
  })

  it('refuses parameters and options out of range', () => {
    expect(() => gittinsIndices([1], [0])).toThrow(/positive/)
    expect(() => gittinsIndices([1, 2], [1])).toThrow(/one length/)
    expect(() => gittinsIndices([1], [1], { discount: 1 })).toThrow(/discount/)
    expect(() => gittinsIndices([1], [1], { horizon: 0 })).toThrow(/horizon/)
    expect(() => gittinsIndices([1], [1], { tol: 0 })).toThrow(/tol/)
  })
})

/**
 * The expected discounted successes on two Bernoulli arms with uniform priors, `plays` pulls deep, under a rule that
 * picks an arm from the two posteriors (or the best of both when none is given).
 */
function value(plays: number, rule?: (a: number, b: number, c: number, d: number) => 0 | 1): number {
  const memory = new Map<number, number>()
  const of = (a: number, b: number, c: number, d: number): number => {
    const n = a + b + c + d - 4
    if (n === plays) return 0
    const name = ((a * 64 + b) * 64 + c) * 64 + d
    const found = memory.get(name)
    if (found !== undefined) return found
    const first = (): number => {
      const p = a / (a + b)
      return p * (1 + 0.9 * of(a + 1, b, c, d)) + (1 - p) * 0.9 * of(a, b + 1, c, d)
    }
    const second = (): number => {
      const p = c / (c + d)
      return p * (1 + 0.9 * of(a, b, c + 1, d)) + (1 - p) * 0.9 * of(a, b, c, d + 1)
    }
    const out = rule === undefined ? Math.max(first(), second()) : rule(a, b, c, d) === 0 ? first() : second()
    memory.set(name, out)
    return out
  }
  return of(1, 1, 1, 1)
}

describe('the index policy', () => {
  it('earns what the best policy over both posteriors earns, which greed does not', () => {
    const plays = 30
    const states: [number, number][] = []
    for (let a = 1; a <= plays + 1; a++) for (let b = 1; a + b <= plays + 2; b++) states.push([a, b])
    const found = toFlat(
      gittinsIndices(
        states.map(([a]) => a),
        states.map(([, b]) => b),
        { discount: 0.9 },
      ),
    )
    const indexTable = new Map(states.map(([a, b], i) => [a * 64 + b, found[i] ?? 0]))
    const index = (a: number, b: number): number => indexTable.get(a * 64 + b) ?? 0
    const best = value(plays)
    const gittins = value(plays, (a, b, c, d) => (index(a, b) >= index(c, d) ? 0 : 1))
    const greedy = value(plays, (a, b, c, d) => (a / (a + b) >= c / (c + d) ? 0 : 1))
    // The recursion stops after 30 pulls, where 0.9^30 = 0.04 of a discounted reward is left to lose.
    expect(best - gittins).toBeGreaterThanOrEqual(0)
    expect(best - gittins).toBeLessThan(1e-3)
    expect(best - greedy).toBeGreaterThan(0.02)
  })
})

describe('gittinsBernoulli', () => {
  const coin = () => bernoulliBandit.create({ probs: [0.2, 0.5, 0.8] })

  it('pulls the arm of the largest index, and loses little on a clear bandit', () => {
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

  it('loses less than pulling at random, and no more than twice what Thompson sampling loses', () => {
    const regret = (agent: ReturnType<ReturnType<typeof banditStrategies.make>>): number => {
      // One agent for every run: it keeps the indices it has computed. Thirty seeds: on a few of them the index locks onto
      // the middle arm (a regret near 18), so three seeds measured the luck of the draw more than the policy.
      let total = 0
      for (let seed = 1; seed <= 30; seed++)
        total += (runBandit(coin(), agent, { pulls: 60, seed }).regret.at(-1) ?? 0) / 30
      return total
    }
    const index = regret(gittinsBernoulli(coin(), { discount: 0.9 }))
    // At random: 60 pulls losing 0.3 each on average.
    expect(index).toBeLessThan(5)
    expect(index).toBeLessThan(2 * regret(banditStrategies.make({ kind: 'thompson-bernoulli' })(coin())))
  })
})
