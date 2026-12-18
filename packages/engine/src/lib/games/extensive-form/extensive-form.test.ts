import { describe, expect, it } from 'vitest'
import { policies, recorder, runAlgorithm, tensorSeries } from '../../trace/index.ts'
import {
  backwardInduction,
  bestResponse,
  cfr,
  cfrAlgorithm,
  cfrPlus,
  expectedReturns,
  exploitability,
  gameTree,
  kuhnEquilibrium,
  kuhnPoker,
  leducPoker,
  mccfr,
  mccfrAlgorithm,
  payoffMatrices,
  solveSequenceForm,
  solveZeroSum,
  type TreeSpec,
  toNormalForm,
  treeGame,
  uniformPolicy,
} from '../index.ts'

/** Rosenthal's centipede game with four moves: take ends it, pass doubles the pot for the other player. */
function centipede(): TreeSpec {
  const payoffs = [
    [1, 0],
    [0, 2],
    [3, 1],
    [2, 4],
  ]
  const node = (k: number): TreeSpec =>
    k === 4
      ? { returns: [4, 3] }
      : {
          player: k % 2,
          actions: [
            { label: 'take', child: { returns: payoffs[k] ?? [0, 0] } },
            { label: 'pass', child: node(k + 1) },
          ],
        }
  return node(0)
}

describe('perfect-information games', () => {
  it('backward induction takes at the first node of the centipede game', () => {
    const g = treeGame('centipede', 2, centipede())
    const r = backwardInduction(g)
    expect(r.values).toEqual([1, 0])
    expect(r.policy['0@']).toEqual([1, 0])
    // Every player takes wherever it moves.
    for (const probs of Object.values(r.policy)) expect(probs).toEqual([1, 0])
    expect(exploitability(gameTree(g), r.policy)).toBeCloseTo(0, 12)
  })

  it('takes expectations at chance nodes', () => {
    const g = treeGame('gamble', 1, {
      player: 0,
      actions: [
        { label: 'safe', child: { returns: [1] } },
        {
          label: 'risky',
          child: {
            chance: [
              { p: 0.3, child: { returns: [5] } },
              { p: 0.7, child: { returns: [0] } },
            ],
          },
        },
      ],
    })
    expect(backwardInduction(g).values[0]).toBeCloseTo(1.5, 12)
  })

  it('rejects games with imperfect information', () => {
    expect(() => backwardInduction(kuhnPoker())).toThrow(/perfect information/)
  })
})

describe('Kuhn poker', () => {
  const tree = gameTree(kuhnPoker())

  it('has the equilibrium family of value -1/18', () => {
    for (const alpha of [0, 1 / 6, 1 / 3]) {
      const policy = kuhnEquilibrium(alpha)
      expect(expectedReturns(tree, policy)[0]).toBeCloseTo(-1 / 18, 12)
      expect(exploitability(tree, policy)).toBeLessThan(1e-12)
    }
    expect(() => kuhnEquilibrium(0.5)).toThrow()
  })

  it('its normal form has the same value', () => {
    const nf = toNormalForm(tree)
    expect(nf.shape).toEqual([64, 64])
    expect(solveZeroSum(payoffMatrices(nf)[0]).value).toBeCloseTo(-1 / 18, 9)
  })

  it('the sequence-form LP and CFR+ agree on the value', () => {
    const lp = solveSequenceForm(tree)
    expect(lp.values[0]).toBeCloseTo(-1 / 18, 9)
    expect(lp.values[1]).toBeCloseTo(1 / 18, 9)
    const r = cfrPlus(tree, { iterations: 300 })
    expect(r.exploitability).toBeLessThan(1e-3)
    expect(expectedReturns(tree, r.averagePolicy)[0]).toBeCloseTo(-1 / 18, 3)
  })

  it('best responses beat the uniform policy', () => {
    const u = uniformPolicy(tree)
    const b = bestResponse(tree, u, 1)
    expect(b.value).toBeGreaterThan(b.onPolicyValue)
    expect(Object.keys(b.policy).every((k) => /[pb]/.test(k))).toBe(true)
  })

  it('CFR variants and simultaneous updates converge, tracing exploitability', () => {
    for (const variant of ['cfr', 'cfr+', 'linear', 'discounted'] as const) {
      for (const alternating of [true, false]) {
        const rec = recorder()
        const r = cfr(tree, { iterations: 150, variant, alternating, tracer: rec })
        expect(r.exploitability).toBeLessThan(0.03)
        const values = rec.events.flatMap((e) => (e.type === 'metric' && e.name === 'exploitability' ? [e.value] : []))
        expect(values.length).toBe(151)
        expect(values[values.length - 1]).toBeLessThan(values[1] ?? 0)
      }
    }
    expect(() => cfr(tree, { variant: 'other' as 'cfr' })).toThrow()
  })

  it('Monte Carlo CFR converges with either sampling scheme and is reproducible', () => {
    const ext = mccfr(tree, { iterations: 4000, seed: 3 })
    expect(ext.exploitability).toBeLessThan(0.03)
    expect(mccfr(tree, { iterations: 4000, seed: 3 }).averagePolicy).toEqual(ext.averagePolicy)
    const out = mccfr(tree, { iterations: 20_000, sampling: 'outcome', seed: 4 })
    expect(out.exploitability).toBeLessThan(0.05)
    expect(() => mccfr(tree, { exploration: 0 })).toThrow()
  })
})

describe('Leduc poker', () => {
  it('CFR+ makes progress in a few iterations', () => {
    const tree = gameTree(leducPoker())
    const start = exploitability(tree, uniformPolicy(tree))
    const r = cfrPlus(tree, { iterations: 10 })
    expect(r.exploitability).toBeLessThan(start / 3)
  })
})

describe('a forbidden leaf', () => {
  const leaf = (...returns: number[]): TreeSpec => ({ returns })
  const move = (player: number, first: TreeSpec, second: TreeSpec): TreeSpec => ({
    player,
    actions: [
      { label: 'a', child: first },
      { label: 'b', child: second },
    ],
  })
  // Chance leads either to player 1, who should take b, or to player 0, whose b is worth `worst`.
  const apart = (worst: number) =>
    treeGame('apart', 2, {
      chance: [
        { p: 0.5, child: move(1, leaf(0, 1), leaf(0, 2)) },
        { p: 0.5, child: move(0, leaf(1, 0), leaf(worst, 0)) },
      ],
    })

  it('leaves the information sets that never meet it learning, to the end of the run', () => {
    const rec = recorder()
    const r = cfr(apart(Number.NEGATIVE_INFINITY), { iterations: 300, tracer: rec })
    const end = rec
      .run()
      .events.filter((e) => e.type === 'end')
      .at(-1)
    expect([r.iterations, end?.type === 'end' ? end.status : undefined]).toEqual([300, 'completed'])
    // As release 0.1.17 learnt it.
    expect(r.averagePolicy['1@0']?.[1]).toBeCloseTo(0.998333, 6)
    const sampled = mccfr(apart(Number.NEGATIVE_INFINITY), { iterations: 300, seed: 1, sampling: 'outcome' })
    expect(sampled.iterations).toBe(300)
    expect(sampled.averagePolicy['1@0']?.[1]).toBeGreaterThan(0.9)
    expect(sampled.averagePolicy['0@1']?.[0]).toBeGreaterThan(0.99)
  })

  it('refuses a payoff that is not a number before the first iteration', () => {
    expect(cfr(apart(Number.NaN), { iterations: 300 }).iterations).toBe(0)
    expect(mccfr(apart(Number.NaN), { iterations: 300 }).iterations).toBe(0)
  })
})

describe('the current policy on the tape', () => {
  const flat = (xs: readonly Float64Array[]): number[] => xs.flatMap((x) => [...x])

  it('is the one the CFR state holds', () => {
    const rec = recorder()
    const { state } = runAlgorithm(cfrAlgorithm(kuhnPoker()), { maxSteps: 7, tracer: rec, policy: policies.teaching })
    expect(tensorSeries(rec.run(), 'current').at(-1)?.values).toEqual(flat(state.current))
    expect(tensorSeries(rec.run(), 'current').at(-1)?.values).not.toEqual(
      tensorSeries(rec.run(), 'average').at(-1)?.values,
    )
  })

  it('is the regret-matching one of Monte Carlo CFR', () => {
    const rec = recorder()
    const { state } = runAlgorithm(mccfrAlgorithm(kuhnPoker()), {
      maxSteps: 50,
      tracer: rec,
      policy: policies.teaching,
      seed: 2,
    })
    const matched = state.regrets.map((r) => {
      const total = r.reduce((a, v) => a + Math.max(0, v), 0)
      return total > 0 ? r.map((v) => Math.max(0, v) / total) : r.map(() => 1 / r.length)
    })
    expect(tensorSeries(rec.run(), 'current').at(-1)?.values).toEqual(flat(matched))
  })
})
