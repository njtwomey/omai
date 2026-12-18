import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { policies, recorder, runAlgorithm, tensorSeries } from '../trace/index.ts'
import {
  type AlphaVector,
  beliefRegions,
  beliefUpdate,
  beliefValue,
  type Pomdp,
  pointBasedValueIteration,
  pointBasedValueIterationAlgorithm,
  pomdp,
  pomdpValueIteration,
  pomdpValueIterationAlgorithm,
  pruneAlphaVectors,
  simulatePomdp,
  TIGER,
  tigerPomdp,
} from './pomdp.ts'

describe('point-based value iteration with a forbidden action', () => {
  // Listening costs 1 everywhere; the other action costs 1 in the first state, or gains 5, and is forbidden in the first.
  const model = pomdp({
    transitions: [
      [
        [1, 0],
        [0, 1],
      ],
      [
        [0.5, 0.5],
        [0.5, 0.5],
      ],
    ],
    observations: [
      [
        [0.85, 0.15],
        [0.15, 0.85],
      ],
      [
        [0.5, 0.5],
        [0.5, 0.5],
      ],
    ],
    rewards: [
      [-1, Number.NEGATIVE_INFINITY],
      [-1, 5],
    ],
    gamma: 0.95,
  })

  it('goes past the infinite first changes to the value of never taking it', () => {
    const r = pointBasedValueIteration(
      model,
      [
        [0.9, 0.1],
        [0.5, 0.5],
        [0.1, 0.9],
      ],
      { iterations: 500 },
    )
    expect(r.converged).toBe(true)
    expect(r.alphas).toHaveLength(1)
    expect(r.alphas[0]?.action).toBe(0)
    for (const v of r.alphas[0]?.values ?? []) expect(v).toBeCloseTo(-20, 5)
  })

  it('runs its iterations out when an action pays +Infinity, the value of taking it', () => {
    const won = pomdp({
      transitions: [
        [
          [1, 0],
          [0, 1],
        ],
        [
          [0.5, 0.5],
          [0.5, 0.5],
        ],
      ],
      observations: [
        [
          [0.85, 0.15],
          [0.15, 0.85],
        ],
        [
          [0.5, 0.5],
          [0.5, 0.5],
        ],
      ],
      rewards: [
        [-1, Number.POSITIVE_INFINITY],
        [-1, 5],
      ],
      gamma: 0.95,
    })
    const rec = recorder()
    const r = pointBasedValueIteration(won, [[0.5, 0.5]], { iterations: 50, tracer: rec })
    expect(r.alphas[0]).toMatchObject({ action: 1, values: [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY] })
    expect(rec.run().events.find((e) => e.type === 'end')).toMatchObject({ status: 'completed', steps: 50 })
  })
})

/** The optimal finite-horizon value of a belief by expectimax over actions and observations (no alpha vectors). */
function expectimax(p: Pomdp, b: readonly number[], horizon: number): number {
  if (horizon === 0) return 0
  let best = -Infinity
  for (let a = 0; a < p.nActions; a++) {
    let value = b.reduce((acc, bs, s) => acc + bs * (p.rewards[s]?.[a] ?? 0), 0)
    for (let o = 0; o < p.nObservations; o++) {
      const predicted = b.map((_, s2) => b.reduce((acc, bs, s) => acc + bs * (p.transitions[a]?.[s]?.[s2] ?? 0), 0))
      const evidence = predicted.reduce((acc, x, s2) => acc + x * (p.observations[a]?.[s2]?.[o] ?? 0), 0)
      if (evidence < 1e-15) continue
      value += p.gamma * evidence * expectimax(p, beliefUpdate(p, b, a, o).posterior, horizon - 1)
    }
    best = Math.max(best, value)
  }
  return best
}

/** A three-state, two-action, two-observation POMDP with fixed, non-trivial tables. */
const threeStates = (): Pomdp =>
  pomdp({
    transitions: [
      [
        [0.8, 0.2, 0],
        [0.1, 0.7, 0.2],
        [0, 0.3, 0.7],
      ],
      [
        [0.2, 0.3, 0.5],
        [0.5, 0.25, 0.25],
        [0.4, 0.4, 0.2],
      ],
    ],
    observations: [
      [
        [0.9, 0.1],
        [0.5, 0.5],
        [0.1, 0.9],
      ],
      [
        [0.6, 0.4],
        [0.3, 0.7],
        [0.5, 0.5],
      ],
    ],
    rewards: [
      [1, -0.5],
      [0, 0.8],
      [-1, 0.2],
    ],
    gamma: 0.9,
  })

const simplex = (n: number): fc.Arbitrary<number[]> =>
  fc
    .array(fc.double({ min: 0.01, max: 1, noNaN: true }), { minLength: n, maxLength: n })
    .map((w) => w.map((x) => x / w.reduce((a, b) => a + b, 0)))

describe('pomdp builder', () => {
  it('builds the tiger problem with its tables', () => {
    const p = tigerPomdp({ accuracy: 0.85 })
    expect([p.nStates, p.nActions, p.nObservations, p.gamma]).toEqual([2, 3, 2, 0.95])
    expect(p.rewards).toEqual([
      [-1, -100, 10],
      [-1, 10, -100],
    ])
  })

  it('rejects rows that are not distributions and tables that disagree in size', () => {
    const ok = tigerPomdp()
    expect(() =>
      pomdp({
        ...ok,
        transitions: [
          [
            [0.5, 0.4],
            [0, 1],
          ],
          ...ok.transitions.slice(1),
        ],
      }),
    ).toThrow(/sums to/)
    expect(() => pomdp({ ...ok, observations: ok.observations.slice(1) })).toThrow(/number of actions/)
    expect(() => pomdp({ ...ok, rewards: [[0, 0]] })).toThrow(/rows/)
  })
})

describe('belief update', () => {
  it('listening once with accuracy 0.85 from the uniform belief gives 0.85', () => {
    const step = beliefUpdate(tigerPomdp({ accuracy: 0.85 }), [0.5, 0.5], TIGER.listen, TIGER.hearLeft)
    expect(step.posterior[0]).toBeCloseTo(0.85, 12)
    expect(step.evidence).toBeCloseTo(0.5, 12)
    expect(step.predicted).toEqual([0.5, 0.5])
  })

  it('two consistent observations multiply the odds: 0.85^2 / (0.85^2 + 0.15^2)', () => {
    const p = tigerPomdp({ accuracy: 0.85 })
    const once = beliefUpdate(p, [0.5, 0.5], TIGER.listen, TIGER.hearLeft).posterior
    const twice = beliefUpdate(p, once, TIGER.listen, TIGER.hearLeft).posterior
    expect(twice[0]).toBeCloseTo(0.85 ** 2 / (0.85 ** 2 + 0.15 ** 2), 12)
  })

  it('opening a door resets the belief to uniform whatever it was', () => {
    const p = tigerPomdp()
    const step = beliefUpdate(p, [0.97, 0.03], TIGER.openLeft, TIGER.hearRight)
    expect(step.posterior[0]).toBeCloseTo(0.5, 12)
  })

  it('has a posterior that sums to one, and evidence that sums to one over the observations', () => {
    const p = threeStates()
    fc.assert(
      fc.property(simplex(3), fc.integer({ min: 0, max: 1 }), (b, a) => {
        let total = 0
        for (let o = 0; o < p.nObservations; o++) {
          const step = beliefUpdate(p, b, a, o)
          expect(step.posterior.reduce((x, y) => x + y, 0)).toBeCloseTo(1, 12)
          total += step.evidence
        }
        expect(total).toBeCloseTo(1, 12)
      }),
    )
  })

  it('throws when the observation cannot happen', () => {
    const p = pomdp({
      transitions: [
        [
          [1, 0],
          [0, 1],
        ],
      ],
      observations: [
        [
          [1, 0],
          [1, 0],
        ],
      ],
      rewards: [[0], [0]],
    })
    expect(() => beliefUpdate(p, [0.5, 0.5], 0, 1)).toThrow()
  })
})

describe('exact value iteration', () => {
  it('has the one-step values of the tiger: listen is worth -1, a door is worth 10 b - 100 (1 - b) or the mirror', () => {
    const { layers } = pomdpValueIteration(tigerPomdp(), 1, { epsilon: 0 })
    const v1 = layers[1] ?? []
    // b is P(tiger left): opening the right door wins 10 in that case.
    for (const b of [0, 0.2, 0.5, 0.95, 1]) {
      const expected = Math.max(-1, 10 * b - 100 * (1 - b), -100 * b + 10 * (1 - b))
      expect(beliefValue(v1, [b, 1 - b]).value).toBeCloseTo(expected, 12)
    }
    expect(layers[0]).toEqual([{ values: [0, 0], action: -1 }])
  })

  it('agrees with expectimax over action-observation trees on the tiger (two independent routes)', () => {
    const p = tigerPomdp({ accuracy: 0.8, gamma: 0.9 })
    const { layers } = pomdpValueIteration(p, 4, { epsilon: 0 })
    for (const h of [1, 2, 3, 4]) {
      for (const b of [0.02, 0.3, 0.5, 0.77, 0.99]) {
        expect(beliefValue(layers[h] ?? [], [b, 1 - b]).value).toBeCloseTo(expectimax(p, [b, 1 - b], h), 9)
      }
    }
  })

  it('agrees with expectimax on a three-state problem, where pruning goes through linear programs', () => {
    const p = threeStates()
    const { layers } = pomdpValueIteration(p, 3, { epsilon: 0 })
    fc.assert(
      fc.property(simplex(3), (b) => {
        expect(beliefValue(layers[3] ?? [], b).value).toBeCloseTo(expectimax(p, b, 3), 8)
      }),
      { numRuns: 25 },
    )
  })

  it('gives the same values with and without pruning, and keeps the pruned set smaller', () => {
    const p = tigerPomdp()
    const pruned = pomdpValueIteration(p, 3, { epsilon: 0 }).layers[3] ?? []
    const raw = pomdpValueIteration(p, 3, { prune: 'none' }).layers[3] ?? []
    expect(pruned.length).toBeLessThan(raw.length)
    for (const b of [0, 0.1, 0.4, 0.5, 0.9, 1]) {
      expect(beliefValue(pruned, [b, 1 - b]).value).toBeCloseTo(beliefValue(raw, [b, 1 - b]).value, 9)
    }
  })

  it('has a long-horizon value of the tiger near the known 19.37 at the uniform belief, with a small alpha set', () => {
    const { layers } = pomdpValueIteration(tigerPomdp(), 120)
    const last = layers[120] ?? []
    expect(beliefValue(last, [0.5, 0.5]).value).toBeCloseTo(19.37, 1)
    expect(last.length).toBeLessThan(20)
  })

  it('is cheap at a low listening accuracy because of the epsilon tolerance', () => {
    const { layers } = pomdpValueIteration(tigerPomdp({ accuracy: 0.6 }), 60)
    expect((layers[60] ?? []).length).toBeLessThan(60)
  })

  it('grows the value with the horizon at the uniform belief once the tiger is worth finding', () => {
    const { layers } = pomdpValueIteration(tigerPomdp(), 12, { epsilon: 0 })
    const at = (h: number): number => beliefValue(layers[h] ?? [], [0.5, 0.5]).value
    expect(at(1)).toBeCloseTo(-1, 12)
    expect(at(12)).toBeGreaterThan(at(6))
  })

  it('is stepped by the algorithm one layer at a time and reports the size of each layer', () => {
    const result = runAlgorithm(pomdpValueIterationAlgorithm(tigerPomdp()), { maxSteps: 5 })
    expect(result.state.horizon).toBe(5)
    expect(result.state.layers.map((layer) => layer.length)).toEqual(
      pomdpValueIteration(tigerPomdp(), 5).layers.map((l) => l.length),
    )
  })
})

describe('pruning', () => {
  it('keeps the upper envelope of two-state lines, ordered from b = 0 to b = 1, and drops a vector below it', () => {
    const vs: AlphaVector[] = [
      { values: [1, 0], action: 0 },
      { values: [0, 1], action: 1 },
      { values: [0.2, 0.2], action: 2 },
      { values: [0.6, 0.6], action: 3 },
    ]
    const kept = pruneAlphaVectors(tigerPomdp(), vs, 0)
    expect(kept.map((v) => v.action)).toEqual([1, 3, 0])
  })

  it('never lowers the value anywhere beyond the tolerance (three states, by linear programs)', () => {
    const p = threeStates()
    const vectors = fc.array(fc.array(fc.double({ min: -2, max: 2, noNaN: true }), { minLength: 3, maxLength: 3 }), {
      minLength: 2,
      maxLength: 8,
    })
    fc.assert(
      fc.property(vectors, simplex(3), (vs, b) => {
        const all = vs.map((values) => ({ values, action: 0 }))
        const kept = pruneAlphaVectors(p, all, 0)
        expect(kept.length).toBeLessThanOrEqual(all.length)
        expect(beliefValue(kept, b).value).toBeCloseTo(beliefValue(all, b).value, 7)
      }),
      { numRuns: 25 },
    )
  })

  it('removes a vector that is the best at no belief on three states', () => {
    const p = threeStates()
    const vs: AlphaVector[] = [
      { values: [1, 0, 0], action: 0 },
      { values: [0, 1, 0], action: 1 },
      { values: [0, 0, 1], action: 2 },
      // Below the mean of the three at every belief, but not below any one of them pointwise.
      { values: [0.3, 0.3, 0.3], action: 3 },
    ]
    expect(pruneAlphaVectors(p, vs, 0).map((v) => v.action)).toEqual([0, 1, 2])
  })
})

describe('point-based value iteration', () => {
  const grid = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99].map((x) => [x, 1 - x])

  it('is a lower bound of the exact value, close to it on a belief grid', () => {
    const p = tigerPomdp()
    const point = pointBasedValueIteration(p, grid, { iterations: 600 })
    const exact = pomdpValueIteration(p, 150).layers[150] ?? []
    expect(point.converged).toBe(true)
    for (const b of grid) {
      const lower = beliefValue(point.alphas, b).value
      const upper = beliefValue(exact, b).value
      expect(lower).toBeLessThanOrEqual(upper + 1e-6)
      expect(upper - lower).toBeLessThan(0.6)
    }
    expect(point.alphas.length).toBeLessThanOrEqual(grid.length)
  })

  it('never lowers the value at a belief of the set from one backup to the next', () => {
    const p = tigerPomdp()
    const algorithm = pointBasedValueIterationAlgorithm(p, grid)
    let state = algorithm.init(key(0))
    let before = grid.map((b) => beliefValue(state.alphas, b).value)
    for (let i = 0; i < 15; i++) {
      state = algorithm.step(state, undefined as never)
      const after = grid.map((b) => beliefValue(state.alphas, b).value)
      for (const [j, v] of after.entries()) expect(v).toBeGreaterThanOrEqual((before[j] ?? 0) - 1e-9)
      before = after
    }
  })

  it('stops by itself when the values stop changing', () => {
    const result = runAlgorithm(pointBasedValueIterationAlgorithm(tigerPomdp(), grid), { maxSteps: 2000 })
    expect(result.status).toBe('converged')
  })
})

describe('rollouts', () => {
  const p = tigerPomdp()
  const { layers } = pomdpValueIteration(p, 8)
  const policy = layers[8] ?? []

  it('is reproducible from the key and keeps one more state and belief than steps', () => {
    const a = simulatePomdp(p, policy, [0.5, 0.5], 12, key(3))
    const b = simulatePomdp(p, policy, [0.5, 0.5], 12, key(3))
    expect(a).toEqual(b)
    expect([a.states.length, a.beliefs.length, a.actions.length, a.rewards.length, a.observations.length]).toEqual([
      13, 13, 12, 12, 12,
    ])
  })

  it('has beliefs that follow the belief update along the actions and observations it drew', () => {
    const run = simulatePomdp(p, policy, [0.5, 0.5], 20, key(5))
    for (let t = 0; t < 20; t++) {
      const next = beliefUpdate(p, run.beliefs[t] ?? [], run.actions[t] ?? 0, run.observations[t] ?? 0).posterior
      expect(run.beliefs[t + 1]?.[0]).toBeCloseTo(next[0] ?? 0, 12)
    }
  })

  it('draws the observation of listening correct with the stated accuracy', () => {
    const run = simulatePomdp(tigerPomdp({ accuracy: 0.85 }), () => TIGER.listen, [1, 0], 4000, key(11))
    // The tiger stays on the left, so "hear left" should come 85% of the time.
    const left = run.observations.filter((o) => o === TIGER.hearLeft).length / 4000
    expect(left).toBeGreaterThan(0.82)
    expect(left).toBeLessThan(0.88)
    expect(new Set(run.states)).toEqual(new Set([0]))
  })

  it('collects on average the discounted value that the alpha vectors promise', () => {
    const horizon = 40
    const exact = pomdpValueIteration(p, horizon).layers[horizon] ?? []
    let total = 0
    const n = 400
    for (let i = 0; i < n; i++) {
      const run = simulatePomdp(p, exact, [0.5, 0.5], horizon, key(100 + i))
      total += run.rewards.reduce((acc, r, t) => acc + p.gamma ** t * r, 0)
    }
    // The horizon-40 plan is the optimal 40-step policy, but the rollout follows it as a stationary policy.
    expect(total / n).toBeGreaterThan(beliefValue(exact, [0.5, 0.5]).value - 3)
  })
})

describe('belief regions of the tiger', () => {
  it('open the left door when it is nearly sure the tiger is on the right, listen in the middle, open the right door otherwise', () => {
    const { layers } = pomdpValueIteration(tigerPomdp(), 20)
    const regions = beliefRegions(layers[20] ?? [])
    const actions = regions.map((r) => r.action)
    expect(actions[0]).toBe(TIGER.openLeft)
    expect(actions[actions.length - 1]).toBe(TIGER.openRight)
    expect(actions.includes(TIGER.listen)).toBe(true)
    expect(regions[0]?.from).toBe(0)
    expect(regions[regions.length - 1]?.to).toBe(1)
    for (let i = 1; i < regions.length; i++) expect(regions[i]?.from).toBeCloseTo(regions[i - 1]?.to ?? -1, 12)
  })
})

describe('the alpha vectors on the tape', () => {
  it('are the last layer of exact value iteration, with their actions', () => {
    const rec = recorder()
    const { state } = runAlgorithm(pomdpValueIterationAlgorithm(tigerPomdp()), {
      maxSteps: 3,
      tracer: rec,
      policy: policies.teaching,
    })
    const layer = state.layers.at(-1) ?? []
    const alphas = tensorSeries(rec.run(), 'alphas').at(-1)
    expect(alphas?.shape).toEqual([layer.length, 2])
    expect(alphas?.values).toEqual(layer.flatMap((v) => v.values))
    expect(tensorSeries(rec.run(), 'actions').at(-1)?.values).toEqual(layer.map((v) => v.action))
  })

  it('are the set point-based value iteration holds', () => {
    const rec = recorder()
    const beliefs = [
      [0.5, 0.5],
      [0.9, 0.1],
      [0.1, 0.9],
    ]
    const { state } = runAlgorithm(pointBasedValueIterationAlgorithm(tigerPomdp(), beliefs), {
      maxSteps: 4,
      tracer: rec,
      policy: policies.teaching,
    })
    expect(tensorSeries(rec.run(), 'alphas').at(-1)?.values).toEqual(state.alphas.flatMap((v) => v.values))
    expect(tensorSeries(rec.run(), 'actions').at(-1)?.values).toEqual(state.alphas.map((v) => v.action))
  })
})
