import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { maxOf } from '../base/index.ts'
import {
  blackjack,
  cartPole,
  cliffWalking,
  frozenLake,
  mountainCarContinuous,
  pendulum,
} from '../environments/index.ts'
import { foldIn, key } from '../random/index.ts'
import type { BoxSpace } from '../space/index.ts'
import { type Env, resetAfter } from './env.ts'
import { greedyPolicy, mdpFromEnv, valueIteration } from './mdp.ts'
import {
  flattenObservation,
  frameStack,
  normalizeObservation,
  oneHotObservation,
  pixelObservation,
  timeAwareObservation,
} from './observation-wrappers.ts'
import {
  actionRepeat,
  clipAction,
  clipReward,
  episodeStatistics,
  normalizeReward,
  potentialShaping,
  rescaleAction,
  runningMeanStd,
  stickyAction,
  timeLimit,
  transformAction,
  transformObservation,
  transformReward,
  transformTransition,
  updateRunningMeanStd,
} from './wrappers.ts'

function run<S, O, A>(env: Env<S, O, A>, action: A, steps: number, seed = 0): { states: S[]; last: S } {
  let s = env.reset(key(seed)).state
  const states = [s]
  for (let t = 0; t < steps; t++) {
    const r = env.step(s, action, foldIn(key(seed), t))
    s = r.terminated || r.truncated ? resetAfter(env, r.state, foldIn(key(seed + 1), t)).state : r.state
    states.push(s)
  }
  return { states, last: s }
}

describe('time limits and episode statistics', () => {
  it('truncates exactly at the limit, never on a terminal step', () => {
    const env = timeLimit(pendulum.create(), 3)
    let s = env.reset(key(0)).state
    const flags: boolean[] = []
    for (let t = 0; t < 3; t++) {
      const r = env.step(s, [0], key(t))
      flags.push(r.truncated)
      s = r.state
    }
    expect(flags).toEqual([false, false, true])
    const term = timeLimit(cartPole.create(), 1)
    const r = term.step({ inner: [0, 0, 0.3, 0], t: 0 }, 1, key(0))
    expect([r.terminated, r.truncated]).toEqual([true, false])
    expect(() => timeLimit(cartPole.create(), 0)).toThrow(/at least 1/)
  })

  it('records returns and lengths in info and keeps the last episodes across resets', () => {
    const env = episodeStatistics(timeLimit(cartPole.create(), 50), { bufferLength: 2 })
    const { last } = run(env, 1, 60)
    expect(last.episodes).toBeGreaterThanOrEqual(3)
    expect(last.returns.length).toBe(2)
    expect(last.returns).toEqual(last.lengths)
    let s = env.reset(key(5)).state
    for (;;) {
      const r = env.step(s, 0, key(9))
      s = r.state
      if (r.terminated || r.truncated) {
        expect(r.info['episode']).toEqual({ r: s.episodeReturn, l: s.episodeLength })
        break
      }
    }
  })
})

describe('reward and action wrappers', () => {
  it('normalises rewards by the running variance of the discounted return', () => {
    const env = normalizeReward(cartPole.create(), { gamma: 0.5 })
    const { last } = run(env, 1, 30)
    expect(last.stats.count).toBeGreaterThan(30)
    const frozen = normalizeReward(cartPole.create(), { update: false })
    expect(frozen.step(frozen.reset(key(0)).state, 1, key(1)).reward).toBeCloseTo(1 / Math.sqrt(1 + 1e-8), 12)
    expect(() => normalizeReward(cartPole.create(), { gamma: 2 })).toThrow(/gamma/)
  })

  it('transforms and clips rewards, observations and actions', () => {
    const base = cartPole.create()
    const s = base.reset(key(0)).state
    expect(transformReward(base, (r) => -r).step(s, 1, key(1)).reward).toBe(-1)
    expect(clipReward(base, -0.25, 0.25).step(s, 1, key(1)).reward).toBe(0.25)
    expect(transformObservation(base, (o) => o[0]).step(s, 1, key(1)).observation).toBe(
      base.step(s, 1, key(1)).observation[0],
    )
    const named = transformAction(base, (a: 'left' | 'right') => (a === 'right' ? 1 : 0))
    expect(named.step(s, 'right', key(1)).state).toEqual(base.step(s, 1, key(1)).state)
    expect(() => clipReward(base, 1, 0)).toThrow(/max/)
    // Models pass through observation and reward wrappers (the rewards mapped) but not action wrappers.
    expect(transformObservation(frozenLake.create(), (o) => o).model).toBeDefined()
    expect(transformReward(frozenLake.create(), (r) => r).model).toBeDefined()
    expect(transformAction(frozenLake.create(), (a: number) => a).model).toBeUndefined()
  })

  it('clips and rescales box actions', () => {
    const env = mountainCarContinuous.create()
    const s = env.reset(key(0)).state
    const clipped = clipAction(env)
    expect(clipped.step(s, [5], key(1)).state).toEqual(env.step(s, [1], key(1)).state)
    const rescaled = rescaleAction(pendulum.create(), 0, 1)
    expect((rescaled.actionSpace as BoxSpace).low).toBe(0)
    const p = pendulum.create()
    const ps = p.reset(key(2)).state
    expect(rescaled.step(ps, [0.75], key(0)).state).toEqual(p.step(ps, [1], key(0)).state)
    expect(() => rescaleAction(p, 1, 1)).toThrow(/min < max/)
    expect(() => clipAction(cartPole.create() as never)).toThrow(/box/)
  })

  it('repeats actions, summing rewards and stopping at the end of an episode', () => {
    const env = actionRepeat(cartPole.create(), 3)
    const s = env.reset(key(0)).state
    expect(env.step(s, 1, key(1)).reward).toBe(3)
    const r = env.step([0, 0, 0.2, 1], 0, key(1))
    expect(r.terminated).toBe(true)
    expect(r.reward).toBeLessThan(3)
    expect(() => actionRepeat(cartPole.create(), 0)).toThrow(/positive/)
  })

  it('makes actions sticky: with p = 1 the first action repeats forever, with p = 0 never', () => {
    const always = stickyAction(cartPole.create(), 1)
    let s = always.reset(key(0)).state
    for (let t = 0; t < 4; t++) s = always.step(s, t === 0 ? 1 : 0, key(t)).state
    expect(s.last).toBe(1)
    const never = stickyAction(cartPole.create(), 0)
    let n = never.reset(key(0)).state
    n = never.step(n, 1, key(0)).state
    n = never.step(n, 0, key(1)).state
    expect(n.last).toBe(0)
    expect(never.spec.deterministic).toBe(false)
  })
})

describe('observation wrappers', () => {
  it('normalises observations with running statistics carried by resetFrom', () => {
    const env = normalizeObservation(timeLimit(cartPole.create(), 20))
    const { last } = run(env, 1, 50)
    // One update per step and per reset: more than the 51 observations of a single episode.
    expect(last.stats.count).toBeGreaterThan(51)
    const stats = updateRunningMeanStd(runningMeanStd(2, 0), [
      [1, 2],
      [3, 6],
    ])
    expect(stats.mean).toEqual([2, 4])
    expect(stats.var).toEqual([1, 4])
    expect(updateRunningMeanStd(stats, [])).toBe(stats)
  })

  it('stacks frames, padding with the first observation', () => {
    const env = frameStack(cartPole.create(), 3)
    const r = env.reset(key(0))
    expect(r.observation).toEqual([r.observation[2], r.observation[2], r.observation[2]])
    const r1 = env.step(r.state, 1, key(1))
    expect(r1.observation[0]).toEqual(r.observation[0])
    expect(r1.observation[2]).not.toEqual(r.observation[2])
    expect(env.observationSpace.kind).toBe('tuple')
    const zero = frameStack(cartPole.create(), 2, { padding: { value: [0, 0, 0, 0] } })
    expect(zero.reset(key(0)).observation[0]).toEqual([0, 0, 0, 0])
  })

  it('flattens tuples, one-hot encodes discrete observations and appends time', () => {
    expect(flattenObservation(blackjack.create()).reset(key(0)).observation.length).toBe(3)
    const oh = oneHotObservation(frozenLake.create())
    expect(oh.reset(key(0)).observation).toEqual([1, ...new Array<number>(15).fill(0)])
    expect(() => oneHotObservation(cartPole.create() as never)).toThrow(/discrete/)
    const ta = timeAwareObservation(cartPole.create(), { horizon: 10 })
    const s0 = ta.reset(key(0))
    const s1 = ta.step(s0.state, 1, key(1))
    expect([s0.observation[4], s1.observation[4]]).toEqual([0, 0.1])
  })

  it('renders pixel observations, in colour or grey', () => {
    const env = pixelObservation(cartPole.create(), { width: 60, height: 40 })
    const o = env.reset(key(0)).observation
    expect(o.shape).toEqual([40, 60, 3])
    expect(maxOf(Array.from(o.data).slice(0, 3))).toBe(255)
    const grey = pixelObservation(cartPole.create(), { width: 30, height: 20, grayscale: true })
    expect(grey.step(grey.reset(key(0)).state, 1, key(1)).observation.shape).toEqual([20, 30, 1])
  })
})

describe('transformTransition', () => {
  it('shows the map the observation, the action, the next observation and the reward of the step', () => {
    const seen: unknown[] = []
    const env = transformTransition(cartPole.create(), (o, a, o2, r, end) => {
      seen.push([o, a, o2, r, end])
      return 10 * r
    })
    const start = env.reset(key(0))
    const step = env.step(start.state, 1, key(1))
    expect(seen).toEqual([[start.observation, 1, step.observation, 1, { terminated: false, truncated: false }]])
    expect(step.reward).toBe(10)
  })

  it('keeps the model with every outcome reward mapped, so the exact solution sees the new rewards', () => {
    const env = transformTransition(cliffWalking.create(), (_o, _a, _o2, r) => 2 * r)
    const base = mdpFromEnv(cliffWalking.create(), 0.9)
    const mapped = mdpFromEnv(env, 0.9)
    expect(Array.from(mapped.rewards)).toEqual(Array.from(base.rewards, (r) => 2 * r))
    expect(Array.from(mapped.transitions)).toEqual(Array.from(base.transitions))
  })

  it('rejects an environment that has no observe', () => {
    const { observe: _observe, ...bare } = cartPole.create()
    expect(() => transformTransition(bare, (_o, _a, _o2, r) => r)).toThrow(/observe/)
  })
})

describe('potentialShaping', () => {
  // A potential that is not the optimal value: the Manhattan distance to the goal cell of the 4 x 12 cliff grid.
  const phi = (o: number): number => -(Math.abs(Math.floor(o / 12) - 3) + Math.abs((o % 12) - 11))

  it('adds gamma phi(o2) - phi(o) to the reward of a step and phi of a terminal observation counts as 0', () => {
    const gamma = 0.9
    const plain = cartPole.create()
    const env = potentialShaping(plain, (o) => (o[0] ?? 0) ** 2 + 3, { gamma })
    const start = env.reset(key(0))
    let state = start.state
    let previous = start.observation
    for (let t = 0; t < 40; t++) {
      const k = foldIn(key(1), t)
      const a = t % 2
      const base = plain.step(state, a, k)
      const shaped = env.step(state, a, k)
      const after = base.terminated ? 0 : (base.observation[0] ?? 0) ** 2 + 3
      expect(shaped.reward).toBeCloseTo(base.reward + gamma * after - ((previous[0] ?? 0) ** 2 + 3), 12)
      expect(shaped.state).toEqual(base.state)
      if (base.terminated || base.truncated) break
      state = base.state
      previous = base.observation
    }
  })

  it('keeps the potential of a terminal observation when terminalZero is false', () => {
    const goal = 47
    const withZero = potentialShaping(cliffWalking.create(), phi, { gamma: 1 })
    const without = potentialShaping(cliffWalking.create(), phi, { gamma: 1, terminalZero: false })
    // From the cell above the goal, moving down (action 2) reaches the goal; phi(goal) is 0 here, so lift it.
    const lifted = (o: number): number => phi(o) + 5
    const keep = potentialShaping(cliffWalking.create(), lifted, { gamma: 1, terminalZero: false })
    const zero = potentialShaping(cliffWalking.create(), lifted, { gamma: 1 })
    const k = key(0)
    const above = goal - 12
    expect(keep.step(above, 2, k).terminated).toBe(true)
    expect(keep.step(above, 2, k).reward - zero.step(above, 2, k).reward).toBeCloseTo(lifted(goal), 12)
    expect(without.step(above, 2, k).reward).toBeCloseTo(withZero.step(above, 2, k).reward + phi(goal), 12)
  })

  it('shifts the optimal action values by the potential: Q*_shaped(s, a) = Q*(s, a) - phi(s), so the optimal policy is unchanged', () => {
    const gamma = 0.9
    const base = valueIteration(mdpFromEnv(cliffWalking.create(), gamma), { tol: 1e-13 })
    const shaped = valueIteration(mdpFromEnv(potentialShaping(cliffWalking.create(), phi, { gamma }), gamma), {
      tol: 1e-13,
    })
    expect(base.converged && shaped.converged).toBe(true)
    for (const [s, row] of base.Q.entries()) {
      for (const [a, q] of row.entries()) expect((shaped.Q[s]?.[a] ?? 0) + phi(s)).toBeCloseTo(q, 8)
      expect((shaped.V[s] ?? 0) + phi(s)).toBeCloseTo(base.V[s] ?? 0, 8)
    }
    // The shaped greedy action is optimal for the unshaped problem too (equal up to ties).
    const greedy = greedyPolicy(shaped.Q)
    for (const [s, a] of greedy.entries()) expect(base.Q[s]?.[a] ?? -Infinity).toBeCloseTo(base.V[s] ?? 0, 8)
  })

  it('does change the optimal policy when the potential is not applied with the learner discount (a sanity check of the test)', () => {
    const gamma = 0.9
    // Shaping with gamma = 1 but solving with 0.9 is not potential-based for that problem: Q is not just shifted.
    const base = valueIteration(mdpFromEnv(cliffWalking.create(), gamma), { tol: 1e-13 })
    const off = valueIteration(
      mdpFromEnv(
        potentialShaping(cliffWalking.create(), (o) => 40 * phi(o), { gamma: 1 }),
        gamma,
      ),
      {
        tol: 1e-13,
      },
    )
    const gap = Math.max(
      ...base.Q.flatMap((row, s) => row.map((q, a) => Math.abs((off.Q[s]?.[a] ?? 0) + 40 * phi(s) - q))),
    )
    expect(gap).toBeGreaterThan(1)
  })

  it('telescopes along any episode: the discounted shaping terms sum to gamma^T phi(final) - phi(first) (property)', () => {
    const gamma = 0.95
    const plain = cliffWalking.create()
    const env = potentialShaping(plain, phi, { gamma })
    fc.assert(
      fc.property(fc.nat(10_000), (seed) => {
        let state = env.reset(key(seed)).state
        let total = 0
        let discount = 1
        const first = state
        let last = state
        let ended = false
        for (let t = 0; t < 60 && !ended; t++) {
          const k = foldIn(key(seed), t)
          const a = Math.floor(((seed * 7919 + t * 104729) % 4) + 4) % 4
          const base = plain.step(state, a, k)
          const shaped = env.step(state, a, k)
          total += discount * (shaped.reward - base.reward)
          discount *= gamma
          state = base.state
          last = base.state
          ended = base.terminated
        }
        const final = ended ? 0 : phi(last)
        expect(total).toBeCloseTo(discount * final - phi(first), 9)
      }),
    )
  })
})
