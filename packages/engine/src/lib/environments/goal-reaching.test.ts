import { describe, expect, it } from 'vitest'
import { bitFlippingFeatures, goalConditionedQ, relabelEpisode } from '../agents/index.ts'
import { foldIn, key } from '../random/index.ts'
import { trainAgent } from '../rl/index.ts'
import {
  achievedGoal,
  type BitFlippingState,
  bitFlipping,
  bitFlippingDistance,
  desiredGoal,
  goalReached,
  goalReward,
  makeBitFlipping,
  makeReachGoal,
  type ReachGoalState,
  reachGoalOptimalSteps,
} from './goal-reaching.ts'

describe('the reaching task', () => {
  it('observes the position then the goal and pays a sparse reward', () => {
    const env = makeReachGoal()
    const r = env.reset(key(3))
    expect(r.observation).toHaveLength(4)
    expect(achievedGoal(r.observation)).toEqual([...r.state.position])
    expect(desiredGoal(r.observation)).toEqual([...r.state.goal])
    const s = env.step({ position: [0.5, 0.5], goal: [0.9, 0.9], t: 0 }, 1, key(0))
    expect(s.reward).toBe(-1)
    expect(s.state.position[0]).toBeCloseTo(0.6, 12)
    const done = env.step({ position: [0.5, 0.5], goal: [0.62, 0.5], t: 0 }, 1, key(0))
    expect([done.reward, done.terminated]).toEqual([0, true])
  })

  it('stays in the square and recomputes rewards for any goal', () => {
    const env = makeReachGoal()
    expect(env.step({ position: [1, 1], goal: [0, 0], t: 0 }, 1, key(0)).state.position).toEqual([1, 1])
    expect(goalReward([0.2, 0.2], [0.21, 0.2])).toBe(0)
    expect(goalReward([0.2, 0.2], [0.5, 0.5])).toBe(-1)
    expect(goalReached([0, 0], [0.04, 0])).toBe(true)
  })

  it('knows the fewest moves to a goal, which a greedy walk achieves', () => {
    const options = { stepSize: 0.1, tolerance: 0.075 }
    expect(reachGoalOptimalSteps([0.5, 0.5], [0.8, 0.5], options)).toBe(3)
    expect(reachGoalOptimalSteps([0.5, 0.5], [0.5, 0.5], options)).toBe(0)
    const env = makeReachGoal(options)
    const state0: ReachGoalState = { position: [0.2, 0.3], goal: [0.7, 0.9], t: 0 }
    let s = state0
    let steps = 0
    while (!goalReached(s.position, s.goal, 0.075) && steps < 50) {
      const dx = s.goal[0] - s.position[0]
      const dy = s.goal[1] - s.position[1]
      const a = Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 3) : dy > 0 ? 0 : 2
      s = env.step(s, a, key(steps)).state
      steps += 1
    }
    expect(steps).toBeLessThanOrEqual(reachGoalOptimalSteps(state0.position, state0.goal, options) + 1)
  })
})

describe('the bit-flipping task', () => {
  it('observes the bits then a goal that differs from them, and flips one bit per action', () => {
    const env = makeBitFlipping({ n: 5 })
    for (let seed = 0; seed < 60; seed++) {
      const r = env.reset(key(seed))
      expect(r.observation).toEqual([...r.state.bits, ...r.state.goal])
      expect(bitFlippingDistance(r.observation)).toBeGreaterThanOrEqual(1)
      expect(r.observation.every((b) => b === 0 || b === 1)).toBe(true)
    }
    const s0 = { bits: [0, 1, 0], goal: [1, 1, 1], t: 0 }
    const s1 = makeBitFlipping({ n: 3 }).step(s0, 1, key(0))
    expect(s1.state.bits).toEqual([0, 0, 0])
    expect(s1.reward).toBe(-1)
    expect(s1.terminated).toBe(false)
  })

  it('draws the goal uniformly among the strings that differ from the start', () => {
    const env = makeBitFlipping({ n: 2 })
    const counts = new Map<number, number>()
    const draws = 600
    for (let seed = 0; seed < draws; seed++) {
      const { state } = env.reset(foldIn(key(1), seed))
      const flips = state.bits.map((b, i) => (b === state.goal[i] ? 0 : 1)).join('')
      counts.set(Number.parseInt(flips, 2), (counts.get(Number.parseInt(flips, 2)) ?? 0) + 1)
    }
    expect(counts.get(0)).toBeUndefined()
    // Three equally likely masks: each near 200 of 600 (standard deviation about 11).
    for (const mask of [1, 2, 3]) expect(Math.abs((counts.get(mask) ?? 0) - draws / 3)).toBeLessThan(50)
  })

  it('pays 0 and ends on the matching step, and truncates after maxSteps', () => {
    const env = makeBitFlipping({ n: 3, maxSteps: 4 })
    let s: BitFlippingState = { bits: [0, 0, 0], goal: [1, 0, 1], t: 0 }
    const first = env.step(s, 0, key(0))
    expect([first.reward, first.terminated, first.truncated]).toEqual([-1, false, false])
    s = first.state
    const last = env.step(s, 2, key(0))
    expect([last.reward, last.terminated, last.truncated, last.info['success']]).toEqual([0, true, false, 1])
    // Flip the same bit back and forth: no success, truncated at the fourth step.
    let t: BitFlippingState = { bits: [0, 0, 0], goal: [1, 1, 1], t: 0 }
    const flags: boolean[] = []
    for (let i = 0; i < 4; i++) {
      const r = env.step(t, 0, key(0))
      flags.push(r.truncated)
      t = r.state
    }
    expect(flags).toEqual([false, false, false, true])
  })

  it('has an optimal return of one flip fewer than the Hamming distance', () => {
    const env = makeBitFlipping({ n: 6 })
    for (let seed = 0; seed < 20; seed++) {
      const r = env.reset(key(seed))
      const distance = bitFlippingDistance(r.observation)
      let total = 0
      let state = r.state
      let steps = 0
      for (let i = 0; i < 6; i++) {
        if (state.bits[i] === state.goal[i]) continue
        const step = env.step(state, i, key(0))
        total += step.reward
        state = step.state
        steps += 1
        if (step.terminated) break
      }
      expect(steps).toBe(distance)
      expect(total).toBeCloseTo(-(distance - 1), 12)
    }
  })

  it('works with hindsight relabelling: a failed episode relabelled with its final bits succeeds', () => {
    const env = makeBitFlipping({ n: 4 })
    const steps = []
    let state = env.reset(key(2)).state
    for (const a of [0, 0, 1]) {
      const before = env.observe?.(state) ?? []
      const step = env.step(state, a, key(0))
      steps.push({
        observation: before,
        action: a,
        reward: step.reward,
        nextObservation: step.observation,
        terminated: step.terminated,
      })
      state = step.state
    }
    const last = relabelEpisode(steps, { strategy: 'final' }, key(0)).at(-1)
    expect([last?.reward, last?.terminated]).toEqual([0, true])
  })

  it('is learnt by goal-conditioned Q-learning with hindsight faster than without it', () => {
    const env = makeBitFlipping({ n: 5 })
    const success = (strategy: 'none' | 'future'): number => {
      const agent = goalConditionedQ(env, {
        features: bitFlippingFeatures(5),
        nActions: 5,
        alpha: 0.2,
        gamma: 0.9,
        epsilon: 0.1,
        her: { strategy, k: 4 },
      })
      const run = trainAgent(env, agent, { episodes: 150, seed: 3, checkpoints: false })
      return run.returns.slice(-40).filter((x, i) => x > -(run.lengths.slice(-40)[i] ?? 0)).length / 40
    }
    expect(success('future')).toBeGreaterThan(success('none') + 0.2)
  })

  it('is a registered definition', () => {
    expect(bitFlipping.create({ n: 6 }).spec.maxEpisodeSteps).toBe(6)
    expect(() => makeBitFlipping({ n: 0 })).toThrow(/positive integer/)
    expect(() => makeBitFlipping({ n: 3, maxSteps: 0 })).toThrow(/maxSteps/)
  })
})
