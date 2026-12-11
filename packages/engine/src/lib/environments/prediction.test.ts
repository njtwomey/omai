import { describe, expect, it } from 'vitest'
import { type Key, key, uniform } from '../random/index.ts'
import { mdpFromEnv, policyEvaluation, runEpisode } from '../rl/index.ts'
import {
  BAIRD_BEHAVIOUR,
  BAIRD_FEATURES,
  BAIRD_TARGET,
  BAIRD_TRUTH,
  INFINITE_VARIANCE_VALUE,
  makeBairdCounterexample,
  makeInfiniteVariance,
  makeMaximisationBias,
  makeRandomWalk,
  randomWalkValues,
} from './prediction.ts'

const uniformPolicy = (_o: number, k: Key): number => ((uniform(k, []).data[0] ?? 0) < 0.5 ? 0 : 1)

describe('the random walk', () => {
  it('has the closed-form values of the books, equal to the exact solve of its own model', () => {
    for (const options of [{ n: 5 }, { n: 19, leftReward: -1 }, { n: 7, rightReward: 3 }]) {
      const mdp = mdpFromEnv(makeRandomWalk(options), 1)
      const exact = policyEvaluation(mdp, new Array(options.n).fill([0.5, 0.5]) as number[][])
      for (const [i, v] of randomWalkValues(options).entries()) expect(v).toBeCloseTo(exact[i] ?? Number.NaN, 10)
    }
    expect(randomWalkValues({ n: 5 }).map((v) => Math.round(v * 6))).toEqual([1, 2, 3, 4, 5])
  })

  it('solves the walk with jumps by the linear system: antisymmetric and increasing', () => {
    const v = randomWalkValues({ n: 21, jump: 4, leftReward: -1 })
    for (let i = 0; i < 21; i++) expect((v[i] ?? 0) + (v[20 - i] ?? 0)).toBeCloseTo(0, 10)
    for (let i = 1; i < 21; i++) expect(v[i] ?? 0).toBeGreaterThan(v[i - 1] ?? 0)
  })

  it('pays the value of the middle state on average when a random policy runs it', () => {
    const env = makeRandomWalk({ n: 5 })
    let total = 0
    const episodes = 3000
    for (let e = 0; e < episodes; e++) total += runEpisode(env, uniformPolicy, key(e)).return
    expect(total / episodes).toBeCloseTo(randomWalkValues({ n: 5 })[2] ?? Number.NaN, 1)
    expect(Math.abs(total / episodes - 0.5)).toBeLessThan(0.04)
  })
})

describe("Baird's counterexample", () => {
  it('has the features of the book and zero true values that the weights represent exactly', () => {
    expect(BAIRD_FEATURES).toHaveLength(7)
    expect(BAIRD_FEATURES[0]).toEqual([2, 0, 0, 0, 0, 0, 0, 1])
    expect(BAIRD_FEATURES[6]).toEqual([0, 0, 0, 0, 0, 0, 1, 2])
    expect(BAIRD_TRUTH.values).toEqual([0, 0, 0, 0, 0, 0, 0])
    expect(BAIRD_BEHAVIOUR[0]).toBeCloseTo(6 / 7, 12)
    expect(BAIRD_TARGET).toEqual([0, 1])
  })

  it('moves to a uniform upper state on the dashed action and to the lower state on the solid one', () => {
    const m = makeBairdCounterexample().model
    expect(m?.transitions(3, 1)).toEqual([{ probability: 1, state: 6, reward: 0, terminated: false }])
    const dashed = m?.transitions(6, 0) ?? []
    expect(dashed.map((o) => o.state)).toEqual([0, 1, 2, 3, 4, 5])
    expect(dashed.every((o) => Math.abs(o.probability - 1 / 6) < 1e-12 && !o.terminated)).toBe(true)
  })
})

describe('the infinite-variance process', () => {
  it('pays 1 under the always-left policy', () => {
    const env = makeInfiniteVariance()
    let total = 0
    for (let e = 0; e < 500; e++) total += runEpisode(env, () => 0, key(e)).return
    expect(total / 500).toBe(INFINITE_VARIANCE_VALUE)
  })
})

describe('the maximisation-bias example', () => {
  it('has A with right (ends, 0) and left (to B), and B with the branches that end with N(mean, sd)', () => {
    const env = makeMaximisationBias({ branches: 4, sd: 0, mean: -0.25 })
    expect(env.legalActions(0)).toEqual([0, 1])
    expect(env.legalActions(1)).toEqual([0, 1, 2, 3])
    expect(env.actionSpace).toMatchObject({ kind: 'discrete', n: 4 })
    expect(env.observationSpace).toMatchObject({ kind: 'discrete', n: 2 })
    const start = env.reset(key(0))
    expect(start.state).toBe(0)
    const right = env.step(0, 0, key(1))
    expect([right.reward, right.terminated]).toEqual([0, true])
    const left = env.step(0, 1, key(1))
    expect([left.state, left.reward, left.terminated]).toEqual([1, 0, false])
    const atB = env.step(1, 2, key(2))
    expect([atB.reward, atB.terminated]).toEqual([-0.25, true])
    expect(() => env.step(0, 2, key(3))).toThrow(/not allowed in state 0/)
    expect(() => env.step(1, 4, key(3))).toThrow(/not allowed in state 1/)
    expect(() => makeMaximisationBias({ branches: 1 })).toThrow(/at least 2/)
    expect(() => makeMaximisationBias({ sd: -1 })).toThrow(/sd/)
  })

  it('pays N(-0.1, 1) at B by default: mean and spread of a few thousand draws, the same for every branch', () => {
    const env = makeMaximisationBias()
    const draws = Array.from({ length: 2000 }, (_, i) => env.step(1, i % 8, key(i)).reward)
    const m = draws.reduce((a, b) => a + b, 0) / draws.length
    const v = draws.reduce((a, b) => a + (b - m) ** 2, 0) / draws.length
    expect(Math.abs(m + 0.1)).toBeLessThan(0.1)
    expect(Math.abs(Math.sqrt(v) - 1)).toBeLessThan(0.1)
    const sums = [0, 0]
    for (let i = 0; i < 1000; i++) {
      sums[0] = (sums[0] ?? 0) + env.step(1, 0, key(5000 + i)).reward
      sums[1] = (sums[1] ?? 0) + env.step(1, 7, key(9000 + i)).reward
    }
    expect(Math.abs((sums[0] ?? 0) / 1000 - (sums[1] ?? 0) / 1000)).toBeLessThan(0.2)
  })
})
