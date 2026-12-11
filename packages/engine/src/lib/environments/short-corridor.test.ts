import { describe, expect, it } from 'vitest'
import { fminbound } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { mdpFromEnv, policyEvaluation } from '../rl/index.ts'
import {
  makeShortCorridor,
  SHORT_CORRIDOR_BEST_RIGHT,
  shortCorridor,
  shortCorridorEnv,
  shortCorridorReturn,
} from './short-corridor.ts'

const shared = (p: number): number[][] => [0, 1, 2, 3].map(() => [1 - p, p])

describe('the short corridor', () => {
  it('has the expected return of the shared policy in closed form, for any probability of going right', () => {
    const mdp = shortCorridor()
    for (const p of [0.05, 0.25, 0.5, 0.586, 0.9]) {
      expect(policyEvaluation(mdp, shared(p))[0]).toBeCloseTo(shortCorridorReturn(p), 8)
    }
    expect(shortCorridorReturn(0.5)).toBe(-12)
  })

  it('is best at 2 - sqrt(2), where the return is -6 - 4 sqrt(2), and worse for any deterministic policy', () => {
    const mdp = shortCorridor()
    const best = fminbound((p) => -(policyEvaluation(mdp, shared(p))[0] ?? 0), { bounds: [0.01, 0.99], tol: 1e-9 })
    expect(best.x).toBeCloseTo(SHORT_CORRIDOR_BEST_RIGHT, 6)
    expect(shortCorridorReturn(SHORT_CORRIDOR_BEST_RIGHT)).toBeCloseTo(-6 - 4 * Math.SQRT2, 10)
    // Always right never leaves cell 1 for the goal, always left never leaves cell 0: both are far worse.
    expect(shortCorridorReturn(0.99)).toBeLessThan(-100)
    expect(shortCorridorReturn(0.01)).toBeLessThan(-100)
    expect(shortCorridorReturn(SHORT_CORRIDOR_BEST_RIGHT)).toBeGreaterThan(shortCorridorReturn(0.5))
  })

  it('discounts: a smaller gamma gives a smaller loss from cell 0', () => {
    const undiscounted = policyEvaluation(shortCorridor(), shared(0.5))[0] ?? 0
    const discounted = policyEvaluation(shortCorridor({ gamma: 0.9 }), shared(0.5))[0] ?? 0
    expect(discounted).toBeGreaterThan(undiscounted)
    expect(discounted).toBeLessThan(-1)
  })

  it('has an environment with the same table whose observations do not identify the cell', () => {
    const env = makeShortCorridor()
    const table = shortCorridor()
    const fromEnv = mdpFromEnv(env, 1)
    expect(Array.from(fromEnv.transitions)).toEqual(Array.from(table.transitions))
    expect(Array.from(fromEnv.rewards)).toEqual(Array.from(table.rewards))
    // Cell 0 keeps the agent on a left move, cell 1 swaps the actions, cell 2 reaches the goal on the right.
    expect(env.step(0, 0, key(0)).state).toBe(0)
    expect(env.step(1, 0, key(0)).state).toBe(2)
    expect(env.step(1, 1, key(0)).state).toBe(0)
    const last = env.step(2, 1, key(0))
    expect([last.state, last.terminated, last.reward]).toEqual([3, true, -1])
    for (const s of [0, 1, 2]) expect(env.step(s, 1, key(1)).observation).toBe(0)
    expect(env.reset(key(0)).observation).toBe(0)
    expect(shortCorridorEnv.create().observationSpace).toMatchObject({ kind: 'discrete', n: 1 })
  })
})
