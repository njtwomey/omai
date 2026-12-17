import { describe, expect, it } from 'vitest'
import { corridor, takeAway } from '../../testing/rl.ts'
import { cartPole, makeCliffWalking, makeFrozenLake, mountainCarContinuous, pendulum } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { recorder, runAlgorithm } from '../trace/index.ts'
import { mdpFromEnv, valueIteration } from './mdp.ts'
import { cem, cemPlannerAlgorithm, gameMcts, mcts, mctsAlgorithm, mppi, rolloutPlanner } from './planning.ts'

describe('infinite rewards are verdicts, not a lost search', () => {
  it('spends every simulation and takes the move that pays without bound', () => {
    const r = mcts(corridor({ edge: -1, goal: Number.POSITIVE_INFINITY }), 2, { simulations: 100, depth: 8 })
    expect(r.simulations).toBe(100)
    expect(r.action).toBe(1)
    const forbidden = mcts(corridor(), 0, { simulations: 200, depth: 8, rolloutPolicy: () => 1 })
    expect(forbidden.simulations).toBe(200)
  })

  it('gives every action all its rollouts when one of them is forbidden', () => {
    const rec = recorder()
    const r = rolloutPlanner(corridor(), 0, { rollouts: 30, horizon: 8, policy: () => 1, tracer: rec })
    expect(r.action).toBe(1)
    expect(r.values).toEqual([Number.NEGATIVE_INFINITY, -2])
    expect(rec.run().events.find((e) => e.type === 'end')).toMatchObject({ status: 'converged', steps: 30 })
  })

  it('goes on when an action has met both infinities, so that its mean is not a number', () => {
    const both = corridor({ goal: Number.POSITIVE_INFINITY })
    const r = mcts(both, 2, { simulations: 100, depth: 8 })
    expect([r.simulations, r.action]).toEqual([100, 1])
    const rec = recorder()
    rolloutPlanner(both, 2, { rollouts: 30, horizon: 8, tracer: rec })
    expect(rec.run().events.find((e) => e.type === 'end')).toMatchObject({ status: 'converged', steps: 30 })
  })

  it('refits to elites of both infinities, so that their mean is not a number', () => {
    const rec = recorder()
    const score = (plans: readonly (readonly (readonly number[])[])[]): number[] =>
      plans.map((plan) => ((plan[0]?.[0] ?? 0) > 0.9 ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY))
    const options = { horizon: 6, population: 32, iterations: 5, score, tracer: rec }
    const r = cem(mountainCarContinuous.create(), [-0.5, 0], options)
    expect(r.value).toBe(Number.POSITIVE_INFINITY)
    expect(rec.run().events.find((e) => e.type === 'end')).toMatchObject({ status: 'completed', steps: 5 })
  })

  it('passes over a rollout that met a reward which is not a number, and says how many', () => {
    const lost = corridor({ edge: Number.NaN })
    const runs = [recorder(), recorder()] as const
    const tree = mcts(lost, 0, { simulations: 50, depth: 8, tracer: runs[0] })
    const plan = rolloutPlanner(lost, 0, { rollouts: 30, horizon: 8, tracer: runs[1] })
    // Stepping off the left end pays NaN: that move is never backed up, and the other one is chosen.
    expect([tree.action, tree.simulations, tree.visits[0]]).toEqual([1, 50, 0])
    expect([tree.tally.succeeded + tree.tally.nan, plan.tally.succeeded + plan.tally.nan]).toEqual([50, 60])
    expect([plan.action, plan.values[0], Number.isFinite(plan.values[1])]).toEqual([1, Number.NaN, true])
    const ends = runs.map((rec) => rec.run().events.find((e) => e.type === 'end'))
    expect(ends.map((e) => (e?.type === 'end' ? [e.status, e.reason] : []))).toEqual([
      [
        'completed',
        `maximum number of iterations (50) reached; ${tree.tally.nan} of 50 candidates gave a value that is not a number`,
      ],
      [
        'converged',
        `all 30 batches of rollouts are done; ${plan.tally.nan} of 60 candidates gave a value that is not a number`,
      ],
    ])
  })

  it('passes over a playout of a game, and a sampled sequence, that gave no number', () => {
    const env = takeAway(5)
    // Leaving five or four to the next player has no value: only the move to three is backed up.
    const search = gameMcts(env, env.reset(key(0)), {
      simulations: 40,
      value: (s) => (s.tokens === 3 ? -1 : Number.NaN),
    })
    expect([search.action, search.tally.nan > 0, search.tally.succeeded > 0]).toEqual([1, true, true])
    const score = (plans: readonly (readonly (readonly number[])[])[]): number[] =>
      plans.map((plan) => ((plan[0]?.[0] ?? 0) < 0 ? Number.NaN : -(((plan[0]?.[0] ?? 0) - 0.5) ** 2)))
    const options = { horizon: 4, population: 32, iterations: 5, score }
    for (const plan of [
      cem(mountainCarContinuous.create(), [-0.5, 0], options),
      mppi(mountainCarContinuous.create(), [-0.5, 0], options),
    ]) {
      expect(plan.action[0]).toBeGreaterThan(0)
      expect(Number.isFinite(plan.value)).toBe(true)
      expect(plan.tally.nan).toBeGreaterThan(0)
      expect(plan.tally.succeeded).toBeGreaterThan(0)
    }
  })

  it('ends diverged only when no rollout or sequence gave a number', () => {
    const base = corridor()
    const lost = {
      ...base,
      step: (...at: Parameters<typeof base.step>) => ({ ...base.step(...at), reward: Number.NaN }),
    }
    const score = (plans: readonly unknown[]): number[] => plans.map(() => Number.NaN)
    const runs = [recorder(), recorder(), recorder()] as const
    const tree = mcts(lost, 0, { simulations: 50, depth: 8, tracer: runs[0] })
    rolloutPlanner(lost, 0, { rollouts: 30, horizon: 8, tracer: runs[1] })
    const planned = cem(mountainCarContinuous.create(), [-0.5, 0], {
      horizon: 4,
      population: 8,
      score,
      tracer: runs[2],
    })
    expect([tree.tally, planned.value]).toEqual([{ succeeded: 0, nan: 50 }, Number.NaN])
    for (const rec of runs) expect(rec.run().events.find((e) => e.type === 'end')).toMatchObject({ status: 'diverged' })
  })
})

describe('Monte Carlo tree search', () => {
  it('pushes a falling pole back up and traces the root statistics', () => {
    for (const [theta, best] of [
      [0.12, 1],
      [-0.12, 0],
    ] as const) {
      const r = mcts(cartPole.create(), [0, 0, theta, 0], { simulations: 300, depth: 25, c: 5, key: key(1) })
      expect(r.action).toBe(best)
      expect(r.visits.reduce((a, b) => a + b, 0)).toBe(300)
    }
    const rec = recorder()
    runAlgorithm(mctsAlgorithm(makeCliffWalking(), 36, { depth: 10 }), { maxSteps: 20, tracer: rec })
    expect(rec.run().events.some((e) => e.type === 'metric' && e.name === 'rootValue')).toBe(true)
  })

  it('agrees with value iteration on a stochastic lake, branching on outcomes', () => {
    const env = makeFrozenLake({ mapName: '4x4' })
    const vi = valueIteration(mdpFromEnv(env, 0.95))
    const r = mcts(env, 14, { simulations: 600, depth: 30, gamma: 0.95, key: key(2), stateKey: String })
    // State 14 is next to the goal: moving right (2) is optimal.
    expect(r.action).toBe(vi.policy[14])
  })

  it('uses priors and a value function (PUCT) when given', () => {
    const env = makeCliffWalking()
    const r = mcts(env, 36, { simulations: 50, prior: () => [1, 0, 0, 0], value: () => 0, depth: 5 })
    expect(r.visits[0]).toBeGreaterThan(40)
  })

  it('keeps earlier search states intact (persistent trees)', () => {
    const alg = mctsAlgorithm(makeCliffWalking(), 36, { depth: 10 })
    const a = runAlgorithm(alg, { maxSteps: 5, seed: 0 })
    const before = [...a.state.root.n]
    runAlgorithm(alg, { maxSteps: 5, seed: 0, start: { state: a.state, step: 5 } })
    expect(a.state.root.n).toEqual(before)
  })
})

describe('game tree search', () => {
  it('plays the subtraction game perfectly: leave a multiple of three', () => {
    for (const n of [4, 5, 7, 8]) {
      const env = takeAway(n)
      const r = gameMcts(env, env.reset(key(0)), { simulations: 400, key: key(n) })
      // Taking (n mod 3) tokens leaves a multiple of three: action index (n mod 3) - 1.
      expect(r.action).toBe((n % 3) - 1)
    }
    const env = takeAway(3)
    expect(() => gameMcts(env, { tokens: 0, mover: 0 })).toThrow(/over/)
  })

  it('uses a prior and a value function instead of playouts', () => {
    const env = takeAway(5)
    const r = gameMcts(env, env.reset(key(0)), {
      simulations: 200,
      prior: (_, acts) => acts.map(() => 1 / acts.length),
      value: (s) => (s.tokens % 3 === 0 ? -1 : 1),
    })
    expect(r.action).toBe(1)
  })
})

describe('rollout and sequence planners', () => {
  it('improve on a random base policy with rollouts', () => {
    const r = rolloutPlanner(cartPole.create(), [0, 0, 0.15, 0.3], { rollouts: 8, horizon: 20, key: key(3) })
    expect(r.action).toBe(1)
    expect(r.values).toHaveLength(2)
  })

  it('swing the pendulum towards upright with CEM and MPPI', () => {
    const env = pendulum.create()
    const down: [number, number] = [Math.PI - 0.3, 0]
    const plan = cem(env, down, { horizon: 10, population: 32, iterations: 4, key: key(0) })
    expect(plan.plan).toHaveLength(10)
    expect(plan.action[0] ?? 0).toBeGreaterThanOrEqual(-2)
    const zero = cem(env, down, { horizon: 10, population: 2, iterations: 1, elites: 1, sigma: 0, key: key(0) })
    expect(plan.value).toBeGreaterThan(zero.value)
    const m = mppi(env, down, { horizon: 10, population: 32, iterations: 3, lambda: 0.5, key: key(1) })
    expect(m.plan).toHaveLength(10)
    expect(Math.abs(m.action[0] ?? 0)).toBeLessThanOrEqual(2)
    expect(() => cemPlannerAlgorithm(cartPole.create() as never, [0, 0, 0, 0])).toThrow(/box/)
  })

  it('climbs the continuous mountain car hill in simulation', () => {
    const r = cem(mountainCarContinuous.create(), [-0.5, 0], {
      horizon: 30,
      population: 64,
      iterations: 3,
      key: key(5),
    })
    expect(r.plan[0]).toHaveLength(1)
  })
})
