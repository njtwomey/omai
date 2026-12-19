/**
 * The typed channels of the distributional, actor-critic, policy-gradient, model-based and planning agents. Switching
 * them on changes nothing an agent computes or draws, every value fits its declaration, and what is reported agrees
 * with what was done.
 */

import { describe, expect, it } from 'vitest'
import { argmaxOf } from '../base/index.ts'
import {
  cartPole,
  cartPoleModel,
  cliffWalking,
  nim,
  pendulum,
  pendulumModel,
  randomWalk,
  tMaze,
  tMazeActionMask,
} from '../environments/index.ts'
import { foldIn, key } from '../random/index.ts'
import { type Agent, make, type ObservableAgent, type PerStep, type Transition, trainAgent } from '../rl/index.ts'
import { matmul, mean, sum, toArray, toFlat } from '../tensor/index.ts'
import { ddpg, sac, sacDiscrete, td3 } from './actor-critic.ts'
import { cemAgent, lqrAgent, mpcAgent, swingUpAgent } from './control.ts'
import { c51, iqn, qrDqn, rainbow } from './distributional.ts'
import { categoricalTd, quantileTd } from './distributional-td.ts'
import { dreamer, mbpo, muZero, pets } from './model-based.ts'
import {
  alphaZero,
  alphaZeroAgent,
  gameMctsAgent,
  mctsAgent,
  minimaxAgent,
  policyIterationAgent,
  sweepingPlannerAgent,
  valueIterationAgent,
} from './planning.ts'
import { a2c, maskablePpo, ppo, recurrentPpo, reinforce, trpo } from './policy-gradient.ts'
import { lagrangianPpo } from './safe.ts'
import { dqn } from './value-based.ts'

const cart = () => make(cartPole)
const walk = () => randomWalk.create({ n: 3 })
const value = { hidden: [8], learningStarts: 16, batchSize: 8, explorationSteps: 40 }
const still = [0.01, 0, 0.02, 0]

/**
 * The same run with nothing switched on and with everything: equal returns, equal final state (the parameters, buffers
 * and counters, so every number and draw). Every channel of the run is then read, which checks it against its
 * declaration.
 */
function unchanged<G, O, A, L extends PerStep<L>, Q extends PerStep<Q>>(
  env: () => Parameters<typeof trainAgent<G, unknown, O, A>>[0],
  agent: ObservableAgent<G, O, A, L, Q>,
  steps: number,
) {
  const off = trainAgent(env(), agent, { maxSteps: steps, seed: 1 })
  const on = trainAgent(env(), agent.withObservables({ learn: 'all', act: 'all' }), { maxSteps: steps, seed: 1 })
  expect(on.returns).toEqual(off.returns)
  expect(on.agent).toEqual(off.agent)
  const series = Object.entries(on.observed as Readonly<Record<string, { readonly steps: unknown }>>)
  expect(series.map(([name]) => name).sort()).toEqual(
    [...Object.keys(agent.channels.learn), ...Object.keys(agent.channels.act)].sort(),
  )
  for (const [, read] of series) expect(read).toBeDefined()
  return on
}

/** A query answers with the action `act` gives for the same key, under several keys. */
function agrees<G, O, A>(
  agent: Agent<G, O, A> & { query(s: G, o: O, k: ReturnType<typeof key>): { action: A } },
  state: G,
  observation: O,
) {
  for (let i = 0; i < 6; i++) {
    const k = foldIn(key(7), i)
    expect(agent.query(state, observation, k).action).toEqual(agent.act(state, observation, k))
  }
}

describe('the distributional agents with their channels on', () => {
  it('c51: the values are the means of the distributions the action was chosen from', () => {
    const agent = c51(cart(), { ...value, atoms: 11, vMin: 0, vMax: 50 })
    const run = unchanged(cart, agent, 32)
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, still)
    for (let i = 0; i < 12; i++) {
      const asked = on.query(run.agent, still, foldIn(key(3), i))
      const o = asked.observed
      const means = toFlat(matmul(o['act/atom-probabilities'], o['act/atoms']))
      expect(means).toEqual(toFlat(o['act/values']))
      if (o['act/explored'] === 0) expect(asked.action).toBe(argmaxOf(toFlat(o['act/values'])))
    }
    expect(toFlat(run.observed['learn/loss'].values).at(-1)).toBe(run.agent.loss)
    expect(run.agent.updates).toBeGreaterThan(0)
  })

  it('rainbow: its noise explores, so it never says it drew at random', () => {
    const agent = rainbow(cart(), { ...value, atoms: 11, vMin: 0, vMax: 50 })
    const run = unchanged(cart, agent, 28)
    const asked = agent.withObservables({ act: 'all' }).query(run.agent, still, key(2))
    expect(asked.observed['act/explored']).toBe(0)
    expect(toFlat(asked.observed['act/probabilities'])[asked.action]).toBe(1)
    expect(argmaxOf(toFlat(asked.observed['act/values']))).toBe(asked.action)
  })

  it('qrDqn: the values are the means of the quantiles', () => {
    const agent = qrDqn(cart(), { ...value, quantiles: 8 })
    const run = unchanged(cart, agent, 32)
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, still)
    const o = on.query(run.agent, still, key(2)).observed
    expect(o['act/quantiles'].shape).toEqual([2, 8])
    expect(toFlat(mean(o['act/quantiles'], 1))).toEqual(toFlat(o['act/values']))
  })

  it('iqn: the quantiles are read at the fractions of this draw', () => {
    const sizes = { embedding: 4, quantiles: 4, targetQuantiles: 4, policySamples: 6 }
    const agent = iqn(cart(), { ...value, ...sizes, distortion: { kind: 'cvar', eta: 0.5 } })
    const run = unchanged(cart, agent, 28)
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, still)
    const o = on.query(run.agent, still, key(2)).observed
    expect(o['act/quantiles'].shape).toEqual([2, 6])
    for (const tau of toFlat(o['act/fractions'])) expect(tau).toBeLessThanOrEqual(0.5)
    for (const [a, quantiles] of (toArray(o['act/quantiles']) as number[][]).entries())
      expect(toFlat(o['act/values'])[a]).toBeCloseTo(toFlat(mean(quantiles))[0] ?? Number.NaN, 12)
  })

  it('quantile and categorical TD: the whole table as learnt, and the rows of the state behind an action', () => {
    const quantile = quantileTd(walk(), { levels: 4 })
    const run = unchanged(walk, quantile, 25)
    expect(toFlat(run.observed['learn/quantiles'].values.at(-1) ?? fail())).toEqual(Array.from(run.agent.theta))
    expect(toFlat(run.observed['learn/values'].values.at(-1) ?? fail())).toEqual(Array.from(run.agent.Q))
    const asked = quantile.withObservables({ act: 'all' }).query(run.agent, 1, key(2))
    expect(asked.action).toBe(quantile.act(run.agent, 1, key(2)))
    expect(asked.observed['act/quantiles'].shape).toEqual([2, 4])
    expect(toFlat(asked.observed['act/probabilities'])).toEqual([0.5, 0.5])

    const categorical = categoricalTd(walk(), { atoms: 5, vMin: 0, vMax: 1 })
    const other = unchanged(walk, categorical, 25)
    const o = categorical.withObservables({ act: 'all' }).query(other.agent, 1, key(2)).observed
    const means = toFlat(matmul(o['act/atom-probabilities'], o['act/atoms']))
    for (const [a, q] of toFlat(o['act/values']).entries()) expect(means[a]).toBeCloseTo(q, 12)
    for (const p of toFlat(sum(o['act/atom-probabilities'], 1))) expect(p).toBeCloseTo(1, 12)
  })
})

describe('the off-policy actor-critics with their channels on', () => {
  const swing = () => make(pendulum)
  const small = { hidden: [8], learningStarts: 16, batchSize: 8 }
  const up = [-0.5, 0.8, 1]

  it('ddpg and td3: the action is the mean and the noise, and the value is the critic of it', () => {
    for (const agent of [ddpg(pendulum.create(), small), td3(pendulum.create(), small)]) {
      const run = unchanged(swing, agent, 28)
      expect(toFlat(run.observed['act/explored'].values).slice(0, 16)).toEqual(Array(16).fill(1))
      expect(toFlat(run.observed['learn/critic-loss'].values).at(-1)).toBe(run.agent.stats['criticLoss'])
      const on = agent.withObservables({ act: 'all' })
      agrees(on, run.agent, up)
      const asked = on.query(run.agent, up, key(2))
      const o = asked.observed
      // The pendulum's torque lies in [-2, 2], so one unit of noise is 2.
      const sum0 = (toFlat(o['act/mean'])[0] ?? 0) + 2 * (toFlat(o['act/noise'])[0] ?? 0)
      expect(asked.action[0]).toBeCloseTo(Math.max(-2, Math.min(2, sum0)), 12)
      expect(Number.isFinite(o['act/value'])).toBe(true)
    }
  })

  it('sac: the mode is the greedy action and the spread is positive', () => {
    const agent = sac(pendulum.create(), small)
    const run = unchanged(swing, agent, 28)
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, up)
    const o = on.query(run.agent, up, key(2)).observed
    expect(toFlat(o['act/mean'])).toEqual(agent.greedy(run.agent, up))
    expect(toFlat(o['act/std'])[0]).toBeGreaterThan(0)
    expect(toFlat(run.observed['learn/alpha'].values).at(-1)).toBe(run.agent.stats['alpha'])
  })

  it('sacDiscrete: the probabilities it samples from and the values it weighs them by', () => {
    const agent = sacDiscrete(cartPole.create(), small)
    const run = unchanged(cart, agent, 28)
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, still)
    const o = on.query(run.agent, still, key(2)).observed
    expect(toFlat(sum(o['act/probabilities']))[0]).toBeCloseTo(1, 12)
    expect(o['act/values'].shape).toEqual([2])
    expect(o['act/explored']).toBe(0)
  })
})

describe('the policy-gradient agents with their channels on', () => {
  const rollout = { hidden: [8], nSteps: 16, batchSize: 8 }

  it('reinforce and a2c: the distribution the action is drawn from, and the losses of the last update', () => {
    for (const agent of [reinforce(cartPole.create(), { hidden: [8] }), a2c(cartPole.create(), { hidden: [8] })]) {
      const run = unchanged(cart, agent, 40)
      expect(run.agent.updates).toBeGreaterThan(0)
      expect(toFlat(run.observed['learn/policy-loss'].values).at(-1)).toBe(run.agent.stats['policyLoss'])
      const on = agent.withObservables({ act: 'all' })
      agrees(on, run.agent, still)
      const policy = on.query(run.agent, still, key(2)).observed['act/policy']
      if (!policy.discrete) throw new Error('cart-pole actions are discrete')
      expect(argmaxOf(toFlat(policy.probabilities))).toBe(agent.greedy(run.agent, still))
      expect(toFlat(sum(policy.probabilities))[0]).toBeCloseTo(1, 12)
      expect(run.observed['act/policy'].values).toHaveLength(40)
    }
  })

  it('a2c over a box: the mean is the greedy action', () => {
    const agent = a2c(pendulum.create(), { hidden: [8], nSteps: 8 })
    const run = unchanged(() => make(pendulum), agent, 20)
    const up = [-0.5, 0.8, 1]
    const policy = agent.withObservables({ act: 'all' }).query(run.agent, up, key(2)).observed['act/policy']
    if (policy.discrete) throw new Error('pendulum actions are continuous')
    expect(toFlat(policy.mean)).toEqual(agent.greedy(run.agent, up))
    expect(toFlat(policy.std)[0]).toBeGreaterThan(0)
  })

  it('trpo, ppo and Lagrangian ppo: what their updates report', () => {
    const trust = unchanged(cart, trpo(cartPole.create(), { ...rollout, criticUpdates: 2 }), 40)
    const accepted = toFlat(trust.observed['learn/line-search-success'].values).at(-1)
    expect(accepted).toBe(trust.agent.stats['lineSearchSuccess'])
    const clipped = unchanged(cart, ppo(cartPole.create(), { ...rollout, nEpochs: 2, objective: 'kl' }), 40)
    expect(toFlat(clipped.observed['learn/kl-coefficient'].values).at(-1)).toBe(clipped.agent.klCoef)
    expect(toFlat(clipped.observed['learn/clip-fraction'].values).at(-1)).toBe(clipped.agent.stats['clipFraction'])
    const cost = (t: Transition<readonly number[], unknown>) => Math.abs(t.nextObservation[0] ?? 0)
    const safe = lagrangianPpo(cartPole.create(), { ...rollout, nEpochs: 2, cost })
    const priced = unchanged(cart, safe, 40)
    expect(toFlat(priced.observed['learn/lagrange-multiplier'].values).at(-1)).toBe(priced.agent.lagrange)
    agrees(safe.withObservables({ act: 'all' }), priced.agent, still)
  })

  it('maskable ppo: the actions that were allowed, beside the distribution over them', () => {
    const corridor = () => make(tMaze, { length: 2 })
    const agent = maskablePpo(tMaze.create(), { ...rollout, nEpochs: 2, actionMask: tMazeActionMask })
    const run = unchanged(corridor, agent, 40)
    expect(run.observed['act/mask'].values).toHaveLength(40)
    const junction = [0, 0, 0, 1]
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, junction)
    const o = on.query(run.agent, junction, key(2)).observed
    expect(toFlat(o['act/mask'])).toEqual([1, 0, 1, 1])
    const policy = o['act/policy']
    if (!policy.discrete) throw new Error('the T-maze actions are discrete')
    expect(toFlat(policy.probabilities)[1]).toBe(0)
  })

  it('recurrent ppo: the memory behind the action, and what was done from it', () => {
    const corridor = () => make(tMaze, { length: 2 })
    const agent = recurrentPpo(tMaze.create(), { nSteps: 16, batchSize: 8, nEpochs: 2, hidden: [], hiddenSize: 6 })
    const run = unchanged(corridor, agent, 40)
    expect(run.agent.updates).toBe(2)
    expect(toFlat(run.observed['learn/approx-kl'].values).at(-1)).toBe(run.agent.stats['approxKl'])
    for (const h of run.observed['act/memory'].values) expect(h.shape).toEqual([6])
    const sign = [1, 0, 0, 0]
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, sign)
    // The query reads the observation on from the memory the state holds, as a memory policy does from its own.
    const memory = agent.memoryPolicy?.(run.agent)
    if (memory === undefined) throw new Error('no memory policy')
    const first = memory.step(memory.start(), sign, key(2))
    const fresh = on.query({ ...run.agent, memory: agent.init(key(0)).memory }, sign, key(2)).observed
    expect(toFlat(fresh['act/memory'])).toEqual(toFlat((first.memory as { h: (typeof fresh)['act/memory'] }).h))
    // withObservables keeps the memory policy.
    expect(on.memoryPolicy).toBeDefined()
  })
})

describe('the model-based agents with their channels on', () => {
  const swing = () => make(pendulum)
  const up = [-0.5, 0.8, 1]
  const ensemble = { hidden: [8], members: 2, warmup: 16, trainEvery: 16, gradientSteps: 5, batchSize: 8 }
  const planner = { ...ensemble, horizon: 3, population: 8, iterations: 2, particles: 2 }

  it('pets: the plan whose first action is taken, and the returns its planner scored', () => {
    const agent = pets(pendulum.create(), planner)
    const run = unchanged(swing, agent, 24)
    const plans = run.observed['act/plan'].values
    expect(plans.at(0)?.shape).toEqual([0, 1])
    expect(plans.at(-1)?.shape).toEqual([3, 1])
    expect(run.observed['act/returns'].values.at(0)?.shape).toEqual([0])
    expect(run.observed['act/returns'].values.at(-1)?.shape).toEqual([8])
    expect(toFlat(run.observed['act/explored'].values).at(-1)).toBe(0)
    expect(toFlat(run.observed['learn/trainings'].values).at(-1)).toBe(run.agent.trainings)
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, up)
    // An observation with no stored plan is planned afresh; the stored one is reused.
    const fresh = on.query(run.agent, up, key(2))
    expect(toFlat(fresh.observed['act/plan'])[0]).toBe(fresh.action[0])
    const stored = on.query(run.agent, run.agent.plannedFor ?? [], key(2))
    expect(stored.observed['act/value']).toBe(run.agent.planValue)
    expect(toFlat(stored.observed['act/returns'])).toEqual(run.agent.planReturns)
  })

  it("mbpo: what its ensemble learnt, beside the learner's own channels", () => {
    const env = cartPole.create()
    const learner = dqn(env, { hidden: [8], learningStarts: 8, batchSize: 4, explorationSteps: 40 })
    const agent = mbpo(env, learner, { ...ensemble, rollouts: 2 })
    expect(Object.keys(agent.channels.act)).toEqual(Object.keys(learner.channels.act))
    expect(Object.keys(agent.channels.learn)).toEqual([
      ...Object.keys(learner.channels.learn),
      'learn/model-loss',
      'learn/trainings',
      'learn/model-transitions',
    ])
    const run = unchanged(cart, agent, 24)
    const fed = toFlat(run.observed['learn/model-transitions'].values).at(-1)
    expect(fed).toBe(run.agent.modelTransitions)
    expect(run.agent.modelTransitions).toBeGreaterThan(0)
  })

  it('dreamer: the latent state, distribution and value behind an action', () => {
    const sizes = { embed: 4, deter: 4, stoch: 2, hidden: 8, batchSize: 4, sequenceLength: 4, horizon: 3 }
    const small = { ...sizes, warmup: 12, trainEvery: 6 }
    const check = <A extends number | readonly number[]>(
      create: () => Parameters<typeof trainAgent<unknown, unknown, readonly number[], A>>[0],
      agent: ReturnType<typeof dreamer<A>>,
      observation: readonly number[],
    ) => {
      const run = unchanged(create, agent, 30)
      expect(run.agent.updates).toBeGreaterThan(0)
      expect(toFlat(run.observed['learn/world-loss'].values).at(-1)).toBe(run.agent.worldLoss)
      const on = agent.withObservables({ act: 'all' })
      agrees(on, run.agent, observation)
      const o = on.query(run.agent, observation, key(2)).observed
      expect(o['act/belief'].shape).toEqual([6])
      expect(o['act/explored']).toBe(0)
      return o['act/policy'].discrete
    }
    const swinging = () => make(pendulum, {}, { maxEpisodeSteps: 8 })
    const balancing = () => make(cartPole, {}, { maxEpisodeSteps: 8 })
    expect(check(swinging, dreamer(pendulum.create(), small), up)).toBe(false)
    expect(check(balancing, dreamer<number>(cartPole.create(), small), still)).toBe(true)
  })

  it('muzero: the search behind an action', () => {
    const agent = muZero(cartPole.create(), { hidden: 8, latent: 4, simulations: 6, warmup: 8, batchSize: 4 })
    const run = unchanged(cart, agent, 20)
    expect(toFlat(run.observed['learn/loss'].values).at(-1)).toBe(run.agent.loss)
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, still)
    const o = on.query(run.agent, still, key(2)).observed
    expect(toFlat(sum(o['act/visits']))[0]).toBe(6)
    expect(toFlat(sum(o['act/priors']))[0]).toBeCloseTo(1, 12)
    expect(toFlat(sum(o['act/probabilities']))[0]).toBeCloseTo(1, 12)
  })
})

describe('the dynamic-programming and search agents with their channels on', () => {
  const cliff = () => make(cliffWalking, {}, { maxEpisodeSteps: 12 })

  it('value and policy iteration: the action values behind the plan', () => {
    for (const agent of [valueIterationAgent(cliffWalking.create()), policyIterationAgent(cliffWalking.create())]) {
      expect(Object.keys(agent.channels.learn)).toEqual([])
      const run = unchanged(cliff, agent, 15)
      const on = agent.withObservables({ act: 'all' })
      agrees(on, run.agent, 36)
      const asked = on.query(run.agent, 36, key(2))
      const q = toFlat(asked.observed['act/values'])
      expect(q[asked.action]).toBe(Math.max(...q))
    }
  })

  it('a sweeping planner: the values its sweeps leave', () => {
    const agent = sweepingPlannerAgent(cliffWalking.create(), { sweeps: 3 })
    const run = unchanged(cliff, agent, 30)
    expect(run.agent.iterations).toBeGreaterThan(0)
    expect(toFlat(run.observed['learn/iterations'].values).at(-1)).toBe(run.agent.iterations)
    expect(toFlat(run.observed['learn/state-values'].values.at(-1) ?? fail())).toEqual(run.agent.V)
    expect(toFlat(run.observed['learn/residual'].values).at(0)).toBe(Number.POSITIVE_INFINITY)
  })

  it('mcts: the visits and values of the root', () => {
    const balancing = () => make(cartPole, {}, { maxEpisodeSteps: 6 })
    const agent = mctsAgent(cartPole.create(), { simulations: 20, depth: 8 })
    const run = unchanged(balancing, agent, 6)
    const on = agent.withObservables({ act: 'all' })
    agrees(on, run.agent, still)
    const asked = on.query(run.agent, still, key(2))
    const visits = toFlat(asked.observed['act/visits'])
    expect(toFlat(sum(asked.observed['act/visits']))[0]).toBe(20)
    expect(visits[asked.action]).toBe(Math.max(...visits))
  })

  const game = nim.create({ heaps: [2, 3] })
  const position = game.reset(key(0))

  it('a game search: an entry per legal move', () => {
    const agent = gameMctsAgent(game, { simulations: 40 })
    const on = agent.withObservables({ act: 'all' })
    agrees(on, null, position)
    const asked = on.query(null, position, key(2))
    const moves = toFlat(asked.observed['act/moves'])
    expect(asked.observed['act/moves'].dtype).toBe('int32')
    expect(moves).toEqual(game.legalActions?.(position, 'player_0'))
    const visits = toFlat(asked.observed['act/visits'])
    expect(visits[moves.indexOf(asked.action)]).toBe(Math.max(...visits))
  })

  it('minimax: the move taken has the largest value, which is the position value', () => {
    for (const agent of [minimaxAgent(game), minimaxAgent(game, { depth: 2, evaluate: () => 0.25 })]) {
      const asked = agent.withObservables({ act: 'all' }).query(null, position, key(2))
      expect(asked.action).toBe(agent.act(null, position, key(2)))
      const values = toFlat(asked.observed['act/values'])
      const moves = toFlat(asked.observed['act/moves'])
      expect(values).toHaveLength(moves.length)
      expect(asked.observed['act/value']).toBe(Math.max(...values))
      expect(values[moves.indexOf(asked.action)]).toBe(asked.observed['act/value'])
      expect(asked.observed['act/nodes']).toBeGreaterThan(1)
    }
  })

  it('alphaZero: the priors of the network and the search they guide', () => {
    const options = { hidden: [8], iterations: 1, gamesPerIteration: 1, trainSteps: 1, simulations: 4 }
    const { params } = alphaZero(game, options)
    for (const simulations of [0, 16]) {
      // The agent takes the network's and the search's options; iterations is the training's alone.
      const { iterations: _iterations, ...agentOptions } = options
      const agent = alphaZeroAgent(game, params, { ...agentOptions, simulations })
      const on = agent.withObservables({ act: 'all' })
      agrees(on, params, position)
      const asked = on.query(params, position, key(2))
      expect(toFlat(sum(asked.observed['act/priors']))[0]).toBeCloseTo(1, 12)
      expect(toFlat(sum(asked.observed['act/visits']))[0]).toBe(simulations === 0 ? 0 : simulations)
      expect(asked.observed['act/values'].shape).toEqual(asked.observed['act/moves'].shape)
    }
  })
})

describe('the control agents with their channels on', () => {
  const swing = () => make(pendulum, {}, { maxEpisodeSteps: 6 })
  const toState = (o: readonly number[]) => [Math.atan2(o[1] ?? 0, o[0] ?? 1), o[2] ?? 0] as const
  const up = [-0.5, 0.8, 1]

  it('lqr: the deviation it feeds back and the control before rounding', () => {
    const agent = lqrAgent<number>(cartPoleModel())
    const run = unchanged(cart, agent, 8)
    const asked = agent.withObservables({ act: 'all' }).query(run.agent, [0, 0, 0.05, 0], key(2))
    expect(toFlat(asked.observed['act/deviation'])).toEqual([0, 0, 0.05, 0])
    expect(asked.observed['act/control'].shape).toEqual([1])
  })

  it('swing-up: the energy and which controller acts', () => {
    const agent = swingUpAgent()
    const run = unchanged(swing, agent, 8)
    const on = agent.withObservables({ act: 'all' })
    expect(on.query(run.agent, [1, 0, 0], key(2)).observed).toEqual({ 'act/energy': 0, 'act/balancing': 1 })
    const hanging = on.query(run.agent, [-1, 0, 0], key(2)).observed
    expect(hanging['act/energy']).toBeCloseTo(-30, 12)
    expect(hanging['act/balancing']).toBe(0)
  })

  it('mpc and cem: the plan whose first control is applied, and the candidates scored', () => {
    const agents = [
      mpcAgent(pendulumModel(), { horizon: 4, toState }),
      mpcAgent(pendulumModel(), { planner: 'cem', horizon: 4, population: 8, toState }),
      mpcAgent(pendulumModel(), { planner: 'mppi', horizon: 4, population: 8, toState }),
      cemAgent(pendulum.create(), { toState, horizon: 4, population: 8 }),
    ]
    for (const [i, agent] of agents.entries()) {
      const run = unchanged(swing, agent, 8)
      const on = agent.withObservables({ act: 'all' })
      agrees(on, run.agent, up)
      const asked = on.query(run.agent, up, key(2))
      expect(asked.observed['act/plan'].shape).toEqual([4, 1])
      expect(asked.action[0]).toBeCloseTo(Math.max(-2, Math.min(2, toFlat(asked.observed['act/plan'])[0] ?? 0)), 12)
      expect(asked.observed['act/returns'].shape).toEqual([i === 0 ? 0 : 8])
    }
  })
})

function fail(): never {
  throw new Error('no value')
}
