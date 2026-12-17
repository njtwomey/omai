/**
 * The typed channels of the bandits, the episodic exploration agents and the wrappers around agents: switching them on
 * changes no action, state or return, and what they report is what the agent did.
 */

import { describe, expect, it } from 'vitest'
import { argmaxOf } from '../base/index.ts'
import {
  bernoulliBandit,
  cartPole,
  changePointBandit,
  contextualLinearBandit,
  makeRiverSwim,
} from '../environments/index.ts'
import { key } from '../random/index.ts'
import { type Agent, make, type ObservableAgent, timeLimit, trainAgent } from '../rl/index.ts'
import { sum, type Tensor, toFlat } from '../tensor/index.ts'
import {
  epsilonGreedyBandit,
  exp3,
  gradientBandit,
  klUcb,
  linearThompson,
  linUcb,
  runBandit,
  thompsonBernoulli,
  thompsonGaussian,
  ucb1,
} from './bandits.ts'
import { psrlAgent, rmaxAgent, ucbviAgent } from './episodic-exploration.ts'
import { countBonusModule, intrinsicReward } from './exploration.ts'
import { mbpo } from './model-based.ts'
import { discountedUcb, slidingWindowUcb } from './non-stationary-bandits.ts'
import { predicateShield, shield } from './safe.ts'
import { dqn } from './value-based.ts'

const coin = () => bernoulliBandit.create({ probs: [0.2, 0.5, 0.8] })
const drift = () => changePointBandit.create()
const linear = () => contextualLinearBandit.create({ arms: 3, dimension: 2 })
// River swim never ends by itself: the time limit is what makes its episodes.
const river = () => timeLimit(makeRiverSwim({ n: 4 }), 6)
const cart = () => make(cartPole)
const small = { hidden: [8], learningStarts: 20, batchSize: 8, explorationSteps: 60 }

const last = <T>(xs: readonly T[]): T => {
  const x = xs.at(-1)
  if (x === undefined) throw new Error('no value')
  return x
}

/** The runs of a bandit agent with nothing on and with everything on, which must pull alike. */
function compared<G, O, L, Q, LC, QC>(
  env: () => Parameters<typeof runBandit<G, unknown, O, L, Q, LC, QC>>[0],
  plain: ObservableAgent<G, O, number, L, Q>,
  watched: ObservableAgent<G, O, number, L, Q, LC, QC>,
  pulls = 25,
) {
  const off = runBandit(env(), plain, { pulls, seed: 3 })
  const on = runBandit(env(), watched, { pulls, seed: 3 })
  expect([on.actions, on.rewards, on.regret, on.agent]).toEqual([off.actions, off.rewards, off.regret, off.agent])
  expect(off.observed).toEqual({})
  return on
}

const all = { learn: 'all', act: 'all' } as const
const chosen = (values: readonly Tensor[]): number[] => values.map((v) => argmaxOf(toFlat(v)))
const totals = (values: readonly Tensor[]): number[] => values.map((v) => toFlat(sum(v))[0] ?? Number.NaN)

describe('context-free bandits with their channels on', () => {
  it('epsilon-greedy takes a best estimate where it did not explore, with probabilities that sum to one', () => {
    const make = () => epsilonGreedyBandit(coin(), { epsilon: 0.3 })
    const on = compared(coin, make(), make().withObservables(all), 40)
    const explored = toFlat(on.observed['act/explored'].values)
    expect(new Set(explored)).toEqual(new Set([0, 1]))
    on.observed['act/values'].values.forEach((v, i) => {
      const values = toFlat(v)
      if (explored[i] === 0) expect(values[on.actions[i] ?? 0]).toBe(Math.max(...values))
    })
    for (const t of totals(on.observed['act/probabilities'].values)) expect(t).toBeCloseTo(1, 12)
    expect(toFlat(last(on.observed['learn/estimates'].values))).toEqual(Array.from(on.agent.estimates))
  })

  it('KL-UCB pulls the arm of the largest bound it reports', () => {
    const on = compared(coin, klUcb(coin()), klUcb(coin()).withObservables(all))
    expect(chosen(on.observed['act/bounds'].values)).toEqual(on.actions)
    expect(toFlat(last(on.observed['learn/counts'].values))).toEqual(Array.from(on.agent.counts))
  })

  it('Thompson sampling pulls the arm of the largest sample it reports', () => {
    const on = compared(coin, thompsonBernoulli(coin()), thompsonBernoulli(coin()).withObservables(all))
    expect(chosen(on.observed['act/samples'].values)).toEqual(on.actions)
    expect(toFlat(last(on.observed['learn/alpha'].values))).toEqual(Array.from(on.agent.alpha))
    expect(toFlat(last(on.observed['learn/beta'].values))).toEqual(Array.from(on.agent.beta))
  })

  it('Gaussian Thompson sampling reports the posterior it sampled from, with the variance known and not', () => {
    for (const options of [{}, { variance: 1 }]) {
      const make = () => thompsonGaussian(coin(), options)
      const on = compared(coin, make(), make().withObservables(all))
      expect(chosen(on.observed['act/samples'].values)).toEqual(on.actions)
      const arms = options.variance === undefined ? 3 : 0
      expect(toFlat(last(on.observed['act/precisions'].values))).toHaveLength(arms)
      expect(toFlat(last(on.observed['learn/posterior-rates'].values))).toHaveLength(arms)
      expect(toFlat(last(on.observed['learn/posterior-means'].values))).toHaveLength(3)
    }
  })

  it('EXP3 reports the distribution it drew from and the estimate that moved the weight', () => {
    const on = compared(coin, exp3(coin(), { gamma: 0.3 }), exp3(coin(), { gamma: 0.3 }).withObservables(all))
    const drawn = on.observed['act/probabilities'].values.map(toFlat)
    const left = on.observed['learn/probabilities'].values.map(toFlat)
    expect(drawn.slice(1)).toEqual(left.slice(0, -1))
    expect(toFlat(on.observed['learn/estimate'].values)).toEqual(
      on.rewards.map((r, i) => r / (drawn[i]?.[on.actions[i] ?? 0] ?? 1)),
    )
  })

  it('the gradient bandit reports preferences, the policy they give and the advantage', () => {
    const on = compared(coin, gradientBandit(coin()), gradientBandit(coin()).withObservables(all))
    expect(on.observed['act/preferences'].values.slice(1).map(toFlat)).toEqual(
      on.observed['learn/preferences'].values.slice(0, -1).map(toFlat),
    )
    for (const t of totals(on.observed['act/probabilities'].values)) expect(t).toBeCloseTo(1, 12)
    expect(toFlat(on.observed['learn/advantage'].values)[0]).toBe(0)
    expect(toFlat(on.observed['learn/baseline'].values).at(-1)).toBe(on.agent.baseline)
  })

  it('the strategies of the table have the learn channels of every bandit', () => {
    const agent = ucb1(coin()).withObservables({ learn: { 'learn/means': true } })
    expect(Object.keys(runBandit(coin(), agent, { pulls: 2 }).observed)).toEqual(['learn/means'])
  })
})

describe('linear bandits with their channels on', () => {
  it('LinUCB pulls the arm of the largest bound, above its estimate', () => {
    const on = compared(linear, linUcb(linear()), linUcb(linear()).withObservables(all))
    expect(chosen(on.observed['act/bounds'].values)).toEqual(on.actions)
    const values = on.observed['act/values'].values.map(toFlat)
    on.observed['act/bounds'].values.forEach((b, i) => {
      for (const [a, bound] of toFlat(b).entries())
        expect(bound).toBeGreaterThan(values[i]?.[a] ?? Number.POSITIVE_INFINITY)
    })
    expect(last(on.observed['learn/theta'].values).shape).toEqual([1, 2])
  })

  it('linear Thompson sampling pulls the arm of the largest sample', () => {
    const make = () => linearThompson(linear(), { model: 'disjoint', v: 0.5 })
    const on = compared(linear, make(), make().withObservables(all))
    expect(chosen(on.observed['act/samples'].values)).toEqual(on.actions)
    expect(last(on.observed['act/theta'].values).shape).toEqual([3, 2])
  })
})

describe('forgetting bandits with their channels on', () => {
  it('sliding-window UCB reports the window it compares', () => {
    const make = () => slidingWindowUcb(drift(), { window: 10 })
    const on = compared(drift, make(), make().withObservables(all), 30)
    expect(chosen(on.observed['act/bounds'].values)).toEqual(on.actions)
    expect(totals(on.observed['learn/counts'].values).at(-1)).toBe(10)
    expect(toFlat(last(on.observed['learn/means'].values))).toHaveLength(4)
  })

  it('discounted UCB reports fractional counts', () => {
    const make = () => discountedUcb(drift(), { discount: 0.9 })
    const on = compared(drift, make(), make().withObservables(all), 30)
    expect(chosen(on.observed['act/bounds'].values)).toEqual(on.actions)
    expect(totals(on.observed['learn/counts'].values).at(-1)).toBeCloseTo((1 - 0.9 ** 30) / 0.1, 10)
  })
})

describe('episodic exploration with its channels on', () => {
  const options = { horizon: 6 }
  const agents = {
    rmax: () => rmaxAgent(river(), { ...options, visitThreshold: 2, rMax: 1 }),
    ucbvi: () => ucbviAgent(river(), { ...options, bonusScale: 0.1, rMax: 1 }),
    psrl: () => psrlAgent(river(), options),
  }

  it('learns and returns as it does without them', () => {
    for (const make of Object.values(agents)) {
      const off = trainAgent(river(), make(), { episodes: 3, seed: 2 })
      const on = trainAgent(river(), make().withObservables(all), { episodes: 3, seed: 2 })
      expect(on.steps).toBe(18)
      expect([on.returns, on.agent]).toEqual([off.returns, off.agent])
      expect(toFlat(sum(last(on.observed['learn/visits'].values)))[0]).toBe(on.steps)
      expect(last(on.observed['learn/policy'].values).shape).toEqual([6, 4])
      expect(toFlat(on.observed['act/step'].values).slice(0, 7)).toEqual([0, 1, 2, 3, 4, 5, 0])
      expect(toFlat(last(on.observed['learn/values'].values))).toEqual(
        on.agent.plan.values.slice(0, 6).flatMap((v) => v.slice(0, 4)),
      )
    }
  })

  it('takes the best action of the values it reports, and tells the tries of the state', () => {
    for (const make of [agents.rmax, agents.psrl]) {
      const agent = make().withObservables(all)
      const trained = trainAgent(river(), agent, { episodes: 2, seed: 4 }).agent
      for (let s = 0; s < 4; s++) {
        const asked = agent.query(trained, s, key(0))
        expect(argmaxOf(toFlat(asked.observed['act/values']))).toBe(asked.action)
        expect(Math.max(...toFlat(asked.observed['act/values']))).toBe(asked.observed['act/value'])
        expect(toFlat(asked.observed['act/visits'])).toEqual(Array.from(trained.counts.n.slice(2 * s, 2 * s + 2)))
      }
    }
  })
})

describe('a wrapper around an agent', () => {
  const bonus = () => countBonusModule<readonly number[], number>(cart())

  it('keeps the wrapped channels and adds its own, changing nothing', () => {
    const make = () => intrinsicReward(dqn(cart(), small), bonus(), { scale: 0.1 })
    const off = trainAgent(cart(), make(), { maxSteps: 60, seed: 1 })
    const agent = make().withObservables(all)
    const on = trainAgent(cart(), agent, { maxSteps: 60, seed: 1 })
    expect([on.returns, on.agent.agent.params, on.agent.lastBonus]).toEqual([
      off.returns,
      off.agent.agent.params,
      off.agent.lastBonus,
    ])
    expect(off.observed).toEqual({})
    expect(toFlat(on.observed['learn/loss'].values).at(-1)).toBe(on.agent.agent.loss)
    expect(toFlat(on.observed['learn/intrinsic'].values).at(-1)).toBe(on.agent.lastBonus)
    expect(toFlat(on.observed['learn/shaped-reward'].values).at(-1)).toBe(1 + 0.1 * on.agent.lastBonus)
    expect(on.observed['act/values'].values).toHaveLength(60)
    expect(Object.keys(agent.channels.learn)).toContain('learn/loss')
    expect(Object.keys(agent.channels.learn)).toContain('learn/intrinsic')
    // Read back from the agent too, and asked about one decision.
    expect(Object.keys(agent.query(on.agent, [0, 0, 0, 0], key(1)).observed)).toEqual(Object.keys(agent.channels.act))
  })

  it('keeps what was switched on before it was wrapped, and no channel of its own', () => {
    const inner = dqn(cart(), small).withObservables({ learn: 'all' })
    const agent = intrinsicReward(inner, bonus())
    const on = trainAgent(cart(), agent, { maxSteps: 5 })
    expect(Object.keys(on.observed)).toEqual(Object.keys(inner.channels.learn))
    expect(on.observed['learn/loss'].values.shape).toEqual([5])
    expect(Object.keys(trainAgent(cart(), agent.withObservables({}), { maxSteps: 2 }).observed)).toEqual([])
    expect(() => agent.withObservables({ learn: { 'learn/other': true } as never })).toThrow(
      /no channel 'learn\/other'/,
    )
  })

  it('has channels of its own around an agent with none', () => {
    const plain: Agent<null, readonly number[], number> = {
      name: 'still',
      config: {},
      init: () => null,
      act: () => 0,
      learn: (s) => s,
      greedy: () => 0,
    }
    const agent = intrinsicReward(plain, bonus()).withObservables({ learn: 'all' })
    const on = trainAgent(cart(), agent, { maxSteps: 3 })
    expect(toFlat(on.observed['learn/intrinsic'].values)).toHaveLength(3)
    expect(Object.keys(agent.channels.act)).toEqual([])
    expect(() => agent.withObservables({ act: { 'act/values': true } as never })).toThrow(/no channel 'act\/values'/)
  })

  it('gives the name to the outer of two bonuses, and writes it once a step', () => {
    const twice = intrinsicReward(intrinsicReward(dqn(cart(), small), bonus()).withObservables(all), bonus(), {
      scale: 0.5,
    }).withObservables(all)
    const on = trainAgent(cart(), twice, { maxSteps: 8 })
    expect(toFlat(on.observed['learn/intrinsic-scale'].values)).toEqual(Array.from({ length: 8 }, () => 0.5))
  })

  it('MBPO reports the learner’s update from the real transition, once a step', () => {
    for (const warmup of [1000, 8]) {
      const make = () => mbpo(cart(), dqn(cart(), small), { hidden: [4], warmup, batchSize: 4, rollouts: 2 })
      const off = trainAgent(cart(), make(), { maxSteps: 24, seed: 5 })
      const on = trainAgent(cart(), make().withObservables(all), { maxSteps: 24, seed: 5 })
      expect([on.returns, on.agent.learner.params, on.agent.modelTransitions]).toEqual([
        off.returns,
        off.agent.learner.params,
        off.agent.modelTransitions,
      ])
      expect(on.observed['learn/loss'].values.shape).toEqual([24])
      expect(on.observed['act/values'].values).toHaveLength(24)
    }
  })

  it('a shield keeps the channels, which tell what lay behind the choice it replaced', () => {
    const never = predicateShield((_o: unknown, a: number) => a !== 0, [0, 1, 2])
    const agent = shield(ucb1(coin()), never).withObservables(all)
    const on = runBandit(coin(), agent, { pulls: 6, seed: 0 })
    expect(on.actions).not.toContain(0)
    expect(on.observed['act/bounds'].values).toHaveLength(6)
  })
})
