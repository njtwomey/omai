/**
 * The types of the channels of bandits, episodic exploration and wrappers: a wrapper keeps the names and types of the
 * agent inside it, and a choice made before wrapping does not switch on the wrapper's own.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { bernoulliBandit, cartPole, makeRiverSwim } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { type Agent, make, timeLimit, trainAgent } from '../rl/index.ts'
import type { Tensor } from '../tensor/index.ts'
import type { RealSteps, TensorSteps } from '../trace/index.ts'
import { banditStrategies, runBandit, thompsonGaussian, ucb1 } from './bandits.ts'
import { psrlAgent, ucbviAgent } from './episodic-exploration.ts'
import { type BonusModule, intrinsicReward } from './exploration.ts'
import { mbpo } from './model-based.ts'
import { predicateShield, shield } from './safe.ts'
import { dqn } from './value-based.ts'

const coin = bernoulliBandit.create({ probs: [0.2, 0.8] })
const env = make(cartPole)
const river = timeLimit(makeRiverSwim({ n: 4 }), 6)
declare const bonus: BonusModule<null, readonly number[], number>

describe('the channels of the converted agents', () => {
  it('are typed per bandit', () => {
    const agent = thompsonGaussian(coin).withObservables({ learn: { 'learn/posterior-rates': true }, act: 'all' })
    const asked = agent.query(agent.init(key(0)), 0, key(1))
    expectTypeOf(asked.observed['act/samples']).toEqualTypeOf<Tensor<'float64'>>()
    expectTypeOf(runBandit(coin, agent, { pulls: 1 }).observed['learn/posterior-rates']).toEqualTypeOf<
      TensorSteps<'float64'>
    >()
    // @ts-expect-error a channel of another strategy
    agent.withObservables({ act: { 'act/bounds': true } })
  })

  it('give every strategy of the table the pulls and means', () => {
    const agent = banditStrategies
      .make({ kind: 'ucb1' })(coin)
      .withObservables({ learn: { 'learn/means': true } })
    expectTypeOf(runBandit(coin, agent, { pulls: 1 }).observed['learn/means']).toEqualTypeOf<TensorSteps<'float64'>>()
  })

  it('give action values where the plan has them', () => {
    const planned = psrlAgent(river, { horizon: 6 }).withObservables({ act: 'all' })
    expectTypeOf(planned.query(planned.init(key(0)), 0, key(1)).observed['act/values']).toEqualTypeOf<
      Tensor<'float64'>
    >()
    const bonused = ucbviAgent(river, { horizon: 6, bonusScale: 0.1, rMax: 1 })
    // @ts-expect-error UCB-VI keeps no action values
    bonused.withObservables({ act: { 'act/values': true } })
  })

  it('pass through a wrapper, which adds its own', () => {
    const wrapped = intrinsicReward(dqn(env), bonus).withObservables({
      learn: { 'learn/loss': true, 'learn/intrinsic': true },
      act: { 'act/values': true },
    })
    const trained = trainAgent(env, wrapped, { maxSteps: 1 })
    expectTypeOf(trained.observed['learn/loss']).toEqualTypeOf<RealSteps>()
    expectTypeOf(trained.observed['learn/intrinsic']).toEqualTypeOf<RealSteps>()
    expectTypeOf(trained.observed['act/values']).toEqualTypeOf<TensorSteps<'float64'>>()
    // A choice made before wrapping switches on none of the wrapper's own.
    const before = trainAgent(env, intrinsicReward(dqn(env).withObservables({ learn: 'all' }), bonus), { maxSteps: 1 })
    expectTypeOf(before.observed['learn/loss']).toEqualTypeOf<RealSteps>()
    // @ts-expect-error not switched on
    before.observed['learn/intrinsic']
  })

  it('pass through MBPO and a shield', () => {
    const inner = dqn(env).withObservables({ learn: { 'learn/loss': true } })
    expectTypeOf(trainAgent(env, mbpo(env, inner), { maxSteps: 1 }).observed['learn/loss']).toEqualTypeOf<RealSteps>()
    const safe = shield(
      ucb1(coin).withObservables({ act: 'all' }),
      predicateShield((_o, a: number) => a === 0, [0, 1]),
    )
    expectTypeOf(runBandit(coin, safe, { pulls: 1 }).observed['act/bounds']).toEqualTypeOf<TensorSteps<'float64'>>()
    const bare: Agent<null, number, number> = {
      ...shield(
        plain,
        predicateShield((_o: number, _a: number) => true, [0]),
      ),
    }
    expectTypeOf(bare).toEqualTypeOf<Agent<null, number, number>>()
  })
})

declare const plain: Agent<null, number, number>
