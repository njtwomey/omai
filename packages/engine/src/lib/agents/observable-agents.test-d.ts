/**
 * The types of an observable agent: its channels by name, what a query and a run give back for a choice of them, and
 * what does not compile.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { bernoulliBandit, cartPole } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { type Agent, make, policyAgent, trainAgent } from '../rl/index.ts'
import type { Tensor } from '../tensor/index.ts'
import type { CountSteps, RealSteps, TensorSteps } from '../trace/index.ts'
import { type BanditSpaces, runBandit, ucb1 } from './bandits.ts'
import { type DqnState, dqn } from './value-based.ts'

const coin = bernoulliBandit.create({ probs: [0.2, 0.8] })
const env = make(cartPole)
const plain: BanditSpaces = coin

describe('the channels of an observable agent', () => {
  it('are listed by name, and no other name compiles', () => {
    const agent = ucb1(plain)
    expectTypeOf(agent.channels.act['act/bounds'].written).toEqualTypeOf<'perStep'>()
    expectTypeOf<keyof typeof agent.channels.learn>().toEqualTypeOf<'learn/counts' | 'learn/means'>()
    // @ts-expect-error not an act channel of it
    agent.withObservables({ act: { 'act/probabilities': true } })
    // @ts-expect-error a learn channel is not an act channel
    agent.withObservables({ act: { 'learn/counts': true } })
    // @ts-expect-error not a side
    agent.withObservables({ predict: { 'act/bounds': true } })
  })

  it('give one value each for a query, those switched on and no other', () => {
    const agent = dqn(env).withObservables({ act: { 'act/values': true, 'act/explored': true } })
    const asked = agent.query(agent.init(key(0)), [0, 0, 0, 0], key(1))
    expectTypeOf(asked.action).toEqualTypeOf<number>()
    expectTypeOf(asked.observed['act/values']).toEqualTypeOf<Tensor<'float64'>>()
    expectTypeOf(asked.observed['act/explored']).toEqualTypeOf<number>()
    // @ts-expect-error switched off
    asked.observed['act/probabilities']
    const off = dqn(env)
    // @ts-expect-error nothing is switched on
    off.query(off.init(key(0)), [0, 0, 0, 0], key(1)).observed['act/values']
  })

  it('give a series each for a run, from either loop', () => {
    const trained = trainAgent(env, dqn(env).withObservables({ learn: { 'learn/loss': true }, act: 'all' }), {
      maxSteps: 1,
    })
    expectTypeOf(trained.observed['learn/loss']).toEqualTypeOf<RealSteps>()
    expectTypeOf(trained.observed['act/values']).toEqualTypeOf<TensorSteps<'float64'>>()
    expectTypeOf(trained.observed['act/explored']).toEqualTypeOf<CountSteps>()
    // @ts-expect-error switched off
    trained.observed['learn/epsilon']
    const pulled = runBandit(coin, ucb1(coin).withObservables({ learn: { 'learn/counts': true } }), { pulls: 1 })
    expectTypeOf(pulled.observed['learn/counts']).toEqualTypeOf<TensorSteps<'int32'>>()
  })

  it('may be undefined when the switch is only known at run time', () => {
    const wanted: boolean = Math.PI > 3
    const agent = ucb1(plain).withObservables({ act: { 'act/bounds': wanted } })
    expectTypeOf(agent.query(agent.init(key(0)), 0, key(1)).observed['act/bounds']).toEqualTypeOf<
      Tensor<'float64'> | undefined
    >()
  })

  it('are still those of an agent, which has none', () => {
    const agent: Agent<unknown, unknown, number> = ucb1(plain).withObservables({ act: 'all' })
    // @ts-expect-error an agent is not known to be observable
    agent.query
    const bare: Agent<DqnState, readonly number[], number> = dqn(env)
    const trained = trainAgent(env, bare, { maxSteps: 1 })
    // @ts-expect-error a plain agent has nothing observed
    trained.observed
    const still = runBandit(
      coin,
      policyAgent(() => 0),
      { pulls: 1 },
    )
    // @ts-expect-error nor has the run of a bandit agent without channels
    still.observed
  })
})
