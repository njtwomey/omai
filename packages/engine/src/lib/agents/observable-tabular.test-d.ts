/**
 * The types of the channels of the tabular, hierarchical and self-play learners: what each lists, what a run gives back
 * and what does not compile.
 */

import { describe, expectTypeOf, it } from 'vitest'
import { kuhnPoker, makeCliffWalking, matrixGame } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { type Agent, trainAgent } from '../rl/index.ts'
import { discrete } from '../space/index.ts'
import type { Tensor } from '../tensor/index.ts'
import type { CountSteps, RealSteps, TensorSteps } from '../trace/index.ts'
import { fictitiousSelfPlay, selfPlay } from './multi-agent.ts'
import { type DynaQState, dynaQ, qLearning, sarsaLambda, td0, tdLambda } from './tabular.ts'
import { type TwoLevelState, twoLevelAgent } from './two-level.ts'

const env = makeCliffWalking()
const game = matrixGame.create()
const seat = { observationSpace: discrete(5), actionSpace: discrete(2) }

describe('the channels of the tabular agents', () => {
  it('are listed for each agent, its own among the shared ones', () => {
    expectTypeOf<keyof ReturnType<typeof dynaQ<number>>['channels']['learn']>().toEqualTypeOf<
      'learn/q-values' | 'learn/visits' | 'learn/td-error' | 'learn/epsilon' | 'learn/model-size'
    >()
    // @ts-expect-error only SARSA(lambda) and the TD(lambda) predictor keep traces here
    qLearning(env).withObservables({ learn: { 'learn/traces': true } })
    sarsaLambda(env).withObservables({ learn: { 'learn/traces': true } })
    tdLambda(env).withObservables({ learn: { 'learn/traces': true } })
    // @ts-expect-error a prediction agent's action follows its policy
    td0(env).withObservables({ act: { 'act/probabilities': true } })
  })

  it('give a series each, and leave the agent an agent', () => {
    const trained = trainAgent(env, dynaQ(env).withObservables({ learn: 'all', act: { 'act/explored': true } }), {
      maxSteps: 1,
    })
    expectTypeOf(trained.observed['learn/q-values']).toEqualTypeOf<TensorSteps<'float64'>>()
    expectTypeOf(trained.observed['learn/td-error']).toEqualTypeOf<RealSteps>()
    expectTypeOf(trained.observed['act/explored']).toEqualTypeOf<CountSteps>()
    // @ts-expect-error switched off
    trained.observed['act/values']
    const agent: Agent<DynaQState, number, number> = dynaQ(env)
    expectTypeOf(agent.name).toEqualTypeOf<string>()
  })

  it('keep the walk of the two-level agent through the choice of channels', () => {
    const agent = twoLevelAgent(env, { subgoals: [3], horizon: 2, low: 'learnt' })
    const on = agent.withObservables({ act: { 'act/values': true } })
    expectTypeOf(on.rollout).toEqualTypeOf<typeof agent.rollout>()
    const asked = on.query(on.init(key(0)), 0, key(1))
    expectTypeOf(asked.observed['act/values']).toEqualTypeOf<Tensor<'float64'>>()
    // @ts-expect-error switched off
    asked.observed['act/subgoal']
    const bare: Agent<TwoLevelState, number, number> = agent
    expectTypeOf(bare.name).toEqualTypeOf<string>()
  })

  it('come back from self-play', () => {
    const played = selfPlay(game, qLearning(seat).withObservables({ learn: { 'learn/td-error': true } }))
    expectTypeOf(played.observed['learn/td-error']).toEqualTypeOf<RealSteps>()
    // @ts-expect-error switched off
    played.observed['learn/epsilon']
  })

  it('come back from fictitious self-play by player, when asked for', () => {
    const observed = fictitiousSelfPlay(kuhnPoker.create(), { observe: { learn: { 'learn/loss': true } } }).observed
    expectTypeOf(observed['player_0']?.['learn/loss']).toEqualTypeOf<RealSteps | undefined>()
    // @ts-expect-error not asked for
    observed['player_0']?.['act/values']
    // @ts-expect-error not a channel of the best response
    fictitiousSelfPlay(kuhnPoker.create(), { observe: { learn: { 'learn/nothing': true } } })
    // @ts-expect-error nothing to read without observe
    fictitiousSelfPlay(kuhnPoker.create()).observed
  })
})
