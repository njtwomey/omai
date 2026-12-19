import { describe, expect, it } from 'vitest'
import { cartPole, cliffWalking, frozenLake, pendulum } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { type Env, make } from '../rl/index.ts'
import { defaults } from '../space/index.ts'
import { metricSeries } from '../trace/index.ts'
import { sac } from './actor-critic.ts'
import { agentSession } from './agent-base.ts'
import { actorCriticAgents, agentMethod, agentTable, plannerAgents, tabularAgents } from './agent-tables.ts'
import { valueIterationAgent } from './planning.ts'
import { ppo } from './policy-gradient.ts'
import { qLearning, sarsa } from './tabular.ts'
import { dqn } from './value-based.ts'

const lake = (): Env<unknown, unknown, unknown> => make(frozenLake) as Env<unknown, unknown, unknown>
const pole = (): Env<unknown, unknown, unknown> => make(cartPole) as Env<unknown, unknown, unknown>
const swing = (): Env<unknown, unknown, unknown> => make(pendulum) as Env<unknown, unknown, unknown>
const cliff = (): Env<unknown, unknown, unknown> => make(cliffWalking) as Env<unknown, unknown, unknown>

describe('the agent tables', () => {
  it('hold every family under one tag, each entry with the properties of what it needs', () => {
    expect(agentTable.names).toHaveLength(26)
    expect(agentTable.where((p) => p.family === 'tabular')).toEqual(tabularAgents.names)
    expect(agentTable.where((p) => p.model)).toEqual(['value-iteration', 'policy-iteration', 'sweeping-planner'])
    expect(agentTable.where((p) => p.actions === 'continuous')).toEqual(['ddpg', 'td3', 'sac'])
    expect(plannerAgents.properties({ agent: 'mcts' }).model).toBe(false)
  })

  it('at their defaults, build the agents the factories build at theirs', () => {
    const at = (name: string, env: Env<unknown, unknown, unknown>) =>
      agentTable.make({ agent: name })(env, key(0)).config
    expect(at('q-learning', lake())).toEqual(qLearning(lake()).config)
    expect(at('sarsa', lake())).toEqual(sarsa(lake()).config)
    expect(at('dqn', pole())).toEqual(dqn(pole()).config)
    expect(at('ppo', pole())).toEqual(ppo(pole()).config)
    expect(at('sac', swing())).toEqual(sac(swing()).config)
    expect(at('value-iteration', cliff())).toEqual(valueIterationAgent(cliff()).config)
  })

  it('give a deep agent the networks its knobs say', () => {
    const agent = actorCriticAgents.make({ agent: 'sac-discrete', width: 8, depth: 3 })(pole(), key(0))
    expect((agent.config as { readonly hidden: readonly number[] }).hidden).toEqual([8, 8, 8])
  })
})

describe('agentMethod', () => {
  it('trains a table agent on a registry environment as the agent base does with the factory', () => {
    const method = agentMethod({ environment: 'frozenLake', agent: { agent: 'q-learning', alpha: 0.5 }, episodes: 8 })
    const trained = method.train({ seed: 2 })
    const env = make(frozenLake)
    const direct = agentSession(env, qLearning(env, { alpha: 0.5, gamma: 0.99, epsilon: 0.1 }), {
      episodes: 8,
      seed: 2,
    })
    direct.advance()
    expect(trained.returns).toEqual(direct.state.returns)
    expect((trained.agent as { readonly Q: readonly number[] }).Q).toEqual(direct.agentAt(direct.t).Q)
  })

  it('starts its space at the agent and the knobs it was given', () => {
    const method = agentMethod({ environment: 'cartPole', agent: { agent: 'ppo', nSteps: 8, width: 4 }, steps: 20 })
    expect(defaults(method.method().config)).toEqual({
      agent: { agent: 'ppo', width: 4, depth: 2, learningRate: 3e-4, gamma: 0.99, nSteps: 8 },
    })
  })

  it('changes its agent with `with`, and refuses what it does not know', () => {
    const method = agentMethod({ environment: 'frozenLake', agent: { agent: 'sarsa' }, episodes: 3 })
    const changed = method.with({ agent: { agent: 'expected-sarsa', alpha: 0.3 } })
    expect(changed.hyper.agent).toEqual({ agent: 'expected-sarsa', alpha: 0.3, gamma: 0.99, epsilon: 0.1 })
    expect(() => method.with({ agent: { agent: 'nope' } })).toThrow(/nope is not an agent of the table/)
    expect(() => method.with({ agnet: 1 } as never)).toThrow(/unknown option 'agnet'/)
    expect(() => agentMethod({ environment: 'frozenLake', episodes: 3, agnet: 1 } as never)).toThrow(/agnet/)
    expect(() => agentMethod({ environment: 'frozenLake', agent: { agent: 'nope' }, episodes: 3 })).toThrow(
      /nope is not an agent of the table/,
    )
    expect(() => agentMethod({ environment: 'frozenLake', agent: { agent: 'sarsa', alpha: 2 }, episodes: 3 })).toThrow(
      /outside their space/,
    )
  })

  it('refuses an agent the environment does not fit, with the reason', () => {
    const run = (environment: string, agent: string) => () =>
      agentMethod({ environment, agent: { agent }, steps: 5 }).session({ seed: 0 })
    expect(run('cartPole', 'q-learning')).toThrow(/needs discrete observations/)
    expect(run('cartPole', 'sac')).toThrow(/acts in continuous action spaces/)
    expect(run('cartPole', 'value-iteration')).toThrow(/needs discrete observations/)
  })

  it('records what the base declares for any agent, the reward of each step among it', () => {
    const s = agentMethod({ environment: 'cartPole', agent: { agent: 'dqn', width: 4, depth: 1 }, steps: 20 }).session({
      seed: 1,
      logs: 'all',
    })
    s.advance()
    expect(metricSeries(s.run(), 'reward').values).toHaveLength(20)
  })
})
