/**
 * The typed channels of the hierarchical agents: switching them on changes no action and no state, and what they report
 * is what the agent did.
 */

import { describe, expect, it } from 'vitest'
import { unchangedByChannels } from '../../testing/agent-channels-on-off.ts'
import { makeCliffWalking, makeFourRooms } from '../environments/index.ts'
import { foldIn, key } from '../random/index.ts'
import { trainAgent } from '../rl/index.ts'
import { toFlat } from '../tensor/index.ts'
import {
  hallwayOptions,
  intraOptionQLearning,
  optionCritic,
  optionTerminations,
  primitiveOptions,
  smdpQLearning,
} from './hierarchical.ts'
import { twoLevelAgent } from './two-level.ts'

const rooms = () => makeFourRooms()
const cliff = () => makeCliffWalking()
const options = (env: ReturnType<typeof rooms>) => ({ options: [...hallwayOptions(env), ...primitiveOptions(4)] })
const subgoals = { subgoals: [3, 11, 47], horizon: 6, epsilon: 0.3 }
const last = <T>(list: readonly T[]): T => {
  const value = list.at(-1)
  if (value === undefined) throw new Error('no value')
  return value
}

describe('the hierarchical agents with their channels on', () => {
  it('compute what they compute without them', () => {
    unchangedByChannels(rooms, (e) => smdpQLearning(e, options(e)))
    unchangedByChannels(rooms, (e) => intraOptionQLearning(e, options(e)))
    unchangedByChannels(rooms, (e) => optionCritic(e, { nOptions: 3, temperature: 0.5 }))
    unchangedByChannels(cliff, (e) => twoLevelAgent(e, { ...subgoals, low: 'learnt' }))
    unchangedByChannels(cliff, (e) => twoLevelAgent(e, { ...subgoals, low: 'model' }))
  })

  it('report the option followed, and when a new one was chosen', () => {
    const env = rooms()
    const agent = smdpQLearning(env, options(env)).withObservables({ learn: 'all', act: 'all' })
    const trained = trainAgent(env, agent, { maxSteps: 150, seed: 2 })
    const option = toFlat(trained.observed['act/option'].values)
    const fresh = toFlat(trained.observed['act/new-option'].values)
    const explored = toFlat(trained.observed['act/explored'].values)
    // An option changes only where one is chosen, and only a chosen one is explored.
    for (let i = 1; i < option.length; i++) if (fresh[i] === 0) expect(option[i]).toBe(option[i - 1])
    expect(explored.every((x, i) => x === 0 || fresh[i] === 1)).toBe(true)
    expect(fresh.filter((x) => x === 1).length).toBe(trained.agent.decisions + (trained.agent.running ? 1 : 0))
    expect(toFlat(last(trained.observed['learn/option-values'].values))).toEqual(Array.from(trained.agent.Q))
  })

  it('report the critics and terminations of option-critic', () => {
    const env = rooms()
    const agent = optionCritic(env, { nOptions: 3 }).withObservables({ learn: 'all' })
    const trained = trainAgent(env, agent, { maxSteps: 40, seed: 2 })
    const { observed } = trained
    expect(toFlat(last(observed['learn/option-values'].values))).toEqual(Array.from(trained.agent.QOmega))
    expect(toFlat(last(observed['learn/option-action-values'].values))).toEqual(Array.from(trained.agent.QU))
    expect(toFlat(last(observed['learn/policy-parameters'].values))).toEqual(Array.from(trained.agent.theta))
    expect(toFlat(last(observed['learn/terminations'].values))).toEqual(optionTerminations(trained.agent).flat())
  })

  it('keeps the walk of the two-level agent, and says what lies behind a move', () => {
    const env = cliff()
    const plain = twoLevelAgent(env, { ...subgoals, low: 'learnt' })
    const agent = plain.withObservables({ learn: 'all' }).withObservables({ learn: 'all', act: 'all' })
    const trained = trainAgent(env, agent, { maxSteps: 120, seed: 2 })
    expect(agent.rollout(trained.agent, env, { key: key(4) })).toEqual(
      plain.rollout(trained.agent, env, { key: key(4) }),
    )
    const goal = toFlat(trained.observed['act/subgoal'].values)
    const fresh = toFlat(trained.observed['act/new-subgoal'].values)
    for (let i = 1; i < goal.length; i++) if (fresh[i] === 0) expect(goal[i]).toBe(goal[i - 1])
    expect(toFlat(last(trained.observed['learn/subgoal-values'].values))).toEqual(Array.from(trained.agent.high))
    for (let i = 0; i < 30; i++) {
      const asked = agent.query(trained.agent, 36, foldIn(key(6), i))
      const probabilities = toFlat(asked.observed['act/probabilities'])
      expect(probabilities[asked.action]).toBeGreaterThan(0)
      if (asked.observed['act/explored'] === 0) {
        const values = toFlat(asked.observed['act/values'])
        expect(values[asked.action]).toBe(Math.max(...values))
      }
    }
  })
})
