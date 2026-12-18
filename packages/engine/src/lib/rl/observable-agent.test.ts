import { describe, expect, it } from 'vitest'
import { argmaxOf } from '../base/index.ts'
import { cartPole } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { fromVector, toFlat } from '../tensor/index.ts'
import {
  type CountSteps,
  policies,
  readChannel,
  recorder,
  stepChannels,
  type TensorSteps,
  type TracePolicy,
} from '../trace/index.ts'
import type { Agent } from './agent.ts'
import { make } from './gym.ts'
import { observableAgent } from './observable-agent.ts'
import { trainAgent, trainingAlgorithm, trainingChannels } from './training.ts'

interface Learns {
  readonly 'learn/totals': TensorSteps
  readonly 'learn/steps': CountSteps
}
interface Behind {
  readonly 'act/values': TensorSteps
}

// Counts the reward each of cart-pole's two actions has paid and takes the one paid more; `counts` says what ran.
function paid(counts = { decide: 0, values: 0, report: 0 }) {
  return observableAgent<number[], unknown, number, Learns, Behind>({
    name: 'paid',
    config: {},
    init: () => [0, 0],
    channels: {
      learn: {
        'learn/totals': stepChannels.float64('the reward each action has paid', 'actions'),
        'learn/steps': stepChannels.integer('the reward in all'),
      },
      act: { 'act/values': stepChannels.float64('what each action is worth', 'actions') },
    },
    decide: (s, _observation, _key, step) => {
      counts.decide += 1
      return {
        action: step('action', () => argmaxOf(s)),
        channels: {
          'act/values': step('act/values', () => {
            counts.values += 1
            return fromVector(s)
          }),
        },
      }
    },
    report: (s) => {
      counts.report += 1
      return { 'learn/totals': () => fromVector(s), 'learn/steps': () => (s[0] ?? 0) + (s[1] ?? 0) }
    },
    learn: (s, t) => s.map((total, a) => (a === t.action ? total + t.reward : total)),
    greedy: (s) => argmaxOf(s),
  })
}

const cart = () => make(cartPole)

// The agent takes the action it values more.
const replayedActions = (values: readonly Parameters<typeof toFlat>[0][]): number[] =>
  values.map((v) => argmaxOf(toFlat(v)))

describe('an observable agent with nothing switched on', () => {
  it('lists its channels by side', () => {
    const agent = paid()
    expect(Object.keys(agent.channels.learn)).toEqual(['learn/totals', 'learn/steps'])
    expect([agent.channels.learn['learn/steps'].phase, agent.channels.act['act/values'].phase]).toEqual([
      'learn',
      'act',
    ])
    expect(agent.recording).toBeUndefined()
  })

  it('computes no channel, and writes the tape an agent without channels writes', () => {
    const counts = { decide: 0, values: 0, report: 0 }
    const agent = paid(counts)
    const { channels: _c, withObservables: _w, query: _q, observed: _o, ...bare } = agent
    const plain: Agent<number[], unknown, number> = bare
    const tapes = [agent, plain].map((of) => {
      const tape = recorder()
      trainAgent(cart(), of, { maxSteps: 20, seed: 0, tracer: tape, policy: policies.debug })
      return tape.events
    })
    expect(tapes[0]).toEqual(tapes[1])
    expect([counts.values, counts.report]).toEqual([0, 0])
    expect(agent.query([1, 3], 0, key(0))).toEqual({ action: 1, observed: {} })
    expect(counts.values).toBe(0)
    expect(trainAgent(cart(), agent, { maxSteps: 2 }).observed).toEqual({})
    expect('observed' in trainAgent(cart(), plain, { maxSteps: 2 })).toBe(false)
  })
})

describe('an observable agent with channels switched on', () => {
  const on = paid().withObservables({ learn: { 'learn/steps': true }, act: 'all' })

  it('gives a series per channel of a training run, at the steps of the rewards', () => {
    const tape = recorder()
    const out = trainAgent(cart(), on, { maxSteps: 4, seed: 0, tracer: tape, policy: policies.debug })
    const reward = readChannel(tape.run(), trainingChannels, 'reward')
    expect(toFlat(out.observed['learn/steps'].steps)).toEqual(toFlat(reward.steps))
    expect(toFlat(out.observed['act/values'].steps)).toEqual(toFlat(reward.steps))
    expect(toFlat(out.observed['learn/steps'].values)).toEqual([1, 2, 3, 4])
    expect(out.observed['act/values'].values.map(toFlat)).toEqual([
      [0, 0],
      [1, 0],
      [2, 0],
      [3, 0],
    ])
    // The same series from the caller's tape.
    expect(toFlat(on.observed(tape.run())['learn/steps'].values)).toEqual([1, 2, 3, 4])
  })

  it("records the transition beside the agent's channels, at the same steps", () => {
    const out = trainAgent(cart(), on, { maxSteps: 4, seed: 0, observables: { 'rl/action': true } })
    expect(Object.keys(out.observed).sort()).toEqual(['act/values', 'learn/steps', 'rl/action'])
    expect(toFlat(out.observed['rl/action'].steps)).toEqual(toFlat(out.observed['learn/steps'].steps))
    expect(out.observed['rl/action'].values).toEqual(replayedActions(out.observed['act/values'].values))
  })

  it('changes no action, reward or state', () => {
    const off = trainAgent(cart(), paid(), { maxSteps: 30, seed: 2 })
    const out = trainAgent(cart(), on, { maxSteps: 30, seed: 2 })
    expect([out.agent, out.returns]).toEqual([off.agent, off.returns])
  })

  it('declares what it writes in the schema of the loop, and only what is switched on', () => {
    const schema = trainingAlgorithm(cart(), on).schema
    expect(Object.keys(schema?.tensors ?? {})).toEqual(['act/values'])
    expect(Object.keys(schema?.metrics ?? {})).toEqual(['reward', 'return', 'learn/steps'])
  })

  it("records what the caller's policy leaves in, and says so of the rest", () => {
    const scalarsOnly: TracePolicy = policies.minimal
    const out = trainAgent(cart(), on, { maxSteps: 3, policy: scalarsOnly })
    expect(toFlat(out.observed['learn/steps'].values)).toEqual([1, 2, 3])
    expect(() => out.observed['act/values']).toThrow(/does not record it/)
  })

  it('keeps the choice through a wrapper that changes how it acts', () => {
    const contrary = { ...on, act: () => 1 }
    const out = trainAgent(cart(), contrary, { maxSteps: 3 })
    expect(toFlat(out.observed['learn/steps'].values)).toEqual([1, 2, 3])
    // The action is the wrapper's; what lay behind the choice it replaced is still told.
    const asked = contrary.query([5, 3], 0, key(0))
    expect([asked.action, toFlat(asked.observed['act/values'])]).toEqual([1, [5, 3]])
    expect(contrary.withObservables({ act: 'all' }).query([5, 3], 0, key(0)).action).toBe(1)
  })

  it('switches off what a new choice leaves out', () => {
    expect(on.withObservables({}).recording).toBeUndefined()
    expect(Object.keys(on.withObservables({ learn: 'all' }).recording?.logs ?? {})).toEqual([
      'learn/totals',
      'learn/steps',
    ])
  })
})

describe('what an observable agent refuses', () => {
  it('a name it does not have, and a channel not named after its side', () => {
    const agent = paid()
    expect(() => agent.withObservables({ act: { 'act/other': true } as never })).toThrow(/no channel 'act\/other'/)
    expect(() =>
      observableAgent<null, null, number, Record<never, never>, { values: CountSteps }>({
        name: 'stray',
        config: {},
        init: () => null,
        channels: { learn: {}, act: { values: stepChannels.integer('a value') } },
        decide: (_s, _o, _k, step) => ({ action: step('action', () => 0), channels: { values: step('v', () => 0) } }),
        report: () => ({}),
        learn: (s) => s,
        greedy: () => 0,
      }),
    ).toThrow(/a act channel is named 'act\/...', not 'values'/)
  })
})
