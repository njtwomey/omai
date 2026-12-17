/**
 * The typed channels of the linear agents: switching them on changes no action and no state, and what they report is
 * what the agent did.
 */

import { describe, expect, it } from 'vitest'
import { unchangedByChannels } from '../../testing/agent-channels-on-off.ts'
import { mountainCar, randomWalk } from '../environments/index.ts'
import { foldIn, key } from '../random/index.ts'
import { trainAgent } from '../rl/index.ts'
import { toFlat } from '../tensor/index.ts'
import {
  actionTileFeatures,
  emphaticTd,
  gradientTd,
  oneHotFeatures,
  semiGradientSarsa,
  semiGradientTd,
  tileCoder,
} from './approximation.ts'

const walk = () => randomWalk.create({ n: 5 })
const car = () => mountainCar.create()
const features = oneHotFeatures(5)
const off = { features, alpha: 0.05, target: () => [0.3, 0.7] }
const coder = tileCoder({ low: [-1.2, -0.07], high: [0.6, 0.07], tilings: 4, tiles: 4 })
const onTiles = { features: actionTileFeatures(coder, 3), alpha: 0.1, epsilon: 0.2 }
const last = <T>(list: readonly T[]): T => {
  const value = list.at(-1)
  if (value === undefined) throw new Error('no value')
  return value
}

describe('the linear agents with their channels on', () => {
  it('compute what they compute without them', () => {
    unchangedByChannels(walk, (e) => semiGradientTd(e, { features, alpha: 0.2, lambda: 0.5 }))
    unchangedByChannels(walk, (e) => gradientTd(e, off))
    unchangedByChannels(walk, (e) => emphaticTd(e, { ...off, lambda: 0.3 }))
    unchangedByChannels(car, (e) => semiGradientSarsa(e, onTiles), 60)
  })

  it('report the weights, traces and ratios of each step', () => {
    const run = { maxSteps: 60, seed: 2 }
    const agent = emphaticTd(walk(), { ...off, lambda: 0.3 }).withObservables({ learn: 'all', act: 'all' })
    const trained = trainAgent(walk(), agent, run)
    const { observed } = trained
    expect(toFlat(last(observed['learn/weights'].values))).toEqual(Array.from(trained.agent.w))
    expect(toFlat(last(observed['learn/traces'].values))).toEqual(Array.from(trained.agent.z))
    expect(toFlat(observed['learn/followon'].values).at(-1)).toBe(trained.agent.followon)
    // Against a uniform behaviour the two actions weigh 0.3 / 0.5 and 0.7 / 0.5.
    expect(new Set(toFlat(observed['learn/importance-ratio'].values))).toEqual(new Set([0.6, 1.4]))
    for (const p of observed['act/probabilities'].values) expect(toFlat(p)).toEqual([0.5, 0.5])
    const second = trainAgent(walk(), gradientTd(walk(), off).withObservables({ learn: 'all' }), run)
    expect(toFlat(last(second.observed['learn/secondary-weights'].values))).toEqual(Array.from(second.agent.h ?? []))
  })

  it('give the probabilities the one key of semi-gradient Sarsa really draws from', () => {
    // Two actions, both worth nothing: exploring with probability 1/2 leaves the draw in [1/2, 1), which is the second.
    const flat = { size: 2, features: (_: number, a: number) => ({ indices: [a] }) }
    const env = walk()
    const agent = semiGradientSarsa<number>(env, { features: flat, epsilon: 0.5 }).withObservables({ act: 'all' })
    const state = agent.init(key(0))
    const drawn = Array.from({ length: 400 }, (_, i) => agent.query(state, 0, foldIn(key(3), i)))
    for (const asked of drawn) expect(toFlat(asked.observed['act/probabilities'])).toEqual([0.25, 0.75])
    expect(drawn.filter((asked) => asked.action === 1).length / drawn.length).toBeCloseTo(0.75, 1)
    // With no exploring the tied actions are equally likely.
    const greedy = semiGradientSarsa<number>(env, { features: flat }).withObservables({ act: 'all' })
    expect(toFlat(greedy.query(state, 0, key(1)).observed['act/probabilities'])).toEqual([0.5, 0.5])
  })

  it('report the values the action was chosen from', () => {
    const agent = semiGradientSarsa(car(), onTiles).withObservables({ learn: 'all', act: 'all' })
    const trained = trainAgent(car(), agent, { maxSteps: 40, seed: 2 })
    expect(toFlat(last(trained.observed['learn/weights'].values))).toEqual(Array.from(trained.agent.w))
    const observation = trained.state.observation
    for (let i = 0; i < 20; i++) {
      const asked = agent.query(trained.agent, observation, foldIn(key(8), i))
      const values = toFlat(asked.observed['act/values'])
      if (asked.observed['act/explored'] === 0) expect(values[asked.action]).toBe(Math.max(...values))
    }
  })
})
