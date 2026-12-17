/**
 * The typed channels of off-policy Monte Carlo: switching them on changes no action and no state, and what they report
 * is what the agent did.
 */

import { describe, expect, it } from 'vitest'
import { unchangedByChannels } from '../../testing/agent-channels-on-off.ts'
import { infiniteVariance, randomWalk } from '../environments/index.ts'
import { trainAgent } from '../rl/index.ts'
import { toFlat } from '../tensor/index.ts'
import { offPolicyMonteCarloControl, offPolicyMonteCarloPrediction } from './off-policy-monte-carlo.ts'

const loop = () => infiniteVariance.create()
const walk = () => randomWalk.create({ n: 5 })
const target = () => [1, 0]
const last = <T>(list: readonly T[]): T => {
  const value = list.at(-1)
  if (value === undefined) throw new Error('no value')
  return value
}

describe('off-policy Monte Carlo with its channels on', () => {
  it('computes what it computes without them', () => {
    unchangedByChannels(loop, (e) => offPolicyMonteCarloPrediction(e, { target }))
    unchangedByChannels(walk, (e) => offPolicyMonteCarloControl(e))
  })

  it('reports the estimates, their weights and the two policies', () => {
    const run = { maxSteps: 80, seed: 2 }
    const agent = offPolicyMonteCarloPrediction(loop(), { target }).withObservables({ learn: 'all', act: 'all' })
    const trained = trainAgent(loop(), agent, run)
    expect(toFlat(last(trained.observed['learn/values'].values))).toEqual(Array.from(trained.agent.V))
    expect(toFlat(last(trained.observed['learn/weight-sums'].values))).toEqual(Array.from(trained.agent.denominator))
    expect(toFlat(last(trained.observed['act/probabilities'].values))).toEqual([0.5, 0.5])
    expect(toFlat(last(trained.observed['act/target-probabilities'].values))).toEqual([1, 0])
    const control = trainAgent(walk(), offPolicyMonteCarloControl(walk()).withObservables({ learn: 'all' }), run)
    expect(toFlat(last(control.observed['learn/q-values'].values))).toEqual(Array.from(control.agent.Q))
    expect(toFlat(last(control.observed['learn/weight-sums'].values))).toEqual(Array.from(control.agent.C))
  })
})
