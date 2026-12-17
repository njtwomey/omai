/**
 * Masked and recurrent PPO against what is known: a mask restricts the softmax of the same logits to the allowed actions;
 * what a recurrent agent's update reads is what it read when it acted; and the T-maze, which a policy without memory can
 * only guess (return 1.95 on average), is solved (return 4) by one with it.
 */

import { describe, expect, it } from 'vitest'
import { taxi, taxiActionMask, tMaze, tMazeActionMask } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { evaluatePolicy, greedyPolicyOf, make, oneHotObservation, trainAgent } from '../rl/index.ts'
import { toFlat } from '../tensor/index.ts'
import { maskablePpo, ppo, recurrentPpo } from './policy-gradient.ts'

const maze = (length = 3) => make(tMaze, { length })

const probabilitiesOf = (policy: { discrete: boolean; probabilities?: unknown }): readonly number[] =>
  toFlat(policy.probabilities as Parameters<typeof toFlat>[0])

const entropyOf = (p: readonly number[]): number => -p.reduce((sum, x) => sum + (x > 0 ? x * Math.log(x) : 0), 0)

describe('maskablePpo', () => {
  const options = { actionMask: tMazeActionMask, hidden: [8], nSteps: 32, batchSize: 16, nEpochs: 2, key: key(3) }

  it('has the probabilities of the unmasked policy, renormalised over the allowed actions', () => {
    const env = maze()
    const masked = maskablePpo(env, options)
    const free = ppo<number>(env, { ...options, actionMask: () => [1, 1, 1, 1] })
    for (const observation of [
      [1, 0, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ]) {
      const asked = masked.withObservables({ act: 'all' }).query(masked.init(key(0)), observation, key(1))
      const open = free.withObservables({ act: 'all' }).query(free.init(key(0)), observation, key(1))
      const mask = tMazeActionMask(observation)
      expect(toFlat(asked.observed['act/mask'])).toEqual(mask)
      const all = probabilitiesOf(open.observed['act/policy'])
      const mass = all.reduce((sum, p, a) => sum + p * (mask[a] ?? 0), 0)
      for (const [a, p] of probabilitiesOf(asked.observed['act/policy']).entries()) {
        expect(p).toBeCloseTo(((all[a] ?? 0) * (mask[a] ?? 0)) / mass, 12)
        if (mask[a] === 0) expect(p).toBe(0)
      }
    }
  })

  it('never takes a forbidden action while it learns, and its greedy action is allowed', () => {
    const agent = maskablePpo(maze(), options)
    const run = trainAgent(maze(), agent, { maxSteps: 200, seed: 1, observables: 'all' })
    const seen = run.observed['rl/observation'].values as readonly (readonly number[])[]
    const done = run.observed['rl/action'].values as readonly number[]
    expect(done).toHaveLength(200)
    for (const [i, action] of done.entries()) expect(tMazeActionMask(seen[i] ?? [])[action]).toBe(1)
    expect(run.agent.updates).toBe(6)
    expect(Number.isFinite(run.agent.stats['entropy'])).toBe(true)
    expect(agent.greedy(run.agent, [1, 0, 0, 0])).toBe(1)
  })

  it('keeps Taxi to the moves its mask allows', () => {
    const env = () => oneHotObservation(make(taxi))
    const mask = (o: readonly number[]) => taxiActionMask(o.indexOf(1))
    const agent = maskablePpo(env(), { ...options, actionMask: mask })
    const run = trainAgent(env(), agent, { maxSteps: 96, seed: 2, observables: 'all' })
    const seen = run.observed['rl/observation'].values as readonly (readonly number[])[]
    for (const [i, action] of (run.observed['rl/action'].values as readonly number[]).entries()) {
      expect(mask(seen[i] ?? [])[action]).toBe(1)
    }
    expect(run.agent.updates).toBe(3)
  })

  it('refuses continuous actions, a mask of the wrong length and one that allows nothing', () => {
    const env = maze()
    const box = { observationSpace: env.observationSpace, actionSpace: env.observationSpace }
    expect(() => maskablePpo(box, options)).toThrow(/discrete/)
    const short = maskablePpo(env, { ...options, actionMask: () => [1] })
    expect(() => short.act(short.init(key(0)), [1, 0, 0, 0], key(1))).toThrow(/1 entries for 4 actions/)
    const none = maskablePpo(env, { ...options, actionMask: () => [0, 0, 0, 0] })
    expect(() => none.act(none.init(key(0)), [1, 0, 0, 0], key(1))).toThrow(/allows no action/)
  })
})

describe('recurrentPpo', () => {
  const still = { hiddenSize: 8, hidden: [], nSteps: 64, learningRate: 0, key: key(2) }

  it.each(['lstm', 'gru'] as const)('reads in its update what it read when it acted (%s)', (cell) => {
    // With nothing learnt, the update's distributions over the replayed episodes are those the actions were drawn from,
    // across episode ends and across the boundary between two rollouts.
    const agent = recurrentPpo(maze(), { ...still, cell, batchSize: 64, nEpochs: 1 })
    const watched = agent.withObservables({ act: { 'act/policy': true }, learn: { 'learn/entropy': true } })
    const run = trainAgent(maze(), watched, { maxSteps: 128, seed: 5 })
    const acted = run.observed['act/policy'].values.map((p) => entropyOf(probabilitiesOf(p as never)))
    const reported = toFlat(run.observed['learn/entropy'].values)
    const mean = (xs: readonly number[]): number => xs.reduce((sum, x) => sum + x, 0) / xs.length
    expect(run.agent.updates).toBe(2)
    expect(reported[63]).toBeCloseTo(mean(acted.slice(0, 64)), 10)
    expect(reported[127]).toBeCloseTo(mean(acted.slice(64)), 10)
  })

  it('reads a minibatch of episodes as it reads the whole rollout', () => {
    const agent = recurrentPpo(maze(), { ...still, batchSize: 8, nEpochs: 3 })
    const run = trainAgent(maze(), agent, { maxSteps: 64, seed: 5 })
    expect(Math.abs(run.agent.stats['approxKl'] ?? Number.NaN)).toBeLessThan(1e-12)
  })

  it('solves the T-maze, where a policy without memory can only guess', () => {
    const options = { hidden: [], learningRate: 1e-2, batchSize: 64, nEpochs: 4, entCoef: 0.01, key: key(0) }
    const solved = (policy: Parameters<typeof evaluatePolicy<unknown, readonly number[], number>>[1]): number =>
      evaluatePolicy(maze(), policy, { episodes: 100, seed: 99 }).meanReturn
    const remembering = recurrentPpo(maze(), { ...options, cell: 'gru', hiddenSize: 16, nSteps: 256 })
    const learnt = trainAgent(maze(), remembering, { maxSteps: 6000, seed: 1 }).agent
    const forgetful = ppo<number>(maze(), { ...options, hidden: [16], nSteps: 256 })
    const guessing = trainAgent(maze(), forgetful, { maxSteps: 6000, seed: 1 }).agent
    const memory = remembering.memoryPolicy?.(learnt)
    if (memory === undefined) throw new Error('no memory policy')
    expect(solved(memory)).toBeGreaterThan(3.8)
    expect(solved(greedyPolicyOf(forgetful, guessing))).toBeLessThan(2.4)
  })

  it('refuses a state of no width', () => {
    expect(() => recurrentPpo(maze(), { hiddenSize: 0 })).toThrow(/positive integer/)
  })
})
