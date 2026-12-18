import { describe, expect, it } from 'vitest'
import { corridor } from '../../testing/rl.ts'
import { cartPole, frozenLake } from '../environments/index.ts'
import { foldIn, key } from '../random/index.ts'
import { episodes, policies, readChannel, recorder, runAlgorithm, type TracePolicy } from '../trace/index.ts'
import { behaviourPolicy, greedyPolicyOf, policyAgent } from './agent.ts'
import { make } from './gym.ts'
import { replayEpisode, trainAgent, trainingAlgorithm, trainingTransitionChannels } from './training.ts'

const balance = (o: readonly number[]): number => ((o[2] ?? 0) + 0.5 * (o[3] ?? 0) > 0 ? 1 : 0)

describe('training loops', () => {
  it('train through episodes that earn an infinite penalty', () => {
    let steps = 0
    // Walks off the edge of the corridor on the first move of all, and goes right ever after.
    const agent = policyAgent((): number => (steps++ === 0 ? 0 : 1), 'once-off')
    const rec = recorder()
    const r = trainAgent(corridor(), agent, { episodes: 3, tracer: rec })
    expect(r.returns).toEqual([Number.NEGATIVE_INFINITY, -2, -2])
    expect(
      rec
        .run()
        .events.filter((e) => e.type === 'end')
        .at(-1),
    ).toMatchObject({ status: 'completed' })
  })

  it('train an agent for episodes, evaluate greedily and record agent statistics', () => {
    const rec = recorder()
    let calls = 0
    const counting = {
      ...policyAgent(balance, 'counting'),
      init: () => 0,
      learn: (s: number) => {
        calls += 1
        return s + 1
      },
      act: (_: number, o: readonly number[]) => balance(o),
      greedy: (_: number, o: readonly number[]) => balance(o),
      metrics: { updates: { description: 'learning updates' } },
      stats: (s: number) => ({ updates: s }),
    }
    const result = trainAgent(make(cartPole, {}, { maxEpisodeSteps: 30 }), counting, {
      episodes: 4,
      evalEvery: 2,
      evalEpisodes: 2,
      seed: 0,
      tracer: rec,
    })
    expect(result.returns).toEqual([30, 30, 30, 30])
    expect(result.agent).toBe(120)
    expect(calls).toBe(120)
    expect(result.evaluations.map((e) => e.episode)).toEqual([2, 4])
    expect(result.evaluations[0]?.meanReturn).toBe(30)
    expect(episodes(rec.run(), result.runId)).toHaveLength(4)
    expect(() => trainAgent(make(cartPole), counting)).toThrow(/episodes or maxSteps/)
  })

  it('keep doubling-spaced checkpoints and replay any episode exactly', () => {
    const env = make(cartPole)
    const agent = policyAgent((_: readonly number[], k) => (k.words[0] % 2 === 0 ? 1 : 0), 'coin')
    const result = trainAgent(env, agent, { episodes: 6, seed: 4 })
    const steps = result.state.checkpoints.map((c) => c.step)
    expect(steps.slice(0, 5)).toEqual([0, 1, 2, 4, 8])
    for (let e = 0; e < 6; e++) {
      const ep = replayEpisode(env, agent, result, e)
      expect(ep.return).toBe(result.returns[e])
      expect(ep.frames.length).toBe(ep.length + 1)
    }
    expect(() => replayEpisode(env, agent, result, 6)).toThrow(/did not finish/)
    const noCheckpoints = trainAgent(env, agent, { episodes: 2, seed: 4, checkpoints: false })
    expect(noCheckpoints.state.checkpoints).toHaveLength(0)
    expect(replayEpisode(env, agent, noCheckpoints, 1).return).toBe(noCheckpoints.returns[1])
  })

  it('expose behaviour and greedy policies of an agent state', () => {
    const agent = policyAgent((o: number) => o * 2)
    expect(behaviourPolicy(agent, null)(2, key(0))).toBe(4)
    expect(greedyPolicyOf(agent, null)(3, key(0))).toBe(6)
    expect(trainingAlgorithm(make(cartPole), agent as never).schema?.episodes).toBe(true)
  })
})

describe('the transition on the training tape', () => {
  // A slippery lake and an agent that moves by its key: nothing about a step is known without the run's keys.
  const lake = () => make(frozenLake)
  const coin = () => policyAgent((_: number, k) => (k.words[0] ?? 0) % 4, 'coin')

  it('records what the agent saw and did, and the actions alone replay each episode', () => {
    const env = lake()
    const agent = coin()
    const result = trainAgent(env, agent, { episodes: 5, seed: 3, observables: 'all' })
    const actions = result.observed['rl/action'].values as readonly number[]
    const seen = result.observed['rl/observation'].values as readonly number[]
    expect([actions.length, seen.length]).toEqual([result.steps, result.steps])
    expect(Array.from(result.observed['rl/action'].steps.data).slice(0, 3)).toEqual([1, 2, 3])
    // The keys of a run: step t steps the environment with foldIn(foldIn(steps, t), 1), where steps = foldIn(key, 1).
    const stepsKey = foldIn(result.key, 1)
    let at = 0
    for (let e = 0; e < 5; e++) {
      const episode = replayEpisode(env, agent, result, e)
      let state = episode.states[0]
      let total = 0
      for (let i = 0; i < episode.length; i++) {
        expect(seen[at + i]).toBe(episode.observations[i])
        const next = env.step(state, actions[at + i] as number, foldIn(foldIn(stepsKey, at + i), 1))
        expect([next.observation, next.reward]).toEqual([episode.observations[i + 1], episode.rewards[i]])
        state = next.state
        total += next.reward
      }
      expect(actions.slice(at, at + episode.length)).toEqual(episode.actions)
      expect(total).toBe(result.returns[e])
      at += episode.length
    }
  })

  it('adds nothing to a run that does not ask, and nothing but the two channels to one that does', () => {
    const run = (policy: TracePolicy | undefined, observables: boolean) => {
      const rec = recorder()
      const result = trainAgent(lake(), coin(), {
        episodes: 3,
        seed: 1,
        evalEvery: 2,
        tracer: rec,
        ...(policy === undefined ? {} : { policy }),
        ...(observables ? { observables: 'all' as const } : {}),
      })
      return { events: rec.events, returns: result.returns, steps: result.steps }
    }
    const transition = (e: { readonly type: string; readonly kind?: string }): boolean =>
      e.type === 'message' && (e.kind === 'rl/action' || e.kind === 'rl/observation')
    for (const policy of [undefined, policies.teaching, policies.debug]) {
      const plain = run(policy, false)
      const asked = run(policy, true)
      expect(plain.events.filter(transition)).toEqual([])
      expect(asked.events.filter(transition)).toHaveLength(2 * asked.steps)
      // Apart from the run event, which lists the channels, the rest of the tape is the same.
      const rest = (events: typeof plain.events) => events.filter((e) => e.type !== 'run' && !transition(e))
      expect(rest(asked.events)).toEqual(rest(plain.events))
      expect(asked.returns).toEqual(plain.returns)
    }
  })

  it('reads the channels from the tape of the algorithm too, and refuses a name it does not have', () => {
    const rec = recorder()
    const agent = coin()
    runAlgorithm(trainingAlgorithm(lake(), agent, { observables: { 'rl/action': true } }), {
      maxSteps: 4,
      seed: 0,
      tracer: rec,
      policy: policies.teaching,
    })
    expect(readChannel(rec.run(), trainingTransitionChannels, 'rl/action').values).toHaveLength(4)
    expect(rec.events.filter((e) => e.type === 'message' && e.kind === 'rl/observation')).toEqual([])
    expect(() => trainAgent(lake(), agent, { episodes: 1, observables: { 'rl/reward': true } as never })).toThrow(
      /no channel 'rl\/reward'/,
    )
  })
})
