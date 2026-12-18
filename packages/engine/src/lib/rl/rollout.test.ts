import { describe, expect, it } from 'vitest'
import { corridor } from '../../testing/rl.ts'
import { cartPole, frozenLake } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { episodes, frames, recorder, resume, runAlgorithm, tracePolicy } from '../trace/index.ts'
import { make } from './gym.ts'
import { compareAgents, evaluatePolicy, rolloutAlgorithm, runEpisode } from './rollout.ts'

const balance = (o: readonly number[]): number => ((o[2] ?? 0) + 0.5 * (o[3] ?? 0) > 0 ? 1 : 0)

describe('rollouts', () => {
  it('play every episode when one of them earns an infinite penalty or is lost', () => {
    let steps = 0
    // The first move of all walks off the edge of the corridor; every later one goes right.
    const once = (): number => (steps++ === 0 ? 0 : 1)
    const r = evaluatePolicy(corridor(), once, { episodes: 5 })
    expect(r.returns).toEqual([Number.NEGATIVE_INFINITY, -2, -2, -2, -2])
    steps = 0
    const lost = runAlgorithm(rolloutAlgorithm(corridor({ edge: Number.NaN }), once, { episodes: 3 }), {
      maxSteps: 100,
    })
    expect([lost.status, lost.state.episode]).toEqual(['diverged', 3])
  })

  it('evaluate policies: a balancing controller solves CartPole, pushing one way does not', () => {
    const env = make(cartPole)
    expect(evaluatePolicy(env, balance, { episodes: 5, seed: 0 }).meanReturn).toBe(500)
    const push = evaluatePolicy(env, () => 1, { episodes: 5, seed: 0 })
    expect(push.meanReturn).toBeLessThan(20)
    expect(push.stdReturn).toBeGreaterThanOrEqual(0)
  })

  it('record episodes and rendered frames by policy', () => {
    const rec = recorder()
    runAlgorithm(
      rolloutAlgorithm(make(cartPole), () => 0, { episodes: 2 }),
      {
        maxSteps: 1000,
        seed: 3,
        tracer: rec,
        policy: tracePolicy({ frames: true }),
      },
    )
    const eps = episodes(rec.run())
    expect(eps).toHaveLength(2)
    expect(eps.every((e) => e.terminated)).toBe(true)
    expect(frames(rec.run()).length).toBeGreaterThan(eps.reduce((n, e) => n + e.length, 0))
  })

  it('run single episodes as pure functions of a key', () => {
    const env = make(frozenLake)
    const random = (_: number, k: Parameters<typeof runEpisode>[2]): number => Math.floor(((k.words[0] % 4) + 4) % 4)
    const a = runEpisode(env, random, key(5), { frames: true })
    const b = runEpisode(env, random, key(5))
    expect(a.rewards).toEqual(b.rewards)
    expect(a.observations.length).toBe(a.length + 1)
    expect(a.frames?.length).toBe(a.length + 1)
    expect(a.terminated || a.truncated).toBe(true)
    expect(() =>
      runEpisode(make(cartPole, {}, { maxEpisodeSteps: null }), balance, key(0), { maxSteps: 5, strict: true }),
    ).toThrow(/no end/)
  })

  it('compare policies with common random numbers', () => {
    const env = make(cartPole)
    const r = compareAgents(env, { balance, left: () => 0, right: () => 1 }, { episodes: 4, seed: 1 })
    expect(r.best).toBe('balance')
    expect(r.paired).toHaveLength(3)
    const first = r.paired[0]
    expect(first?.a).toBe('balance')
    expect(first?.winRate).toBe(1)
    // The same policy against itself differs by exactly zero under common random numbers.
    const same = compareAgents(env, { x: balance, y: balance }, { episodes: 3 })
    expect(same.paired[0]?.meanDifference).toBe(0)
    expect(same.paired[0]?.standardError).toBe(0)
    expect(() => compareAgents(env, {})).toThrow(/no policies/)
  })

  it('start a policy with a memory afresh in every episode, and resume it mid-episode', () => {
    // Pushes left for five steps of an episode and right after them, which only a count of the steps can do.
    const counting = {
      start: () => 0,
      step: (t: number, _o: readonly number[]) => ({ action: t < 5 ? 0 : 1, memory: t + 1 }),
    }
    const env = make(cartPole)
    const ev = evaluatePolicy(env, counting, { episodes: 3, seed: 0 })
    const alg = rolloutAlgorithm(env, counting, { episodes: 3 })
    const full = runAlgorithm(alg, { maxSteps: 1000, seed: 0 })
    expect(full.state.returns).toEqual(ev.returns)
    const half = runAlgorithm(alg, { maxSteps: 7, seed: 0 })
    const rest = runAlgorithm(alg, { maxSteps: 1000, seed: 0, start: { state: half.state, step: 7 } })
    expect(rest.state.returns).toEqual(full.state.returns)
    const episode = runEpisode(env, counting, key(4))
    expect(episode.actions.slice(0, 7)).toEqual([0, 0, 0, 0, 0, 1, 1])
  })

  it('resume a rollout from any state and get the same trajectory', () => {
    const rec = recorder()
    const alg = rolloutAlgorithm(make(cartPole), () => 1, { episodes: 3 })
    const full = runAlgorithm(alg, {
      maxSteps: 1000,
      seed: 2,
      tracer: rec,
      policy: tracePolicy({ checkpoints: false }),
    })
    const half = runAlgorithm(alg, { maxSteps: 7, seed: 2 })
    const rest = runAlgorithm(alg, { maxSteps: 1000, seed: 2, start: { state: half.state, step: 7 } })
    expect(rest.state.returns).toEqual(full.state.returns)
    expect(typeof resume).toBe('function')
  })
})
