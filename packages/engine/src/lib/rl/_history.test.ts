import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { defineAgentMethod } from '../agents/index.ts'
import { cartPole } from '../environments/index.ts'
import { key } from '../random/index.ts'
import { decodeState, encodeState, nullTracer, startRun, stepContext } from '../trace/index.ts'
import { emptyHead, Journal, journalStats, pushHead, withHeads } from './_history.ts'
import { policyAgent } from './agent.ts'
import { make } from './gym.ts'
import { evaluatePolicy } from './rollout.ts'
import { recentEpisodes, trainAgent, trainingAlgorithm } from './training.ts'

describe('journal', () => {
  it('writes in place when a state extends the newest one and copies when it extends an older one', () => {
    const base = emptyHead<number>()
    const a = pushHead(pushHead(base, 1), 2)
    const b = pushHead(a, 3)
    expect(b.journal).toBe(a.journal)
    const fork = pushHead(a, 9)
    expect(fork.journal).not.toBe(a.journal)
    expect(a.journal.prefix(a.count)).toEqual([1, 2])
    expect(b.journal.prefix(b.count)).toEqual([1, 2, 3])
    expect(fork.journal.prefix(fork.count)).toEqual([1, 2, 9])
  })

  it('shows each state only its own prefix, whatever order the states were extended in', () => {
    fc.assert(
      fc.property(fc.array(fc.tuple(fc.nat(100), fc.integer({ min: -9, max: 9 })), { maxLength: 40 }), (moves) => {
        // Each move extends the state at index (n mod number of states so far) by one entry, against plain copies.
        const heads = [emptyHead<number>()]
        const plain: number[][] = [[]]
        for (const [pick, x] of moves) {
          const i = pick % heads.length
          heads.push(pushHead(heads[i] ?? emptyHead<number>(), x))
          plain.push([...(plain[i] ?? []), x])
        }
        return heads.every((h, i) => h.journal.prefix(h.count).join() === (plain[i] ?? []).join())
      }),
    )
  })

  it('reads the last entries of a prefix', () => {
    const j = new Journal([1, 2, 3, 4, 5])
    expect(j.tail(4, 2)).toEqual([3, 4])
    expect(j.tail(2, 5)).toEqual([1, 2])
    expect(j.size).toBe(5)
  })

  it('builds states whose histories read as plain arrays and are made once', () => {
    const head = pushHead(emptyHead<number>(), 7)
    const state = withHeads<{ n: number; xs: readonly number[] }>({ n: 1 }, { xs: head })
    expect(state.xs).toEqual([7])
    expect(state.xs).toBe(state.xs)
    expect(Object.keys(state).sort()).toEqual(['n', 'xs'])
  })
})

describe('the cost of a run of many short episodes', () => {
  const env = make(cartPole, {}, { maxEpisodeSteps: 3 })
  const agent = policyAgent(() => 1, 'push')

  it('copies no history and reads each list a bounded number of times, however many episodes', () => {
    for (const episodes of [200, 800]) {
      const before = { ...journalStats() }
      const trained = trainAgent(env, agent, { episodes, checkpoints: false, seed: 1 })
      expect(trained.returns).toHaveLength(episodes)
      expect(journalStats().forked - before.forked).toBe(0)
      // the final result reads the returns and the lengths once each
      expect(journalStats().materialised - before.materialised).toBeLessThanOrEqual(2 * episodes)
    }
  })

  it('reads the recent episodes at a cost that does not depend on the episodes so far', () => {
    const trained = trainAgent(env, agent, { episodes: 500, checkpoints: false, seed: 1 })
    const before = journalStats().materialised
    const recent = recentEpisodes(trained.state, 3)
    expect(journalStats().materialised - before).toBe(6)
    expect(recent.returns).toEqual(trained.returns.slice(-3))
    expect(recent.lengths).toEqual(trained.lengths.slice(-3))
    expect(recentEpisodes(trained.state, 10_000).returns).toHaveLength(500)
  })

  it('gives the same lists as the episodes it ran, and the same lists after a state is read back from a checkpoint', () => {
    const alg = trainingAlgorithm(env, agent, { checkpoints: false })
    const run = startRun(nullTracer, { name: 't', seed: 0, config: {} })
    const root = key(5)
    const advance = (s: ReturnType<typeof alg.init>, from: number, to: number): ReturnType<typeof alg.init> => {
      let state = s
      for (let t = from; t < to; t++) state = alg.step(state, stepContext(t, key(t + 100), run))
      return state
    }
    const straight = advance(alg.init(root), 0, 40)
    const half = advance(alg.init(root), 0, 20)
    const restored = decodeState(alg, encodeState(alg, half) ?? null)
    if (restored === undefined) throw new Error('the algorithm serialises')
    const resumed = advance(restored, 20, 40)
    expect(resumed.returns).toEqual(straight.returns)
    expect(resumed.lengths).toEqual(straight.lengths)
    expect(resumed.episodeStarts).toEqual(straight.episodeStarts)
    expect(straight.returns).toEqual([3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3].slice(0, straight.episode))
    expect(straight.episodeStarts.at(-1)).toBe(39)
  })

  it('leaves an earlier state as it was when a later one is made, and forks from it correctly', () => {
    const alg = trainingAlgorithm(env, agent, { checkpoints: false })
    const run = startRun(nullTracer, { name: 't', seed: 0, config: {} })
    let s = alg.init(key(2))
    const seen: (typeof s)[] = []
    for (let t = 0; t < 30; t++) {
      s = alg.step(s, stepContext(t, key(t), run))
      seen.push(s)
    }
    const early = seen[7]
    if (early === undefined) throw new Error('state')
    expect(early.returns).toEqual([3, 3])
    expect(early.episodeStarts).toEqual([0, 3, 6])
    const forked = alg.step(early, stepContext(8, key(77), run))
    expect(forked.returns).toEqual([3, 3, 3])
    expect(forked.episodeStarts).toEqual([0, 3, 6, 9])
    expect(early.returns).toEqual([3, 3])
    expect(seen[29]?.returns).toHaveLength(10)
  })

  it('reads a bounded number of entries per episode through the agent base, so doubling the episodes doubles the work', () => {
    const work = (episodes: number): number => {
      const before = journalStats().materialised
      const method = defineAgentMethod({
        name: 'push/short',
        defaults: {},
        environment: () => cartPole,
        agent: () => agent,
        schedule: () => ({ episodes, maxEpisodeSteps: 3 }),
      })
      const trained = method.train()
      expect(trained.returns).toHaveLength(episodes)
      return journalStats().materialised - before
    }
    const small = work(400)
    const large = work(800)
    expect(large).toBeLessThan(2.5 * small)
  })

  it('applies to the rollout of a policy as well', () => {
    const before = { ...journalStats() }
    const ev = evaluatePolicy(env, () => 1, { episodes: 300, seed: 3 })
    expect(ev.returns).toHaveLength(300)
    expect(ev.lengths.every((n) => n === 3)).toBe(true)
    expect(journalStats().forked - before.forked).toBe(0)
  })
})
