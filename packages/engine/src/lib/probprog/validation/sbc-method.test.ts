// Simulation-based calibration as a method: a step is a replication, the ranks are the state, a run of it ranks the
// truth as `sbc` does, resumes from a serialised state, and reads as the tests of the ranks so far.
import { describe, expect, it } from 'vitest'
import { foldIn, key, normal } from '../../random/index.ts'
import { full, item } from '../../tensor/index.ts'
import { decodeState, encodeState, metricSeries, session, tensorSeries } from '../../trace/index.ts'
import { runAnytimeAsync } from '../inference/index.ts'
import { type SbcOptions, sbcReplication, sbcSummary } from './sbc.ts'
import { coverageOf, sbcMethod } from './sbc-method.ts'

// m ~ N(0, 1), y ~ N(m, 1): the posterior is N(y / 2, 1 / 2). `narrow` scales the posterior's width.
const problem = (narrow: number) => ({
  numRanks: 19,
  simulate: (k: ReturnType<typeof key>) => {
    const m = item(normal(foldIn(k, 0), []))
    return { data: m + item(normal(foldIn(k, 1), [])), truth: { m } }
  },
  fit: (y: number, k: ReturnType<typeof key>) => ({
    m: Array.from(normal(k, [19], { loc: y / 2, scale: narrow * Math.SQRT1_2 }).data),
  }),
})

const lostDraws = () => ({ m: Array.from(full([19], Number.NaN).data) })

// A session on seed 0 gives step t the key foldIn(foldIn(key(0), 1), t), and a step is one replication at that key.
const ranksOf = (p: Pick<SbcOptions<number>, 'simulate' | 'fit' | 'numRanks'>, n: number): number[] =>
  Array.from({ length: n }, (_, t) => sbcReplication({ ...p, key: foldIn(foldIn(key(0), 1), t) }, 0)['m'] as number)

describe('sbcMethod', () => {
  it('takes a replication a step and ranks the truth as sbcReplication does at the key of the step', () => {
    const p = problem(1)
    const method = sbcMethod({ ...p, replications: 30 })
    const s = session(method, { steps: 30, mode: 'eager' })
    const ranks = ranksOf(p, 30)
    const whole = sbcSummary({ m: ranks }, { numRanks: 19, nullSimulations: 400 })
    expect(s.t).toBe(30)
    expect(s.status).toBe('completed')
    expect(s.state.ranks['m']).toEqual(ranks)
    expect(method.result(s.state)?.quantities[0]?.histogram).toEqual(whole.quantities[0]?.histogram)
  })

  it('runs every replication when the fit fails on some datasets, and ends diverged', () => {
    const p = problem(1)
    // No draw is a number for a dataset above 1.
    const patchy = { ...p, fit: (y: number, k: ReturnType<typeof key>) => (y > 1 ? lostDraws() : p.fit(y, k)) }
    const method = sbcMethod({ ...patchy, replications: 30 })
    const s = session(method, { steps: 30, mode: 'eager' })
    expect(s.state.lost).toBeGreaterThan(0)
    expect(s.state.lost).toBeLessThan(30)
    expect([s.t, s.status]).toEqual([30, 'diverged'])
    // The lost replications are left out of the ranks, and the result says how many there were.
    const good = ranksOf(p, 30).filter((_, t) => {
      const y = p.simulate(foldIn(foldIn(foldIn(foldIn(key(0), 1), t), 0), 0)).data
      return y <= 1
    })
    expect(s.state.ranks['m']).toEqual(good)
    expect(s.state.ranks['m']).toHaveLength(30 - (s.state.lost ?? 0))
    expect(method.result(s.state)?.lost).toBe(s.state.lost)
    expect(method.result(s.state)?.replications).toBe(30 - (s.state.lost ?? 0))
  })

  it('stops at the tenth replication when the fit never gives a number', () => {
    const p = problem(1)
    const method = sbcMethod({ ...p, fit: lostDraws, replications: 30 })
    const s = session(method, { steps: 30, mode: 'eager' })
    expect([s.t, s.status]).toEqual([10, 'diverged'])
  })

  it('has no result before the tenth replication, and one from then on', () => {
    const method = sbcMethod({ ...problem(1), replications: 50 })
    const s = session(method, { steps: 50, mode: 'live' })
    s.advance({ steps: 9 })
    expect(method.result(s.state)).toBeUndefined()
    s.advance({ steps: 1 })
    expect(method.result(s.state)?.replications).toBe(10)
  })

  it('resumes from a serialised state to the same ranks', () => {
    const method = sbcMethod({ ...problem(1), replications: 24 })
    const whole = session(method, { steps: 24, mode: 'eager', checkpointEvery: 1 })
    const part = session(method, { steps: 24, mode: 'live', checkpointEvery: 1 })
    part.advance({ steps: 11 })
    const json = JSON.parse(JSON.stringify(encodeState(part.algorithm, part.state)))
    const fresh = session(method, { steps: 24, mode: 'live', checkpointEvery: 1 })
    const resumed = session(method, {
      steps: 24,
      mode: 'live',
      start: { state: decodeState(fresh.algorithm, json) as never, t: 11 },
    })
    resumed.advance()
    expect(resumed.state.ranks).toEqual(whole.state.ranks)
  })

  it('finds a posterior that is too narrow, with a run driven in slices of a budget', async () => {
    const method = sbcMethod({ ...problem(0.4), replications: 150, nullSimulations: 300 })
    const s = session(method, { steps: 150 })
    const seen: number[] = []
    const r = await runAnytimeAsync(s, {
      snapshot: { everySteps: 50 },
      yieldToPage: () => Promise.resolve(),
      onSnapshot: (x) => seen.push(x.state.done),
    })
    expect(r.reason).toBe('ended')
    expect(seen).toEqual([50, 100, 150])
    const result = method.result(s.state)
    expect(result?.passes).toBe(false)
    expect(result?.quantities[0]?.diagnosis).toMatch(/U-shaped/)
  })
})

describe('sbcMethod on the tape, with coverage from the same replications', () => {
  it('logs the rank of each replication and the replications lost by default', () => {
    const p = problem(1)
    const patchy = { ...p, fit: (y: number, k: ReturnType<typeof key>) => (y > 1.5 ? lostDraws() : p.fit(y, k)) }
    const s = session(sbcMethod({ ...patchy, replications: 20 }), { steps: 20, mode: 'eager' })
    const tape = s.run()
    const ranks = tensorSeries(tape, 'sbc/rank').map((e) => e.values?.[0])
    expect(ranks).toEqual(s.state.ranks['m'])
    expect(metricSeries(tape, 'sbc/lost').values.at(-1)).toBe(s.state.lost ?? 0)
    expect(ranks.length + (s.state.lost ?? 0)).toBe(20)
  })

  it('reads the expected coverage from the shares of the same state', () => {
    const p = problem(1)
    // The exact posterior N(y / 2, 1 / 2): the mass denser than the truth is uniform.
    const share = (y: number, truth: Readonly<Record<string, number>>, k: ReturnType<typeof key>): number => {
      const draws = Array.from(normal(k, [200], { loc: y / 2, scale: Math.SQRT1_2 }).data)
      const gap = Math.abs((truth['m'] as number) - y / 2)
      return draws.filter((d) => Math.abs(d - y / 2) < gap).length / draws.length
    }
    const method = sbcMethod({ ...p, share, replications: 200 })
    const s = session(method, { steps: 200, mode: 'eager' })
    const got = method.coverage(s.state, [0.5, 0.9])
    expect(got?.replications).toBe(200)
    expect(Math.abs((got?.coverage[0] ?? 0) - 0.5)).toBeLessThan(3 * (got?.standardErrors[0] ?? 0))
    expect(Math.abs((got?.coverage[1] ?? 0) - 0.9)).toBeLessThan(3 * (got?.standardErrors[1] ?? 0))
    expect(metricSeries(s.run(), 'sbc/share').values).toEqual(s.state.shares)
    expect(sbcMethod(p).coverage(s.state)).toBeDefined()
    expect(method.coverage({ ranks: {}, done: 0 })).toBeUndefined()
    expect(coverageOf([0.1, 0.3, 0.6, 0.9], [0.5]).coverage).toEqual([0.5])
  })
})
