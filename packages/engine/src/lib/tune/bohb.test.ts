import { describe, expect, it } from 'vitest'
import { choice, dict, int, real, type SpaceValue } from '../space/index.ts'
import { iterate, runAlgorithm } from '../trace/index.ts'
import {
  type BohbOptions,
  type BohbState,
  bohbAlgorithm,
  hyperbandSchedule,
  successiveHalvingSchedule,
} from './index.ts'

// A bowl in four parameters whose loss approaches its floor as the budget grows: the same configurations win at every
// budget, so the low budgets are informative.
const centre = [0.2, 0.7, 0.4, 0.8]
const space = dict(Object.fromEntries(centre.map((_, j) => [`x${j}`, real(0, 1)])))
const distance = (p: SpaceValue): number =>
  centre.reduce((a, c, j) => a + (((p as Record<string, number>)[`x${j}`] as number) - c) ** 2, 0)
const loss = (p: SpaceValue, budget: number): number => distance(p) * (1 + 2 / budget) + 0.3 / budget ** 0.7

const schedule = (repeat = false) => hyperbandSchedule({ maxResource: 27, repeat })
// The time one Hyperband iteration of R = 27 takes at one worker: 108 + 99 + 108 + 108.
const ITERATION = 423

function until(options: BohbOptions, time: number, seed: number, objective = loss): BohbState {
  const alg = bohbAlgorithm(objective, space, schedule(true), options)
  let last: BohbState | undefined
  for (const x of iterate(alg, { maxSteps: 3000, seed })) {
    last = x.state
    if (x.state.time >= time) break
  }
  return last as BohbState
}

const median = (v: readonly number[]): number => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] as number

describe('bohbAlgorithm runs Hyperband', () => {
  it('evaluates the brackets of the schedule, a finished evaluation per step', () => {
    const { state } = runAlgorithm(bohbAlgorithm(loss, space, schedule()), { maxSteps: 200, seed: 0 })
    expect(state.finished).toBe(true)
    // The paper's table for R = 27, eta = 3: (27 at 1, 9 at 3, 3 at 9, 1 at 27), (12 at 3, 4 at 9, 1 at 27), ...
    expect(state.evaluations).toHaveLength(69)
    expect(state.configs).toBe(27 + 12 + 6 + 4)
    expect(state.time).toBe(ITERATION)
    const count = (bracket: number, rung: number) =>
      state.evaluations.filter((e) => e.bracket === bracket && e.rung === rung).length
    expect([count(0, 0), count(0, 1), count(0, 2), count(0, 3)]).toEqual([27, 9, 3, 1])
    expect([count(1, 0), count(1, 1), count(1, 2)]).toEqual([12, 4, 1])
    expect([count(2, 0), count(2, 1), count(3, 0)]).toEqual([6, 2, 4])
    // A promotion re-runs the best configurations of the rung below.
    for (const p of state.promotions) {
      const parent = state.evaluations.find((e) => e.trial === p.from)
      expect(parent?.config).toBe(p.config)
    }
  })

  it('draws every configuration at random when rho is 1, whatever the model would say', () => {
    const s = until({ rho: 1 }, 3 * ITERATION, 1)
    expect(s.draws.some((d) => d.source === 'model')).toBe(false)
    expect(s.draws[0]?.source).toBe('startup')
    // Once a budget has enough results the draws are the random fraction's rather than the start-up's.
    expect(s.draws.some((d) => d.source === 'random')).toBe(true)
  })

  it('is deterministic, and stepping by hand ends in the state a run does', () => {
    const run = (seed: number) => runAlgorithm(bohbAlgorithm(loss, space, schedule()), { maxSteps: 200, seed }).state
    expect(run(2)).toEqual(run(2))
    const stepped = [...iterate(bohbAlgorithm(loss, space, schedule()), { maxSteps: 200, seed: 2 })].at(-1)
    expect(stepped?.state).toEqual(run(2))
    expect(run(3).points).not.toEqual(run(2).points)
  })
})

describe('bohbAlgorithm model', () => {
  const s = until({}, 4 * ITERATION, 0)

  it('is built at the largest budget with at least minPoints + 2 results', () => {
    // d = 4 parameters, so minPoints = 5 and a budget needs 7 results: the top budget has 8 per iteration.
    const results = (budget: number) => s.evaluations.filter((e) => e.budget === budget)
    const budgets = [...new Set(s.evaluations.map((e) => e.budget))].filter((b) => results(b).length >= 7)
    expect(s.model?.budget).toBe(Math.max(...budgets))
    const ranked = [...results(s.model?.budget as number)].sort((a, b) => a.loss - b.loss)
    expect(s.model?.results).toBe(ranked.length)
    // The good group is the best floor(0.15 n) results, at least minPoints; the bad group the worst.
    const nGood = Math.max(5, Math.floor(0.15 * ranked.length))
    expect(s.model?.good).toEqual(ranked.slice(0, nGood).map((e) => e.config))
    expect(s.model?.bad).toEqual(ranked.slice(ranked.length - Math.max(5, ranked.length - nGood)).map((e) => e.config))
    expect(s.model?.threshold).toBe(ranked[nGood - 1]?.loss)
  })

  it('draws the configurations of the model from its largest budget, the best candidate by the log ratio', () => {
    const modelled = s.draws.filter((d) => d.source === 'model')
    expect(modelled.length).toBeGreaterThan(50)
    for (const d of modelled) {
      expect(d.modelBudget).toBeGreaterThan(0)
      expect(d.scores).toHaveLength(64)
      expect(d.scores[d.picked]).toBe(Math.max(...d.scores))
    }
    // The log densities are summed in log space: far candidates keep distinct finite ratios.
    expect(modelled.every((d) => d.scores.every(Number.isFinite))).toBe(true)
    expect(modelled.some((d) => Math.max(...d.scores) - Math.min(...d.scores) > 5)).toBe(true)
  })

  it('leaves about a third of the configurations to the prior once there is a model', () => {
    const after = s.draws.filter((d) => d.source !== 'startup')
    const random = after.filter((d) => d.source === 'random').length
    expect(after.length).toBeGreaterThan(80)
    expect(random / after.length).toBeGreaterThan(0.2)
    expect(random / after.length).toBeLessThan(0.5)
  })

  it('draws configurations much nearer the optimum than the prior does', () => {
    const nearness = (draws: typeof s.draws): number =>
      median(draws.map((d) => distance(s.points[d.config] as SpaceValue)))
    const model = nearness(s.draws.filter((d) => d.source === 'model'))
    const prior = nearness(s.draws.filter((d) => d.source !== 'model'))
    expect(model).toBeLessThan(prior / 5)
  })
})

describe('bohbAlgorithm against Hyperband', () => {
  it('finds a better configuration for the same simulated time, by the median of five seeds', () => {
    const seeds = [0, 1, 2, 3, 4]
    const found = (rho: number) =>
      seeds.map((seed) => {
        const s = until({ rho }, 6 * ITERATION, seed)
        return distance(s.points[s.incumbent?.config as number] as SpaceValue)
      })
    // Hyperband is the same loop with every configuration from the prior.
    expect(median(found(1 / 3))).toBeLessThan(median(found(1)) / 3)
  })
})

describe('bohbAlgorithm with workers, failures and mixed spaces', () => {
  it('finishes the same evaluations sooner with two workers, none overlapping on a worker', () => {
    const run = (workers: number) =>
      runAlgorithm(bohbAlgorithm(loss, space, schedule(), { workers }), { maxSteps: 200, seed: 0 }).state
    const one = run(1)
    const two = run(2)
    expect(two.evaluations).toHaveLength(one.evaluations.length)
    expect(two.time).toBeLessThan(one.time)
    for (const w of [0, 1]) {
      const mine = two.evaluations.filter((e) => e.worker === w).sort((a, b) => a.start - b.start)
      for (let i = 1; i < mine.length; i++)
        expect((mine[i] as (typeof mine)[number]).start).toBeGreaterThanOrEqual(
          (mine[i - 1] as (typeof mine)[number]).end,
        )
    }
  })

  it('passes over a loss that is not a number: counted, never promoted, modelled or the incumbent', () => {
    const holes = (p: SpaceValue, budget: number): number =>
      ((p as Record<string, number>)['x0'] as number) < 0.1 ? Number.NaN : loss(p, budget)
    const s = until({}, 4 * ITERATION, 1, holes)
    expect(s.tally.nan).toBeGreaterThan(0)
    expect(s.tally.nan + s.tally.succeeded).toBe(s.evaluations.length)
    const lost = new Set(s.evaluations.filter((e) => Number.isNaN(e.loss)).map((e) => e.config))
    expect(s.promotions.every((p) => !lost.has(p.config))).toBe(true)
    expect([...(s.model?.good ?? []), ...(s.model?.bad ?? [])].every((c) => !lost.has(c))).toBe(true)
    expect(Number.isFinite(s.incumbent?.loss)).toBe(true)
  })

  it('draws valid configurations from a space of reals, integers and options', () => {
    const mixed = dict({ rate: real(1e-4, 1, { log: true }), width: int(8, 64), act: choice(['relu', 'tanh', 'gelu']) })
    const objective = (p: SpaceValue, budget: number): number => {
      const v = p as { rate: number; width: number; act: string }
      return (Math.log10(v.rate) + 2) ** 2 + ((v.width - 40) / 30) ** 2 + (v.act === 'tanh' ? 0 : 1) + 1 / budget
    }
    const alg = bohbAlgorithm(objective, mixed, schedule(true), { rho: 0.2 })
    let last: BohbState | undefined
    for (const x of iterate(alg, { maxSteps: 3000, seed: 0 })) {
      last = x.state
      if (x.state.time >= 4 * ITERATION) break
    }
    const s = last as BohbState
    const modelled = s.draws.filter((d) => d.source === 'model')
    expect(modelled.length).toBeGreaterThan(30)
    const picked = modelled.map((d) => s.points[d.config] as { rate: number; width: number; act: string })
    for (const v of picked) {
      expect(v.rate).toBeGreaterThanOrEqual(1e-4)
      expect(v.rate).toBeLessThanOrEqual(1)
      expect(Number.isInteger(v.width) && v.width >= 8 && v.width <= 64).toBe(true)
      expect(['relu', 'tanh', 'gelu']).toContain(v.act)
    }
    // The model has learnt which option is better.
    expect(picked.filter((v) => v.act === 'tanh').length / picked.length).toBeGreaterThan(0.6)
  })

  it('works over successive halving, a single bracket', () => {
    const halving = successiveHalvingSchedule({ nConfigs: 9, minResource: 1, maxResource: 9 })
    const { state } = runAlgorithm(bohbAlgorithm(loss, space, halving), { maxSteps: 50, seed: 0 })
    expect(state.evaluations.map((e) => e.budget)).toEqual([...Array(9).fill(1), 3, 3, 3, 9])
  })
})

describe('bohbAlgorithm options', () => {
  it('refuses an ASHA schedule and options that cannot work', () => {
    const make = (options: BohbOptions) => () => bohbAlgorithm(loss, space, schedule(), options)
    expect(() =>
      bohbAlgorithm(loss, space, {
        kind: 'asha',
        reductionFactor: 3,
        minResource: 1,
        maxResource: 9,
        rungs: [1, 3, 9],
      }),
    ).toThrow(/synchronous/)
    expect(make({ rho: 2 })).toThrow(/rho/)
    expect(make({ topFraction: 0 })).toThrow(/topFraction/)
    expect(make({ bandwidthFactor: 0 })).toThrow(/bandwidthFactor/)
    expect(make({ candidates: 0 })).toThrow(/candidates/)
    expect(make({ minPoints: 1.5 })).toThrow(/minPoints/)
    expect(make({ workers: 0 })).toThrow(/workers/)
    expect(() =>
      runAlgorithm(bohbAlgorithm(loss, space, schedule(), { cost: () => 0 }), { maxSteps: 3, seed: 0 }),
    ).toThrow(/cost/)
  })
})
