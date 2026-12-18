import { describe, expect, it } from 'vitest'
import { key, normal, uniform } from '../random/index.ts'
import { add, mul, sub, type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { iterate, runAlgorithm } from '../trace/index.ts'
import {
  type PbtEvent,
  type PbtOptions,
  type PbtProblem,
  type PbtState,
  pbtToyProblem,
  populationBasedTrainingAlgorithm,
} from './index.ts'

const run = (problem: PbtProblem, options: PbtOptions, steps: number, seed = 0): PbtState =>
  runAlgorithm(populationBasedTrainingAlgorithm(problem, options), { maxSteps: steps, seed }).state

const states = (problem: PbtProblem, options: PbtOptions, steps: number, seed = 0): PbtState[] =>
  [...iterate(populationBasedTrainingAlgorithm(problem, options), { maxSteps: steps, seed })].map((x) => x.state)

// Members whose parameters become their hyperparameters in one step and whose score is that number: the score of member
// i after a step is h[i], so a test sets the scores it wants.
const scoring = (h: readonly number[], direction: 'maximize' | 'minimize' = 'maximize'): PbtProblem => ({
  theta: tensor([0]),
  direction,
  train: (_, hyper) => hyper,
  score: (theta) => toFlat(theta)[0] as number,
  initial: (member) => tensor([h[member] as number]),
  sample: () => tensor([0]),
  perturb: (hyper) => hyper,
})
const each = (h: readonly number[]): PbtOptions => ({
  population: h.length,
  fraction: 0.25,
  explore: 'none',
  readyInterval: 1,
})

describe('pbtToyProblem', () => {
  it('takes a gradient step on the surrogate, by hand', () => {
    const p = pbtToyProblem({ stepSize: 0.1 })
    // theta <- theta - 2 alpha h theta
    const next = toFlat(p.train(tensor([0.9, 0.5]), tensor([1, 0.5]), key(0)))
    expect(next[0]).toBeCloseTo(0.9 - 0.18, 14)
    expect(next[1]).toBeCloseTo(0.5 - 0.05, 14)
    expect(p.surrogate?.(tensor([0.5, 0.5]), tensor([1, 0]))).toBeCloseTo(0.95, 14)
    expect(p.score(tensor([0.5, 0.5]), key(0))).toBeCloseTo(0.7, 14)
  })

  it('starts two members at the paper settings and a larger population from the prior', () => {
    const p = pbtToyProblem()
    expect(toFlat(p.initial(0, 2, key(0)))).toEqual([1, 0])
    expect(toFlat(p.initial(1, 2, key(0)))).toEqual([0, 1])
    expect(toFlat(p.initial(3, 10, key(1))).every((v) => v >= 0 && v < 1)).toBe(true)
    expect(toFlat(p.perturb(tensor([0, 0.05]), key(2))).every((v) => v >= 0)).toBe(true)
  })

  it('refuses a step size that is not positive and negative noise', () => {
    expect(() => pbtToyProblem({ stepSize: 0 })).toThrow(/stepSize/)
    expect(() => pbtToyProblem({ noise: -1 })).toThrow(/noise/)
  })
})

describe('populationBasedTrainingAlgorithm on the toy of Jaderberg et al. (2017), Figure 2', () => {
  it('starts both members at (0.9, 0.9) with h = (1, 0) and (0, 1)', () => {
    const s = run(pbtToyProblem(), {}, 0)
    expect(toArray(s.theta)).toEqual([
      [0.9, 0.9],
      [0.9, 0.9],
    ])
    expect(toArray(s.h)).toEqual([
      [1, 0],
      [0, 1],
    ])
    expect(toFlat(s.scores)[0]).toBeCloseTo(1.2 - 1.62, 14)
    expect(s.lineage).toEqual([0, 1])
  })

  it('stalls at Q = 0.39 trained apart and reaches the optimum 1.2 with exploit', () => {
    for (const seed of [0, 1, 2, 3]) {
      const grid = run(pbtToyProblem(), { exploit: 'none', explore: 'none' }, 100, seed)
      const pbt = run(pbtToyProblem(), {}, 100, seed)
      // Each member can move one coordinate only: 1.2 - 0.81 is the most any of them reaches.
      expect(grid.best).toBeCloseTo(0.39, 6)
      expect(grid.exploits).toBe(0)
      expect(pbt.best).toBeGreaterThan(1.199)
      expect(pbt.best).toBeLessThanOrEqual(1.2)
      expect(pbt.exploits).toBeGreaterThan(0)
    }
  })

  it('gets most of the gain from exploit alone, and loses it by inheriting the hyperparameters too', () => {
    const exploitOnly = run(pbtToyProblem(), { explore: 'none' }, 40)
    const inheriting = run(pbtToyProblem(), { explore: 'none', inherit: 'all' }, 40)
    expect(exploitOnly.best).toBeGreaterThan(1.15)
    // Both members then have the same h, whose zero coordinate never moves.
    expect(inheriting.best).toBeLessThan(0.4)
  })

  it('carries the events of a ready step: the weaker member copies the stronger, then explores', () => {
    const all = states(pbtToyProblem(), { readyInterval: 4 }, 8, 3)
    expect(all.map((s) => s.ready)).toEqual([false, false, false, false, true, false, false, false, true])
    expect(all.filter((s) => !s.ready).every((s) => s.events.length === 0)).toBe(true)
    const at = all[4] as PbtState
    expect(at.events.map((e) => e.kind)).toEqual(['exploit', 'explore'])
    const [copy, explore] = at.events as [PbtEvent, PbtEvent]
    expect(copy.source).not.toBe(copy.member)
    // The member now has its source's parameters and descends from the source's start.
    const theta = toArray(at.theta) as number[][]
    expect(theta[copy.member]).toEqual(theta[copy.source as number])
    expect(at.lineage[copy.member]).toBe((all[3] as PbtState).lineage[copy.source as number])
    // It kept its own hyperparameters through the copy, and explore moved them.
    expect(copy.after).toEqual(copy.before)
    expect(explore.before).toEqual(copy.after)
    expect(explore.after).not.toEqual(explore.before)
    expect(toFlat(at.h).slice(2 * copy.member, 2 * copy.member + 2)).toEqual(explore.after)
    expect(at.exploits).toBe(1)
    expect(at.explores).toBe(1)
  })

  it('truncates a population of ten: the bottom two copy from the top two, and resampled h lie in the prior', () => {
    const all = states(pbtToyProblem(), { population: 10, explore: 'resample' }, 4, 5)
    const at = all[4] as PbtState
    const exploits = at.events.filter((e) => e.kind === 'exploit')
    expect(exploits).toHaveLength(2)
    for (const e of exploits) {
      expect(at.ranking.slice(8)).toContain(e.member)
      expect(at.ranking.slice(0, 2)).toContain(e.source)
    }
    for (const e of at.events.filter((x) => x.kind === 'explore'))
      expect(e.after.every((v) => v >= 0 && v < 1)).toBe(true)
  })

  it('is deterministic, and stepping by hand gives the state a run ends in', () => {
    const a = run(pbtToyProblem(), { population: 6 }, 12, 7)
    expect(run(pbtToyProblem(), { population: 6 }, 12, 7)).toEqual(a)
    expect(states(pbtToyProblem(), { population: 6 }, 12, 7).at(-1)).toEqual(a)
    expect(run(pbtToyProblem(), { population: 6 }, 12, 8)).not.toEqual(a)
  })
})

describe('populationBasedTrainingAlgorithm exploit', () => {
  it('ranks a score that is not a number below every number, and replaces it from the top', () => {
    const h = [1, Number.NaN, 3, 2]
    const s = run(scoring(h), each(h), 1)
    expect(s.ranking).toEqual([2, 3, 0, 1])
    expect(s.events).toHaveLength(1)
    expect(s.events[0]).toMatchObject({ member: 1, kind: 'exploit', source: 2, sourceScore: 3 })
    expect(Number.isNaN((s.events[0] as PbtEvent).score)).toBe(true)
    expect(toFlat(s.scores)).toEqual([1, 3, 3, 2])
    expect(s.lineage).toEqual([0, 2, 2, 3])
    expect(s.tally).toEqual({ succeeded: 7, nan: 1 })
  })

  it('never copies a member that has no score', () => {
    const h = [Number.NaN, Number.NaN, Number.NaN, Number.NaN]
    const s = run(scoring(h), each(h), 3)
    expect(s.events).toEqual([])
    expect(s.exploits).toBe(0)
    expect(s.bestMember).toBe(-1)
    expect(s.best).toBe(Number.NEGATIVE_INFINITY)
  })

  it('breaks ties toward the lower member, and copies at a tie as the paper toy needs', () => {
    const h = [2, 2, 1, 1]
    const s = run(scoring(h), each(h), 1)
    expect(s.ranking).toEqual([0, 1, 2, 3])
    expect(s.events[0]).toMatchObject({ member: 3, source: 0 })
  })

  it('minimises when the problem says so, with a missing score still last', () => {
    const h = [4, 1, 3, Number.NaN]
    const s = run(scoring(h, 'minimize'), each(h), 1)
    expect(s.ranking).toEqual([1, 2, 0, 3])
    expect(s.events[0]).toMatchObject({ member: 3, source: 1 })
    expect(s.best).toBe(1)
    expect(toFlat(s.scores)[s.bestMember]).toBe(1)
  })

  it('lets a tournament copy only a member that scores better', () => {
    const h = [0, 1, 2, 3, 4, 5]
    const s = run(scoring(h), { ...each(h), exploit: 'tournament' }, 1, 2)
    expect(s.events.length).toBeGreaterThan(0)
    for (const e of s.events) {
      expect(e.source).not.toBe(e.member)
      expect(e.sourceScore as number).toBeGreaterThan(e.score)
    }
    // The best member meets nobody better.
    expect(s.events.some((e) => e.member === 5)).toBe(false)
  })

  it('copies the hyperparameters as well when the member inherits all', () => {
    const h = [1, 2, 3, 4]
    const s = run(scoring(h), { ...each(h), inherit: 'all' }, 1)
    expect(s.events[0]).toMatchObject({ member: 0, source: 3, before: [1], after: [4] })
    expect(toFlat(s.h)).toEqual([4, 2, 3, 4])
  })

  it('survives a member that blows up, which is replaced and never the source of a copy', () => {
    // Gradient descent on theta^2 with the learning rate as the hyperparameter: 1.5 overshoots and grows without bound.
    const problem: PbtProblem = {
      theta: tensor([1]),
      direction: 'minimize',
      train: (theta, h) => mul(theta, sub(1, mul(h, 2))) as Tensor,
      score: (theta) => (Math.abs(toFlat(theta)[0] as number) > 5 ? Number.NaN : (toFlat(theta)[0] as number) ** 2),
      initial: (member) => tensor([[0.1, 0.2, 0.3, 1.5][member] as number]),
      sample: (k) => uniform(k, [1]) as Tensor,
      perturb: (h, k) => mul(h, add(1, mul(normal(k, h.shape), 0.1))) as Tensor,
    }
    const all = states(problem, { population: 4, readyInterval: 4 }, 40)
    const at = all[4] as PbtState
    // After four steps member 3 has blown up: it ranks last and is replaced.
    expect(at.ranking.at(-1)).toBe(3)
    expect(at.events[0]).toMatchObject({ member: 3, kind: 'exploit' })
    const last = all.at(-1) as PbtState
    expect(last.tally.nan).toBeGreaterThan(0)
    expect(last.best).toBeLessThan(1e-9)
    for (const s of all)
      for (const e of s.events) if (e.kind === 'exploit') expect(Number.isNaN(e.sourceScore as number)).toBe(false)
  })
})

describe('populationBasedTrainingAlgorithm options', () => {
  it('refuses a population below two, a ready interval that is not whole, and a fraction out of range', () => {
    const make = (options: PbtOptions) => () => populationBasedTrainingAlgorithm(pbtToyProblem(), options)
    expect(make({ population: 1 })).toThrow(/at least 2/)
    expect(make({ readyInterval: 0 })).toThrow(/readyInterval/)
    expect(make({ readyInterval: 2.5 })).toThrow(/readyInterval/)
    expect(make({ fraction: 0.7 })).toThrow(/fraction/)
    expect(make({ fraction: 0 })).toThrow(/fraction/)
  })

  it('keeps the truncated groups to at most half the population', () => {
    const s = run(pbtToyProblem(), { population: 3, fraction: 0.5, readyInterval: 1, explore: 'none' }, 1, 0)
    expect(s.events.filter((e) => e.kind === 'exploit')).toHaveLength(1)
  })
})
