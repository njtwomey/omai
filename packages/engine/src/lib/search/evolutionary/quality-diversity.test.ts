import { describe, expect, it } from 'vitest'
import { type Key, normal, uniform } from '../../random/index.ts'
import { policies, recorder, runAlgorithm, tensorSeries } from '../../trace/index.ts'
import { gaussianMutation, mapElites, mapElitesAlgorithm, noveltySearch } from '../index.ts'

const square = {
  random: (k: Key) => Array.from(uniform(k, [2]).data),
  mutate: (k: Key, x: number[]) => gaussianMutation(k, x, { sigma: 0.1, lower: [0, 0], upper: [1, 1] }),
  crossover: (_k: Key, a: number[], b: number[]) => a.map((v, i) => (v + (b[i] ?? 0)) / 2),
  fitness: (x: number[]) => (x[0] ?? 0) + (x[1] ?? 0),
  descriptor: (x: number[]) => x,
}

describe('MAP-Elites', () => {
  it('fills the grid and keeps the fittest per cell', () => {
    const r = mapElites(square, {
      bins: [4, 4],
      bounds: [
        [0, 1],
        [0, 1],
      ],
      iterations: 60,
      seed: 1,
    })
    expect(r.coverage).toBe(1)
    for (const [cell, e] of r.archive) {
      const i = Math.min(3, Math.floor((e.descriptor[0] ?? 0) * 4))
      const j = Math.min(3, Math.floor((e.descriptor[1] ?? 0) * 4))
      expect(cell).toBe(i * 4 + j)
    }
    expect(r.best?.fitness).toBeGreaterThan(1.8)
    expect(r.qdScore).toBeGreaterThan(0)
    expect(() => mapElites(square, { bins: [4], bounds: [] })).toThrow()
    expect(() => mapElitesAlgorithm(square, { bins: [0], bounds: [[0, 1]] })).toThrow()
  })

  it('never loses an elite as iterations increase', () => {
    const short = mapElites(square, {
      bins: [3, 3],
      bounds: [
        [0, 1],
        [0, 1],
      ],
      iterations: 5,
      seed: 2,
    })
    const long = mapElites(square, {
      bins: [3, 3],
      bounds: [
        [0, 1],
        [0, 1],
      ],
      iterations: 30,
      seed: 2,
    })
    for (const [cell, e] of short.archive)
      expect(long.archive.get(cell)?.fitness ?? -1).toBeGreaterThanOrEqual(e.fitness)
  })
})

describe('novelty search', () => {
  it('explores a deceptive maze-free walk and tracks fitness', () => {
    // Fitness pulls towards 0; the goal lies at |x| > 15, which novelty finds and fitness alone would not seek.
    const walker = {
      random: () => 0,
      mutate: (k: Key, x: number) => x + (normal(k, []).data[0] ?? 0),
      behaviour: (x: number) => [x],
      fitness: (x: number) => -Math.abs(x),
    }
    const r = noveltySearch(walker, {
      generations: 150,
      k: 10,
      threshold: 0.5,
      isGoal: (x) => Math.abs(x) > 15,
      seed: 3,
    })
    expect(r.found).not.toBeNull()
    expect(r.archive.length).toBeGreaterThan(0)
    expect(r.bestFitness).toBeLessThanOrEqual(0)
    expect(() => noveltySearch(walker, { populationSize: 1 })).toThrow()
  })
})

describe('a genome whose fitness is not a number', () => {
  const options = {
    bins: [4, 4],
    bounds: [
      [0, 1],
      [0, 1],
    ],
    iterations: 20,
    seed: 1,
  } as const

  it('is never an elite of MAP-Elites, and is counted', () => {
    const fitness = (x: number[]): number => ((x[0] ?? 0) < 0.25 ? Number.NaN : (x[0] ?? 0) + (x[1] ?? 0))
    const r = mapElites({ ...square, fitness }, options)
    // The first of the four columns of cells has no genome with a fitness.
    expect(r.coverage).toBe(0.75)
    for (const e of r.archive.values()) expect(Number.isFinite(e.fitness)).toBe(true)
    expect(r.tally.nan).toBeGreaterThan(0)
    expect(r.tally.succeeded).toBeGreaterThan(0)
  })

  it('ends the run diverged only when no genome had a fitness', () => {
    const rec = recorder()
    const r = mapElites({ ...square, fitness: () => Number.NaN }, { ...options, tracer: rec })
    expect([r.archive.size, r.tally.succeeded]).toEqual([0, 0])
    expect(rec.run().events.find((e) => e.type === 'end')).toMatchObject({ status: 'diverged' })
  })
})

describe('a novelty search in which some candidates are not numbers', () => {
  const walk = {
    random: () => 0,
    mutate: (k: Key, x: number) => x + (normal(k, []).data[0] ?? 0),
    behaviour: (x: number) => [x],
  }
  const run = (problem: Parameters<typeof noveltySearch<number>>[0]) => {
    const rec = recorder()
    const r = noveltySearch(problem, { generations: 20, populationSize: 20, k: 5, seed: 0, tracer: rec })
    return { ...r, end: rec.run().events.find((e) => e.type === 'end') }
  }

  it('passes over a behaviour that is not a number and counts it', () => {
    const r = run({ ...walk, behaviour: (x: number) => [x > 0 ? Number.NaN : x] })
    expect(r.tally.nan).toBeGreaterThan(0)
    expect(r.tally.succeeded).toBeGreaterThan(0)
    expect(r.archive.flat().some(Number.isNaN)).toBe(false)
    expect(r.end).toMatchObject({ status: 'completed' })
    expect(r.end?.type === 'end' ? r.end.reason : '').toContain('gave a value that is not a number')
  })

  it('counts a fitness that is not a number, which is never the best', () => {
    const r = run({ ...walk, fitness: (x: number) => (x > 0 ? Number.NaN : x) })
    expect(r.tally.nan).toBeGreaterThan(0)
    expect(r.bestFitness).toBeLessThanOrEqual(0)
    expect(r.end).toMatchObject({ status: 'completed' })
  })

  it('ends diverged when no candidate is a number', () => {
    for (const problem of [
      { ...walk, behaviour: () => [Number.NaN] },
      { ...walk, fitness: () => Number.NaN },
    ]) {
      const r = run(problem)
      expect(r.tally).toEqual({ succeeded: 0, nan: 420 })
      expect(r.end).toMatchObject({ status: 'diverged', reason: 'no candidate gave a number (420 tried)' })
    }
  })
})

describe('the MAP-Elites archive on the tape', () => {
  it('holds the filled cells and their elites as the state does', () => {
    const options = {
      bins: [4, 4],
      bounds: [
        [0, 1],
        [0, 1],
      ] as const,
      initial: 10,
      batch: 5,
    }
    const rec = recorder()
    const { state } = runAlgorithm(mapElitesAlgorithm(square, options), {
      maxSteps: 4,
      tracer: rec,
      policy: policies.teaching,
      seed: 1,
    })
    const cells = [...state.archive.keys()].sort((a, b) => a - b)
    expect(tensorSeries(rec.run(), 'cells').at(-1)?.values).toEqual(cells)
    expect(tensorSeries(rec.run(), 'elites').at(-1)?.values).toEqual(cells.map((c) => state.archive.get(c)?.fitness))
  })
})
