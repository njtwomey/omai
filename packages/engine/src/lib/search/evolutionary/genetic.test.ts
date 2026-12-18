import { describe, expect, it } from 'vitest'
import { key } from '../../random/index.ts'
import {
  metricSeries,
  policies,
  recorder,
  runAlgorithm,
  tensorSeries,
  validateAgainstSchema,
} from '../../trace/index.ts'
import {
  arithmeticPrimitives,
  bitStrings,
  evaluateTree,
  evolutionStrategy,
  evolutionStrategyAlgorithm,
  formatTree,
  geneticAlgorithm,
  geneticAlgorithmAlgorithm,
  geneticProgramming,
  permutations,
  pointMutation,
  rampedHalfAndHalf,
  randomTree,
  realVectors,
  regressionFitness,
  subtreeCrossover,
  subtreeMutation,
  treeDepth,
  treeSize,
  trees,
} from '../index.ts'

const onemax = (g: readonly number[]): number => g.reduce((a, b) => a + b, 0)

/** A small travelling-salesman instance: cities on a circle, so the optimal tour visits them in angular order. */
const cities = [0, 3, 6, 1, 4, 7, 2, 5].map((k) => [Math.cos((2 * Math.PI * k) / 8), Math.sin((2 * Math.PI * k) / 8)])
const tourLength = (p: readonly number[]): number =>
  p.reduce((s, c, i) => {
    const a = cities[c] ?? [0, 0]
    const b = cities[p[(i + 1) % p.length] ?? 0] ?? [0, 0]
    return s + Math.hypot((a[0] ?? 0) - (b[0] ?? 0), (a[1] ?? 0) - (b[1] ?? 0))
  }, 0)
const optimum = 8 * 2 * Math.sin(Math.PI / 8)

describe('genetic algorithms', () => {
  it('solve OneMax with every selection and crossover', () => {
    for (const selection of ['tournament', 'roulette', 'rank', 'universal'] as const) {
      for (const crossover of ['one-point', 'two-point', 'uniform'] as const) {
        const r = geneticAlgorithm(bitStrings(16, { crossover }), onemax, {
          selection,
          target: 16,
          generations: 300,
          seed: 1,
        })
        expect(r.fitness).toBeGreaterThanOrEqual(15)
        for (let i = 1; i < r.history.length; i++) expect(r.history[i]).toBeGreaterThanOrEqual(r.history[i - 1] ?? 0)
      }
    }
  })

  it('find the optimal tour of a small travelling-salesman problem', () => {
    for (const crossover of ['order', 'pmx', 'cycle'] as const) {
      const r = geneticAlgorithm(permutations(8, { crossover }), (p) => -tourLength(p), {
        populationSize: 80,
        generations: 150,
        target: -optimum + 1e-9,
        seed: 2,
      })
      expect(-r.fitness).toBeCloseTo(optimum, 9)
    }
  })

  it('optimise real vectors with every crossover and mutation', () => {
    const sphere = (x: readonly number[]): number => -x.reduce((a, v) => a + (v - 0.3) ** 2, 0)
    for (const crossover of ['blend', 'sbx', 'arithmetic'] as const) {
      for (const mutation of ['gaussian', 'polynomial'] as const) {
        const r = geneticAlgorithm(realVectors([-1, -1, -1], [1, 1, 1], { crossover, mutation }), sphere, {
          generations: 150,
          seed: 3,
        })
        expect(r.fitness).toBeGreaterThan(-0.01)
        for (const x of r.best) expect(Math.abs(x)).toBeLessThanOrEqual(1)
      }
    }
  })

  it('traces generations and rejects bad options', () => {
    const algorithm = geneticAlgorithmAlgorithm(bitStrings(8), onemax)
    const rec = recorder()
    geneticAlgorithm(bitStrings(8), onemax, { generations: 5, tracer: rec, policy: policies.teaching })
    expect(validateAgainstSchema(rec.events, algorithm.schema ?? (undefined as never))).toEqual([])
    expect(metricSeries(rec.run(), 'best').values.length).toBe(6)
    expect(() => geneticAlgorithm(bitStrings(4), onemax, { populationSize: 1 })).toThrow()
    expect(() => geneticAlgorithm(bitStrings(4), onemax, { populationSize: 4, elitism: 4 })).toThrow()
    expect(() => realVectors([0], [0, 1])).toThrow()
    expect(() => realVectors([1], [0])).toThrow()
  })
})

describe('evolution strategies', () => {
  const sphere = (x: readonly number[]): number => -x.reduce((a, v) => a + v * v, 0)
  it('converge on the sphere in comma and plus forms with each recombination', () => {
    for (const plus of [false, true]) {
      for (const recombination of ['intermediate', 'discrete', 'none'] as const) {
        const r = evolutionStrategy(sphere, [2, -1, 3, 0.5], { plus, recombination, generations: 300, seed: 4 })
        expect(r.fitness).toBeGreaterThan(-1e-3)
        expect(r.best.sigma).toBeGreaterThan(0)
      }
    }
    expect(evolutionStrategy(sphere, [1], { target: -0.5, seed: 0 }).status).toBe('target')
    expect(() => evolutionStrategy(sphere, [1], { mu: 10, lambda: 5 })).toThrow()
  })
})

describe('genetic programming', () => {
  const set = { functions: arithmeticPrimitives(), variables: ['x'], constants: { low: -1, high: 1 } }

  it('builds, measures, prints and varies trees within depth limits', () => {
    const full = randomTree(key(1), set, { depth: 4, method: 'full' })
    expect(treeDepth(full)).toBe(4)
    expect(treeSize(full)).toBe(31)
    const ramp = rampedHalfAndHalf(key(2), set, 20, { minDepth: 1, maxDepth: 3 })
    for (const t of ramp) expect(treeDepth(t)).toBeLessThanOrEqual(3)
    expect(formatTree({ op: 'mul', children: [{ variable: 'x' }, { constant: 0.5 }] })).toBe('(mul x 0.5)')
    for (let s = 0; s < 30; s++) {
      const [a, b] = subtreeCrossover(key(s), full, ramp[s % 20] ?? full, { maxDepth: 5 })
      expect(treeDepth(a)).toBeLessThanOrEqual(5)
      expect(treeDepth(b)).toBeLessThanOrEqual(5)
      expect(treeDepth(subtreeMutation(key(s), full, set, { maxDepth: 5 }))).toBeLessThanOrEqual(5)
      const p = pointMutation(key(s), full, set, 0.5)
      expect(treeSize(p)).toBe(treeSize(full))
      expect(Number.isFinite(evaluateTree(p, set.functions, { x: 0.7 }))).toBe(true)
    }
    expect(trees(set).random(key(0))).toBeDefined()
    expect(() => evaluateTree({ variable: 'y' }, set.functions, { x: 1 })).toThrow()
    expect(() => evaluateTree({ op: 'pow', children: [] }, set.functions, {})).toThrow()
    expect(() => randomTree(key(0), { functions: set.functions, variables: [] })).toThrow()
  })

  it('rediscovers a polynomial by symbolic regression', () => {
    const xs = [-3, -2, -1, 0, 1, 2, 3].map((x) => ({ x }))
    const fitness = regressionFitness(
      set.functions,
      xs,
      xs.map(({ x }) => x * x * x - x),
    )
    const r = geneticProgramming({ functions: set.functions, variables: ['x'] }, fitness, {
      populationSize: 300,
      generations: 60,
      target: -1e-9,
      seed: 7,
    })
    expect(r.status).toBe('target')
    expect(evaluateTree(r.best, set.functions, { x: 4 })).toBeCloseTo(60, 9)
  })
})

describe('a genome whose fitness is not a number', () => {
  // OneMax on the genomes that start with 0; one that starts with 1 has no fitness.
  const fitness = (g: readonly number[]): number => (g[0] === 1 ? Number.NaN : g.reduce((a, b) => a + b, 0))
  const none = (): number => Number.NaN

  it('is never a parent or an elite of a genetic algorithm, and is counted', () => {
    for (const selection of ['tournament', 'roulette', 'rank', 'universal'] as const) {
      const rec = recorder()
      const r = geneticAlgorithm(bitStrings(8), fitness, { selection, generations: 30, seed: 0, tracer: rec })
      expect(r.best[0]).toBe(0)
      expect(r.fitness).toBe(fitness(r.best))
      expect(r.tally.nan).toBeGreaterThan(0)
      expect(r.tally.succeeded + r.tally.nan).toBe(r.evaluations)
      const end = rec.run().events.find((e) => e.type === 'end')
      expect(end).toMatchObject({ status: 'completed' })
      expect(end?.type === 'end' ? end.reason : '').toContain('gave a value that is not a number')
    }
  })

  it('is left out of the survivors of an evolution strategy', () => {
    const bowl = (x: readonly number[]): number => ((x[0] ?? 0) < 0 ? Number.NaN : -(((x[0] ?? 0) - 1) ** 2))
    for (const plus of [true, false]) {
      const r = evolutionStrategy(bowl, [-0.5], { plus, generations: 60, seed: 0 })
      expect(r.best.x[0]).toBeCloseTo(1, 2)
      expect(r.tally.nan).toBeGreaterThan(0)
    }
  })

  it('ends a run diverged only when no genome had a fitness', () => {
    const rec = recorder()
    const bits = geneticAlgorithm(bitStrings(8), none, { generations: 5, seed: 0, tracer: rec })
    const rec2 = recorder()
    const real = evolutionStrategy(none, [0], { generations: 5, seed: 0, tracer: rec2 })
    expect([bits.fitness, bits.tally.succeeded, real.tally.succeeded]).toEqual([Number.NaN, 0, 0])
    for (const run of [rec, rec2]) {
      expect(run.run().events.find((e) => e.type === 'end')).toMatchObject({ status: 'diverged' })
    }
  })
})

describe('the population on the tape', () => {
  it('holds every member and its fitness as the state does', () => {
    const algorithm = geneticAlgorithmAlgorithm(bitStrings(8), onemax, { populationSize: 6 })
    const rec = recorder()
    const { state } = runAlgorithm(algorithm, { maxSteps: 3, tracer: rec, policy: policies.teaching, seed: 1 })
    expect(tensorSeries(rec.run(), 'fitness').at(-1)?.values).toEqual(state.fitness)
    const population = tensorSeries(rec.run(), 'population').at(-1)
    expect(population?.shape).toEqual([6, 8])
    expect(population?.values).toEqual(state.population.flat())
    expect(validateAgainstSchema(rec.events, algorithm.schema ?? (undefined as never))).toEqual([])
  })

  it('holds the points of an evolution strategy', () => {
    const algorithm = evolutionStrategyAlgorithm((x) => -x.reduce((a, v) => a + v * v, 0), [1, 1], { mu: 3 })
    const rec = recorder()
    const { state } = runAlgorithm(algorithm, { maxSteps: 3, tracer: rec, policy: policies.teaching, seed: 1 })
    const population = tensorSeries(rec.run(), 'population').at(-1)
    expect(population?.shape).toEqual([3, 2])
    expect(population?.values).toEqual(state.population.flatMap((p) => p.x))
  })

  it('leaves out genomes that are no vectors', () => {
    const words = {
      random: () => 'a',
      mutate: (_k: unknown, g: string) => g,
      crossover: (_k: unknown, a: string, b: string): [string, string] => [a, b],
    }
    const rec = recorder()
    runAlgorithm(
      geneticAlgorithmAlgorithm(words, () => 1),
      { maxSteps: 2, tracer: rec, policy: policies.teaching },
    )
    expect(tensorSeries(rec.run(), 'population')).toEqual([])
    expect(tensorSeries(rec.run(), 'fitness')).toHaveLength(3)
  })
})
