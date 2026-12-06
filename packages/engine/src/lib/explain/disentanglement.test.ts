import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { key, randint, uniform } from '../random/index.ts'
import { matmul, toArray, toFlat } from '../tensor/index.ts'
import {
  betaVaeScore,
  dciScores,
  disentanglementMetrics,
  factorVaeScore,
  modularity,
  mutualInformationGap,
  sapScore,
} from './disentanglement.ts'

/** A full factorial design of levels 0 .. a - 1 by 0 .. b - 1, `reps` times. */
const factorial = (a: number, b: number, reps = 1): number[][] =>
  Array.from({ length: a * b * reps }, (_, i) => [Math.floor(i / b) % a, i % b])

/** n independent factors with the given numbers of levels. */
const draws = (seed: number, n: number, levels: readonly number[]): number[][] => {
  const columns = levels.map((l, j) => toFlat(randint(key(seed + j), [n], 0, l)))
  return Array.from({ length: n }, (_, i) => columns.map((c) => c[i] as number))
}

const rotate = (z: number[][], angle: number): number[][] =>
  z.map(([a, b]) => [
    Math.cos(angle) * (a as number) - Math.sin(angle) * (b as number),
    Math.sin(angle) * (a as number) + Math.cos(angle) * (b as number),
  ])

describe('mutual information gap', () => {
  it('is 1 when each factor has a code dimension of its own, and 0 when a dimension is copied or a factor is missing', () => {
    const f = factorial(4, 4, 3)
    const own = f.map(([a, b]) => [b as number, a as number])
    expect(mutualInformationGap(own, f, { bins: 4 }).mig).toBeCloseTo(1, 12)
    // The first factor is in both dimensions: no gap; the second is nowhere: no information.
    const copied = f.map(([a]) => [a as number, a as number])
    const gap = mutualInformationGap(copied, f, { bins: 4 })
    expect(gap.mig).toBeCloseTo(0, 12)
    expect(gap.perFactor).toHaveLength(2)
  })

  it('is the entropy-normalised gap worked out by hand on a four-point table', () => {
    // z0 separates factor 0 exactly; z1 is informative about it by half: gap = (ln 2 - 0) / ln 2 for the first factor.
    const z = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ]
    const f = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ]
    const r = mutualInformationGap(z, f, { bins: 2 })
    expect(r.perFactor[0]).toBeCloseTo(1, 12)
    expect(r.perFactor[1]).toBeCloseTo(1, 12)
  })

  it('is nearly 0 for a code unrelated to the factors', () => {
    const f = draws(1, 600, [4, 4])
    const z = toArray(uniform(key(9), [600, 3])) as number[][]
    expect(mutualInformationGap(z, f, { bins: 4 }).mig).toBeLessThan(0.1)
  })

  it('falls as the code is turned to mix the factors', () => {
    const f = factorial(5, 5, 8)
    const scores = [0, Math.PI / 8, Math.PI / 4].map(
      (angle) => mutualInformationGap(rotate(f, angle), f, { bins: 10 }).mig,
    )
    expect(scores[0]).toBeGreaterThan(scores[1] as number)
    expect(scores[1]).toBeGreaterThan(scores[2] as number)
  })

  it('refuses mismatched rows and too few bins', () => {
    expect(() => mutualInformationGap([[0], [1], [2], [3]], [[0], [1], [0]])).toThrow(/one row/)
    expect(() => mutualInformationGap([[0], [1], [2]], [[0], [1], [0]], { bins: 1 })).toThrow(/bins/)
  })
})

describe('modularity', () => {
  it('is 1 for a modular code and falls for a mixed one', () => {
    const f = factorial(4, 4, 4)
    expect(modularity(f, f, { bins: 4 })).toBeCloseTo(1, 12)
    expect(modularity(rotate(f, Math.PI / 4), f, { bins: 12 })).toBeLessThan(0.9)
  })

  it('needs two factors', () => {
    expect(() => modularity([[0], [1], [2]], [[0], [1], [0]])).toThrow(/two factors/)
  })
})

describe('SAP score', () => {
  it('is 1 for a code that is the factors in a factorial design, with scaling and shifts', () => {
    const f = factorial(4, 4, 2)
    const z = f.map(([a, b]) => [3 * (b as number) + 5, -2 * (a as number)])
    expect(sapScore(z, f).sap).toBeCloseTo(1, 12)
  })

  it('has no gap when two dimensions predict a factor equally well, and gives each factor its own gap', () => {
    const f = factorial(4, 4, 2)
    const copies = f.map(([a, b]) => [a as number, a as number, b as number])
    const r = sapScore(copies, f)
    expect(r.perFactor[0]).toBeCloseTo(0, 12)
    expect(r.perFactor[1]).toBeCloseTo(1, 12)
    expect(r.sap).toBeCloseTo(0.5, 12)
  })

  it('counts a constant dimension as predicting nothing', () => {
    const f = factorial(3, 3, 2)
    const z = f.map(([a]) => [a as number, 1])
    expect(sapScore(z, f).perFactor[0]).toBeCloseTo(1, 12)
  })
})

describe('DCI', () => {
  const f = draws(3, 400, [5, 5])

  it('is 1, 1, 1 for a code that is the factors permuted, whichever regressor reads it', () => {
    const z = f.map(([a, b]) => [2 * (b as number) + 1, -(a as number)])
    const linear = dciScores(z, f)
    expect(linear.disentanglement).toBeCloseTo(1, 9)
    expect(linear.completeness).toBeCloseTo(1, 9)
    expect(linear.informativeness).toBeCloseTo(1, 9)
    const lasso = dciScores(z, f, { regressor: 'lasso' })
    expect(lasso.disentanglement).toBeGreaterThan(0.95)
    expect(lasso.completeness).toBeGreaterThan(0.95)
    const forest = dciScores(z, f, { regressor: 'forest', trees: 10 })
    expect(forest.disentanglement).toBeGreaterThan(0.9)
    expect(forest.completeness).toBeGreaterThan(0.9)
    expect(forest.informativeness).toBeGreaterThan(0.9)
  })

  it('has the permutation in its importance matrix', () => {
    const z = f.map(([a, b]) => [(b as number) + 0.0, (a as number) + 0.0])
    const r = toArray(dciScores(z, f).importance) as number[][]
    expect(r[0]?.[0]).toBeCloseTo(0, 9)
    expect(r[1]?.[1]).toBeCloseTo(0, 9)
    expect(r[0]?.[1]).toBeGreaterThan(0.5)
    expect(r[1]?.[0]).toBeGreaterThan(0.5)
  })

  it('is near 0 for a code that adds and subtracts the two factors, which no dimension owns', () => {
    const z = f.map(([a, b]) => [(a as number) + (b as number), (a as number) - (b as number)])
    const r = dciScores(z, f)
    expect(r.disentanglement).toBeLessThan(0.1)
    expect(r.completeness).toBeLessThan(0.1)
    expect(r.informativeness).toBeCloseTo(1, 9)
  })

  it('has per-dimension and per-factor scores that combine into the totals', () => {
    const z = f.map(([a, b]) => [(a as number) + 0.5 * (b as number), b as number])
    const r = dciScores(z, f)
    const imp = toArray(r.importance) as number[][]
    const total = imp.flat().reduce((s, v) => s + v, 0)
    const rows = imp.map((row) => row.reduce((s, v) => s + v, 0))
    expect(r.disentanglement).toBeCloseTo(
      r.perCode.reduce((s, v, j) => s + (v * (rows[j] as number)) / total, 0),
      12,
    )
    expect(r.completeness).toBeCloseTo(r.perFactor.reduce((s, v) => s + v, 0) / 2, 12)
  })

  it('refuses a bad held-out share', () => {
    expect(() => dciScores(f, f, { testFraction: 1 })).toThrow(/testFraction/)
  })
})

describe('disentanglementMetrics', () => {
  it('collects the table scores of one code', () => {
    const f = factorial(4, 4, 6)
    const z = f.map(([a, b]) => [b as number, a as number])
    const s = disentanglementMetrics(z, f, { bins: 4 })
    expect(s.mig).toBeCloseTo(1, 12)
    expect(s.sap).toBeCloseTo(1, 12)
    expect(s.modularity).toBeCloseTo(1, 12)
    expect(s.dci.disentanglement).toBeCloseTo(1, 9)
    expect(s.migPerFactor).toHaveLength(2)
    expect(s.sapPerFactor).toHaveLength(2)
  })

  it('stays within [0, 1] for random codes (property)', () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 300 }), (seed) => {
        const f = draws(seed, 120, [3, 4])
        const z = toArray(uniform(key(seed + 1000), [120, 3])) as number[][]
        const s = disentanglementMetrics(z, f, { bins: 5 })
        for (const v of [s.mig, s.sap, s.modularity, s.dci.disentanglement, s.dci.completeness]) {
          expect(v).toBeGreaterThanOrEqual(-1e-9)
          expect(v).toBeLessThanOrEqual(1 + 1e-9)
        }
      }),
      { numRuns: 25 },
    )
  })
})

describe('intervention scores', () => {
  /** Two factors of three levels each; the observation is the factor pair. */
  const sampler = (
    k: ReturnType<typeof key>,
    n: number,
    options: { readonly fixed?: readonly [number, number] } = {},
  ): { inputs: number[][]; factors: number[][] } => {
    const u = toFlat(uniform(k, [n, 2]))
    const factors = Array.from({ length: n }, (_, i) => [
      Math.floor(3 * (u[2 * i] as number)),
      Math.floor(3 * (u[2 * i + 1] as number)),
    ])
    if (options.fixed !== undefined) for (const row of factors) row[options.fixed[0]] = options.fixed[1]
    return { inputs: factors, factors }
  }
  const mix = (x: unknown): ReturnType<typeof matmul> =>
    matmul(x as number[][], [
      [1, 1],
      [1, -1],
    ])

  it('score 1 for a code that is the factors and well below it for a code that adds and subtracts them', () => {
    const k = key(5)
    expect(betaVaeScore((x) => x, sampler, { key: k, points: 120 })).toBeGreaterThan(0.95)
    expect(factorVaeScore((x) => x, sampler, { key: k, points: 120, pairs: 30 })).toBe(1)
    expect(betaVaeScore(mix, sampler, { key: k, points: 120 })).toBeLessThan(0.8)
    expect(factorVaeScore(mix, sampler, { key: k, points: 120, pairs: 30 })).toBeLessThan(0.8)
  })

  it('are reproducible from the key', () => {
    const a = factorVaeScore(mix, sampler, { key: key(7), points: 60, pairs: 20 })
    expect(factorVaeScore(mix, sampler, { key: key(7), points: 60, pairs: 20 })).toBe(a)
  })

  it('FactorVAE needs groups of at least two', () => {
    expect(() => factorVaeScore((x) => x, sampler, { key: key(1), pairs: 1 })).toThrow(/two/)
  })
})
