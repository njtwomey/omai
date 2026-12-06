// The approximate and sample entropies against the definition: the templates of length m (and m + 1) within the tolerance of each
// other counted by comparing every pair, with the sample entropy -log(A / B) over pairs (strictly within the tolerance, self-matches
// left out) and the approximate entropy phi(m) - phi(m + 1) of the mean log fractions (within or at the tolerance, self-matches in).
// The counts are integers, so they are exact, and the entropies equal the formulas to rounding. Beyond the reference there are
// closed forms: a tolerance of infinity or a flat series gives 0, a period gives a sample entropy of 0, and a tolerance of 0 on
// distinct values leaves only the self-matches, so the approximate entropy is log((n - m) / (n - m + 1)); the default tolerance is
// 0.2 of the standard deviation, so the entropies do not change with the scale or the level of the series.
import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { fromStorage, toFlat } from '../tensor/index.ts'
import { approximateEntropy, sampleEntropy } from './index.ts'

/** How many of the first (count) templates of length (dim) lie within r (at it included) of each of them, itself included: every pair compared. */
function naiveCounts(xs: readonly number[], dim: number, count: number, r: number): number[] {
  const counts: number[] = []
  for (let i = 0; i < count; i++) {
    let c = 0
    for (let j = 0; j < count; j++) {
      let d = 0
      for (let k = 0; k < dim; k++) d = Math.max(d, Math.abs((xs[i + k] as number) - (xs[j + k] as number)))
      if (d <= r) c++
    }
    counts.push(c)
  }
  return counts
}

/** The pairs of the first (count) templates of length (dim), different ones, strictly within r of each other. */
function pairsWithin(xs: readonly number[], dim: number, count: number, r: number): number {
  let pairs = 0
  for (let i = 0; i < count; i++)
    for (let j = i + 1; j < count; j++) {
      let d = 0
      for (let k = 0; k < dim; k++) d = Math.max(d, Math.abs((xs[i + k] as number) - (xs[j + k] as number)))
      if (d < r) pairs++
    }
  return pairs
}

/** The sample entropy by the definition: pairs of templates of length m against pairs of length m + 1 (both over the first n - m). */
function sampleRef(x: readonly number[], m: number, r: number): number {
  const n = x.length
  const b = pairsWithin(x, m, n - m, r)
  const a = pairsWithin(x, m + 1, n - m, r)
  return b === 0 ? Number.NaN : a === 0 ? Number.POSITIVE_INFINITY : -Math.log(a / b)
}

/** The approximate entropy by the definition. */
function approximateRef(x: readonly number[], m: number, r: number): number {
  const phi = (dim: number): number => {
    const count = x.length - dim + 1
    return naiveCounts(x, dim, count, r).reduce((s, c) => s + Math.log(c / count), 0) / count
  }
  return phi(m) - phi(m + 1)
}

const NOISE = Array.from(toFlat(normal(key(11), [240])))
const GRID = NOISE.map((v) => Math.round(v * 2) / 2)
const SMOOTH = NOISE.map((v, t) => Math.sin(t / 5) + 0.3 * v)
const SINE = NOISE.map((_, t) => Math.sin(t / 5))

/** Both entropies against the definition, at the orders and tolerances given. */
function expectDefinition(
  x: readonly number[],
  orders: readonly number[],
  tolerances: readonly number[],
  label: string,
): void {
  for (const m of orders)
    for (const r of tolerances) {
      const sample = sampleRef(x, m, r)
      const got = sampleEntropy(x, { order: m, tolerance: r })
      if (Number.isNaN(sample)) expect(got, `sample ${label} ${m} ${r}`).toBeNaN()
      else expect(got, `sample ${label} ${m} ${r}`).toBe(sample)
      expect(approximateEntropy(x, { order: m, tolerance: r }), `approximate ${label} ${m} ${r}`).toBeCloseTo(
        approximateRef(x, m, r),
        12,
      )
    }
}

describe('approximate and sample entropy are the definition', () => {
  it('noise at several tolerances (zero, tiny, large)', () => {
    expectDefinition(NOISE, [1, 2, 3, 4], [0, 1e-9, 0.3, 1, 1e9], 'noise')
    expectDefinition(SMOOTH, [1, 2, 3, 4], [0.1, 0.5], 'smooth')
  })

  it('values on a grid of 0.5, with pairs exactly at the tolerance (strict for the sample entropy, not for the approximate)', () => {
    expectDefinition(GRID, [1, 2, 3, 4], [0, 0.5, 1, 1.5], 'grid')
    expectDefinition(GRID.slice(0, 7), [1, 2, 3, 4], [0.5, 1], 'grid-short')
    // Two samples a tolerance apart are within it for the approximate entropy and not for the sample entropy.
    const pair = [0, 0.5, 0, 0.5, 0, 0.5]
    expect(approximateEntropy(pair, { order: 1, tolerance: 0.5 })).toBeCloseTo(0, 12)
    expect(sampleEntropy(pair, { order: 1, tolerance: 0.5 }) + 0).toBe(0)
    expect(sampleEntropy(pair, { order: 1, tolerance: 0.25 }) + 0).toBe(0)
  })

  it('the shortest series a window allows, and the refusal below it', () => {
    for (const n of [3, 4, 5, 6, 7, 8])
      for (const m of [1, 2, 3, 4]) {
        const x = NOISE.slice(0, n)
        if (n < m + 2) {
          expect(() => sampleEntropy(x, { order: m, tolerance: 0.5 }), `sample ${n} ${m}`).toThrow(/order/)
          expect(() => approximateEntropy(x, { order: m, tolerance: 0.5 }), `approximate ${n} ${m}`).toThrow(/order/)
        } else expectDefinition(x, [m], [0.5, 100], `${n}`)
      }
  })

  it('a float32 tensor is its values read as numbers, as is a plain array', () => {
    const single = Float32Array.from(NOISE)
    const tensor = fromStorage(single, [NOISE.length], 'float32')
    const array = Array.from(single)
    for (const options of [{ order: 2 }, { order: 3, tolerance: 0.4 }]) {
      expect(sampleEntropy(tensor, options)).toBe(sampleEntropy(array, options))
      expect(approximateEntropy(tensor, options)).toBe(approximateEntropy(array, options))
    }
    expectDefinition(array, [2], [0.4], 'float32')
  })

  it('refuses a missing sample, a bad tolerance and a short series', () => {
    for (const f of [sampleEntropy, approximateEntropy]) {
      const withGap = NOISE.slice(0, 50)
      withGap[20] = Number.NaN
      // With the default tolerance the missing sample makes it NaN; with one given, the missing sample itself is refused.
      expect(() => f(withGap), f.name).toThrow(/tolerance/)
      expect(() => f(withGap, { tolerance: 0.5 }), f.name).toThrow(/non-finite/)
      expect(() => f(NOISE, { tolerance: -1 }), f.name).toThrow(/tolerance/)
      expect(() => f([1, 2]), f.name).toThrow(/order/)
    }
  })
})

describe('approximate and sample entropy have closed forms', () => {
  it('every template within the tolerance (a tolerance of infinity, or a flat series): both are 0', () => {
    for (const order of [1, 2, 3, 4]) {
      expect(sampleEntropy(NOISE, { order, tolerance: Number.POSITIVE_INFINITY }) + 0).toBe(0)
      expect(approximateEntropy(NOISE, { order, tolerance: Number.POSITIVE_INFINITY }) + 0).toBe(0)
      const flat = Array.from({ length: 30 }, () => 3)
      for (const tolerance of [0.1, 5]) expect(sampleEntropy(flat, { order, tolerance }) + 0).toBe(0)
      // At a tolerance of 0 every template is still at it, but the sample entropy counts pairs strictly within it and has none.
      for (const tolerance of [0, 0.1]) expect(approximateEntropy(flat, { order, tolerance }) + 0).toBe(0)
      expect(sampleEntropy(flat, { order, tolerance: 0 })).toBeNaN()
    }
  })

  it('a periodic series has a sample entropy of 0: the next sample is known from the template', () => {
    const periods = [
      [1, 2],
      [0, 1, 3],
      [2, 0, 5, 1],
    ]
    for (const cycle of periods)
      for (const n of [40, 41, 43]) {
        const x = Array.from({ length: n }, (_, t) => cycle[t % cycle.length] as number)
        for (const order of [1, 2, 3])
          expect(sampleEntropy(x, { order, tolerance: 0.01 }) + 0, `${cycle} ${n} ${order}`).toBe(0)
      }
  })

  it('a tolerance of 0 on distinct values leaves the self-matches: the approximate entropy is log((n - m) / (n - m + 1))', () => {
    for (const order of [1, 2, 3, 4]) {
      const n = NOISE.length
      expect(approximateEntropy(NOISE, { order, tolerance: 0 })).toBeCloseTo(
        Math.log((n - order) / (n - order + 1)),
        12,
      )
      // With no pair of templates within the tolerance the sample entropy has no counts and is undefined.
      expect(sampleEntropy(NOISE, { order, tolerance: 0 })).toBeNaN()
    }
  })

  it('with the default tolerance the entropies do not change with the scale or the level of the series', () => {
    const scaled = SMOOTH.map((v) => 7.5 * v - 40)
    for (const order of [1, 2, 3]) {
      expect(sampleEntropy(scaled, { order })).toBeCloseTo(sampleEntropy(SMOOTH, { order }), 9)
      expect(approximateEntropy(scaled, { order })).toBeCloseTo(approximateEntropy(SMOOTH, { order }), 9)
    }
  })

  it('noise is more irregular than a smooth signal', () => {
    expect(sampleEntropy(NOISE, { order: 2 })).toBeGreaterThan(sampleEntropy(SINE, { order: 2 }))
    expect(approximateEntropy(NOISE, { order: 2 })).toBeGreaterThan(approximateEntropy(SINE, { order: 2 }))
  })
})
