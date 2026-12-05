// The approximate and sample entropies pinned bit for bit: they counted the templates within the tolerance through a KD tree and now
// count them directly in the embedded space (integer counts, so the entropies are the same numbers). Each pin is a hash of the
// entropies of one series over several orders and tolerances. The series are noise, values on a coarse grid (pairs at exactly the
// tolerance, ties), a flat series, a period-two series, a series in single precision, and the shortest a window allows.
import { afterAll, describe, expect, it } from 'vitest'
import { hashOf } from '../../testing/pins.ts'
import { key, normal } from '../random/index.ts'
import { fromStorage, toFlat } from '../tensor/index.ts'
import { approximateEntropy, sampleEntropy } from './index.ts'

/** How many of the first `count` templates of length `dim` lie within `r` of each of them, itself included: every pair compared. */
function naiveCounts(xs: readonly number[], dim: number, count: number, r: number, strict: boolean): number[] {
  const counts: number[] = []
  for (let i = 0; i < count; i++) {
    let c = 0
    for (let j = 0; j < count; j++) {
      let d = 0
      for (let k = 0; k < dim; k++) d = Math.max(d, Math.abs((xs[i + k] as number) - (xs[j + k] as number)))
      if (strict ? d < r : d <= r) c++
    }
    counts.push(c)
  }
  return counts
}

// Retaken after the pairwise order of the tensor sums (TB-22, docs/perf/pairwise-summation.md): the entropies average logs with the tensor sum.
// With the old kernels restored every pin taken from the code before the change passes, so only the last bits of the sums moved.
const PINS: Record<string, string> = {
  noise: 'c2e721ca50bac648',
  smooth: '0e4a8a0d2b112ce9',
  grid: 'cd3afbc8bbfb4078',
  'grid-short': '0876187b65e887a9',
  flat: '7b54fc25db9d9187',
  period2: '2777ccc329cc62e7',
  period3: '1f2303eee765ba4e',
  shortest: 'fefac35953ce3c0b',
  five: '0355a3da2e01ced0',
  float32: '63dc6b2024ed3d2a',
}

const unset: string[] = []

/** Compare a hash with the pin taken from the code before the speed fix (an unset pin fails at the end). */
function pin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, name).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** The entropies of a series at several orders and tolerances, as one text with the non-finite values kept. */
function entropies(x: Parameters<typeof sampleEntropy>[0], tolerances: readonly (number | undefined)[]): string {
  const out: string[] = []
  for (const order of [1, 2, 3, 4]) {
    for (const tolerance of tolerances) {
      const options = tolerance === undefined ? { order } : { order, tolerance }
      out.push(`${order} ${tolerance}`)
      for (const f of [sampleEntropy, approximateEntropy]) {
        try {
          out.push(String(f(x, options)))
        } catch (error) {
          out.push(`throws ${(error as Error).name}`)
        }
      }
    }
  }
  return out.join('\n')
}

const NOISE = Array.from(toFlat(normal(key(11), [240])))
const GRID = NOISE.map((v) => Math.round(v * 2) / 2)
const ZERO_MEAN = NOISE.map((v, t) => Math.sin(t / 5) + 0.3 * v)

describe('approximate and sample entropy, bit for bit', () => {
  it('noise, at the default and several tolerances (zero, tiny, large, infinite)', () => {
    pin('noise', hashOf(entropies(NOISE, [undefined, 0, 1e-9, 0.3, 1, 1e9, Number.POSITIVE_INFINITY])))
    pin('smooth', hashOf(entropies(ZERO_MEAN, [undefined, 0.1, 0.5])))
  })

  it('values on a grid of 0.5, with pairs exactly at the tolerance', () => {
    pin('grid', hashOf(entropies(GRID, [undefined, 0, 0.5, 1, 1.5])))
    pin('grid-short', hashOf(entropies(GRID.slice(0, 7), [undefined, 0.5, 1])))
  })

  it('flat, periodic and short series', () => {
    pin(
      'flat',
      hashOf(entropies(Array.from(toFlat(fromStorage(new Float64Array(30), [30], 'float64'))), [undefined, 0, 0.1])),
    )
    pin(
      'period2',
      hashOf(
        entropies(
          Array.from({ length: 40 }, (_, t) => 1 + (t % 2)),
          [undefined, 0.01, 0.5],
        ),
      ),
    )
    pin(
      'period3',
      hashOf(
        entropies(
          Array.from({ length: 41 }, (_, t) => [0, 1, 3][t % 3] as number),
          [undefined, 0.5, 2],
        ),
      ),
    )
    pin('shortest', hashOf(entropies(NOISE.slice(0, 4), [undefined, 0.5])))
    pin('five', hashOf(entropies(NOISE.slice(0, 5), [undefined, 0.5, 100])))
  })

  it('a float32 tensor, a plain array and a refusal of a missing sample, a bad tolerance and a short series', () => {
    const single = fromStorage(Float32Array.from(NOISE), [NOISE.length], 'float32')
    pin('float32', hashOf(entropies(single, [undefined, 0.4])))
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

describe('approximate and sample entropy against every pair compared', () => {
  it('give the entropies of the definition for random series, orders and tolerances (grids included)', () => {
    for (const [seed, n, grid] of [
      [1, 12, false],
      [2, 40, false],
      [3, 90, true],
      [4, 150, false],
      [5, 60, true],
    ] as const) {
      const noise = Array.from(toFlat(normal(key(seed), [n])))
      const x = grid ? noise.map((v) => Math.round(v * 2) / 2) : noise
      for (const m of [1, 2, 3, 4]) {
        for (const r of [0.05, 0.5, 1, 3]) {
          const b = naiveCounts(x, m, n - m, r, true).reduce((s, c) => s + c - 1, 0) / 2
          const a = naiveCounts(x, m + 1, n - m, r, true).reduce((s, c) => s + c - 1, 0) / 2
          const sample = b === 0 ? Number.NaN : a === 0 ? Number.POSITIVE_INFINITY : -Math.log(a / b)
          expect(sampleEntropy(x, { order: m, tolerance: r }), `sample ${seed} ${m} ${r}`).toBe(sample)
          const phi = (dim: number): number => {
            const count = n - dim + 1
            const counts = naiveCounts(x, dim, count, r, false)
            return counts.reduce((s, c) => s + Math.log(c / count), 0) / count
          }
          expect(approximateEntropy(x, { order: m, tolerance: r }), `approximate ${seed} ${m} ${r}`).toBeCloseTo(
            phi(m) - phi(m + 1),
            12,
          )
        }
      }
    }
  })
})
