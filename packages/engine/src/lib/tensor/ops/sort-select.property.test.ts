import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import * as V from '../../autodiff/index.ts'
import { cpu } from '../cpu.ts'
import type { Tensor } from '../tensor.ts'
import { toFlat } from '../tensor.ts'
import type { Value } from '../traced.ts'
import { argsort, searchsorted, slice, takeAlongAxis, topk, unique } from './indexing.ts'
import { sum } from './reduce.ts'

// `topk` by its selection primitive against what it was (a full argsort, a slice of the first k, a gather), concrete, under
// `vmap` and under `grad`; `searchsorted` without its per-comparison closure and `unique` by sort-then-runs against the
// versions they replace, copied here as they were. Exact equality throughout, with ties, NaN, infinities and both zeros.

const VALUES = [0, -0, 1, -1, 2.5, -2.5, 3, Number.NaN, Infinity, -Infinity, 7, 0.5]

function vector(codes: readonly number[]): Tensor {
  return cpu.wrap(
    'float64',
    [codes.length],
    Float64Array.from(codes, (c) => VALUES[c % VALUES.length] ?? 0),
  )
}

function same(got: ArrayLike<number>, want: ArrayLike<number>, what: string): void {
  expect(got.length).toBe(want.length)
  for (let i = 0; i < want.length; i++)
    if (!Object.is(got[i], want[i])) expect.fail(`${what}: element ${i} is ${got[i]}, the old version gives ${want[i]}`)
}

/** `topk` as it was: the first k of a full argsort, then a gather. */
function topkBefore(x: Value, k: number, axis: number, largest: boolean): { values: Value; indices: Value } {
  const shape = (x as Tensor).shape ?? []
  const order = argsort(x, axis, largest)
  const indices = slice(
    order,
    shape.map(() => undefined),
    shape.map((n, i) => (i === axis ? k : n)),
  )
  return { values: takeAlongAxis(x, indices, axis), indices }
}

/** `searchsorted` as it was (a comparison closure per step). */
function searchsortedBefore(s: ArrayLike<number>, v: ArrayLike<number>, side: 'left' | 'right'): number[] {
  const before =
    side === 'left'
      ? (m: number, x: number): boolean => (Number.isNaN(m) ? false : Number.isNaN(x) ? true : m < x)
      : (m: number, x: number): boolean => (Number.isNaN(x) ? true : Number.isNaN(m) ? false : m <= x)
  return Array.from(v, (x) => {
    let lo = 0
    let hi = s.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (before(s[mid] ?? 0, x)) lo = mid + 1
      else hi = mid
    }
    return lo
  })
}

/** `unique` as it was (counts in a Map, keys sorted by a comparator). */
function uniqueBefore(data: ArrayLike<number>): { values: number[]; counts: number[] } {
  const counts = new Map<number, number>()
  for (let i = 0; i < data.length; i++) counts.set(data[i] ?? 0, (counts.get(data[i] ?? 0) ?? 0) + 1)
  const keys = [...counts.keys()].sort((a, b) =>
    Number.isNaN(a) ? (Number.isNaN(b) ? 0 : 1) : Number.isNaN(b) ? -1 : a - b,
  )
  return { values: keys, counts: keys.map((k) => counts.get(k) ?? 0) }
}

const codes = fc.array(fc.nat(30), { minLength: 0, maxLength: 40 })

describe('topk by selection', () => {
  it('values and indices equal the first k of the full sort, for every k and both directions', () => {
    fc.assert(
      fc.property(codes, fc.nat(45), fc.boolean(), (cs, k, largest) => {
        const x = vector(cs)
        const got = topk(x, k, 0, largest)
        const want = topkBefore(x, k, 0, largest)
        same(toFlat(got.indices), toFlat(want.indices), 'indices')
        same(toFlat(got.values), toFlat(want.values), 'values')
      }),
      { numRuns: 300 },
    )
  })

  it('along each axis of a matrix, under vmap, and under grad', () => {
    fc.assert(
      fc.property(fc.array(fc.nat(30), { minLength: 24, maxLength: 24 }), fc.nat(7), fc.boolean(), (cs, k, largest) => {
        const x = cpu.wrap(
          'float64',
          [4, 6],
          Float64Array.from(cs, (c) => VALUES[c % VALUES.length] ?? 0),
        )
        for (const axis of [0, 1]) {
          same(
            toFlat(topk(x, k, axis, largest).indices),
            toFlat(topkBefore(x, k, axis, largest).indices),
            `axis ${axis}`,
          )
          same(toFlat(topk(x, k, axis, largest).values), toFlat(topkBefore(x, k, axis, largest).values), `axis ${axis}`)
        }
        const mapped = V.vmap((r: Value) => topk(r, k, 0, largest).values)(x)
        const mappedBefore = V.vmap((r: Value) => topkBefore(r, k, 0, largest).values)(x)
        same(toFlat(mapped), toFlat(mappedBefore), 'vmap')
        const finite = cpu.wrap(
          'float64',
          [4, 6],
          Float64Array.from(cs, (c, i) => ((c * 7 + i) % 13) - 6),
        )
        const g = V.grad((y: Value) => sum(topk(y, k, 1, largest).values))(finite)
        const gBefore = V.grad((y: Value) => sum(topkBefore(y, k, 1, largest).values))(finite)
        same(toFlat(g), toFlat(gBefore), 'grad')
      }),
      { numRuns: 100 },
    )
  })
})

describe('searchsorted and unique against the versions they replace', () => {
  it('searchsorted: both sides, NaN needles and a NaN tail in the sorted array', () => {
    fc.assert(
      fc.property(codes, codes, (sortedCodes, needleCodes) => {
        const s = Float64Array.from(sortedCodes, (c) => VALUES[c % VALUES.length] ?? 0).sort()
        const v = vector(needleCodes)
        for (const side of ['left', 'right'] as const)
          same(toFlat(searchsorted(s, v, side)), searchsortedBefore(s, v.data, side), side)
      }),
      { numRuns: 300 },
    )
  })

  it('searchsorted on an unsorted array still lands where the old search landed', () => {
    fc.assert(
      fc.property(codes, codes, (arrayCodes, needleCodes) => {
        const s = vector(arrayCodes)
        const v = vector(needleCodes)
        for (const side of ['left', 'right'] as const)
          same(toFlat(searchsorted(s, v, side)), searchsortedBefore(s.data, v.data, side), side)
      }),
      { numRuns: 200 },
    )
  })

  it('unique: values and counts, -0 and +0 as one value stored as +0, every NaN as one value, in every dtype', () => {
    fc.assert(
      fc.property(codes, (cs) => {
        const x = vector(cs)
        for (const dtype of ['float64', 'float32', 'int32', 'bool'] as const) {
          const t = cpu.cast(x, dtype)
          const got = unique(t)
          const want = uniqueBefore(t.data)
          expect(got.values.dtype).toBe(dtype)
          same(got.values.data, want.values, `values in ${dtype}`)
          same(got.counts.data, want.counts, `counts in ${dtype}`)
        }
      }),
      { numRuns: 300 },
    )
  })
})
