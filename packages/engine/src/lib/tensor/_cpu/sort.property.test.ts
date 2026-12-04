import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { cpu } from '../cpu.ts'
import { allocate, type DType } from '../dtype.ts'
import { type Shape, sizeOf } from '../shape.ts'
import type { Tensor } from '../tensor.ts'
import { argsort, argtopk } from './sort.ts'

// The merge-sort argsort and the heap selection of `argtopk` against the comparator sort they replace (copied below as it
// was: `Array.prototype.sort`, stable, on an index list with NaN last in either direction). Exact equality of the
// permutations, over random shapes and axes, with ties, NaN, infinities and both zeros in every lane, short lanes and lanes
// long enough for several merge levels.

const RUNS = 300
const VALUES = [0, -0, 1, -1, 2.5, -2.5, 3, Number.NaN, Infinity, -Infinity, 7, 1e-300, 1e300, 0.5]

function compareValues(a: number, b: number, descending: boolean): number {
  const an = Number.isNaN(a)
  const bn = Number.isNaN(b)
  if (an || bn) return an === bn ? 0 : an ? 1 : -1
  return descending ? b - a : a - b
}

function argsortReference(x: Tensor, axis: number, descending: boolean): Int32Array {
  const n = x.shape[axis] ?? 1
  const outer = sizeOf(x.shape.slice(0, axis))
  const inner = sizeOf(x.shape.slice(axis + 1))
  const out = new Int32Array(x.data.length)
  const order = new Array<number>(n)
  const values = new Array<number>(n)
  for (let o = 0; o < outer; o++) {
    for (let k = 0; k < inner; k++) {
      for (let i = 0; i < n; i++) {
        order[i] = i
        values[i] = x.data[(o * n + i) * inner + k] ?? 0
      }
      order.sort((i, j) => compareValues(values[i] ?? 0, values[j] ?? 0, descending))
      for (let i = 0; i < n; i++) out[(o * n + i) * inner + k] = order[i] ?? 0
    }
  }
  return out
}

/** The first `k` entries along the axis of a full argsort. */
function firstAlong(order: Int32Array, shape: Shape, axis: number, k: number): Int32Array {
  const n = shape[axis] ?? 1
  const kk = Math.min(k, n)
  const outer = sizeOf(shape.slice(0, axis))
  const inner = sizeOf(shape.slice(axis + 1))
  const out = new Int32Array(outer * kk * inner)
  for (let o = 0; o < outer; o++)
    for (let p = 0; p < kk; p++)
      for (let q = 0; q < inner; q++) out[(o * kk + p) * inner + q] = order[(o * n + p) * inner + q] ?? 0
  return out
}

function make(dtype: DType, shape: Shape, codes: readonly number[]): Tensor {
  const out = allocate(dtype, sizeOf(shape))
  for (let i = 0; i < out.length; i++) out[i] = VALUES[(codes[i % codes.length] ?? 0) % VALUES.length] ?? 0
  return cpu.wrap(dtype, shape, out)
}

function sameOrder(got: ArrayLike<number>, want: ArrayLike<number>, what: string): void {
  expect(got.length).toBe(want.length)
  for (let i = 0; i < want.length; i++)
    if (got[i] !== want[i]) expect.fail(`${what}: position ${i} is ${got[i]}, the comparator sort gives ${want[i]}`)
}

/** A shape (lanes up to 40, so runs of 16 and their merges both occur), an axis, and value codes (few distinct values: ties). */
const lanes = fc.array(fc.integer({ min: 0, max: 40 }), { minLength: 1, maxLength: 3 }).chain((shape) =>
  fc.record({
    shape: fc.constant(shape),
    axis: fc.nat(shape.length - 1),
    codes: fc.array(fc.nat(VALUES.length * 2), { minLength: 1, maxLength: 64 }),
    k: fc.nat(45),
  }),
)

describe('argsort against the comparator sort', () => {
  for (const dtype of ['float64', 'float32', 'int32'] as const) {
    for (const descending of [false, true]) {
      it(`${dtype}, ${descending ? 'descending' : 'ascending'}: the same permutation`, () => {
        fc.assert(
          fc.property(lanes, ({ shape, axis, codes }) => {
            const x = make(dtype, shape, codes)
            const want = argsortReference(x, axis, descending)
            sameOrder(argsort(x, axis, descending).data, want, `argsort ${JSON.stringify(shape)} axis ${axis}`)
          }),
          { numRuns: RUNS },
        )
      })
    }
  }

  it('a long lane of random values with ties and NaN (several merge levels)', () => {
    let seed = 7
    const next = (): number => {
      seed = (seed * 1103515245 + 12345) % 2147483648
      return seed / 2147483648
    }
    const data = new Float64Array(5000)
    for (let i = 0; i < data.length; i++) data[i] = next() < 0.05 ? Number.NaN : Math.round(next() * 300) / 4 - 30
    const x = cpu.wrap('float64', [data.length], data)
    for (const descending of [false, true])
      sameOrder(argsort(x, 0, descending).data, argsortReference(x, 0, descending), 'long lane')
  })
})

describe('argtopk against the first k of the comparator sort', () => {
  for (const dtype of ['float64', 'int32'] as const) {
    for (const largest of [true, false]) {
      it(`${dtype}, ${largest ? 'largest' : 'smallest'}: the same indices in the same order`, () => {
        fc.assert(
          fc.property(lanes, ({ shape, axis, codes, k }) => {
            const x = make(dtype, shape, codes)
            const got = argtopk(x, k, axis, largest)
            const want = firstAlong(argsortReference(x, axis, largest), x.shape, axis, k)
            expect(got.shape).toEqual(x.shape.map((n, a) => (a === axis ? Math.min(k, n) : n)))
            sameOrder(got.data, want, `argtopk k = ${k} of ${JSON.stringify(shape)} axis ${axis}`)
          }),
          { numRuns: RUNS },
        )
      })
    }
  }

  it('more NaN than numbers: the numbers in order, then the first NaN positions', () => {
    const x = cpu.wrap('float64', [7], Float64Array.of(Number.NaN, 2, Number.NaN, Number.NaN, 5, Number.NaN, 2))
    expect([...argtopk(x, 5, 0, true).data]).toEqual([4, 1, 6, 0, 2])
    expect([...argtopk(x, 5, 0, false).data]).toEqual([1, 6, 4, 0, 2])
    expect([...argtopk(x, 0, 0, true).data]).toEqual([])
  })
})
