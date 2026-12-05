import { describe, expect, it } from 'vitest'
import { pairwiseSum, varianceOf } from '../../base/index.ts'
import { cpu } from '../cpu.ts'
import { allocate } from '../dtype.ts'
import type { Tensor } from '../tensor.ts'
import { cast } from './arithmetic.ts'
import { cumsum, mean, norm, std, sum, variance } from './reduce.ts'

// Sums along a contiguous axis add in numpy's blocked pairwise order (tensor review TB-22): fewer than 8 terms in order, up to 128
// in eight running sums, longer rows halved at a multiple of 8. The reference for the order is `pairwiseSum` of `base` (a loop
// of its own, checked against numpy's `np.sum` in the golden tests), for the accuracy a closed form: n copies of 0.1.

const LENGTHS = [1, 2, 7, 8, 9, 15, 16, 17, 100, 127, 128, 129, 130, 255, 256, 257, 1000, 4097]

/** Terms of mixed sign and magnitude (from 1e-4 to 1e4), from a linear congruential generator. */
function terms(n: number, seed: number): Float64Array {
  const out = allocate('float64', n)
  let s = (seed * 2654435761) >>> 0
  const next = (): number => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
  for (let i = 0; i < n; i++) out[i] = (next() - 0.5) * 10 ** (8 * next() - 4)
  return out
}

const f64 = (shape: number[], data: Float64Array): Tensor => cpu.wrap('float64', shape, data)
const flat = (t: unknown): number[] => Array.from((t as Tensor).data)

function sameBits(got: readonly number[], want: readonly number[], what: string): void {
  expect(got.length, what).toBe(want.length)
  for (let i = 0; i < want.length; i++) {
    if (!Object.is(got[i], want[i])) expect.fail(`${what}: entry ${i} is ${got[i]}, expected ${want[i]}`)
  }
}

/** The terms added in storage order from zero: what a sum was before, and what `cumsum` still does. */
function inOrder(xs: ArrayLike<number>): number {
  let a = 0
  for (let i = 0; i < xs.length; i++) a += xs[i] as number
  return a
}

describe("sum, mean, variance, std and norm along a contiguous axis add in numpy's pairwise order", () => {
  for (const n of LENGTHS) {
    it(`rows of ${n}`, () => {
      const rows = 3
      const data = terms(rows * n, n)
      const x = f64([rows, n], data)
      const row = (r: number): Float64Array => data.subarray(r * n, (r + 1) * n)
      const sums = [0, 1, 2].map((r) => pairwiseSum(row(r)))
      sameBits(flat(sum(x, 1)), sums, 'sum over the last axis')
      sameBits(flat(sum(x, -1, true)), sums, 'sum over the last axis, kept')
      sameBits(
        flat(mean(x, 1)),
        sums.map((s) => s / n),
        'mean',
      )
      sameBits(
        flat(variance(x, 1)),
        [0, 1, 2].map((r) => varianceOf(row(r))),
        'variance',
      )
      if (n > 1)
        sameBits(
          flat(variance(x, 1, { ddof: 1 })),
          [0, 1, 2].map((r) => varianceOf(row(r), 1)),
          'ddof 1',
        )
      // Several adjacent axes make one longer row; all axes of a tensor are one row.
      const cube = f64([rows, 1, n], data)
      sameBits(flat(sum(cube, [1, 2])), sums, 'sum over adjacent axes')
      expect(flat(sum(x))).toEqual([pairwiseSum(data)])
      expect(flat(sum(f64([rows * n], data)))).toEqual([pairwiseSum(data)])
      // The norm is the square root of the sum of squares of the row.
      const squares = Float64Array.from(row(1), (v) => v * v)
      expect(flat(norm(f64([n], row(1).slice())))).toEqual([Math.sqrt(pairwiseSum(squares))])
      expect(flat(std(x, 1))).toEqual(flat(variance(x, 1)).map(Math.sqrt))
    })
  }

  it('the length-1 and empty rows are the term and 0', () => {
    expect(flat(sum(f64([2, 1], Float64Array.of(3, -0))))).toEqual([3])
    expect(flat(sum(f64([2, 0], allocate('float64', 0)), 1))).toEqual([0, 0])
  })

  it("a sum of negative zeros is +0 whatever the length, as numpy's", () => {
    for (const n of [1, 3, 8, 20, 129, 300]) {
      const x = f64([n], allocate('float64', n).fill(-0))
      expect(Object.is(flat(sum(x))[0], 0)).toBe(true)
      expect(Object.is(flat(sum(f64([1, n], allocate('float64', n).fill(-0)), 1))[0], 0)).toBe(true)
    }
  })

  it('NaN and the infinities propagate as in a plain sum', () => {
    const x = terms(300, 5)
    const withNaN = x.slice()
    withNaN[170] = Number.NaN
    expect(flat(sum(f64([300], withNaN)))[0]).toBeNaN()
    const withInf = x.slice()
    withInf[9] = Infinity
    expect(flat(sum(f64([300], withInf)))[0]).toBe(Infinity)
    withInf[290] = -Infinity
    expect(flat(sum(f64([300], withInf)))[0]).toBeNaN()
  })
})

describe('the other layouts keep their order', () => {
  it("a sum down a column (an axis with others after it) adds in order from zero, one running sum per column, as numpy's axis 0", () => {
    for (const n of [9, 129, 1000]) {
      const data = terms(n * 3, n)
      const sums = flat(sum(f64([n, 3], data), 0))
      for (let k = 0; k < 3; k++) {
        const column = Float64Array.from({ length: n }, (_, i) => data[i * 3 + k] as number)
        expect(sums[k]).toBe(inOrder(column))
      }
    }
  })

  it('axes with a gap add in order too (the fused normalisation kernels follow this order for channel statistics)', () => {
    const data = terms(40 * 2 * 3, 4)
    const got = flat(sum(f64([40, 2, 3], data), [0, 2]))
    for (let j = 0; j < 2; j++) {
      let a = 0
      for (let i = 0; i < 40; i++) for (let k = 0; k < 3; k++) a += data[(i * 2 + j) * 3 + k] as number
      expect(got[j]).toBe(a)
    }
  })

  it('cumsum stays a running sum from the first element', () => {
    const data = terms(300, 6)
    expect(flat(cumsum(f64([300], data), 0))[299]).toBe(inOrder(data))
  })

  it('a float32 row is summed in float64 in the same blocked order, and rounded once to float32', () => {
    for (const n of [7, 9, 130, 1000]) {
      const x = cast(f64([2, n], terms(2 * n, n)), 'float32') as Tensor
      const widened = Float64Array.from(x.data)
      const want = [0, 1].map((r) => Math.fround(pairwiseSum(widened.subarray(r * n, (r + 1) * n))))
      sameBits(flat(sum(x, 1)), want, `float32 rows of ${n}`)
    }
  })

  it('int32 sums are exact (wrapping modulo 2^32) and bool sums count', () => {
    const n = 1000
    const ints = cpu.wrap(
      'int32',
      [2, n],
      Int32Array.from({ length: 2 * n }, (_, i) => ((i * 7919) % 2001) - 1000),
    )
    const exact = [0, 1].map((r) => {
      let a = 0
      for (let i = 0; i < n; i++) a += (ints.data[r * n + i] as number) | 0
      return a
    })
    expect(flat(sum(ints, 1))).toEqual(exact)
    const bools = cpu.wrap(
      'bool',
      [n],
      Uint8Array.from({ length: n }, (_, i) => (i % 3 === 0 ? 1 : 0)),
    )
    expect(flat(sum(bools))).toEqual([334])
  })
})

describe('accuracy of the sum against a closed form', () => {
  // The exact sum of n copies of the double nearest 0.1 (3602879701896397 / 2^55), correctly rounded: BigInt to number rounds to
  // nearest, and the division by a power of two is exact.
  const exactTenths = (n: number): number => Number(BigInt(n) * 3602879701896397n) / 2 ** 55
  const ulp = (x: number): number => 2 ** (Math.floor(Math.log2(Math.abs(x))) - 52)

  it('a million tenths: within two units in the last place, where the running sum is off by 1e-11 relative', () => {
    const n = 1_000_000
    const x = f64([n], allocate('float64', n).fill(0.1))
    const exact = exactTenths(n)
    const got = flat(sum(x))[0] as number
    expect(Math.abs(got - exact)).toBeLessThanOrEqual(2 * ulp(exact))
    expect(Math.abs(inOrder(x.data) - exact) / exact).toBeGreaterThan(1e-12)
    expect(Math.abs((flat(mean(x))[0] as number) - 0.1)).toBeLessThanOrEqual(2 * ulp(0.1))
  })

  it('rows of tenths of every length are within two units in the last place', () => {
    for (const n of [9, 100, 129, 1000, 4097, 100_000]) {
      const x = f64([2, n], allocate('float64', 2 * n).fill(0.1))
      for (const s of flat(sum(x, 1))) expect(Math.abs(s - exactTenths(n))).toBeLessThanOrEqual(2 * ulp(exactTenths(n)))
    }
  })
})
