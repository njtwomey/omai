// The median filter against its definition: the window of odd size around each sample, padded with zeros, sorted (a missing sample last), and its
// middle element taken, in one and several dimensions. A one-dimensional double-precision signal that nothing traces goes through a sorted
// window that slides along it; single precision, integers, matrices and a missing sample go window by window; both must give the sorted
// window's middle. The gradient of a function of the filtered signal is checked against the selected sample of each window.
import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { key, normal } from '../../random/index.ts'
import { fromStorage, mul, sum, toFlat, type Value } from '../../tensor/index.ts'
import { medfilt } from './index.ts'

const NOISE = Array.from(toFlat(normal(key(31), [300])))
const GRID = NOISE.map((v) => Math.round(v * 2) / 2)
const ZEROS = NOISE.map((v, i) => (i % 3 === 0 ? 0 : i % 3 === 1 ? -0 : Math.round(v)))
const SPIKY = NOISE.map((v, i) => (i % 17 === 0 ? 50 * v : v))
const WITH_INFINITY = NOISE.map((v, i) =>
  i % 23 === 0 ? Number.POSITIVE_INFINITY : i % 29 === 0 ? Number.NEGATIVE_INFINITY : v,
)
const WITH_NAN = NOISE.map((v, i) => (i % 41 === 0 ? Number.NaN : v))

const SIGNALS = {
  noise: NOISE,
  grid: GRID,
  zeros: ZEROS,
  spiky: SPIKY,
  infinity: WITH_INFINITY,
  nan: WITH_NAN,
  one: [4],
  two: [3, -1],
  five: NOISE.slice(0, 5),
  constant: NOISE.map(() => 2),
}

/** Ascending, a NaN after everything. */
const order = (a: number, b: number): number =>
  Number.isNaN(a) ? (Number.isNaN(b) ? 0 : 1) : Number.isNaN(b) ? -1 : a < b ? -1 : a > b ? 1 : 0

/** The median filter of a one-dimensional signal by definition: zeros beyond the ends, the middle of the sorted window. */
function reference1d(x: readonly number[], k: number): number[] {
  const half = (k - 1) / 2
  return x.map((_, i) => {
    const window = Array.from({ length: k }, (_, j) => x[i + j - half] ?? 0)
    return window.sort(order)[half] as number
  })
}

/** The same for a matrix with a window of k rows by l columns. */
function reference2d(x: readonly number[], rows: number, cols: number, k: number, l: number): number[] {
  const out: number[] = []
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++) {
      const window: number[] = []
      for (let a = 0; a < k; a++)
        for (let b = 0; b < l; b++) {
          const y = i + a - (k - 1) / 2
          const z = j + b - (l - 1) / 2
          window.push(y < 0 || y >= rows || z < 0 || z >= cols ? 0 : (x[y * cols + z] as number))
        }
      out.push(window.sort(order)[(k * l - 1) / 2] as number)
    }
  return out
}

/** The same numbers, the two zeros alike (a median of a zero of either sign is a zero). */
const plain = (xs: readonly number[]): number[] => xs.map((v) => v + 0)

describe('medfilt is the middle of the sorted, zero-padded window', () => {
  for (const [name, x] of Object.entries(SIGNALS))
    it(`${name}: several kernel sizes`, () => {
      for (const k of [1, 3, 5, 7, 31, 101, 301, 401])
        expect(plain(toFlat(medfilt(x, k))), `${name} k=${k}`).toEqual(plain(reference1d(x, k)))
    })

  it('a single-precision signal, integers and a list kernel', () => {
    const f32 = fromStorage(Float32Array.from(NOISE), [300], 'float32')
    expect(plain(toFlat(medfilt(f32, 5)))).toEqual(plain(reference1d(Array.from(toFlat(f32)), 5)))
    const ints = NOISE.map((v) => Math.round(3 * v))
    expect(plain(toFlat(medfilt(ints, 7)))).toEqual(plain(reference1d(ints, 7)))
    expect(plain(toFlat(medfilt(NOISE, [9])))).toEqual(plain(reference1d(NOISE, 9)))
  })

  it('two-dimensional arrays, with one kernel size or one per axis', () => {
    const m = NOISE.slice(0, 120)
    const matrix = fromStorage(Float64Array.from(m), [10, 12], 'float64')
    expect(plain(toFlat(medfilt(matrix, 3)))).toEqual(plain(reference2d(m, 10, 12, 3, 3)))
    expect(plain(toFlat(medfilt(matrix, [3, 5])))).toEqual(plain(reference2d(m, 10, 12, 3, 5)))
    expect(medfilt(matrix, [1, 7]).shape).toEqual([10, 12])
    expect(plain(toFlat(medfilt(matrix, [1, 7])))).toEqual(plain(reference2d(m, 10, 12, 1, 7)))
  })

  it('the documented example, a ramp, and a constant', () => {
    expect(toFlat(medfilt([1, 9, 2, 3, 8], 3))).toEqual([1, 2, 3, 3, 3])
    // A spike of one sample is removed by a window of three (away from the zero padding).
    expect(toFlat(medfilt([5, 5, 100, 5, 5], 3))).toEqual([5, 5, 5, 5, 5])
    // A monotone ramp is unchanged inside, and the edges are pulled towards the zero padding.
    expect(toFlat(medfilt([1, 2, 3, 4, 5], 3))).toEqual([1, 2, 3, 4, 4])
  })

  it('rejects an even kernel and a kernel of the wrong rank', () => {
    expect(() => medfilt(NOISE, 4)).toThrow(/odd/)
    expect(() => medfilt(NOISE, [3, 3])).toThrow(/one kernel size/)
  })
})

describe('the gradient of a function of the filtered signal', () => {
  it('flows to the sample each window selected, and nowhere else', () => {
    const data = NOISE.slice(0, 40)
    const k = 5
    const x = fromStorage(Float64Array.from(data), [40], 'float64')
    const loss = (v: Value): Value => {
      const m = medfilt(v, k)
      return sum(mul(m, m))
    }
    const got = toFlat(grad(loss)(x) as Value)
    // d/dx sum(m^2) = sum_i 2 m_i [the sample window i selected is x_j]; padding zeros take their share and drop it.
    const half = (k - 1) / 2
    const want = new Array<number>(data.length).fill(0)
    const m = reference1d(data, k)
    for (let i = 0; i < data.length; i++) {
      const window = Array.from({ length: k }, (_, j) => ({ at: i + j - half, v: data[i + j - half] ?? 0 })).sort(
        (a, b) => order(a.v, b.v),
      )
      const chosen = window[half] as { at: number; v: number }
      if (chosen.at >= 0 && chosen.at < data.length)
        want[chosen.at] = (want[chosen.at] as number) + 2 * (m[i] as number)
    }
    expect(got.length).toBe(data.length)
    for (const [i, v] of want.entries()) expect(got[i] as number).toBeCloseTo(v, 12)
  })
})
