// The forward kernels of the matrix-vector product and of `diagonal` and `trace` (numerics review F32 and F34): the vector product
// takes a row-dot loop with the summation order of the general loop, so its result is the same to the last bit; the diagonal is
// read with a stride instead of two axis moves.
import { describe, expect, it } from 'vitest'
import { dgemv } from '../../numerics/linalg/index.ts'
import { cast, diagonal, matmul, tensor, toArray, toFlat, trace, type Value, zeros } from '../index.ts'

/** A deterministic sequence with entries of mixed size, so that the order of summation shows in the last bits. */
function sequence(seed: number, count: number): number[] {
  let state = seed
  const out: number[] = []
  for (let i = 0; i < count; i++) {
    state = (state * 1103515245 + 12345) % 2147483648
    out.push((state / 2147483648 - 0.5) * 10 ** ((i % 7) - 3))
  }
  return out
}

describe('matmul of a matrix and a vector', () => {
  it.each([
    [1, 1],
    [1, 5],
    [5, 1],
    [3, 4],
    [17, 33],
    [100, 100],
  ])('[%i, %i] @ a vector: the dgemv kernel, bit for bit', (m, k) => {
    const a = sequence(m * 31 + k, m * k)
    const v = sequence(k + 7, k)
    const rows = Array.from({ length: m }, (_, i) => a.slice(i * k, (i + 1) * k))
    const want = Array.from(dgemv(a, m, k, v))
    expect(Array.from(toFlat(matmul(tensor(rows), tensor(v)) as Value))).toEqual(want)
    // A column right-hand side takes the same route.
    expect(Array.from(toFlat(matmul(tensor(rows), tensor(v.map((x) => [x]))) as Value))).toEqual(want)
  })

  it('batches of matrices against one vector, and a vector against a batch', () => {
    const a = tensor([
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ])
    expect(toArray(matmul(a, tensor([1, -1])))).toEqual([
      [-1, -1],
      [-1, -1],
    ])
    expect(toArray(matmul(tensor([1, -1]), a))).toEqual([
      [-2, -2],
      [-2, -2],
    ])
  })

  it('keeps IEEE: 0 * Infinity and 0 * NaN are NaN, and an empty inner dimension is zeros', () => {
    expect(toArray(matmul(tensor([[0, 1]]), tensor([Number.POSITIVE_INFINITY, 1])))).toEqual([Number.NaN])
    expect(toArray(matmul(zeros([3, 0]), zeros([0])))).toEqual([0, 0, 0])
  })

  it('accumulates a float32 product in float64 and rounds once (it used to round the running sum at every step)', () => {
    // 1 + 4 * 2^-24 = 1.00000024 is representable in float32. A float32 running sum rounds back to 1 after every added 2^-24 (this test
    // used to pin that result); the exact sum (math.fsum) is 1.000000238418579 and numpy's blocked float32 dot gives 1.0000001192092896,
    // so the old answer matched neither reference (the review of 2026-11-14, finding F04).
    const tiny = 2 ** -24
    const a = cast(tensor([[1, tiny, tiny, tiny, tiny]]), 'float32')
    const v = cast(tensor([1, 1, 1, 1, 1]), 'float32')
    expect(toArray(matmul(a, v))).toEqual([1.000000238418579])
  })
})

describe('diagonal and trace', () => {
  const m = tensor([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
  ])
  it('read the diagonal of a rectangular matrix at any offset', () => {
    expect(toArray(diagonal(m))).toEqual([1, 6, 11])
    expect(toArray(diagonal(m, 1))).toEqual([2, 7, 12])
    expect(toArray(diagonal(m, -1))).toEqual([5, 10])
    expect(toArray(diagonal(m, 3))).toEqual([4])
    expect(toArray(diagonal(m, 4))).toEqual([])
    expect(toArray(trace(m))).toBe(18)
    expect(toArray(trace(m, 1))).toBe(21)
  })
  it('read the last two axes of a batch, and any pair of axes in either order', () => {
    const b = tensor([
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ])
    expect(toArray(diagonal(b, 0, -2, -1))).toEqual([
      [1, 4],
      [5, 8],
    ])
    expect(toArray(diagonal(b, 0, 1, 2))).toEqual([
      [1, 4],
      [5, 8],
    ])
    // Axes 0 and 1 of a [2, 2, 2] tensor, the diagonal last: [b[i, i, 0], ...] = [[1, 7], [2, 8]] (numpy.diagonal).
    expect(toArray(diagonal(b))).toEqual([
      [1, 7],
      [2, 8],
    ])
    expect(toArray(diagonal(b, 0, 2, 1))).toEqual([
      [1, 4],
      [5, 8],
    ])
    expect(toArray(diagonal(b, 1, -2, -1))).toEqual([[2], [6]])
  })
  it('stay linear: the empty matrix has an empty diagonal', () => {
    expect(toArray(diagonal(zeros([0, 0])))).toEqual([])
  })
})
