import { describe, expect, it } from 'vitest'
import * as T from './index.ts'

const t = (xs: number[], dtype: 'float64' | 'float32' = 'float64'): T.Tensor => T.tensor(xs, { dtype })
const flat = (v: T.Value): number[] => T.toFlat(v)

// References from the oracle environment (numpy 2.5.4, scipy 1.18.1; math.fsum for the exact sums):
//   .venv/bin/python scratchpad/ref3.py and scratchpad/ref4.py

describe('float32 matmul and dot accumulate in float64 and round once', () => {
  it('a dot of 1e6 values of float32(0.1) with ones is 100000 (a float32 running sum gave 100958)', () => {
    // math.fsum of 1e6 copies of float64(float32(0.1)) = 100000.00149, which float32 rounds to 100000.0 (numpy's BLAS
    // float32 accumulation returns 99985.0 here, the library's float64 accumulator is the accurate answer)
    const a = T.full([1, 1_000_000], 0.1, { dtype: 'float32' })
    const b = T.ones([1_000_000, 1], { dtype: 'float32' })
    expect(flat(T.matmul(a, b))).toEqual([100000])
    expect(flat(T.dot(T.reshape(a, [1_000_000]), T.reshape(b, [1_000_000])))).toEqual([100000])
  })

  it('a small product is the float32 rounding of the exact sum of float32 products', () => {
    // math.fsum over p of float64(A[i,p]) * float64(B[p,j]), then np.float32
    const A = T.tensor(
      [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
      ],
      { dtype: 'float32' },
    )
    const B = T.tensor(
      [
        [0.7, 0.8],
        [0.9, 1.0],
        [1.1, 1.2],
      ],
      { dtype: 'float32' },
    )
    const out = T.matmul(A, B)
    expect(out.dtype).toBe('float32')
    expect(T.toArray(out)).toEqual([
      [0.5800000429153442, 0.64000004529953],
      [1.3899999856948853, 1.540000081062317],
    ])
  })

  it('cancellation: [1e8, 1, -1e8, 1] . ones is 2 (the float32 running sum gives 1)', () => {
    expect(flat(T.matmul(t([1e8, 1, -1e8, 1], 'float32'), T.ones([4], { dtype: 'float32' })))).toEqual([2])
  })

  it('float64 results are unchanged by the float32 path', () => {
    const a = T.tensor([[0.1, 0.2, 0.3]])
    const b = T.tensor([[0.7], [0.9], [1.1]])
    expect(flat(T.matmul(a, b))).toEqual([0.1 * 0.7 + 0.2 * 0.9 + 0.3 * 1.1])
  })
})

describe('softmax divides by the sum, as scipy does', () => {
  it('large equal logits give exactly one half', () => {
    expect(flat(T.softmax(t([1000, 1000])))).toEqual([0.5, 0.5])
    expect(flat(T.softmax(t([1e5, 1e5])))).toEqual([0.5, 0.5])
    expect(flat(T.softmax(t([1e4, 1e4], 'float32')))).toEqual([0.5, 0.5])
  })

  it('logits of 1e8 (scipy.special.softmax)', () => {
    expect(flat(T.softmax(t([1e8, 1e8, 1e8 - 1])))).toEqual([
      0.4223187982515182, 0.4223187982515182, 0.15536240349696362,
    ])
  })

  it('along either axis of a matrix', () => {
    expect(
      T.toArray(
        T.softmax(
          T.tensor([
            [1, 2, 3],
            [1000, 1000, 999],
          ]),
          1,
        ),
      ),
    ).toEqual([
      [0.09003057317038046, 0.24472847105479764, 0.6652409557748218],
      [0.4223187982515182, 0.4223187982515182, 0.15536240349696362],
    ])
    const col = T.toArray(
      T.softmax(
        T.tensor([
          [1, 2],
          [3, 5],
          [7, 11],
        ]),
        0,
      ),
    ) as number[][]
    const ref = [
      [0.0024282580295913376, 0.00012308950525587303],
      [0.017942534803329194, 0.0024723188026737402],
      [0.9796292071670796, 0.9974045916920704],
    ]
    for (const [i, row] of col.entries()) {
      for (const [j, v] of row.entries()) expect(v).toBeCloseTo(ref[i]?.[j] as number, 15)
    }
  })

  it('a -Infinity logit gets probability 0 and an all -Infinity row is NaN, as in scipy', () => {
    expect(flat(T.softmax(t([0, -Infinity, 1])))).toEqual([0.2689414213699951, 0, 0.7310585786300049])
    expect(flat(T.softmax(t([-Infinity, -Infinity])))).toEqual([Number.NaN, Number.NaN])
  })
})
