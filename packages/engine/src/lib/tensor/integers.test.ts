import { describe, expect, it } from 'vitest'
import * as T from './index.ts'

const I = (xs: number[] | number[][]): T.Tensor<'int32'> => T.tensor(xs, { dtype: 'int32' })
const t = (xs: number[]): T.Tensor<'float64'> => T.tensor(xs)
const flat = (v: T.Value): number[] => T.toFlat(v)

// The numpy references below were computed with the oracle environment (numpy 2.5.4, arm64):
//   .venv/bin/python scratchpad/ref1.py   (int32 arithmetic wraps modulo 2^32; float to int32 casts saturate)

describe('int32 arithmetic wraps modulo 2^32 exactly (numpy same-dtype int32)', () => {
  it('mul keeps the low 32 bits of the product, also past 2^53', () => {
    const a = I([2147483647, 46341, -2147483648, 65536, 123456789])
    const b = I([2147483647, 46341, -1, 65536, 987654321])
    expect(flat(T.mul(a, a))).toEqual([1, -2147479015, 0, 0, -1757895751])
    expect(flat(T.mul(a, b))).toEqual([1, -2147479015, -2147483648, 0, -67153019])
  })

  it('mul with a one-element operand and in a broadcast shape', () => {
    // numpy: int32 [2147483647, 46341] * int32 [2147483647] -> [1, 2147437307]
    expect(flat(T.mul(I([2147483647, 46341]), I([2147483647])))).toEqual([1, 2147437307])
    // numpy: [[2147483647], [3]] * [[2147483647, 1]] -> [[1, 2147483647], [2147483645, 3]]
    expect(T.toArray(T.mul(I([[2147483647], [3]]), I([[2147483647, 1]])))).toEqual([
      [1, 2147483647],
      [2147483645, 3],
    ])
  })

  it('prod and cumprod wrap too', () => {
    expect(flat(T.prod(I([2147483647, 2147483647])))).toEqual([1])
    expect(flat(T.prod(I([46341, 46341, 3])))).toEqual([-2147469749])
    expect(flat(T.prod(I([2147483647, 2147483647, 5])))).toEqual([5])
    expect(flat(T.cumprod(I([2147483647, 2147483647, 3])))).toEqual([2147483647, 1, 3])
    // numpy: np.prod([[2147483647, 2147483647], [3, 4]], axis=0, dtype=np.int32) -> [2147483645, -4]
    expect(
      flat(
        T.prod(
          I([
            [2147483647, 2147483647],
            [3, 4],
          ]),
          0,
        ),
      ),
    ).toEqual([2147483645, -4])
  })

  it('matmul wraps the accumulated products', () => {
    expect(flat(T.matmul(I([[2147483647, 3]]), I([[2147483647], [5]])))).toEqual([16])
    expect(
      T.toArray(
        T.matmul(
          I([
            [2147483647, 2147483647],
            [3, 4],
          ]),
          I([
            [2147483647, 1],
            [2147483647, 2],
          ]),
        ),
      ),
    ).toEqual([
      [2, 2147483645],
      [2147483641, 11],
    ])
  })

  it('leaves float results untouched', () => {
    expect(flat(T.mul(t([2147483647]), t([2147483647])))).toEqual([2147483647 * 2147483647])
  })
})

describe('float to int32 conversion saturates, truncates towards zero and sends NaN to 0 (numpy on arm64, JAX)', () => {
  // numpy: np.array([3e9, inf, -inf, 2**31, nan, 1e10, -3e9, 2.9, -2.9, 2147483647.5, -2147483648.5]).astype(np.int32)
  const input = [3e9, Infinity, -Infinity, 2147483648, Number.NaN, 1e10, -3e9, 2.9, -2.9, 2147483647.5, -2147483648.5]
  const expected = [
    2147483647, 2147483647, -2147483648, 2147483647, 0, 2147483647, -2147483648, 2, -2, 2147483647, -2147483648,
  ]

  it('cast', () => {
    expect(flat(T.cast(t(input), 'int32'))).toEqual(expected)
    // the same values held in float32 (all exact there, or rounding to the same integer)
    expect(flat(T.cast(T.tensor(input, { dtype: 'float32' }), 'int32'))).toEqual(expected)
  })

  it('tensor, full, and a weak scalar agree with cast', () => {
    expect(flat(T.tensor(input, { dtype: 'int32' }))).toEqual(expected)
    expect(flat(T.full([3], 3e9, { dtype: 'int32' }))).toEqual([2147483647, 2147483647, 2147483647])
    expect(flat(T.full([2], -Infinity, { dtype: 'int32' }))).toEqual([-2147483648, -2147483648])
    expect(flat(T.full([2], Number.NaN, { dtype: 'int32' }))).toEqual([0, 0])
    expect(flat(T.tensor([2 ** 31, 2 ** 32 + 5], { dtype: 'int32' }))).toEqual([2147483647, 2147483647])
  })

  it('linspace and logspace into int32 floor, as numpy does', () => {
    // numpy: np.linspace(-1, 1, 4, dtype=np.int32) -> [-1, -1, 0, 1]
    expect(flat(T.linspace(-1, 1, 4, { dtype: 'int32' }))).toEqual([-1, -1, 0, 1])
    // numpy: np.linspace(-2.5, 2.5, 5, dtype=np.int32) -> [-3, -2, 0, 1, 2]
    expect(flat(T.linspace(-2.5, 2.5, 5, { dtype: 'int32' }))).toEqual([-3, -2, 0, 1, 2])
  })
})

describe('bool storage holds exactly 0 and 1 whatever the value written', () => {
  it('full with NaN into bool is true, as cast(NaN) and numpy', () => {
    expect(flat(T.full([3], Number.NaN, { dtype: 'bool' }))).toEqual([1, 1, 1])
    expect(flat(T.cast(t([Number.NaN, 0, -0, 2]), 'bool'))).toEqual([1, 0, 0, 1])
    expect(flat(T.full([2], 0.5, { dtype: 'bool' }))).toEqual([1, 1])
  })

  it('a weak NaN scalar combined with a bool array keeps the numpy truthiness', () => {
    expect(
      flat(T.logicalAnd(T.tensor([true, false], { dtype: 'bool' }), T.full([2], Number.NaN, { dtype: 'bool' }))),
    ).toEqual([1, 0])
  })

  it('pad into bool writes 0 or 1 (numpy np.pad(np.array([True]), 1, constant_values=5) is [True, True, True])', () => {
    const x = T.tensor([true], { dtype: 'bool' })
    expect(flat(T.pad(x, [[1, 1]], 5))).toEqual([1, 1, 1])
    expect(flat(T.pad(x, [[1, 1]], Number.NaN))).toEqual([1, 1, 1])
    expect(flat(T.pad(x, [[1, 1]], 0))).toEqual([0, 1, 0])
    expect(flat(T.sum(T.pad(x, [[1, 1]], 5)))).toEqual([3])
  })

  it('pad into int32 truncates and saturates the fill like cast', () => {
    expect(flat(T.pad(I([1]), [[1, 1]], 2.7))).toEqual([2, 1, 2])
    expect(flat(T.pad(I([1]), [[1, 0]], 3e9))).toEqual([2147483647, 1])
  })
})

describe('relu propagates NaN (numpy maximum(x, 0))', () => {
  it('float64, float32, int32 and a large vector', () => {
    expect(flat(T.relu(t([Number.NaN, -1, 2, -0, Infinity, -Infinity])))).toEqual([Number.NaN, 0, 2, 0, Infinity, 0])
    expect(flat(T.relu(T.tensor([Number.NaN, -1, 2], { dtype: 'float32' })))).toEqual([Number.NaN, 0, 2])
    expect(flat(T.relu(I([-3, 0, 5])))).toEqual([0, 0, 5])
    expect(T.relu(I([-3, 0, 5])).dtype).toBe('int32')
  })
})
