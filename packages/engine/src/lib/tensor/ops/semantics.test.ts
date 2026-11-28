import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../base/index.ts'
import * as T from '../index.ts'

const t = (xs: number[] | number[][]): T.Tensor<'float64'> => T.tensor(xs)
const flat = (v: T.Value): number[] => T.toFlat(v)

// References: numpy 2.5.4 (the oracle environment):
//   np.argmax(np.zeros((2, 3)), keepdims=True).shape == (1, 1); np.mod([-1., 0.], [1., -5.]) == [0., -0.];
//   np.sign(-0.0) == 0.0 (positive zero)

describe('argmax and argmin keep the reduced axis with keepDims when no axis is given (numpy keepdims)', () => {
  it('shape [1, 1] for a matrix, [1] for a vector, [] without keepDims', () => {
    expect(T.argmax(T.zeros([2, 3]), undefined, true).shape).toEqual([1, 1])
    expect(T.argmin(T.zeros([2, 3]), undefined, true).shape).toEqual([1, 1])
    expect(T.argmax(T.zeros([4]), undefined, true).shape).toEqual([1])
    expect(T.argmax(T.zeros([2, 3])).shape).toEqual([])
    expect(
      flat(
        T.argmax(
          t([
            [1, 9, 3],
            [4, 5, 6],
          ]),
          undefined,
          true,
        ),
      ),
    ).toEqual([1])
    expect(
      flat(
        T.argmin(
          t([
            [1, 9, 3],
            [4, 5, -6],
          ]),
          undefined,
          true,
        ),
      ),
    ).toEqual([5])
  })
})

describe('the sign of a zero result', () => {
  it('mod takes the sign of the divisor (numpy copysign(0, b))', () => {
    const out = flat(T.mod(t([-1, 0, 4, -0, 6]), t([1, -5, -2, 3, 3])))
    expect(out.map((v) => Object.is(v, -0))).toEqual([false, true, true, false, false])
    expect(out.map(Math.abs)).toEqual([0, 0, 0, 0, 0])
    // nonzero results are unchanged: Python semantics, the result takes the sign of the divisor
    expect(flat(T.mod(t([5, -5, 5, -5]), t([3, 3, -3, -3])))).toEqual([2, 1, -1, -2])
    expect(flat(T.mod(t([1]), t([0])))).toEqual([Number.NaN])
  })
  it('sign of a negative zero is a positive zero (numpy), NaN stays NaN', () => {
    const out = flat(T.sign(t([-0, 0, Number.NaN, -2, 3])))
    expect(Object.is(out[0], 0)).toBe(true)
    expect(Object.is(out[1], 0)).toBe(true)
    expect(out.slice(2)).toEqual([Number.NaN, -1, 1])
  })
})

describe('asTensor refuses typed arrays it has no dtype for with a message that says so', () => {
  it('Int16Array and BigInt64Array', () => {
    expect(() => T.asTensor(new Int16Array(3) as never)).toThrow(OmaiError)
    expect(() => T.asTensor(new Int16Array(3) as never)).toThrow(/asTensor: Int16Array has no dtype/)
    expect(() => T.asTensor(new BigInt64Array(2) as never)).toThrow(/asTensor: BigInt64Array has no dtype/)
  })
})

describe('int32 sums wrap modulo 2^32 (documented; numpy widens to int64, mean goes through float64)', () => {
  it('sum, cumsum and mean past 2^31', () => {
    const x = T.tensor([2 ** 30, 2 ** 30, 2 ** 30], { dtype: 'int32' })
    expect(flat(T.sum(x))).toEqual([-1073741824])
    expect(flat(T.cumsum(x))).toEqual([1073741824, -2147483648, -1073741824])
    expect(flat(T.mean(x))).toEqual([1073741824])
  })
})

describe('a float64 tensor with a plain number takes the direct loop, bit for bit the primitive (small-tensor fast path)', () => {
  // The direct loop of add, sub, mul and div with a number against the same operation with the number as a 0-d tensor
  // (the path through bind and the CPU kernel), element by element with Object.is: signed zeros, NaN, infinities.
  const values = [0, -0, 1, -2.5, 1e-310, 1e308, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN, 0.1, 3]
  const ops = { add: T.add, sub: T.sub, mul: T.mul, div: T.div } as const
  it('matches on both sides of the number', () => {
    const x = T.tensor(values)
    for (const [name, op] of Object.entries(ops)) {
      for (const c of values) {
        const pairs: [T.Value, T.Value][] = [
          [op(x, c), op(x, T.tensor(c))],
          [op(c, x), op(T.tensor(c), x)],
        ]
        for (const [fast, slow] of pairs) {
          const got = T.toFlat(fast)
          const want = T.toFlat(slow)
          expect(fast.shape).toEqual(slow.shape)
          for (const [i, v] of got.entries()) expect(Object.is(v, want[i]), `${name} ${c} at ${i}`).toBe(true)
        }
      }
    }
  })
  it('keeps the shape, the dtype and the other paths', () => {
    expect(T.mul(T.zeros([2, 3]), 2).shape).toEqual([2, 3])
    expect(T.add(T.tensor(1), 2).shape).toEqual([])
    expect(T.add(T.tensor([1, 2], { dtype: 'int32' }), 1).dtype).toBe('int32')
    expect(T.div(T.tensor([1, 2], { dtype: 'int32' }), 2).dtype).toBe('float64')
    expect(T.mul(T.tensor([1, 2], { dtype: 'float32' }), 0.1).dtype).toBe('float32')
  })
})
