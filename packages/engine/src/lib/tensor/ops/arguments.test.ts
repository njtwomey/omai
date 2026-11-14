import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../base/index.ts'
import * as T from '../index.ts'

const I = (xs: number[]): T.Tensor<'int32'> => T.tensor(xs, { dtype: 'int32' })
const t = (xs: number[] | number[][]): T.Tensor<'float64'> => T.tensor(xs)
const flat = (v: T.Value): number[] => T.toFlat(v)
const nan = Number.NaN

// Reference: numpy 2.5.4 (the oracle environment), `.venv/bin/python scratchpad/ref6.py`. Where numpy raises, the library
// raises an OmaiError with a message that names the operation and the offending argument.
function failure(f: () => unknown): OmaiError {
  try {
    f()
  } catch (e) {
    expect(e).toBeInstanceOf(OmaiError)
    return e as OmaiError
  }
  throw new Error('expected a throw')
}

describe('index arguments are validated (numpy raises TypeError or IndexError)', () => {
  const x = t([1, 2, 3])

  it('take rejects a fractional, NaN, infinite and beyond-int32 index', () => {
    expect(failure(() => T.take(x, [1.7])).message).toMatch(/take: index 1\.7 is not an integer/)
    expect(failure(() => T.take(x, [nan])).message).toMatch(/take: index NaN is not an integer/)
    expect(failure(() => T.take(x, [Infinity])).message).toMatch(/take: index Infinity is not an integer/)
    expect(failure(() => T.take(x, [4294967297])).message).toMatch(/take: index 4294967297 is not an integer/)
    expect(failure(() => T.take(x, t([0, 1.5]))).message).toMatch(/take: index 1\.5 is not an integer/)
    expect(failure(() => T.take(x, T.tensor([0.5], { dtype: 'float32' }))).message).toMatch(/not an integer/)
  })

  it('take still accepts integer-valued floats, negative indices from the end and bool as 0 and 1', () => {
    expect(flat(T.take(x, t([2, 0])))).toEqual([3, 1])
    expect(flat(T.take(x, [-3]))).toEqual([1])
    expect(flat(T.take(x, T.tensor([true, false, true], { dtype: 'bool' })))).toEqual([2, 1, 2])
  })

  it('an out of range index is reported as the caller wrote it, not as the wrapped one', () => {
    expect(failure(() => T.take(x, [-5])).message).toMatch(/take: index -5 out of range for length 3/)
    expect(failure(() => T.take(x, [3])).message).toMatch(/take: index 3 out of range for length 3/)
    expect(
      failure(() =>
        T.take(
          T.tensor([
            [1, 2],
            [3, 4],
          ]),
          [-4],
          1,
        ),
      ).message,
    ).toMatch(/index -4 out of range for length 2/)
  })

  it('bincount, segmentSum, scatterAdd, takeAlongAxis and oneHot take the same rule', () => {
    expect(failure(() => T.bincount(t([1.7, 2.2]))).message).toMatch(/bincount: index 1\.7 is not an integer/)
    expect(failure(() => T.segmentSum(t([1, 2]), [0, nan], 2)).message).toMatch(
      /segmentSum: index NaN is not an integer/,
    )
    expect(failure(() => T.scatterAdd([3], [0, 0.5], t([1, 2]), 0)).message).toMatch(
      /scatterAdd: index 0\.5 is not an integer/,
    )
    expect(failure(() => T.takeAlongAxis(t([[1, 2]]), [[0.5]], 1)).message).toMatch(
      /takeAlongAxis: index 0\.5 is not an integer/,
    )
    expect(failure(() => T.oneHot(t([1.7]), 3)).message).toMatch(/oneHot: index 1\.7 is not an integer/)
    expect(failure(() => T.gather(t([1, 2]), [[0.5]])).message).toMatch(/gather: index 0\.5 is not an integer/)
  })
})

describe('slice bounds and steps are integers (numpy: TypeError "slice indices must be integers")', () => {
  const x = t([1, 2, 3, 4, 5, 6])
  it('rejects a fractional or NaN start, stop and step', () => {
    expect(failure(() => T.slice(x, [0.5])).message).toMatch(/slice: start 0\.5 is not an integer/)
    expect(failure(() => T.slice(x, [0], [5.5])).message).toMatch(/slice: stop 5\.5 is not an integer/)
    expect(failure(() => T.slice(x, [1], [5], [1.5])).message).toMatch(/slice: step 1\.5 is not an integer/)
    expect(failure(() => T.slice(x, [nan])).message).toMatch(/slice: start NaN is not an integer/)
    expect(failure(() => T.slice(x, [0], [nan])).message).toMatch(/slice: stop NaN is not an integer/)
    expect(failure(() => T.slice(x, [0], [], [Infinity])).message).toMatch(/slice: step Infinity is not an integer/)
  })
  it('keeps the integer cases, undefined bounds and infinite bounds (clamped like numpy for huge integers)', () => {
    expect(flat(T.slice(x, [1], [5], [2]))).toEqual([2, 4])
    expect(flat(T.slice(x, [undefined], [undefined], [-2]))).toEqual([6, 4, 2])
    expect(flat(T.slice(x, [-Infinity], [Infinity]))).toEqual([1, 2, 3, 4, 5, 6])
    expect(flat(T.slice(x, [10], [20]))).toEqual([])
  })
})

describe('searchsorted places NaN last, as numpy and sort do', () => {
  it('a NaN needle', () => {
    // numpy: np.searchsorted([1, 2, 3], [nan]) -> [3]
    expect(flat(T.searchsorted(t([1, 2, 3]), t([nan])))).toEqual([3])
    // numpy: np.searchsorted([1, 2, nan], [5, nan], side='right') -> [2, 3]; side='left' -> [2, 2]
    expect(flat(T.searchsorted(t([1, 2, nan]), t([5, nan]), 'right'))).toEqual([2, 3])
    expect(flat(T.searchsorted(t([1, 2, nan]), t([5, nan]), 'left'))).toEqual([2, 2])
  })
  it('infinities (numpy: [3, 0])', () => {
    expect(flat(T.searchsorted(t([1, 2, Infinity]), t([Infinity, -Infinity]), 'right'))).toEqual([3, 0])
  })
  it('a matrix as the sorted array and an unknown side are errors (numpy: ValueError)', () => {
    expect(
      failure(() =>
        T.searchsorted(
          t([
            [1, 2],
            [3, 4],
          ]),
          t([2.5]),
        ),
      ).message,
    ).toMatch(/searchsorted: .*1-D/)
    expect(failure(() => T.searchsorted(t([1, 2]), t([1.5]), 'middle' as 'left')).message).toMatch(/side/)
  })
})

describe('topk rejects a negative or fractional k (numpy and torch raise)', () => {
  it('errors', () => {
    expect(failure(() => T.topk(t([1, 3, 2]), -1)).message).toMatch(/topk: k must be a non-negative integer/)
    expect(failure(() => T.topk(t([1, 3, 2]), 1.5)).message).toMatch(/topk: k must be a non-negative integer/)
    expect(failure(() => T.topk(t([1, 3, 2]), nan)).message).toMatch(/topk: k must be a non-negative integer/)
  })
  it('a k above the length returns everything (documented) and k 0 is empty', () => {
    expect(flat(T.topk(t([1, 3, 2]), 10).values)).toEqual([3, 2, 1])
    expect(flat(T.topk(t([1, 3, 2]), 0).values)).toEqual([])
    expect(flat(T.topk(t([1, 3, 2]), 2).indices)).toEqual([1, 2])
  })
})

describe('transpose checks the length of the permutation (numpy: ValueError "axes don\'t match array")', () => {
  it('a short permutation that starts with the identity', () => {
    expect(failure(() => T.transpose(T.zeros([2, 3]), [0])).message).toMatch(/transpose/)
    expect(failure(() => T.transpose(T.zeros([2, 3]), [0, 1, 2])).message).toMatch(/transpose/)
    expect(failure(() => T.transpose(T.zeros([2, 3]), [0, 0])).message).toMatch(/transpose/)
  })
  it('valid permutations are unchanged', () => {
    expect(T.transpose(T.zeros([2, 3]), [1, 0]).shape).toEqual([3, 2])
    expect(T.transpose(T.zeros([2, 3]), [-2, -1]).shape).toEqual([2, 3])
  })
})

describe('chunk, roll, repeat, split validate their integers', () => {
  const x = t([1, 2, 3, 4, 5])
  it('chunk needs an integer of at least 1 (it used to loop forever for -1 and Infinity)', () => {
    for (const n of [-1, 0, Infinity, 2.5, nan]) {
      expect(failure(() => T.chunk(x, n)).message).toMatch(/chunk: n must be a positive integer/)
    }
    expect(T.chunk(x, 2).map((c) => c.shape[0])).toEqual([3, 2])
    expect(T.chunk(x, 9).map((c) => c.shape[0])).toEqual([1, 1, 1, 1, 1])
  })
  it('split needs positive integer sections', () => {
    expect(failure(() => T.split(T.arange(4), -1)).message).toMatch(/split: sections must be a positive integer/)
    expect(failure(() => T.split(T.arange(4), 0)).message).toMatch(/split: sections must be a positive integer/)
    expect(failure(() => T.split(T.arange(4), 1.5)).message).toMatch(/split: sections must be a positive integer/)
  })
  it('roll of a zero-length axis is empty, as numpy (it used to throw), and a fractional shift is an error', () => {
    expect(T.roll(T.zeros([0]), 1, 0).shape).toEqual([0])
    expect(T.roll(T.zeros([2, 0]), -3, 1).shape).toEqual([2, 0])
    expect(T.roll(T.zeros([0]), 2).shape).toEqual([0])
    expect(failure(() => T.roll(x, 1.5, 0)).message).toMatch(/roll: shift 1\.5 is not an integer/)
    expect(flat(T.roll(x, -7, 0))).toEqual([3, 4, 5, 1, 2])
  })
  it('repeat needs one non-negative integer count per element', () => {
    expect(failure(() => T.repeat(t([1, 2, 3]), [1, 2])).message).toMatch(/repeat: 2 counts for an axis of length 3/)
    expect(failure(() => T.repeat(t([1, 2]), [1, 1, 1])).message).toMatch(/repeat: 3 counts for an axis of length 2/)
    expect(failure(() => T.repeat(t([1, 2]), -1)).message).toMatch(/repeat: counts must be non-negative integers/)
    expect(failure(() => T.repeat(t([1, 2]), 1.5)).message).toMatch(/repeat: counts must be non-negative integers/)
    expect(flat(T.repeat(t([1, 2]), [2, 0]))).toEqual([1, 1])
    expect(flat(T.repeat(t([1, 2]), 2))).toEqual([1, 1, 2, 2])
  })
})

describe('tensordot, inner and dot over a zero-length axis are zeros (numpy), not an error', () => {
  it('a zero-length contracted axis', () => {
    // numpy: np.tensordot(zeros((2, 0)), zeros((0, 3)), 1) -> zeros((2, 3)); np.inner and np.dot likewise
    expect(T.toArray(T.tensordot(T.zeros([2, 0]), T.zeros([0, 3]), 1))).toEqual([
      [0, 0, 0],
      [0, 0, 0],
    ])
    expect(T.toArray(T.inner(T.zeros([2, 0]), T.zeros([3, 0])))).toEqual([
      [0, 0, 0],
      [0, 0, 0],
    ])
    expect(T.toArray(T.dot(T.zeros([2, 0]), T.zeros([0, 3])))).toEqual([
      [0, 0, 0],
      [0, 0, 0],
    ])
  })
  it('an empty free axis (numpy shape (0, 2))', () => {
    expect(T.tensordot(T.zeros([0, 3]), T.ones([3, 2]), 1).shape).toEqual([0, 2])
  })
})

describe('segmentSum, scatterAdd and bincount check the length of their data (numpy ValueError)', () => {
  it('shorter data used to give NaN silently', () => {
    expect(failure(() => T.segmentSum(t([1, 2]), I([0, 1, 1]), 2)).message).toMatch(
      /segmentSum: 3 segment ids for 2 rows/,
    )
    expect(failure(() => T.scatterAdd([3], I([0, 1, 2]), t([1, 2]), 0)).message).toMatch(
      /scatterAdd: indices \[3\] do not match updates \[2\]/,
    )
    expect(failure(() => T.bincount(I([0, 1, 1]), 0, t([1, 2]))).message).toMatch(
      /segmentSum: 3 segment ids for 2 rows|bincount: .*weights/,
    )
  })
  it('longer data too, and matching data is unchanged', () => {
    expect(failure(() => T.segmentSum(t([1, 2, 3, 4]), I([0, 1, 1]), 2)).message).toMatch(
      /segmentSum: 3 segment ids for 4 rows/,
    )
    expect(flat(T.segmentSum(t([1, 2, 3]), I([0, 1, 1]), 2))).toEqual([1, 5])
    expect(flat(T.bincount(I([0, 1, 1]), 0, t([1, 2, 3])))).toEqual([1, 5])
    expect(flat(T.scatterAdd([3], I([0, 2, 0]), t([1, 2, 3]), 0))).toEqual([4, 0, 2])
  })
})

describe('sumToShape refuses shapes that are not a reduction of the input', () => {
  it('numpy cannot broadcast (3, 2) to (2, 3) either', () => {
    expect(
      failure(() =>
        T.sumToShape(
          t([
            [1, 2, 3],
            [4, 5, 6],
          ]),
          [3, 2],
        ),
      ).message,
    ).toMatch(/sumToShape/)
    expect(failure(() => T.sumToShape(t([1, 2, 3]), [2])).message).toMatch(/sumToShape/)
  })
  it('real reductions are unchanged', () => {
    expect(flat(T.sumToShape(T.ones([3, 2]), [2]))).toEqual([3, 3])
    expect(flat(T.sumToShape(T.ones([3, 2]), [3, 1]))).toEqual([2, 2, 2])
    expect(T.sumToShape(T.ones([3, 2]), []).shape).toEqual([])
  })
})

describe('other arguments numpy rejects', () => {
  it('diagonal with equal axes, repeated axes in squeeze and flip, a negative split', () => {
    expect(
      failure(() =>
        T.diagonal(
          t([
            [1, 2],
            [3, 4],
          ]),
          0,
          1,
          1,
        ),
      ).message,
    ).toMatch(/diagonal: axis1 and axis2 must differ/)
    expect(failure(() => T.squeeze(T.zeros([1, 1]), [0, 0])).message).toMatch(/squeeze: repeated axis/)
    expect(failure(() => T.flip(T.zeros([2, 2]), [0, 0])).message).toMatch(/flip: repeated axis/)
  })
})

describe('sizes are non-negative integers (numpy: ValueError / TypeError)', () => {
  it('creation functions and fromStorage', () => {
    expect(failure(() => T.zeros([-1])).code).toBe('shape')
    expect(failure(() => T.zeros([2.5])).message).toMatch(/invalid shape \[2\.5\]/)
    expect(failure(() => T.eye(-1)).code).toBe('shape')
    expect(failure(() => T.ones([2, nan])).message).toMatch(/invalid shape/)
    expect(failure(() => T.fromStorage(new Float64Array(5), [-1, -5], 'float64')).code).toBe('shape')
    expect(failure(() => T.oneHot(I([0]), -1)).code).toBe('value')
    expect(failure(() => T.arange(nan)).message).toMatch(/arange/)
    expect(failure(() => T.arange(0, Infinity)).message).toMatch(/arange/)
    expect(failure(() => T.zeros([1e16])).code).toBe('shape')
  })
  it('valid shapes, including zero-size, are unchanged', () => {
    expect(T.zeros([0, 3]).shape).toEqual([0, 3])
    expect(T.zeros([]).shape).toEqual([])
    expect(T.eye(0).shape).toEqual([0, 0])
  })
})
