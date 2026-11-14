import { describe, expect, it } from 'vitest'
import {
  argmaxOf,
  argminOf,
  clamp,
  decodeNumber,
  estimate,
  factorialOf,
  fromJson,
  linspaceNumbers,
  maxOf,
  minOf,
  OmaiError,
  range,
  toJson,
} from './index.ts'

const nan = Number.NaN

// References: numpy 2.5.4 and scipy 1.18.1 from the oracle environment (`.venv/bin/python scratchpad/ref7.py`).

describe('range counts its elements as numpy arange does', () => {
  it('a fractional step: ceil((stop - start) / step) elements, computed as start + i * step', () => {
    // numpy: len(np.arange(0, 1, 0.1)) == 10 (the loop that added the step had 11 elements, the last 0.9999999999999999)
    expect(range(0, 1, 0.1)).toHaveLength(10)
    expect(range(0, 1, 0.1)[9]).toBeCloseTo(0.9, 15)
    expect(range(1, 0, -0.1)).toHaveLength(10)
    expect(range(0, 0.3, 0.1)).toHaveLength(3)
    // numpy: np.arange(-1, 2, 0.5) -> [-1, -0.5, 0, 0.5, 1, 1.5]
    expect(range(-1, 2, 0.5)).toEqual([-1, -0.5, 0, 0.5, 1, 1.5])
  })
  it('integer ranges are unchanged', () => {
    expect(range(5)).toEqual([0, 1, 2, 3, 4])
    expect(range(2, 11, 3)).toEqual([2, 5, 8])
    expect(range(3, 0)).toEqual([])
    expect(range(3, 0, -1)).toEqual([3, 2, 1])
    expect(range(0, 0)).toEqual([])
  })
  it('a non-finite argument is an error (numpy: ValueError); it used to return [] or never end', () => {
    expect(() => range(nan)).toThrow(OmaiError)
    expect(() => range(0, Infinity)).toThrow(/range: start and stop must be finite/)
    expect(() => range(0, 1, Infinity)).toThrow(OmaiError)
    expect(() => range(-Infinity, 0)).toThrow(OmaiError)
  })
})

describe('argmaxOf and argminOf agree with maxOf, minOf and numpy: the first NaN wins', () => {
  it('a NaN that is not first', () => {
    // numpy: np.argmax([1, nan, 3]) == 1, np.argmin([3, nan, 1]) == 1, np.argmax([1, 3, nan, nan]) == 2
    expect(argmaxOf([1, nan, 3])).toBe(1)
    expect(argminOf([3, nan, 1])).toBe(1)
    expect(argmaxOf([1, 3, nan, nan])).toBe(2)
    expect(argmaxOf([nan, 1, 3])).toBe(0)
    expect(argminOf([nan, 1, 3])).toBe(0)
  })
  it('the element at the index is the maximum or minimum the library reports', () => {
    for (const xs of [
      [1, nan, 3],
      [nan, 2],
      [2, 7, nan],
      [4, 4, 1],
    ]) {
      const m = maxOf(xs)
      const at = xs[argmaxOf(xs)] as number
      expect(Object.is(m, at) || m === at).toBe(true)
      const n = minOf(xs)
      const atMin = xs[argminOf(xs)] as number
      expect(Object.is(n, atMin) || n === atMin).toBe(true)
    }
  })
  it('without NaN the first extreme is returned, ties and infinities included; empty is -1', () => {
    expect(argmaxOf([3, 9, 9, 2])).toBe(1)
    expect(argminOf([2, 1, 1])).toBe(1)
    expect(argmaxOf([-Infinity, -Infinity])).toBe(0)
    expect(argminOf([Infinity, Infinity])).toBe(0)
    expect(argmaxOf([])).toBe(-1)
    expect(argminOf([])).toBe(-1)
  })
})

describe('estimate uses an accurate normal quantile', () => {
  it('intervals match scipy.special.ndtri to 1e-14 relative', () => {
    // ndtri(0.975) = 1.959963984540054, ndtri(0.995) = 2.5758293035489004, ndtri(0.9995) = 3.290526731491926
    const half = (level: number): number => (estimate(0, 1, level).interval as readonly [number, number])[1]
    expect(half(0.95)).toBeCloseTo(1.959963984540054, 14)
    expect(Math.abs(half(0.95) / 1.959963984540054 - 1)).toBeLessThan(1e-14)
    expect(Math.abs(half(0.99) / 2.5758293035489004 - 1)).toBeLessThan(1e-14)
    expect(Math.abs(half(0.999) / 3.290526731491926 - 1)).toBeLessThan(1e-14)
    // ndtri(0.5 + 0.8 / 2) = ndtri(0.9) = 1.2815515655446004
    expect(Math.abs(half(0.8) / 1.2815515655446004 - 1)).toBeLessThan(1e-14)
  })
  it('is symmetric about the value', () => {
    const e = estimate(2, 0.5, 0.9)
    const [lo, hi] = e.interval as readonly [number, number]
    expect(hi - 2).toBeCloseTo(2 - lo, 14)
  })
  it('a negative standard error is an error, not a reversed interval', () => {
    expect(() => estimate(1, -1)).toThrow(/estimate: standardError must be non-negative/)
    expect(estimate(1, 0).interval).toEqual([1, 1])
  })
})

describe('numeric helper contracts', () => {
  it('clamp with lo > hi follows numpy clip: min(max(x, lo), hi)', () => {
    // numpy: np.clip(5, 10, 1) == 1 and np.clip(0, 10, 1) == 1
    expect(clamp(5, 10, 1)).toBe(1)
    expect(clamp(0, 10, 1)).toBe(1)
    expect(clamp(0.5, 0, 1)).toBe(0.5)
    expect(clamp(-3, 0, 1)).toBe(0)
    expect(clamp(nan, 0, 1)).toBeNaN()
  })
  it('factorialOf is the correctly rounded value (math.factorial converted to a double)', () => {
    expect(factorialOf(22)).toBe(1.1240007277776077e21)
    expect(factorialOf(23)).toBe(2.585201673888498e22)
    expect(factorialOf(50)).toBe(3.0414093201713376e64)
    expect(factorialOf(100)).toBe(9.332621544394415e157)
    expect(factorialOf(147)).toBe(1.727245890454639e256)
    expect(factorialOf(170)).toBe(7.257415615307999e306)
    expect(factorialOf(171)).toBe(Infinity)
  })
  it('linspaceNumbers needs an integer count; zero gives an empty list, as numpy', () => {
    expect(() => linspaceNumbers(0, 1, 2.5)).toThrow(/linspaceNumbers: n must be a non-negative integer/)
    expect(() => linspaceNumbers(0, 1, nan)).toThrow(OmaiError)
    expect(linspaceNumbers(0, 1, 0)).toEqual([])
    expect(linspaceNumbers(0, 1, 5)).toEqual([0, 0.25, 0.5, 0.75, 1])
  })
})

describe('json and errors', () => {
  it('a malformed $bigint is a schema error, not a SyntaxError', () => {
    expect(() => fromJson({ $bigint: 'abc' })).toThrow(OmaiError)
    expect(() => fromJson({ $bigint: 'abc' })).toThrow(/\$bigint/)
    expect(fromJson({ $bigint: '12345678901234567890' })).toBe(12345678901234567890n)
  })
  it('decodeNumber accepts the encoded tokens and the JavaScript spellings, and refuses the rest', () => {
    expect(decodeNumber('inf')).toBe(Infinity)
    expect(decodeNumber('-inf')).toBe(-Infinity)
    expect(decodeNumber('nan')).toBeNaN()
    expect(decodeNumber('Infinity')).toBe(Infinity)
    expect(decodeNumber('-Infinity')).toBe(-Infinity)
    expect(decodeNumber('NaN')).toBeNaN()
    expect(decodeNumber(2.5)).toBe(2.5)
    expect(() => decodeNumber('INF')).toThrow(OmaiError)
    expect(() => decodeNumber('abc')).toThrow(/decodeNumber/)
  })
  it('toJson of a cyclic structure is an OmaiError (it used to overflow the stack); shared, non-cyclic references are fine', () => {
    const a: Record<string, unknown> = { k: 1 }
    a['self'] = a
    expect(() => toJson(a as never)).toThrow(/cyclic/)
    const list: unknown[] = []
    list.push(list)
    expect(() => toJson(list as never)).toThrow(OmaiError)
    const shared = { v: [1, 2] }
    expect(toJson({ x: shared, y: shared })).toEqual({ x: { v: [1, 2] }, y: { v: [1, 2] } })
  })
  it('OmaiError carries a cause', () => {
    const original = new Error('inner')
    const e = new OmaiError('value', 'outer', { k: 1 }, { cause: original })
    expect(e.cause).toBe(original)
    expect(e.details).toEqual({ k: 1 })
    expect(new OmaiError('value', 'no cause').cause).toBeUndefined()
  })
})
