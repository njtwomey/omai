// norm and std of entries whose squares leave the floating-point range (numerics review F12, autodiff review F07): the
// value and the gradient are those of the exact formula, x / |x| for the 2-norm.

import { describe, expect, it } from 'vitest'
import { grad } from '../../autodiff/index.ts'
import { norm, std, tensor, toFlat, type Value, variance } from '../index.ts'

const rel = (got: number, ref: number): number => Math.abs(got - ref) / Math.abs(ref)

describe('norm of entries beyond the square range', () => {
  // Reference values: sqrt(2) 1e200, 2^(1/3) 1e200 (mpmath, 50 digits) and the gradients x / |x| and x^2 / |x|_3^2.
  it('the 2-norm and its gradient at 1e200 and 1e-200', () => {
    for (const scale of [1e200, 1e-200, 1e300, 1e-300, 3e-320]) {
      const x = tensor([scale, scale])
      expect(rel(toFlat(norm(x))[0] as number, Math.SQRT2 * scale)).toBeLessThan(1e-15)
      const g = toFlat(grad((v: Value) => norm(v))(x) as Value)
      for (const gi of g) expect(rel(gi, Math.SQRT1_2)).toBeLessThan(1e-15)
    }
  })
  it('the p-norm for p = 3 and p = 1.5', () => {
    for (const scale of [1e200, 1e-200]) {
      const x = tensor([scale, scale])
      expect(rel(toFlat(norm(x, 3))[0] as number, 2 ** (1 / 3) * scale)).toBeLessThan(1e-15)
      expect(rel(toFlat(norm(x, 1.5))[0] as number, 2 ** (1 / 1.5) * scale)).toBeLessThan(1e-15)
      for (const gi of toFlat(grad((v: Value) => norm(v, 3))(x) as Value)) {
        expect(rel(gi, 2 ** (-2 / 3))).toBeLessThan(1e-14)
      }
    }
  })
  it('float32 entries at 1e20 and 1e-30', () => {
    for (const scale of [1e20, 1e-30]) {
      const x = tensor([scale, scale], { dtype: 'float32' })
      expect(rel(toFlat(norm(x))[0] as number, Math.SQRT2 * Math.fround(scale))).toBeLessThan(1e-6)
      for (const gi of toFlat(grad((v: Value) => norm(v))(x) as Value)) expect(rel(gi, Math.SQRT1_2)).toBeLessThan(1e-6)
    }
  })
  it('each row is scaled by its own power of two (one row large, one small, one ordinary, one zero)', () => {
    const x = tensor([
      [3e200, 4e200],
      [3e-200, 4e-200],
      [3, 4],
      [0, 0],
    ])
    const n = toFlat(norm(x, 2, 1))
    const want = [5e200, 5e-200, 5, 0]
    for (const [i, w] of want.entries()) expect(i === 3 ? n[i] : rel(n[i] as number, w)).toBeLessThan(1e-15)
  })
  it('ordinary values keep their bits and the gradient at the zero vector is still 0', () => {
    expect(toFlat(norm(tensor([3, 4])))).toEqual([5])
    expect(toFlat(grad((v: Value) => norm(v))(tensor([0, 0])) as Value)).toEqual([0, 0])
  })
})

describe('std and variance of entries beyond the square range', () => {
  it('std([1e200, -1e200]) is 1e200 and variance overflows where the variance does', () => {
    expect(rel(toFlat(std(tensor([1e200, -1e200])))[0] as number, 1e200)).toBeLessThan(1e-15)
    expect(rel(toFlat(std(tensor([1e-200, -1e-200])))[0] as number, 1e-200)).toBeLessThan(1e-15)
    expect(toFlat(variance(tensor([1e200, -1e200])))[0]).toBe(Infinity)
    expect(rel(toFlat(variance(tensor([1e100, -1e100])))[0] as number, 1e200)).toBeLessThan(1e-15)
  })
  it('the gradient of std is (x - mean) / (n std) at any scale', () => {
    for (const scale of [1e200, 1e-200]) {
      const g = toFlat(grad((v: Value) => std(v))(tensor([scale, -scale])) as Value)
      // std = |x| for two symmetric values: d/dx1 = 1/2 sign, so [0.5, -0.5].
      expect(rel(g[0] as number, 0.5)).toBeLessThan(1e-15)
      expect(rel(g[1] as number, -0.5)).toBeLessThan(1e-15)
    }
  })
})
