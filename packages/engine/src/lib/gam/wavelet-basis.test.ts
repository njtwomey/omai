import { describe, expect, it } from 'vitest'
import { abs, arange, eye, matmul, max, mul, sub, swapaxes, toArray, toFlat } from '../tensor/index.ts'
import { waveletBasis } from './wavelet-basis.ts'

const largest = (a: unknown, b: unknown): number => toFlat(max(abs(sub(a as never, b as never))))[0] as number

describe('the wavelet basis', () => {
  it('is orthonormal over the cells of its grid', () => {
    // Haar is drawn on the 16 cells themselves, db2 on a grid 64 times finer.
    for (const [wavelet, finer] of [
      ['haar', 1],
      ['db2', 64],
    ] as const) {
      const cells = 16 * finer
      const centres = mul(sub(arange(0, cells, 1, { dtype: 'float64' }), -0.5), 1 / cells)
      const X = waveletBasis(centres, { wavelet, level: 4, range: [0, 1] }).X
      expect(largest(mul(matmul(swapaxes(X, 0, 1), X), 1 / finer), eye(16))).toBeLessThan(1e-9)
    }
  })

  it('sends points outside the interval to the end cells, and refuses an empty interval', () => {
    const basis = waveletBasis([0, 1], { level: 2 })
    expect(toArray(basis.evaluate([-3, 7]))).toEqual(toArray(basis.X))
    expect(toFlat(basis.knots)).toEqual([0, 0.25, 0.5, 0.75, 1])
    expect(() => waveletBasis([1, 1])).toThrow(/range/)
    expect(() => waveletBasis([0, 1], { level: 0 })).toThrow(/level/)
  })
})
