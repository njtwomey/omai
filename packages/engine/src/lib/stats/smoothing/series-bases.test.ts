import { describe, expect, it } from 'vitest'
import { abs, max, mul, sub, toFlat } from '../../tensor/index.ts'
import { fourierBasis } from './series-bases.ts'

const largest = (a: unknown, b: unknown): number => toFlat(max(abs(sub(a as never, b as never))))[0] as number

describe('the Fourier basis', () => {
  const x = [0.05, 0.31, 0.62, 0.9]

  it('has the exact derivatives of its columns', () => {
    const basis = fourierBasis(x, { period: 1, harmonics: 3 })
    const h = 1e-5
    const up = basis.evaluate(x.map((v) => v + h))
    const down = basis.evaluate(x.map((v) => v - h))
    const slope = mul(sub(up, down), 1 / (2 * h))
    expect(largest(basis.derivative?.(x, 1), slope)).toBeLessThan(1e-5)
    const ahead = basis.derivative?.(
      x.map((v) => v + h),
      1,
    )
    const behind = basis.derivative?.(
      x.map((v) => v - h),
      1,
    )
    expect(largest(basis.derivative?.(x, 2), mul(sub(ahead as never, behind as never), 1 / (2 * h)))).toBeLessThan(1e-3)
  })

  it('takes the range of the data as its period and can leave out the constant', () => {
    const basis = fourierBasis([2, 3, 4], { harmonics: 1, intercept: false })
    expect(basis.X.shape).toEqual([3, 2])
    expect(basis.nullSpaceDimension).toBe(0)
    expect(largest(basis.evaluate([2]), basis.evaluate([4]))).toBeLessThan(1e-12)
    expect(() => fourierBasis([1, 2], { harmonics: 0 })).toThrow(/harmonics/)
    expect(() => fourierBasis([1, 1])).toThrow(/period/)
  })
})
