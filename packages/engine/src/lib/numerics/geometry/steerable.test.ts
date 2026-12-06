import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { add, arange, exp, mul, reshape, sub, sum, tensor, toFlat, type Value } from '../../tensor/index.ts'
import { circularHarmonicBasis, steerCoefficients } from './steerable.ts'

const flat = (v: unknown): number[] => toFlat(v as Value)

/** The combination of the basis filters with the given coefficients, a [size, size] tensor. */
function combine(basis: ReturnType<typeof circularHarmonicBasis>, coefficients: readonly number[]): Value {
  return basis.reduce(
    (total: Value, b, i) => add(total, mul(b.filter, coefficients[i] as number)),
    mul(basis[0]?.filter as Value, 0),
  )
}

/** The same filter written directly at points turned by theta: f_theta(p) = f(R(-theta) p), from the closed form of the default basis. */
function direct(size: number, sigma: number, coefficients: readonly number[], theta: number): Value {
  const axis = sub(arange(size), (size - 1) / 2)
  const x = reshape(axis, [1, size])
  const y = reshape(axis, [size, 1])
  const u = add(mul(x, Math.cos(theta)), mul(y, Math.sin(theta)))
  const v = add(mul(y, Math.cos(theta)), mul(x, -Math.sin(theta)))
  const envelope = exp(mul(add(mul(u, u), mul(v, v)), -1 / (2 * sigma * sigma)))
  // Re and Im of ((u + i v) / sigma)^m.
  let re: Value = add(mul(u, 0), 1)
  let im: Value = mul(u, 0)
  let total: Value = mul(mul(envelope, re), coefficients[0] as number)
  for (let m = 1; m <= (coefficients.length - 1) / 2; m++) {
    const nextRe = sub(mul(re, mul(u, 1 / sigma)), mul(im, mul(v, 1 / sigma)))
    const nextIm = add(mul(re, mul(v, 1 / sigma)), mul(im, mul(u, 1 / sigma)))
    re = nextRe
    im = nextIm
    total = add(
      total,
      mul(envelope, add(mul(re, coefficients[2 * m - 1] as number), mul(im, coefficients[2 * m] as number))),
    )
  }
  return total
}

describe('circularHarmonicBasis', () => {
  it('lists 2 maxOrder + 1 filters with their order and kind, on a size by size grid', () => {
    const basis = circularHarmonicBasis(7, 3)
    expect(basis.map((b) => `${b.order}${b.part}`)).toEqual(['0cos', '1cos', '1sin', '2cos', '2sin', '3cos', '3sin'])
    for (const b of basis) expect(b.filter.shape).toEqual([7, 7])
  })

  it('has the closed forms: a Gaussian, then x and y times the Gaussian over sigma for order one (y up, rows from the bottom)', () => {
    const size = 5
    const sigma = 1.3
    const basis = circularHarmonicBasis(size, 1, { sigma })
    const g = (x: number, y: number): number => Math.exp(-(x * x + y * y) / (2 * sigma * sigma))
    const [zero, cosine, sine] = basis.map((b) => flat(b.filter)) as [number[], number[], number[]]
    for (let row = 0; row < size; row++)
      for (let col = 0; col < size; col++) {
        const x = col - 2
        const y = row - 2
        expect(zero[row * size + col]).toBeCloseTo(g(x, y), 12)
        expect(cosine[row * size + col]).toBeCloseTo((x / sigma) * g(x, y), 12)
        expect(sine[row * size + col]).toBeCloseTo((y / sigma) * g(x, y), 12)
      }
  })

  it('takes a custom radial profile, and centres an even grid between pixels', () => {
    const basis = circularHarmonicBasis(4, 1, { radial: (_m, r) => add(mul(r, 0), 1) })
    expect(flat(basis[0]?.filter as Value).every((v) => v === 1)).toBe(true)
    // With a constant profile the order-one cosine is cos(phi); at the pixel centred at (-0.5, -0.5) it is -sqrt(1/2).
    expect(flat(basis[1]?.filter as Value)[5]).toBeCloseTo(-Math.SQRT1_2, 12)
  })

  it('refuses a bad size, order or width', () => {
    expect(() => circularHarmonicBasis(0, 1)).toThrow(/size/)
    expect(() => circularHarmonicBasis(5, -1)).toThrow(/maxOrder/)
    expect(() => circularHarmonicBasis(5, 1, { sigma: 0 })).toThrow(/sigma/)
  })
})

describe('steerCoefficients', () => {
  it('turns each order by m theta: a quarter turn takes (1, 0) to (0, 1) at order one and back to (-1, 0) at order two', () => {
    const turned = flat(steerCoefficients([5, 1, 0, 1, 0], Math.PI / 2))
    const want = [5, 0, 1, -1, 0]
    for (const [i, v] of want.entries()) expect(turned[i]).toBeCloseTo(v, 12)
  })

  it('gives the filter turned by theta: the steered combination equals the filter sampled at rotated points (property)', () => {
    const basis = circularHarmonicBasis(9, 3, { sigma: 1.7 })
    fc.assert(
      fc.property(fc.double({ min: -3.2, max: 3.2, noNaN: true }), fc.integer({ min: 0, max: 100 }), (theta, seed) => {
        const a = flat(normal(key(seed), [7]))
        const steered = flat(steerCoefficients(a, theta))
        const got = flat(combine(basis, steered))
        const want = flat(direct(9, 1.7, a, theta))
        for (const [i, v] of want.entries()) expect(got[i]).toBeCloseTo(v, 9)
      }),
    )
  })

  it('composes: steering by theta then phi is steering by theta + phi, and by zero changes nothing', () => {
    const a = normal(key(4), [7])
    const twice = flat(steerCoefficients(steerCoefficients(a, 0.4), 1.1))
    const once = flat(steerCoefficients(a, 1.5))
    for (const [i, v] of once.entries()) expect(twice[i]).toBeCloseTo(v, 12)
    const same = flat(steerCoefficients(a, 0))
    for (const [i, v] of flat(a).entries()) expect(same[i]).toBeCloseTo(v, 12)
  })

  it('keeps the norm of each order and broadcasts an angle per row', () => {
    const rows = normal(key(6), [3, 5])
    const out = steerCoefficients(rows, tensor([0.3, -1, 2]))
    expect(out.shape).toEqual([3, 5])
    const before = flat(sum(mul(rows, rows), -1))
    const after = flat(sum(mul(out, out), -1))
    for (const [i, v] of before.entries()) expect(after[i]).toBeCloseTo(v, 12)
    const row = flat(steerCoefficients(flat(rows).slice(5, 10), -1))
    for (let i = 0; i < 5; i++) expect(flat(out)[5 + i]).toBeCloseTo(row[i] as number, 12)
  })

  it('steers one coefficient vector to any number of angles: row i is the vector steered by angle i', () => {
    const a = normal(key(8), [5])
    const angles = [0.3, -1, 2, 0.7]
    const out = steerCoefficients(a, tensor(angles))
    expect(out.shape).toEqual([4, 5])
    for (const [i, angle] of angles.entries()) {
      const one = flat(steerCoefficients(a, angle))
      for (let j = 0; j < 5; j++) expect(flat(out)[i * 5 + j]).toBeCloseTo(one[j] as number, 12)
    }
    expect(
      steerCoefficients(
        a,
        tensor([
          [0.1, 0.2, 0.3],
          [0.4, 0.5, 0.6],
        ]),
      ).shape,
    ).toEqual([2, 3, 5])
    expect(steerCoefficients(a, tensor([0.5])).shape).toEqual([1, 5])
    expect(steerCoefficients(a, 0.5).shape).toEqual([5])
  })

  it('refuses an even last axis', () => {
    expect(() => steerCoefficients([1, 2], 0.1)).toThrow(/length/)
  })
})
