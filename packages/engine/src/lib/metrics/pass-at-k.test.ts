import { describe, expect, it } from 'vitest'
import { binomial } from '../dists/index.ts'
import { arange, item, toFlat } from '../tensor/index.ts'
import { passAtK, passAtKExact } from './pass-at-k.ts'

/** The product form 1 - prod_{i = n - c + 1}^{n} (1 - k / i), the definition of Chen et al. */
function product(n: number, c: number, k: number): number {
  if (n - c < k) return 1
  let fail = 1
  for (let i = n - c + 1; i <= n; i++) fail *= 1 - k / i
  return 1 - fail
}

describe('passAtK', () => {
  it('equals the product form of the definition for every c and k up to n = 60', () => {
    for (const n of [1, 5, 12, 60]) {
      for (let c = 0; c <= n; c++) {
        const ks = toFlat(arange(1, n + 1))
        const got = toFlat(passAtK(n, c, ks))
        ks.forEach((k, i) => {
          expect(got[i]).toBeCloseTo(product(n, c, k), 11)
        })
      }
    }
  })

  it('has the simple limits: none passed, all passed, one draw, and more draws than failures', () => {
    expect(item(passAtK(20, 0, 7))).toBe(0)
    expect(item(passAtK(20, 20, 3))).toBe(1)
    expect(item(passAtK(20, 6, 1))).toBeCloseTo(0.3, 12)
    // Seven samples failed, so any eight draws include a pass.
    expect(item(passAtK(20, 13, 8))).toBe(1)
    expect(item(passAtK(20, 13, 7))).toBeLessThan(1)
  })

  it('is stable for n in the thousands and rises with k and with c', () => {
    expect(item(passAtK(2000, 1000, 1))).toBeCloseTo(0.5, 10)
    expect(item(passAtK(2000, 3, 100))).toBeCloseTo(product(2000, 3, 100), 10)
    const curve = toFlat(passAtK(100, 7, arange(1, 101)))
    for (let i = 1; i < curve.length; i++) expect(curve[i] as number).toBeGreaterThanOrEqual(curve[i - 1] as number)
    const byC = toFlat(passAtK(100, arange(0, 101), 5))
    for (let i = 1; i < byC.length; i++) expect(byC[i] as number).toBeGreaterThanOrEqual(byC[i - 1] as number)
  })

  it('is unbiased: its mean over a binomial count is the exact pass@k', () => {
    for (const [n, p] of [
      [20, 0.3],
      [12, 0.05],
      [30, 0.8],
    ] as const) {
      const weights = toFlat(binomial(n, p).prob(arange(n + 1)))
      for (const k of [1, 2, 5, n]) {
        const estimates = toFlat(passAtK(n, arange(n + 1), k))
        let mean = 0
        for (let c = 0; c <= n; c++) mean += (weights[c] as number) * (estimates[c] as number)
        expect(mean).toBeCloseTo(item(passAtKExact(p, k)), 11)
      }
    }
  })

  it('broadcasts over problems and budgets, and refuses values out of range', () => {
    expect(passAtK(10, [1, 2, 3], 2).shape).toEqual([3])
    expect(() => passAtK(0, 0, 1)).toThrow(/positive integer/)
    expect(() => passAtK(10, 11, 1)).toThrow(/c must be/)
    expect(() => passAtK(10, 2, 0)).toThrow(/k must be/)
    expect(() => passAtK(10, 2, 11)).toThrow(/k must be/)
    expect(() => passAtK(10, 1.5, 2)).toThrow(/c must be/)
  })
})

describe('passAtKExact', () => {
  it('is one minus the failure chance to the k, keeping the digits of a tiny p', () => {
    expect(item(passAtKExact(0.3, 2))).toBeCloseTo(0.51, 14)
    expect(item(passAtKExact(1e-12, 1))).toBeCloseTo(1e-12, 24)
    expect(item(passAtKExact(1, 5))).toBe(1)
    expect(item(passAtKExact(0, 5))).toBe(0)
    expect(item(passAtKExact(1, 0))).toBe(0)
    const pair = toFlat(passAtKExact([0.1, 0.5], [2, 3]))
    expect(pair[0]).toBeCloseTo(1 - 0.9 ** 2, 14)
    expect(pair[1]).toBeCloseTo(1 - 0.5 ** 3, 14)
    expect(() => passAtKExact(1.2, 3)).toThrow(/p must be/)
    expect(() => passAtKExact(0.5, -1)).toThrow(/k must be/)
  })
})
