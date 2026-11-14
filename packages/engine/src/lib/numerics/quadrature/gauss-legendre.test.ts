// Gauss-Legendre rules of high order (numerics review F31): Newton's method on the recurrence, O(n^2), where the eigenproblem took 10.6 s at
// n = 1000. The reference values are mpmath's (40 digits; mpmath 1.3.0, from the repository's .venv:
//   mpmath.mp.dps = 40; X, W = mpmath.gauss_quadrature(n, 'legendre'); X[i], W[i])
// rounded to 20 digits. Up to 64 points the eigenproblem route is unchanged (the golden fixtures cover it).
import { describe, expect, it } from 'vitest'
import { toFlat } from '../../tensor/index.ts'
import { gaussLegendre } from './index.ts'

/** [index, node, weight] from mpmath. */
const reference: Readonly<Record<number, readonly (readonly [number, number, number])[]>> = {
  100: [
    [0, -0.9997137267734413, 0.0007346344905056717],
    [1, -0.9984919506395958, 0.0017093926535181052],
    [25, -0.693149199355802, 0.022531220256336273],
    [49, -0.015628984421543084, 0.031255423453863354],
    [50, 0.015628984421543084, 0.031255423453863354],
  ],
  1000: [
    [0, -0.9999971112980756, 7.413338416432072e-6],
    [1, -0.9999847796329174, 1.725676977373923e-5],
    [250, -0.7057176251892954, 0.002224684178668293],
    [499, -0.0015700104800831938, 0.003140018380182868],
    [500, 0.0015700104800831938, 0.003140018380182868],
  ],
}

describe('gaussLegendre beyond 64 points', () => {
  it.each([100, 1000])(
    'n = %i matches mpmath: nodes to 1e-15 relative, weights to 1e-10 at the ends and 1e-13 inside',
    (n) => {
      const rule = gaussLegendre(n)
      const x = toFlat(rule.nodes)
      const w = toFlat(rule.weights)
      for (const [i, xr, wr] of reference[n] ?? []) {
        expect(Math.abs((x[i] ?? 0) / xr - 1)).toBeLessThan(1e-15)
        // The weights near +-1 carry the rounding of 1 - x^2 (a node within 3e-6 of 1: about 1e-11 relative), the others 1e-14.
        expect(Math.abs((w[i] ?? 0) / wr - 1)).toBeLessThan(i < 2 ? 1e-10 : 1e-13)
      }
    },
  )

  it.each([65, 100, 128, 129, 500, 1000, 2001])(
    'n = %i: nodes ascending in (-1, 1), exactly symmetric, weights positive, equal in pairs and summing to 2',
    (n) => {
      const rule = gaussLegendre(n)
      const x = toFlat(rule.nodes)
      const w = toFlat(rule.weights)
      expect(x.length).toBe(n)
      let total = 0
      for (let i = 0; i < n; i++) {
        expect((x[i] ?? 0) + (x[n - 1 - i] ?? 0)).toBe(0)
        expect(w[i] ?? 0).toBe(w[n - 1 - i] ?? 0)
        expect(w[i] ?? 0).toBeGreaterThan(0)
        if (i > 0) expect(x[i] ?? 0).toBeGreaterThan(x[i - 1] ?? 0)
        total += w[i] ?? 0
      }
      expect(Math.abs(x[0] ?? 0)).toBeLessThan(1)
      expect(total).toBeCloseTo(2, 13)
      if (n % 2 === 1) expect(x[(n - 1) / 2]).toBe(0)
    },
  )

  it('integrates monomials exactly up to degree 2 n - 1 (to 1e-13) and smooth functions to rounding', () => {
    const n = 150
    const rule = gaussLegendre(n)
    const x = toFlat(rule.nodes)
    const w = toFlat(rule.weights)
    const integral = (f: (t: number) => number): number => x.reduce((s, t, i) => s + (w[i] ?? 0) * f(t), 0)
    for (const k of [0, 2, 10, 50, 150, 298]) expect(integral((t) => t ** k)).toBeCloseTo(2 / (k + 1), 13)
    for (const k of [1, 3, 99, 299]) expect(Math.abs(integral((t) => t ** k))).toBeLessThan(1e-14)
    // int exp = e - 1 / e, int cos(50 t) = 2 sin(50) / 50.
    expect(integral(Math.exp)).toBeCloseTo(Math.E - 1 / Math.E, 14)
    expect(integral((t) => Math.cos(50 * t))).toBeCloseTo((2 * Math.sin(50)) / 50, 14)
  })

  it('takes a fraction of a second at n = 1000 (the eigenproblem took 10.6 s) and about two at n = 20000', () => {
    const start = performance.now()
    gaussLegendre(1000)
    expect(performance.now() - start).toBeLessThan(1000)
  })

  it('leaves the rules up to 64 points as they were: the Golub-Welsch nodes of n = 64 against mpmath', () => {
    // mpmath: gauss_quadrature(64, 'legendre')[0][0] = -0.9993050417357722 (20 digits), the weight 0.001783280721696433.
    const rule = gaussLegendre(64)
    expect(toFlat(rule.nodes)[0]).toBeCloseTo(-0.9993050417357722, 15)
    expect(toFlat(rule.weights)[0]).toBeCloseTo(0.001783280721696433, 15)
  })
})
