// Singular spectrum analysis against its definition and against signals whose answer is known. The reference eigendecomposes X X^T of the
// trajectory (Hankel) matrix X, takes each rank-one term u u^T X (which does not depend on the sign of u) and averages it along its
// anti-diagonals; the components must be those, sum to the signal, and have the singular values the eigenvalues give. A constant,
// a ramp and a sinusoid have a trajectory matrix of rank one, two and two, so their remaining components are zero.
import { describe, expect, it } from 'vitest'
import { eigh } from '../numerics/linalg/index.ts'
import { key, normal } from '../random/index.ts'
import { fromStorage, toFlat } from '../tensor/index.ts'
import { ssa } from './index.ts'

const NOISE = Array.from(toFlat(normal(key(41), [120])))
const TREND = NOISE.map((v, i) => 0.05 * i + Math.sin(i / 4) + 0.2 * v)
const FLAT = NOISE.map(() => 3)
const GRID = NOISE.map((v) => Math.round(2 * v) / 2)
const SIGNALS: Record<string, number[]> = {
  noise: NOISE,
  trend: TREND,
  flat: FLAT,
  grid: GRID,
  short: NOISE.slice(0, 9),
  ramp: [1, 2, 3, 4, 5, 6],
}

const windowsOf = (n: number): (number | undefined)[] =>
  [undefined, 2, 3, Math.floor(n / 3), n - 1].filter((w) => w === undefined || (w >= 2 && w <= n - 1))

/** The trajectory matrix: X[i][j] = s[i + j], L rows and K = n - L + 1 columns. */
function trajectory(s: readonly number[], l: number): number[][] {
  const k = s.length - l + 1
  return Array.from({ length: l }, (_, i) => Array.from({ length: k }, (_, j) => s[i + j] as number))
}

/** The definition: eigenvectors of X X^T by decreasing eigenvalue, the term u u^T X of each, averaged along anti-diagonals. */
function reference(s: readonly number[], l: number): { values: number[]; components: number[][] } {
  const n = s.length
  const x = trajectory(s, l)
  const k = n - l + 1
  const gram = x.map((a) => x.map((b) => a.reduce((acc, v, j) => acc + v * (b[j] as number), 0)))
  const { eigenvalues, eigenvectors } = eigh(gram)
  const lambda = Array.from(toFlat(eigenvalues)).reverse()
  const vecs = toFlat(eigenvectors)
  const values = lambda.map((v) => Math.sqrt(Math.max(v, 0)))
  const components = lambda.map((_, c) => {
    // eigh returns ascending order: column l - 1 - c is the c-th largest.
    const col = l - 1 - c
    const u = Array.from({ length: l }, (_, i) => vecs[i * l + col] as number)
    // The row vector u^T X, then the rank-one term u (u^T X).
    const w = Array.from({ length: k }, (_, j) => u.reduce((acc, ui, i) => acc + ui * (x[i]?.[j] as number), 0))
    return Array.from({ length: n }, (_, t) => {
      let total = 0
      let count = 0
      for (let i = Math.max(0, t - k + 1); i <= Math.min(l - 1, t); i++) {
        total += (u[i] as number) * (w[t - i] as number)
        count++
      }
      return total / count
    })
  })
  return { values, components }
}

describe('ssa is the diagonal averaging of the rank-one terms of the trajectory matrix', () => {
  for (const [name, x] of Object.entries(SIGNALS))
    it(`${name}: several windows`, () => {
      const n = x.length
      for (const window of windowsOf(n)) {
        const l = window ?? Math.floor(n / 2)
        const r = ssa(x, window)
        const label = `${name}/${window ?? 'default'}`
        const ref = reference(x, l)
        const sv = Array.from(toFlat(r.singularValues))
        const comps = toFlat(r.components)
        const rows = r.components.shape[0] as number
        expect(r.components.shape, label).toEqual([Math.min(l, n - l + 1), n])
        expect(sv.length, label).toBe(rows)
        // Singular values are descending, and their squares add up to the squared Frobenius norm of the trajectory matrix.
        for (let c = 1; c < sv.length; c++)
          expect(sv[c] as number, label).toBeLessThanOrEqual((sv[c - 1] as number) + 1e-12)
        const frob = trajectory(x, l)
          .flat()
          .reduce((a, v) => a + v * v, 0)
        expect(
          sv.reduce((a, v) => a + v * v, 0),
          label,
        ).toBeCloseTo(frob, 8)
        // They are the square roots of the eigenvalues of X X^T (and the components those of the rank-one terms where the value stands apart
        // from its neighbours, since inside a repeated value the eigenvectors are only fixed up to a rotation).
        const top = sv[0] as number
        for (let c = 0; c < rows; c++) {
          expect(Math.abs((sv[c] as number) - (ref.values[c] as number)), `${label} sigma ${c}`).toBeLessThan(
            1e-7 * Math.max(1, top),
          )
          const gap = Math.min(
            c === 0 ? Number.POSITIVE_INFINITY : (sv[c - 1] as number) - (sv[c] as number),
            c === sv.length - 1 ? Number.POSITIVE_INFINITY : (sv[c] as number) - (sv[c + 1] as number),
          )
          if (gap > 1e-3 * top)
            for (let t = 0; t < n; t++)
              expect(
                Math.abs((comps[c * n + t] as number) - (ref.components[c]?.[t] as number)),
                `${label} component ${c} at ${t}`,
              ).toBeLessThan(1e-7 * Math.max(1, top))
        }
        // The components sum to the signal.
        for (let t = 0; t < n; t++) {
          let total = 0
          for (let c = 0; c < rows; c++) total += comps[c * n + t] as number
          expect(Math.abs(total - (x[t] as number)), `${label} sum at ${t}`).toBeLessThan(1e-8 * Math.max(1, top))
        }
      }
    })

  it('a constant has one component, the constant itself, with singular value c sqrt(L K)', () => {
    const r = ssa(FLAT, 40)
    const sv = toFlat(r.singularValues)
    const comps = toFlat(r.components)
    expect(sv[0] as number).toBeCloseTo(3 * Math.sqrt(40 * 81), 8)
    for (let t = 0; t < 120; t++) expect(comps[t] as number).toBeCloseTo(3, 9)
    for (const v of sv.slice(1)) expect(v).toBeLessThan(1e-6)
    for (const v of comps.slice(120)) expect(Math.abs(v)).toBeLessThan(1e-8)
  })

  it('a ramp has two components, and a sinusoid two of nearly equal size', () => {
    const ramp = ssa([1, 2, 3, 4, 5, 6], 3)
    const rs = toFlat(ramp.singularValues)
    expect(rs.length).toBe(3)
    expect(rs[2] as number).toBeLessThan(1e-7)
    const comps = toFlat(ramp.components)
    for (let t = 0; t < 6; t++) expect((comps[t] as number) + (comps[6 + t] as number)).toBeCloseTo(t + 1, 9)
    for (const v of comps.slice(12)) expect(Math.abs(v)).toBeLessThan(1e-7)
    const wave = Array.from(
      toFlat(
        fromStorage(
          Float64Array.from({ length: 120 }, (_, i) => Math.cos((2 * Math.PI * i) / 12)),
          [120],
          'float64',
        ),
      ),
    )
    const w = ssa(wave, 24)
    const sv = toFlat(w.singularValues)
    expect((sv[1] as number) / (sv[0] as number)).toBeGreaterThan(0.95)
    expect((sv[2] as number) / (sv[0] as number)).toBeLessThan(1e-6)
    const parts = toFlat(w.components)
    for (let t = 0; t < 120; t++)
      expect((parts[t] as number) + (parts[120 + t] as number)).toBeCloseTo(wave[t] as number, 8)
  })

  it('a window outside 2 .. n - 1 is refused', () => {
    expect(() => ssa(TREND, 1)).toThrow(/window/)
    expect(() => ssa(TREND, TREND.length)).toThrow(/window/)
  })
})
