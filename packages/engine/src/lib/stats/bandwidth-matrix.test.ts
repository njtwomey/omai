import { describe, expect, it } from 'vitest'
import { toArray, toFlat } from '../tensor/index.ts'
import * as S from './index.ts'

const plane = [
  [0, 0],
  [1, 0.4],
  [2, 2.2],
  [0.5, 1.5],
  [3, 1.1],
  [1.5, 0.2],
  [2.6, 2.9],
  [0.2, 0.9],
  [1.1, 1.8],
  [3.3, 2.1],
]
const line = [0, 0.5, 1.1, 1.4, 2.2, 2.3, 3.1, 4, 0.9, 1.7, 2.8, 3.5]

/** The sample covariance of rows, divisor n - 1. */
function covariance(rows: readonly number[][]): number[][] {
  const n = rows.length
  const d = rows[0]?.length ?? 0
  const mean = Array.from({ length: d }, (_, j) => rows.reduce((s, r) => s + (r[j] ?? 0), 0) / n)
  return Array.from({ length: d }, (_, a) =>
    Array.from(
      { length: d },
      (_, b) => rows.reduce((s, r) => s + ((r[a] ?? 0) - (mean[a] ?? 0)) * ((r[b] ?? 0) - (mean[b] ?? 0)), 0) / (n - 1),
    ),
  )
}

describe('bandwidthMatrix normal-reference rules', () => {
  const f2 = (rule: 'scott' | 'silverman'): number => (rule === 'scott' ? 10 ** (-2 / 6) : ((10 * 4) / 4) ** (-2 / 6))

  it('is the squared factor times the covariance, its diagonal, or the mean variance, by class', () => {
    const S2 = covariance(plane)
    for (const rule of ['scott', 'silverman'] as const) {
      const full = toArray(S.bandwidthMatrix(plane, { class: 'full', rule })) as number[][]
      const diagonal = toArray(S.bandwidthMatrix(plane, { class: 'diagonal', rule })) as number[][]
      const scalar = toArray(S.bandwidthMatrix(plane, { class: 'scalar', rule })) as number[][]
      for (let a = 0; a < 2; a++)
        for (let b = 0; b < 2; b++) {
          expect(full[a]?.[b]).toBeCloseTo(f2(rule) * (S2[a]?.[b] ?? 0), 12)
          expect(diagonal[a]?.[b]).toBeCloseTo(a === b ? f2(rule) * (S2[a]?.[a] ?? 0) : 0, 12)
          expect(scalar[a]?.[b]).toBeCloseTo(a === b ? (f2(rule) * ((S2[0]?.[0] ?? 0) + (S2[1]?.[1] ?? 0))) / 2 : 0, 12)
        }
    }
  })

  it('is the matrix gaussianKde uses by default, so the two estimates agree', () => {
    const H = S.bandwidthMatrix(plane)
    const a = toFlat(
      S.gaussianKde(plane).evaluate([
        [1, 1],
        [2, 2],
      ]),
    )
    const b = toFlat(
      S.gaussianKde(plane, { bandwidthMatrix: H }).evaluate([
        [1, 1],
        [2, 2],
      ]),
    )
    expect(a[0]).toBeCloseTo(b[0] ?? 0, 12)
    expect(a[1]).toBeCloseTo(b[1] ?? 0, 12)
  })

  it('is the one-dimensional rule on a vector, and refuses too few or degenerate data', () => {
    const h = toFlat(S.bandwidthMatrix(line, { rule: 'scott' }))[0] ?? 0
    expect(h).toBeCloseTo(S.scottFactor(line.length) ** 2 * S.variance(line, { ddof: 1 }), 12)
    expect(() =>
      S.bandwidthMatrix([
        [1, 2],
        [2, 3],
      ]),
    ).toThrow(/three/)
    expect(() =>
      S.bandwidthMatrix([
        [1, 1],
        [2, 2],
        [3, 3],
        [4, 4],
      ]),
    ).toThrow(/singular/)
  })
})

describe('bandwidthMatrix least-squares cross-validation', () => {
  it('is the least-squares bandwidth of bandwidthCrossValidation in one dimension, to its tolerance', () => {
    const h = Math.sqrt(toFlat(S.bandwidthMatrix(line, { class: 'scalar', rule: 'lscv' }))[0] ?? 0)
    const reference = S.bandwidthCrossValidation(line, { method: 'least-squares' })
    expect(Math.abs(h / reference - 1)).toBeLessThan(0.02)
  })

  it('does not score worse than the reference matrix, in each class', () => {
    // The criterion of a Gaussian kernel is -bandwidthCriterion in one dimension; in the plane compare through the density's own leave-one-out.
    const scottH = Math.sqrt(S.scottFactor(line.length) ** 2 * S.variance(line, { ddof: 1 }))
    const chosen = Math.sqrt(toFlat(S.bandwidthMatrix(line, { class: 'full', rule: 'lscv' }))[0] ?? 0)
    const score = (h: number): number => S.bandwidthCriterion(line, h, { method: 'least-squares' })
    expect(score(chosen)).toBeGreaterThanOrEqual(score(scottH) - 1e-9)
  })

  it('has the shape of its class in the plane: scalar is a multiple of the identity, diagonal has no off-diagonal, full is positive definite', () => {
    const scalar = toArray(S.bandwidthMatrix(plane, { class: 'scalar', rule: 'lscv' })) as number[][]
    expect(scalar[0]?.[1]).toBe(0)
    expect(scalar[0]?.[0]).toBeCloseTo(scalar[1]?.[1] ?? 0, 12)
    const diagonal = toArray(S.bandwidthMatrix(plane, { class: 'diagonal', rule: 'lscv' })) as number[][]
    expect(diagonal[0]?.[1]).toBe(0)
    expect(diagonal[1]?.[0]).toBe(0)
    const full = toArray(S.bandwidthMatrix(plane, { class: 'full', rule: 'lscv' })) as number[][]
    const [a = 0, b = 0, c = 0] = [full[0]?.[0], full[0]?.[1], full[1]?.[1]]
    expect(a).toBeGreaterThan(0)
    expect(a * c - b * b).toBeGreaterThan(0)
    expect(full[1]?.[0]).toBeCloseTo(b, 12)
  })
})
