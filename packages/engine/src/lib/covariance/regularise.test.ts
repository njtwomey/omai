import { describe, expect, it } from 'vitest'
import { key, normal } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { regulariseCovariance, selectThreshold } from './regularise.ts'

const S = [
  [2, 0.9, -0.15, 0.4],
  [0.9, 1.5, 0.35, -0.05],
  [-0.15, 0.35, 1, 0.6],
  [0.4, -0.05, 0.6, 3],
]

/** An entry-by-entry reference: the rule written out for one off-diagonal entry. */
function reference(rule: string, s: number, level: number, eta = 1, a = 3.7): number {
  const m = Math.abs(s)
  if (rule === 'hard') return m > level ? s : 0
  const soft = Math.sign(s) * Math.max(m - level, 0)
  if (rule === 'soft') return soft
  if (rule === 'adaptive') return m === 0 ? 0 : s * Math.max(1 - (level / m) ** (eta + 1), 0)
  if (m <= 2 * level) return soft
  if (m <= a * level) return ((a - 1) * s - Math.sign(s) * a * level) / (a - 2)
  return s
}

const matrix = (t: unknown): number[][] => toArray(t as never) as number[][]

describe('regulariseCovariance thresholds', () => {
  it('applies each rule to every off-diagonal entry as written, and keeps the diagonal', () => {
    for (const rule of ['hard', 'soft', 'adaptive', 'scad'] as const)
      for (const level of [0.1, 0.3, 0.5]) {
        const out = matrix(regulariseCovariance(S, { rule, level }))
        for (let i = 0; i < 4; i++)
          for (let j = 0; j < 4; j++) {
            const expected = i === j ? S[i]?.[j] : reference(rule, S[i]?.[j] ?? 0, level)
            expect(out[i]?.[j], `${rule} ${level} [${i},${j}]`).toBeCloseTo(expected ?? 0, 12)
          }
      }
  })

  it('is symmetric for a symmetric input, and does nothing at level zero', () => {
    for (const rule of ['hard', 'soft', 'adaptive', 'scad'] as const) {
      const out = matrix(regulariseCovariance(S, { rule, level: 0.45 }))
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) expect(out[i]?.[j]).toBe(out[j]?.[i])
      expect(Array.from(toFlat(regulariseCovariance(S, { rule, level: 0 })))).toEqual(S.flat())
    }
  })

  it('leaves the diagonal alone when the level is above every entry, and scad leaves large entries unshrunk', () => {
    const diagonal = matrix(regulariseCovariance(S, { rule: 'soft', level: 5 }))
    expect(diagonal).toEqual([
      [2, 0, 0, 0],
      [0, 1.5, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 3],
    ])
    expect(matrix(regulariseCovariance(S, { rule: 'scad', level: 0.2 }))[0]?.[1]).toBe(0.9)
  })

  it('thresholds the correlations and scales back when asked: entry 0.4 of variances 2 and 3 has correlation 0.163', () => {
    const level = 0.2
    const out = matrix(regulariseCovariance(S, { rule: 'hard', level, scale: 'correlation' }))
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < 4; j++) {
        if (i === j) continue
        const r = (S[i]?.[j] ?? 0) / Math.sqrt((S[i]?.[i] ?? 1) * (S[j]?.[j] ?? 1))
        expect(out[i]?.[j]).toBeCloseTo(Math.abs(r) > level ? (S[i]?.[j] ?? 0) : 0, 12)
      }
    expect(out[0]?.[3]).toBe(0)
    expect(out[0]?.[1]).toBe(0.9)
  })
})

describe('regulariseCovariance banding and tapering', () => {
  const big = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => 1 / (1 + Math.abs(i - j))))

  it('zeroes the lags beyond the bandwidth', () => {
    const out = matrix(regulariseCovariance(big, { rule: 'band', level: 2 }))
    for (let i = 0; i < 6; i++)
      for (let j = 0; j < 6; j++) expect(out[i]?.[j]).toBe(Math.abs(i - j) <= 2 ? big[i]?.[j] : 0)
  })

  it('weights by 1 up to lag k / 2, linearly to 0 at lag k', () => {
    const out = matrix(regulariseCovariance(big, { rule: 'taper', level: 4 }))
    const w = (lag: number): number => (lag <= 2 ? 1 : lag < 4 ? 2 - (2 * lag) / 4 : 0)
    for (let i = 0; i < 6; i++)
      for (let j = 0; j < 6; j++) expect(out[i]?.[j]).toBeCloseTo(w(Math.abs(i - j)) * (big[i]?.[j] ?? 0), 14)
    expect(out[0]?.[3]).toBeCloseTo(0.5 * 0.25, 14)
  })
})

describe('regulariseCovariance validation', () => {
  it('refuses a matrix that is not square, a negative level and bad constants', () => {
    expect(() => regulariseCovariance([[1, 2, 3]], { rule: 'hard', level: 1 })).toThrow(/square/)
    expect(() => regulariseCovariance(S, { rule: 'hard', level: -1 })).toThrow(/negative/)
    expect(() => regulariseCovariance(S, { rule: 'scad', level: 1, a: 2 })).toThrow(/exceed 2/)
    expect(() => regulariseCovariance(S, { rule: 'adaptive', level: 1, eta: 0 })).toThrow(/eta/)
  })
})

describe('selectThreshold', () => {
  // Twelve independent variables: the true covariance is diagonal, so thresholding away every off-diagonal entry is best.
  const x = normal(key(11), [100, 12])

  it('prefers a high threshold to none when the truth is diagonal, and reports one risk per level', () => {
    const r = selectThreshold(x, { rule: 'hard', key: key(1), splits: 8 })
    const risk = toFlat(r.risk)
    expect(risk.length).toBe(21)
    expect(toFlat(r.levels)[0]).toBe(0)
    expect(risk[risk.length - 1]).toBeLessThan(risk[0] ?? 0)
    expect(r.level).toBeGreaterThan(0.05)
    expect(risk[toFlat(r.levels).indexOf(r.level)]).toBe(Math.min(...risk))
  })

  it('picks a small bandwidth when the truth is diagonal, from the lags 0 to p - 1', () => {
    const r = selectThreshold(x, { rule: 'band', key: key(2), splits: 8 })
    expect(toFlat(r.levels).length).toBe(12)
    expect(r.level).toBeLessThan(4)
  })

  it('is a function of the key, takes its own levels and validates its input', () => {
    const a = selectThreshold(x, { rule: 'soft', key: key(3), splits: 4, levels: [0, 0.2, 0.4] })
    const b = selectThreshold(x, { rule: 'soft', key: key(3), splits: 4, levels: [0, 0.2, 0.4] })
    const c = selectThreshold(x, { rule: 'soft', key: key(4), splits: 4, levels: [0, 0.2, 0.4] })
    expect(toFlat(a.risk)).toEqual(toFlat(b.risk))
    expect(toFlat(a.risk)).not.toEqual(toFlat(c.risk))
    expect(() =>
      selectThreshold(
        [
          [1, 2],
          [3, 4],
        ],
        { rule: 'hard', key: key(0) },
      ),
    ).toThrow(/four/)
    expect(() => selectThreshold(x, { rule: 'hard', key: key(0), levels: [] })).toThrow(/no candidate/)
  })
})
