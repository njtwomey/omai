import { describe, expect, it } from 'vitest'
import { generalisedEsd, grubbsTest } from './outliers.ts'

// Reference values computed with scipy.stats (t quantiles and survival function) from the definitions of Grubbs (1950)
// and Rosner (1983).
const sample = [199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57]
const nist = [
  -0.25, 0.68, 0.94, 1.15, 1.2, 1.26, 1.26, 1.34, 1.38, 1.43, 1.49, 1.49, 1.55, 1.56, 1.58, 1.65, 1.69, 1.7, 1.76, 1.77,
  1.81, 1.91, 1.94, 1.96, 1.99, 2.06, 2.09, 2.1, 2.14, 2.15, 2.23, 2.24, 2.26, 2.35, 2.37, 2.4, 2.47, 2.54, 2.62, 2.64,
  2.9, 2.92, 2.92, 2.93, 3.21, 3.26, 3.3, 3.59, 3.68, 4.3, 4.64, 5.34, 5.42, 6.01,
]

describe('grubbsTest', () => {
  it('matches the reference for the two-sided alternative', () => {
    const r = grubbsTest(sample, { alternative: 'two-sided' })
    expect(r.statistic).toBeCloseTo(2.46876461121, 9)
    expect(r.index).toBe(7)
    expect(r.critical).toBeCloseTo(2.1266450872, 9)
    expect(r.pValue).toBeCloseTo(3.00263868207e-7, 12)
    expect(r.df).toBe(6)
  })

  it('matches the reference for the greater alternative', () => {
    const r = grubbsTest(sample, { alternative: 'greater' })
    expect(r.statistic).toBeCloseTo(2.46876461121, 9)
    expect(r.index).toBe(7)
    expect(r.critical).toBeCloseTo(2.03165200155, 9)
    expect(r.pValue).toBeCloseTo(1.50131934104e-7, 12)
    expect(r.df).toBe(6)
  })

  it('matches the reference for the less alternative', () => {
    const r = grubbsTest(sample, { alternative: 'less' })
    expect(r.statistic).toBeCloseTo(0.449375244157, 9)
    expect(r.index).toBe(0)
    expect(r.critical).toBeCloseTo(2.03165200155, 9)
    expect(r.pValue).toBeCloseTo(1, 9)
    expect(r.df).toBe(6)
  })

  it('declares the outlier only when the statistic passes the critical value', () => {
    const clean = grubbsTest([9.8, 10.1, 10, 9.9, 10.2, 10.05, 9.95, 10.1])
    expect(clean.statistic).toBeLessThan(clean.critical)
    expect(clean.pValue).toBeGreaterThan(0.05)
    const dirty = grubbsTest(sample)
    expect(dirty.statistic).toBeGreaterThan(dirty.critical)
    expect(dirty.pValue).toBeLessThan(0.05)
  })

  it('refuses fewer than three values and a bad alpha', () => {
    expect(() => grubbsTest([1, 2])).toThrow(/at least 3/)
    expect(() => grubbsTest(sample, { alpha: 0 })).toThrow(/alpha/)
  })
})

describe('generalisedEsd', () => {
  it('matches the reference statistics and critical values on the NIST example and finds three outliers', () => {
    const r = generalisedEsd(nist, { maxOutliers: 10 })
    const expectedR = [
      3.11890604898, 2.94297311364, 3.17942393672, 2.81018114443, 2.81557956344, 2.84817162793, 2.27932705499,
      2.31036605905, 2.10158065102, 2.06717807803,
    ]
    const expectedL = [
      3.15879394089, 3.15143002332, 3.14388968503, 3.13616495606, 3.12824733433, 3.12012773831, 3.11179645429,
      3.1032430776, 3.09445644702, 3.08542457124,
    ]
    for (const [i, v] of expectedR.entries()) expect(r.statistics[i]).toBeCloseTo(v, 9)
    for (const [i, v] of expectedL.entries()) expect(r.criticals[i]).toBeCloseTo(v, 9)
    expect(r.removed).toEqual([53, 52, 51, 50, 0, 49, 48, 47, 1, 46])
    expect(r.outliers.length).toBe(3)
    expect(r.outliers).toEqual(r.removed.slice(0, 3))
  })

  it('is not masked by a second outlier, where Grubbs on its own is', () => {
    const x = [1, 1.1, 0.9, 1.05, 0.95, 1, 1.02, 0.98, 9, 12]
    expect(grubbsTest(x).statistic).toBeLessThan(grubbsTest(x).critical)
    expect(generalisedEsd(x, { maxOutliers: 3 }).outliers).toEqual([9, 8])
  })

  it('finds none in a clean sample, and refuses a bad number of outliers', () => {
    expect(generalisedEsd([9.8, 10.1, 10, 9.9, 10.2, 10.05, 9.95, 10.1], { maxOutliers: 2 }).outliers).toEqual([])
    expect(() => generalisedEsd(sample, { maxOutliers: 0 })).toThrow(/maxOutliers/)
    expect(() => generalisedEsd(sample, { maxOutliers: 7 })).toThrow(/maxOutliers/)
  })
})
