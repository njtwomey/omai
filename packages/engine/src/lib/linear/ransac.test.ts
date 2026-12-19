import { describe, expect, it } from 'vitest'
import { key } from '../random/index.ts'
import { ransacAlgorithm } from '../stats/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { metricSeries, runAlgorithm, tensorSeries } from '../trace/index.ts'
import { linearModel, ransacRegressor } from './index.ts'

// y = 1 + 2 x exactly on rows 0 to 13; rows 14 to 19 are gross outliers in the target.
const n = 20
const x = Array.from({ length: n }, (_, i) => [i / 2])
const outliers = [14, 15, 16, 17, 18, 19]
const y = x.map(([v], i) => (outliers.includes(i) ? 30 - 7 * (i % 3) : 1 + 2 * (v ?? 0)))

describe('ransacRegressor', () => {
  it('recovers the line under 30 percent gross outliers, with exactly the clean rows as inliers', () => {
    const f = ransacRegressor({ residualThreshold: 0.1 }).fit({ x, y }, { key: key(0) })
    expect((f.params.coef as number[])[0]).toBeCloseTo(2, 9)
    expect(f.params.intercept).toBeCloseTo(1, 9)
    expect(f.params.inliers.flatMap((ok, i) => (ok ? [] : [i]))).toEqual(outliers)
    expect(f.params.trials).toBeLessThan(100)
    expect(toArray(f.predict([[10]]))).toEqual([expect.closeTo(21, 8)])
    const ols = linearModel({ family: 'gaussian' }).fit({ x, y })
    expect(Math.abs((ols.params.coef[0] as number) - 2)).toBeGreaterThan(0.5)
  })

  it('takes scikit-learn default threshold, the median absolute deviation of the targets', () => {
    const f = ransacRegressor().fit({ x, y }, { key: key(0) })
    const sorted = Array.from(y).sort((a, b) => a - b)
    const middle = (v: number[]): number =>
      ((v[Math.floor((v.length - 1) / 2)] as number) + (v[Math.ceil((v.length - 1) / 2)] as number)) / 2
    const centre = middle(sorted)
    const mad = middle(y.map((v) => Math.abs(v - centre)).sort((a, b) => a - b))
    expect(f.params.threshold).toBeCloseTo(mad, 12)
  })

  it('takes any regression estimator as the base: a line through the origin', () => {
    const slope = x.map(([v]) => [v as number])
    const targets = slope.map(([v], i) => (outliers.includes(i) ? -40 : 3 * (v as number)))
    const f = ransacRegressor({
      estimator: linearModel({ family: 'gaussian', fitIntercept: false }) as never,
      minSamples: 1,
      residualThreshold: 0.1,
    }).fit({ x: slope, y: targets }, { key: key(2) })
    expect((f.params.coef as number[])[0]).toBeCloseTo(3, 9)
    expect(f.params.intercept).toBe(0)
  })

  it('is reproducible under a key, and its parameters are JSON that revive to the same predictions', () => {
    const a = ransacRegressor({ residualThreshold: 0.1 }).fit({ x, y }, { key: key(4) })
    const b = ransacRegressor({ residualThreshold: 0.1 }).fit({ x, y }, { key: key(4) })
    expect(a.params).toEqual(b.params)
    const revived = ransacRegressor({ residualThreshold: 0.1 }).revive(JSON.parse(JSON.stringify(a.params)))
    expect(toFlat(revived.predict([[1], [2]]))).toEqual(toFlat(a.predict([[1], [2]])))
  })

  it('records every trial in a session: the sample, the consensus set and the best count so far', () => {
    const s = ransacRegressor({ residualThreshold: 0.1, maxTrials: 12 }).session({ x, y }, { key: key(1), logs: 'all' })
    s.advance()
    const run = s.run()
    const samples = tensorSeries(run, 'solver/sample')
    const consensus = tensorSeries(run, 'solver/consensus')
    expect(samples.length).toBeGreaterThan(1)
    expect(samples.length).toBe(consensus.length)
    const ones = (e: { readonly summary?: { readonly mean: number; readonly n: number } }): number =>
      Math.round((e.summary?.mean ?? 0) * (e.summary?.n ?? 0))
    // The first event is the state before any trial; every later one is a sample of d + 1 = 2 rows.
    expect(samples.map(ones)).toEqual(samples.map((_, i) => (i === 0 ? 0 : 2)))
    const best = metricSeries(run, 'solver/inliers').values
    best.forEach((v, i) => {
      if (i > 0) expect(v).toBeGreaterThanOrEqual(best[i - 1] as number)
    })
    const trial = metricSeries(run, 'solver/trialInliers').values
    expect(Math.max(...trial)).toBe(best.at(-1))
  })

  it('refuses a negative threshold, and a minimal sample larger than the data', () => {
    expect(() => ransacRegressor({ residualThreshold: -1 }).fit({ x, y }, { key: key(0) })).toThrow(/non-negative/)
    expect(() => ransacRegressor({ minSamples: 99, residualThreshold: 1 }).fit({ x, y }, { key: key(0) })).toThrow(
      /minSamples/,
    )
  })
})

describe('ransacAlgorithm per-trial state', () => {
  const mean = {
    fit: (p: readonly number[]) => p.reduce((s, v) => s + v, 0) / p.length,
    residual: (m: number, p: number) => p - m,
  }
  const points = [1, 1.1, 0.9, 1.05, 50, -30]

  it('keeps the latest sample, its model and its inliers whether or not the trial was the best', () => {
    const algorithm = ransacAlgorithm(points, mean, { minSamples: 1, residualThreshold: 0.5, maxTrials: 30 })
    let sawWorse = false
    for (let steps = 1; steps <= 12; steps++) {
      const run = runAlgorithm(algorithm, { maxSteps: steps, key: key(7) })
      const s = run.state
      if (s.trials !== steps) break
      expect(s.lastSample).toHaveLength(1)
      const centre = points[s.lastSample[0] as number] as number
      expect(s.lastModel).toBe(centre)
      const expected = points.flatMap((p, i) => (Math.abs(p - centre) <= 0.5 ? [i] : []))
      expect([...s.lastInliers]).toEqual(expected)
      expect(s.bestInliers.length).toBeGreaterThanOrEqual(s.lastInliers.length)
      if (s.lastInliers.length < s.bestInliers.length) sawWorse = true
    }
    expect(sawWorse).toBe(true)
  })

  it('has an empty latest trial before the first step', () => {
    const algorithm = ransacAlgorithm(points, mean, { minSamples: 1, residualThreshold: 0.5 })
    const s = runAlgorithm(algorithm, { maxSteps: 0, key: key(0) }).state
    expect(s.lastSample).toEqual([])
    expect(s.lastModel).toBeUndefined()
    expect(s.lastInliers).toEqual([])
  })
})
