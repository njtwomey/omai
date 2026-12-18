import { describe, expect, it } from 'vitest'
import { precisionRecallCurve, precisionScore, recallScore } from '../metrics/index.ts'
import { key, normal, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { seasonalNaive } from '../timeseries/index.ts'
import {
  compareDetectors,
  compareDetectorsAlgorithm,
  detectionCurve,
  detectionScores,
  detectorComparisonChannels,
} from './compare.ts'
import { forecastResidualDetector } from './forecast-detector.ts'
import { ecod } from './marginal-scores.ts'
import { knnDetector } from './neighbours.ts'
import { pcaDetector } from './pca-detector.ts'
import { matrixProfileDetector } from './series-detectors.ts'

/** Two correlated columns, with a few rows thrown off the line but not out of either column's range. */
function cloud(): { readonly x: number[][]; readonly y: number[] } {
  const noise = toFlat(normal(key(4), [200]))
  const at = toFlat(uniform(key(5), [200]))
  const x = Array.from(noise, (e, i) => {
    const u = 4 * (at[i] as number) - 2
    return i % 25 === 0 ? [u, -u + 1.5 * Math.sign(-u || 1)] : [u, u + 0.15 * e]
  })
  return { x, y: x.map((_, i) => (i % 25 === 0 ? 1 : 0)) }
}

describe('counting what flags get right', () => {
  const labels = [0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0]
  const flags = [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1]

  it('gives the usual precision and recall by row', () => {
    const s = detectionScores(labels, flags)
    expect(s.precision).toBe(precisionScore(labels, flags).estimate.value)
    expect(s.recall).toBe(recallScore(labels, flags).estimate.value)
    expect(s).toMatchObject({ flagged: 4, rightFlags: 1, anomalies: 4, found: 1 })
  })

  it('counts a run as one event, found from within the margin', () => {
    expect(detectionScores(labels, flags, 0)).toMatchObject({ anomalies: 2, found: 1, rightFlags: 1 })
    expect(detectionScores(labels, flags, 1)).toMatchObject({ anomalies: 2, found: 2, rightFlags: 2 })
    expect(detectionScores(labels, flags, 2)).toMatchObject({ anomalies: 2, found: 2, rightFlags: 3 })
  })

  it('refuses labels without an anomaly, and other lengths and values', () => {
    expect(() => detectionScores([0, 0], [0, 1])).toThrow(/no anomaly/)
    expect(() => detectionScores([0, 2], [0, 1])).toThrow(/0 or 1/)
    expect(() => detectionScores([0, 1], [0])).toThrow(/flags/)
    expect(() => detectionScores([0, 1], [0, 1], -1)).toThrow(/margin/)
    expect(() => detectionCurve([0, 1], [0, Number.NaN])).toThrow(/not a number/)
  })

  it('walks the same curve as precisionRecallCurve, each point with a threshold that gives it', () => {
    const scores = toFlat(uniform(key(2), [60])).map((v) => Math.round(v * 20) / 20)
    const y = scores.map((v, i) => (v + (i % 7) / 10 > 0.9 ? 1 : 0))
    const curve = detectionCurve(y, scores)
    const reference = precisionRecallCurve(y, scores)
    const precision = toFlat(reference.precision).slice(0, -1).reverse()
    const recall = toFlat(reference.recall).slice(0, -1).reverse()
    for (const [i, threshold] of curve.threshold.entries()) {
      expect(curve.precision[i]).toBeCloseTo(precision[i] as number, 12)
      expect(curve.recall[i]).toBeCloseTo(recall[i] as number, 12)
      const at = detectionScores(
        y,
        scores.map((v) => (v > threshold ? 1 : 0)),
      )
      expect(at.precision).toBe(curve.precision[i])
      expect(at.recall).toBe(curve.recall[i])
    }
    expect(curve.threshold.length).toBe(new Set(scores).size)
  })
})

describe('comparing detectors on planted anomalies', () => {
  const data = cloud()
  const detectors = () => ({
    ecod: ecod({ contamination: 0.04 }),
    knn: knnDetector({ nNeighbors: 5, contamination: 0.04 }),
    pca: pcaDetector({ nComponents: 1, contamination: 0.04 }),
  })

  it('shows that rows off a correlation are found by neighbours and PCA and missed column by column', () => {
    const { scores } = compareDetectors(detectors(), data, { key: key(0) })
    expect(scores.map((s) => s.name)).toEqual(['ecod', 'knn', 'pca'])
    const [marginal, ...joint] = scores as readonly [(typeof scores)[number], ...(typeof scores)[number][]]
    expect(marginal.averagePrecision).toBeLessThan(0.3)
    for (const s of joint) {
      expect(s.averagePrecision).toBeGreaterThan(0.95)
      expect(s.recall).toBeGreaterThan(0.85)
      expect(s.precisionAtK).toBeGreaterThan(0.85)
      expect(s.bestF1).toBeGreaterThanOrEqual(s.f1)
    }
  })

  it('reports the threshold each detector set, and the one that would have done best', () => {
    const { results } = compareDetectors(detectors(), data, { key: key(0) })
    for (const r of results) {
      expect(r.scores.map((v) => (v > r.threshold ? 1 : 0))).toEqual(r.flags)
      const best = detectionScores(
        data.y,
        r.scores.map((v) => (v > r.bestThreshold ? 1 : 0)),
      )
      expect(best.f1).toBeCloseTo(r.bestF1, 12)
    }
  })

  it('takes a detector a step and writes every channel', () => {
    const algorithm = compareDetectorsAlgorithm(detectors(), data, { key: key(0) })
    let state = algorithm.init(key(0))
    expect(algorithm.done?.(state, 0)).toBeUndefined()
    const written: string[] = []
    const ctx = {
      t: 0,
      log: (path: string, value: unknown) => written.push(`${path}=${path === 'compare/detector' ? value : ''}`),
      wants: () => true,
      emit: () => {},
    }
    state = algorithm.step(state, ctx as never)
    expect(written).toContain('compare/detector=ecod')
    expect(written.length).toBe(Object.keys(detectorComparisonChannels).length)
    const whole = compareDetectors(detectors(), data, { key: key(0) })
    expect(state.results[0]?.precision).toBe(whole.scores[0]?.precision)
  })

  it('judges detectors of a series by the event', () => {
    const noise = toFlat(normal(key(1), [240]))
    const x = Array.from(noise, (e, t) => Math.sin((2 * Math.PI * t) / 12) + 0.1 * e)
    const y = x.map(() => 0)
    for (const [from, to] of [
      [60, 61],
      [150, 162],
    ] as const)
      for (let t = from; t < to; t++) {
        x[t] = from === 60 ? (x[t] as number) + 2 : 0.1 * (noise[t] as number)
        y[t] = 1
      }
    const { scores } = compareDetectors(
      {
        forecast: forecastResidualDetector(seasonalNaive({ period: 12 }), { contamination: 0.03, gate: 4 }),
        profile: matrixProfileDetector({ window: 12, contamination: 0.05, normalize: false }),
      },
      { x, y },
      { margin: 6 },
    )
    for (const s of scores) {
      expect(s.anomalies).toBe(2)
      expect(s.recall).toBe(1)
    }
  })
})
