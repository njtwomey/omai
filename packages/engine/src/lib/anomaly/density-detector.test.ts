import { describe, expect, it } from 'vitest'
import { kdeBandwidthAlgorithm, kdeBandwidthChannels } from '../stats/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import { observedRun } from '../trace/index.ts'
import { kernelDensityDetector } from './density-detector.ts'

// Two tight clusters and, last, one row between them.
const x = [
  ...[0, 1, 2, 3, 4, 5, 6, 7].map((i) => [Math.cos(i) / 4, Math.sin(i) / 4]),
  ...[0, 1, 2, 3, 4, 5, 6, 7].map((i) => [4 + Math.cos(i) / 4, 4 + Math.sin(i) / 4]),
  [2, 2],
]

describe('kernel density detector', () => {
  it('flags the row between two clusters, which a distance from the mean would call typical', () => {
    const fitted = kernelDensityDetector({ bandwidth: 0.2, contamination: 0.06 }).fit({ x })
    const labels = toArray(fitted.predict(x)) as number[]
    const worst = fitted.trainingScores.indexOf(Math.max(...fitted.trainingScores))
    expect(worst).toBe(16)
    expect(labels.filter((l) => l === -1).length).toBeLessThanOrEqual(1)
    expect(
      toArray(
        fitted.predict([
          [0, 0],
          [2, 2.1],
        ]),
      ),
    ).toEqual([1, -1])
  })

  it('shares the density of a query among the rows near it', () => {
    const fitted = kernelDensityDetector({ bandwidth: 0.2 }).fit({ x })
    const shares = toFlat(fitted.shares([[0, 0]])) as ArrayLike<number>
    const total = (values: ArrayLike<number>) => Array.from(values).reduce((s, v) => s + v, 0)
    expect(total(shares)).toBeCloseTo(1, 12)
    expect(total(Array.from(shares).slice(0, 8))).toBeGreaterThan(0.999)
  })

  it('scores a training row without its own kernel unless told otherwise', () => {
    const out = kernelDensityDetector({ bandwidth: 0.2 }).fit({ x }).trainingScores
    const own = kernelDensityDetector({ bandwidth: 0.2, leaveOneOut: false }).fit({ x }).trainingScores
    for (let i = 0; i < x.length; i++) expect(out[i] as number).toBeGreaterThan(own[i] as number)
  })

  it('fits at the factor the watched search ends on', () => {
    const search = observedRun(kdeBandwidthAlgorithm(x), kdeBandwidthChannels, { factor: true }, { maxSteps: 100 })
    expect(kernelDensityDetector().fit({ x }).factor).toBeCloseTo(search.state.factor, 12)
  })
})
