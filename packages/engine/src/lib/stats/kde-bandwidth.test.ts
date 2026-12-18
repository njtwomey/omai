import { describe, expect, it } from 'vitest'
import { toArray, toFlat } from '../tensor/index.ts'
import { observedRun, runAlgorithm } from '../trace/index.ts'
import { gaussianKde } from './density.ts'
import { kdeBandwidthAlgorithm, kdeBandwidthChannels, kdeLeaveOneOut, kdeLogDensity, kdeRows } from './kde-bandwidth.ts'

const x = [
  [0, 0.1],
  [0.3, 0.2],
  [1, 1.2],
  [1.1, 0.9],
  [2, 2.2],
  [2.3, 1.9],
  [3, 3.1],
  [3.2, 2.8],
  [6, 0],
]

describe('kernel density bandwidth by leave-one-out likelihood', () => {
  it('agrees with the estimate refitted without each row', () => {
    const factor = 0.5
    const loo = toFlat(kdeLeaveOneOut(kdeRows(x), factor))
    const kde = gaussianKde(x, { bandwidth: factor })
    const own = toFlat(kde.logpdfLeaveOneOut())
    const bandwidthMatrix = toArray(kde.covariance) as number[][]
    x.forEach((row, i) => {
      const without = gaussianKde(
        x.filter((_, j) => j !== i),
        { bandwidthMatrix },
      )
      const direct = toFlat(without.logpdf([row]))[0] as number
      expect(loo[i] as number).toBeCloseTo(direct, 10)
      expect(own[i] as number).toBeCloseTo(direct, 10)
    })
  })

  it('gives the density of the estimate itself at new points', () => {
    const points = [
      [1, 1],
      [4, 1],
    ]
    const got = toFlat(kdeLogDensity(kdeRows(x), points, 0.6).logDensity)
    const expected = toFlat(gaussianKde(x, { bandwidth: 0.6 }).logpdf(points))
    for (let i = 0; i < points.length; i++) expect(got[i] as number).toBeCloseTo(expected[i] as number, 10)
  })

  it('ends at a factor no neighbour of which predicts the rows better', () => {
    const run = observedRun(
      kdeBandwidthAlgorithm(x),
      kdeBandwidthChannels,
      { criterion: true, logDensity: true },
      { maxSteps: 100 },
    )
    const { factor, criterion } = run.state
    const rows = kdeRows(x)
    for (const other of [factor * 0.98, factor * 1.02]) {
      const at = toFlat(kdeLeaveOneOut(rows, other)).reduce<number>((s, v) => s + (v as number), 0)
      expect(at).toBeLessThan(criterion)
    }
    const trace = toFlat(run.observed.criterion.values)
    for (let i = 1; i < trace.length; i++) expect(trace[i] as number).toBeGreaterThanOrEqual(trace[i - 1] as number)
    expect(gaussianKde(x, { bandwidth: 'cv-likelihood' }).factor).toBe(factor)
  })

  it('takes a rule in one step', () => {
    const run = runAlgorithm(kdeBandwidthAlgorithm(x, { bandwidth: 'scott' }), { maxSteps: 100 })
    expect(run.state.t).toBe(1)
    expect(run.state.factor).toBeCloseTo(9 ** (-1 / 6), 12)
  })
})
