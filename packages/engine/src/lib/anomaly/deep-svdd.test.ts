import { describe, expect, it } from 'vitest'
import { rocAucScore } from '../metrics/index.ts'
import { key, normal } from '../random/index.ts'
import { add, matmul, mul, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { deepSvdd } from './deep-svdd.ts'

/** Rows near a plane through the origin of eight dimensions, and twenty rows of the same size that are off it. */
function lowRank(n = 200): { readonly x: number[][]; readonly y: number[] } {
  const basis = normal(key(5), [2, 8])
  const inliers = add(matmul(normal(key(6), [n, 2]), basis), mul(normal(key(7), [n, 8]), 0.05))
  const size = Math.sqrt(toFlat(inliers as Tensor).reduce((a, v) => a + v * v, 0) / (n * 8))
  const off = toArray(mul(normal(key(8), [20, 8]), size)) as number[][]
  const x = [...(toArray(inliers) as number[][]), ...off]
  return { x, y: x.map((_, i) => (i < n ? 0 : 1)) }
}

/** The baseline: how far a row is from the mean row. */
function fromMean(x: readonly (readonly number[])[]): number[] {
  const centre = (x[0] as readonly number[]).map((_, j) => x.reduce((s, r) => s + (r[j] as number), 0) / x.length)
  return x.map((r) => Math.hypot(...r.map((v, j) => v - (centre[j] as number))))
}

const auc = (y: readonly number[], scores: Parameters<typeof rocAucScore>[1]): number =>
  rocAucScore(y, scores).estimate.value

describe('deep SVDD', () => {
  const { x, y } = lowRank()
  const knobs = { code: 4, learningRate: 3e-3 }

  it('finds rows off the plane the others lie near, which distance from the mean does not', () => {
    const trained = deepSvdd({ ...knobs, epochs: 100 }).fit({ x }, { key: key(0) })
    const barely = deepSvdd({ ...knobs, epochs: 1 }).fit({ x }, { key: key(0) })
    expect(auc(y, fromMean(x))).toBeLessThan(0.7)
    expect(auc(y, barely.anomalyScores(x))).toBeLessThan(0.8)
    expect(auc(y, trained.anomalyScores(x))).toBeGreaterThan(0.97)
    // The centre is kept off the origin in every coordinate.
    expect(Math.min(...trained.params.model.centre.map(Math.abs))).toBeGreaterThanOrEqual(0.1)
  })

  it('flags what is outside its sphere, about the share nu of the training rows', () => {
    const fitted = deepSvdd({ ...knobs, epochs: 60, objective: 'soft-boundary', nu: 0.2, threshold: 'radius' }).fit(
      { x },
      { key: key(0) },
    )
    expect(fitted.params.threshold).toBe(0)
    const flagged = toFlat(fitted.predict(x)).filter((v) => v === -1).length
    expect(flagged / x.length).toBeCloseTo(0.2, 1)
    expect(toFlat(fitted.anomalyScores(x)).filter((v) => v > 0).length).toBe(flagged)
  })

  it('refuses a radius without a soft boundary, and a share outside (0, 1]', () => {
    expect(() => deepSvdd({ threshold: 'radius' })).toThrow(/soft-boundary/)
    expect(() => deepSvdd({ objective: 'soft-boundary', nu: 0 }).fit({ x })).toThrow(/nu/)
    expect(() => deepSvdd({ contamination: 0.7 })).toThrow(/contamination/)
  })

  it('is stepped like its neighbours, and the fitted value at a step is a detector', () => {
    const estimator = deepSvdd({ ...knobs, epochs: 4, batchSize: 55 })
    const session = estimator.session({ x }, { key: key(0), logs: 'all' })
    session.advance()
    const fitted = estimator.fit({ x }, { key: key(0) })
    const last = session.fittedAt(16)
    expect(toFlat(last.anomalyScores(x))).toEqual(toFlat(fitted.anomalyScores(x)))
    expect(session.fittedAt(1).params.threshold).not.toBe(fitted.params.threshold)
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toFlat(revived.predict(x))).toEqual(toFlat(fitted.predict(x)))
  })

  it('shows where the network puts a query', () => {
    const fitted = deepSvdd({ epochs: 3 })
      .withObservables({ predict: 'all' })
      .fit({ x }, { key: key(0) })
    const q = fitted.query(x.slice(0, 3))
    const z = toArray(q.observed['query/embedding'] as Tensor) as number[][]
    const centre = fitted.params.model.centre
    const d2 = z.map((r) => r.reduce((s, v, j) => s + (v - (centre[j] as number)) ** 2, 0))
    expect(toFlat(q.observed['query/distance'] as Tensor)).toEqual(d2.map((v) => expect.closeTo(v, 12)))
    expect(toFlat(q.scores)).toEqual(toFlat(q.observed['query/distance'] as Tensor))
  })
})
