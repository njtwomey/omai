import { describe, expect, it } from 'vitest'
import { rocAucScore } from '../metrics/index.ts'
import { variationalAutoencoder, vectorQuantisedAutoencoder } from '../networks/index.ts'
import { key, normal } from '../random/index.ts'
import { add, matmul, mean, mul, square, sub, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { autoencoderDetector, reconstructionDetector } from './autoencoder-detector.ts'
import { pcaDetector } from './pca-detector.ts'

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

describe('the autoencoder detector', () => {
  const { x, y } = lowRank()

  it('finds rows off the plane the others lie near, which distance from the mean does not', () => {
    const fitted = autoencoderDetector({ code: 2, hidden: [16], epochs: 100 }).fit({ x }, { key: key(0) })
    expect(auc(y, fromMean(x))).toBeLessThan(0.7)
    expect(auc(y, fitted.anomalyScores(x))).toBeGreaterThan(0.99)
  })

  it('scores as the PCA residual does when it is linear', () => {
    const rows = x.slice(0, 60)
    const linear = autoencoderDetector({ code: 2, hidden: [], solver: 'lbfgs', tol: 1e-10 }).fit(
      { x: rows },
      { key: key(0) },
    )
    const pca = pcaDetector({ nComponents: 2 }).withObservables({ predict: 'all' }).fit({ x: rows })
    const q = toFlat(pca.query(rows).observed['query/q'] as Tensor)
    const errors = toFlat(linear.anomalyScores(rows)).map((v) => v * 8)
    // L-BFGS stops on the relative reduction of the loss, which leaves the subspace this close to the principal one.
    for (const [i, v] of errors.entries()) expect(v).toBeCloseTo(q[i] as number, 3)
  })

  it('takes any autoencoder, and scores what the same autoencoder trained alone would miss', () => {
    for (const model of [
      variationalAutoencoder({ latent: 2, hidden: [8], epochs: 3 }),
      vectorQuantisedAutoencoder({ codes: 4, slots: 2, codeWidth: 2, hidden: [8], epochs: 3 }),
    ]) {
      const fitted = reconstructionDetector(model, { contamination: 0.05 }).fit({ x }, { key: key(1) })
      const alone = model.fit({ x }, { key: key(1) })
      const missed = mean(square(sub(x, alone.inverseTransform(alone.transform(x)))), 1) as Tensor
      expect(toFlat(fitted.anomalyScores(x))).toEqual(toFlat(missed).map((v) => expect.closeTo(v, 10)))
      expect(toFlat(fitted.predict(x)).filter((v) => v === -1).length).toBe(11)
    }
  })

  it('is stepped, with the scores of the training rows at every step', () => {
    const estimator = autoencoderDetector({ code: 2, epochs: 3, batchSize: 55 })
    const session = estimator.session({ x }, { key: key(0), logs: 'all' })
    session.advance()
    const scores = session.run().events.filter((e) => e.type === 'tensor' && e.name === 'detector/scores')
    expect(scores.length).toBeGreaterThan(1)
    const fitted = estimator.fit({ x }, { key: key(0) })
    expect(toFlat(session.fittedAt(12).anomalyScores(x))).toEqual(toFlat(fitted.anomalyScores(x)))
    const revived = estimator.revive(JSON.parse(JSON.stringify(fitted.params)))
    expect(toArray(revived.predict(x))).toEqual(toArray(fitted.predict(x)))
  })
})
