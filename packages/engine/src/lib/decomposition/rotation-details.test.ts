import { describe, expect, it } from 'vitest'
import { rotateLoadings, rotationCriterion } from './probabilistic.ts'

const loadings = [
  [0.8, 0.4],
  [0.7, 0.5],
  [0.3, -0.6],
  [0.2, -0.7],
  [0.6, 0.1],
]

const times = (a: readonly (readonly number[])[], r: readonly (readonly number[])[]) =>
  a.map((row) => (r[0] ?? []).map((_, j) => row.reduce((s, v, l) => s + v * (r[l]?.[j] ?? 0), 0)))

describe('rotateLoadings details', () => {
  for (const algorithm of ['svd', 'pairwise'] as const)
    for (const normalise of [false, true])
      it(`returns an orthogonal rotation that gives the loadings (${algorithm}, normalise ${normalise})`, () => {
        const d = rotateLoadings(loadings, 'varimax', { algorithm, normalise, returnDetails: true })
        expect(d.loadings).toEqual(rotateLoadings(loadings, 'varimax', { algorithm, normalise }))
        times(loadings, d.rotation).forEach((row, i) => {
          row.forEach((v, j) => {
            expect(v).toBeCloseTo(d.loadings[i]?.[j] ?? Number.NaN, 12)
          })
        })
        const gram = times(
          (d.rotation[0] ?? []).map((_, j) => d.rotation.map((row) => row[j] ?? 0)),
          d.rotation,
        )
        gram.forEach((row, i) => {
          row.forEach((v, j) => {
            expect(v).toBeCloseTo(i === j ? 1 : 0, 12)
          })
        })
        expect(d.criterion).toBe(rotationCriterion(d.loadings))
        expect(d.iterations).toBeGreaterThan(0)
      })

  it('raises the criterion of the normalised rows when normalising', () => {
    const unit = (a: readonly (readonly number[])[]) => a.map((r) => r.map((v) => v / Math.hypot(...r)))
    const plain = rotateLoadings(loadings, 'varimax', { algorithm: 'pairwise' })
    const kaiser = rotateLoadings(loadings, 'varimax', { algorithm: 'pairwise', normalise: true })
    expect(rotationCriterion(unit(kaiser))).toBeGreaterThanOrEqual(rotationCriterion(unit(plain)) - 1e-12)
  })
})
