import { describe, expect, it } from 'vitest'
import { solve } from '../numerics/linalg/index.ts'
import { toFlat } from '../tensor/index.ts'
import { minimumVarianceWeights, portfolioRisk } from './portfolio.ts'

const weightsOf = (matrix: number[][]): number[] => {
  const w = minimumVarianceWeights(matrix)
  if (w === null) throw new Error('no weights')
  return toFlat(w)
}

const S = [
  [4, 1, 0.5],
  [1, 2, 0.3],
  [0.5, 0.3, 1],
]

describe('minimumVarianceWeights', () => {
  it('is the inverse covariance times ones over its sum, to the solve of the engine', () => {
    const w = weightsOf(S)
    const solved = toFlat(solve(S, [1, 1, 1]))
    const total = solved.reduce((a, b) => a + b, 0)
    for (let i = 0; i < 3; i++) expect(w[i]).toBeCloseTo((solved[i] ?? 0) / total, 12)
    expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 14)
  })

  it('weights uncorrelated assets by their inverse variances', () => {
    const w = weightsOf([
      [4, 0, 0],
      [0, 1, 0],
      [0, 0, 2],
    ])
    const inverse = [1 / 4, 1, 1 / 2]
    const total = inverse.reduce((a, b) => a + b, 0)
    for (let i = 0; i < 3; i++) expect(w[i]).toBeCloseTo((inverse[i] ?? 0) / total, 14)
  })

  it('has less risk than the equal-weight portfolio and than any perturbation of it', () => {
    const w = weightsOf(S)
    const best = portfolioRisk(w, S)
    expect(best).toBeLessThan(portfolioRisk([1 / 3, 1 / 3, 1 / 3], S))
    for (const d of [0.01, -0.01])
      expect(best).toBeLessThan(portfolioRisk([(w[0] ?? 0) + d, (w[1] ?? 0) - d, w[2] ?? 0], S))
  })

  it('is undefined for a singular or nearly singular matrix, and refuses a matrix that is not square', () => {
    expect(
      minimumVarianceWeights([
        [1, 1],
        [1, 1],
      ]),
    ).toBeNull()
    expect(
      minimumVarianceWeights([
        [1, 0.999999999999999],
        [0.999999999, 1],
      ]),
    ).toBeNull()
    expect(() => minimumVarianceWeights([[1, 2, 3]])).toThrow(/square/)
  })
})

describe('portfolioRisk', () => {
  it('is sqrt(w S w) as written out, and refuses weights of the wrong length', () => {
    const w = [0.2, 0.5, 0.3]
    let q = 0
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) q += (w[i] ?? 0) * (S[i]?.[j] ?? 0) * (w[j] ?? 0)
    expect(portfolioRisk(w, S)).toBeCloseTo(Math.sqrt(q), 14)
    expect(() => portfolioRisk([1, 0], S)).toThrow(/3 weights/)
  })
})
