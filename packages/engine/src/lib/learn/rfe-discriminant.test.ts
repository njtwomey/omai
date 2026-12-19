import { describe, expect, it } from 'vitest'
import { discriminantAnalysis } from './discriminant.ts'
import { rfe } from './feature-selection-wrappers.ts'

// rfe wraps the linear discriminant by its coefficients, as scikit-learn's RFE uses LDA's coef_ (review P2-17); before,
// it threw "discriminant-analysis reports no featureImportances".
const x = [
  [0.1, 5.2, 0.3],
  [0.4, 4.1, 0.2],
  [0.2, 6.3, 0.9],
  [3.1, 5.0, 0.4],
  [2.9, 4.4, 0.8],
  [3.3, 6.1, 0.1],
  [0.3, 4.8, 0.6],
  [3.0, 5.6, 0.5],
]
const y = [0, 0, 0, 1, 1, 1, 0, 1]

describe('rfe over discriminantAnalysis', () => {
  it('keeps the feature that separates the classes', () => {
    const f = rfe({ estimator: discriminantAnalysis(), nFeaturesToSelect: 1 }).fit({ x, y })
    expect(f.support).toEqual([true, false, false])
  })

  it('reports two-class importances as the absolute difference of the class coefficients', () => {
    const f = discriminantAnalysis().fit({ x, y })
    const coef = f.params.coef
    const expected = (coef[1] ?? []).map((v, j) => Math.abs(v - (coef[0]?.[j] ?? 0)))
    const importances = f.featureImportances ?? []
    expect(importances.length).toBe(3)
    for (const [j, v] of importances.entries()) expect(v).toBeCloseTo(expected[j] ?? Number.NaN, 12)
  })

  it('refuses an unknown option, naming it', () => {
    expect(() => rfe({ estimator: discriminantAnalysis(), nFeatures: 1 } as never)).toThrow(/nFeatures/)
  })

  it('has no importances when each class has its own covariance', () => {
    expect(discriminantAnalysis({ covariance: 'class' }).fit({ x, y }).featureImportances).toBeUndefined()
  })
})
