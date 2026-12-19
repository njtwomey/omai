/**
 * Every covariance estimator, held to the channels it lists (`testing/channels.ts`): one row per model. The parts each
 * feature adds must add up to the squared Mahalanobis distance.
 */

import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels } from '../../testing/channels.ts'
import { indexedMethods } from '../../testing/observables.ts'
import { key, normal } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import type { Stepped } from '../trace/index.ts'
import * as covariance from './index.ts'

const x = toArray(normal(key(1), [20, 3])) as number[][]
const queries = toArray(normal(key(2), [5, 3])) as number[][]

const row = (name: string, make: () => unknown, answers: Record<string, string> = {}): ChannelRow => ({
  name,
  make,
  data: { x },
  queries,
  answers: { mahalanobis: 'mahalanobis', ...answers },
  sums: [{ contributions: 'query/contributions', score: 'mahalanobis', intercept: () => 0 }],
})

const outlier = { predicted: 'predict', scores: 'anomalyScores' }

const ROWS: readonly ChannelRow[] = [
  row('covarianceEstimator', () => covariance.covarianceEstimator({ method: 'oas' })),
  row('covarianceSelectionEstimator', () => covariance.covarianceSelectionEstimator({ folds: 4 })),
  row('ellipticEnvelope', () => covariance.ellipticEnvelope({ nTrials: 5 }), outlier),
  row('ellipticEnvelope', () => covariance.ellipticEnvelope({ method: 'ledoit-wolf' }), outlier),
  row('mEstimatorScatterEstimator', () => covariance.mEstimatorScatterEstimator({ weight: covariance.huberWeight(2) })),
  row('graphicalLassoEstimator', () => covariance.graphicalLassoEstimator({ alpha: 0.05 })),
  row('graphicalLassoSelectionEstimator', () => covariance.graphicalLassoSelectionEstimator()),
  row('minCovDet', () => covariance.minCovDet({ nTrials: 5 })),
  row('multivariateStudentTEstimator', () => covariance.multivariateStudentTEstimator({ maxIterations: 50 })),
  row('nonlinearShrinkageEstimator', () => covariance.nonlinearShrinkageEstimator()),
  row('poetEstimator', () => covariance.poetEstimator()),
  row('spectralCleaningEstimator', () => covariance.spectralCleaningEstimator()),
  row('targetShrinkageEstimator', () => covariance.targetShrinkageEstimator()),
  row('tylerScatterEstimator', () => covariance.tylerScatterEstimator()),
]

describeChannels(ROWS)

it('has a row for every indexed estimator', () => {
  // The two scatter estimators are plain functions that return the fit.
  const plain = ['mEstimatorScatter', 'tylerScatter']
  const made = covariance as unknown as Readonly<Record<string, unknown>>
  const estimators = indexedMethods('covariance').filter(
    (name) => made[name] !== undefined && !name.endsWith('Algorithm') && !plain.includes(name),
  )
  expect([...new Set(ROWS.map((r) => r.name))].sort()).toEqual(estimators)
})

describe('what a covariance estimator records', () => {
  it('records the support of the concentration steps as row numbers', () => {
    const fitted = covariance
      .minCovDet({ nTrials: 5 })
      .withObservables({ fit: { 'solver/subset': true } })
      .fit({ x })
    const subsets = fitted.observed['solver/subset'].values
    expect(subsets.at(-1)?.dtype).toBe('int32')
  })

  it('records how far the log-determinant fell in each concentration step', () => {
    const fitted = covariance
      .minCovDet({ nTrials: 5 })
      .withObservables({ fit: { 'solver/change': true } })
      .fit({ x })
    const falls = toFlat(fitted.observed['solver/change'].values)
    expect(falls.length).toBeGreaterThan(0)
    // A step that changes nothing may come out below zero by rounding.
    expect(falls.every((v) => v > -1e-12)).toBe(true)
  })
})

describe('the row weights of a robust scatter', () => {
  const data = { x: [...x, [6, -5, 4]] }
  const lastOf = (series: Stepped<readonly Tensor[]>): number[] => toFlat(series.values.at(-1) as Tensor) as number[]

  it('are Huber weights of the distances under the fitted scatter', () => {
    const weight = covariance.huberWeight(2)
    const fitted = covariance
      .mEstimatorScatterEstimator({ weight })
      .withObservables({ fit: { 'solver/weights': true } })
      .fit(data)
    const weights = lastOf(fitted.observed['solver/weights'])
    const expected = (toFlat(fitted.mahalanobis(data.x)) as number[]).map(weight)
    for (const [i, w] of weights.entries()) expect(w).toBeCloseTo(expected[i] as number, 8)
    expect(weights.at(-1)).toBeLessThan(0.5)
  })

  it('are inverse to the distances for Tyler, and 0 for a row at the location', () => {
    const fitted = covariance
      .tylerScatterEstimator({ location: x[0] as number[] })
      .withObservables({ fit: { 'solver/weights': true } })
      .fit(data)
    const weights = lastOf(fitted.observed['solver/weights'])
    const distances = toFlat(fitted.mahalanobis(data.x)) as number[]
    expect(weights[0]).toBe(0)
    const products = weights.slice(1).map((w, i) => w * (distances[i + 1] as number))
    for (const v of products) expect(v / (products[0] as number)).toBeCloseTo(1, 8)
  })
})
