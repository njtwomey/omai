import { expect } from 'vitest'
import { learnGolden, num } from '../../testing/learn.ts'
import { type Tensor, toFlat } from '../tensor/index.ts'
import {
  type CovarianceCandidate,
  covarianceSelectionEstimator,
  defaultCovarianceCandidates,
  selectCovariance,
} from './model-selection.ts'

// The candidates scikit-learn has, in the order of the oracle; the library's others have fixtures of their own.
const REFERENCE_NAMES = ['empirical', 'ledoit-wolf', 'oas']

learnGolden(
  'the covariance selection against scikit-learn held-out scores on interleaved folds',
  'covariance/model_selection',
  {
    selection: (inputs, p) => {
      const [x] = inputs as [Tensor]
      const candidates: CovarianceCandidate[] = defaultCovarianceCandidates().filter((c) =>
        REFERENCE_NAMES.includes(c.name),
      )
      const r = selectCovariance(x, candidates, { folds: num(p, 'folds') })
      return {
        foldScores: r.scores.map((s) => s.folds),
        means: r.scores.map((s) => s.mean),
        bestCovariance: r.covariance,
        bestLocation: r.location,
      }
    },
    estimator: (inputs, p) => {
      const [x] = inputs as [Tensor]
      const f = covarianceSelectionEstimator({ folds: num(p, 'folds') }).fit({ x })
      const named = (name: string): number => f.params.scores[f.params.candidates.indexOf(name)] ?? Number.NaN
      // The winner of all eight is the candidate with the greatest mean, and its covariance is the one exposed.
      const finite = f.params.scores.flatMap((s, i) => (s === null ? [] : [{ s, name: f.params.candidates[i] }]))
      const top = finite.reduce((a, b) => (b.s > a.s ? b : a))
      expect(f.params.selected).toBe(top.name)
      expect(toFlat(f.mahalanobis(x)).length).toBe(toFlat(x).length / f.params.location.length)
      return { means: REFERENCE_NAMES.map(named) }
    },
  },
)
