/**
 * The exemptions of the observability test of covariance: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['graphicalLassoAlgorithm', 2, 0, 2, 0],
    ['graphicalLassoSelectionAlgorithm', 1, 0, 1, 0],
    ['adaptiveGraphicalLassoAlgorithm', 2, 0, 2, 0],
    ['neighbourhoodSelectionAlgorithm', 0, 0, 1, 0],
    ['climeAlgorithm', 1, 0, 1, 0],
    ['glassoNonparanormalAlgorithm', 2, 0, 2, 0],
    ['nearestCorrelationAlgorithm', 3, 0, 2, 0],
    ['cStepAlgorithm', 2, 0, 1, 0],
    ['fastMcdAlgorithm', 2, 0, 1, 0],
    ['multivariateStudentTAlgorithm', 2, 0, 3, 0],
    ['shrinkageAlgorithm', 0, 0, 2, 0],
    ['targetShrinkageAlgorithm', 0, 0, 2, 0],
    ['shrinkagePathAlgorithm', 2, 0, 1, 0],
    ['spectralCleaningAlgorithm', 1, 0, 2, 0],
    ['poetAlgorithm', 0, 0, 1, 0],
    ['nonlinearShrinkageAlgorithm', 1, 0, 4, 0],
    ['selectCovarianceAlgorithm', 2, 0, 1, 0],
    ['covarianceEstimator', 0, 0, 2, 1],
    ['covarianceSelectionEstimator', 2, 0, 1, 1],
    ['ellipticEnvelope', 2, 0, 1, 1],
    ['ellipticEnvelope:ledoit-wolf', 0, 0, 1, 1],
    ['graphicalLassoEstimator', 2, 0, 2, 1],
    ['graphicalLassoSelectionEstimator', 1, 0, 1, 1],
    ['minCovDet', 2, 0, 1, 1],
    ['mEstimatorScatterEstimator', 1, 0, 1, 0],
    ['tylerScatterEstimator', 1, 0, 1, 0],
    ['multivariateStudentTEstimator', 2, 0, 3, 1],
    ['nonlinearShrinkageEstimator', 1, 0, 4, 1],
    ['poetEstimator', 0, 0, 1, 1],
    ['spectralCleaningEstimator', 1, 0, 2, 1],
    ['targetShrinkageEstimator', 0, 0, 2, 1],
    ['graphicalLasso', 2, 0, 2, 0],
    ['adaptiveGraphicalLasso', 2, 0, 2, 0],
    ['neighbourhoodSelection', 0, 0, 1, 0],
    ['clime', 1, 0, 1, 0],
    ['glassoNonparanormal', 2, 0, 2, 0],
    ['nearestCorrelation', 3, 0, 2, 0],
    ['nearestCovariance', 3, 0, 2, 0],
    ['selectGraphicalLassoPenalty', 1, 0, 1, 0],
    ['shrinkagePath', 2, 0, 1, 0],
    ['selectCovariance', 2, 0, 1, 0],
    ['tylerScatter', 1, 0, 1, 0],
    ['mEstimatorScatter', 1, 0, 1, 0],
  ],
}
