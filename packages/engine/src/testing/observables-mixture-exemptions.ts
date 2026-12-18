/**
 * The exemptions of the observability test of mixture: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['gaussianEmAlgorithm', 2, 0, 4, 0],
    ['variationalMixtureAlgorithm', 2, 0, 4, 0],
    ['mixtureOfExpertsAlgorithm', 2, 0, 4, 0],
    ['dpMixtureAlgorithm', 1, 0, 1, 0],
    ['dirichletProcessMixture', 1, 0, 1, 1],
    ['mixtureDiscriminantAlgorithm', 2, 0, 4, 0],
    ['mixtureDiscriminant', 2, 0, 4, 1],
    ['clusterThenLabelAlgorithm', 4, 0, 6, 0],
    ['clusterThenLabelClassifier', 4, 0, 6, 1],
    ['semiSupervisedEmAlgorithm', 2, 0, 4, 0],
    ['semiSupervisedMixture', 2, 0, 4, 1],
    ['gaussianMixture', 2, 0, 4, 1],
    ['gaussianMixture:diag', 2, 0, 4, 1],
    ['bayesianGaussianMixture', 2, 0, 4, 1],
  ],
}
