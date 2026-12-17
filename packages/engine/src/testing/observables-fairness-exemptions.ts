/**
 * The exemptions of the observability test of fairness: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['exponentiatedGradientAlgorithm', 3, 0, 0, 0],
    ['gridReductionAlgorithm', 3, 0, 0, 0],
    ['fairRepresentationAlgorithm', 3, 0, 1, 0],
    ['adversarialDebiasingAlgorithm', 2, 0, 2, 0],
    ['gerryFairAlgorithm', 2, 0, 3, 0],
    ['exponentiatedGradientReduction', 3, 0, 0, 0],
    ['gridReduction', 3, 0, 0, 0],
    ['learnFairRepresentation', 3, 0, 1, 0],
    ['prejudiceRemover', 2, 0, 2, 0],
    ['adversarialDebiasing', 2, 0, 2, 0],
    ['fairConstrainedLogistic', 2, 0, 2, 0],
    ['gerryFairClassifier', 2, 0, 3, 0],
    ['metaFairClassifier', 1, 0, 0, 0],
    ['rejectOptionClassification', 1, 0, 0, 0],
    ['optimiseThresholds', 1, 0, 0, 0],
  ],
}
