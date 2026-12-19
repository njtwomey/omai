/**
 * The exemptions of the observability test of recommenders: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['slimAlgorithm', 2, 0, 1, 0],
    ['lightGcnAlgorithm', 2, 0, 3, 0],
    ['popularityRecommender', 0, 0, 1, 0],
    ['itemKnnRecommender', 0, 0, 1, 0],
    ['implicitAlsRecommender', 2, 0, 2, 1],
    ['userKnnRecommender', 0, 0, 2, 0],
    ['easeRecommender', 0, 0, 3, 0],
    ['slimRecommender', 2, 0, 1, 1],
    ['svdppRecommender', 2, 0, 5, 1],
    ['lightGcnRecommender', 2, 0, 3, 1],
  ],
}
