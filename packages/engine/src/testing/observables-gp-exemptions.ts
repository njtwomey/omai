/**
 * The exemptions of the observability test of gp: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['laplaceMarginal', 2, 0, 1, 0],
    ['epMarginal', 2, 0, 3, 0],
    ['laplaceAlgorithm', 2, 0, 1, 0],
    ['epAlgorithm', 2, 0, 3, 0],
    ['svgpAlgorithm', 3, 0, 3, 0],
    ['svgpAlgorithm:natural', 3, 0, 3, 0],
    ['heteroscedasticGpAlgorithm', 2, 0, 2, 0],
    ['heteroscedasticGp', 2, 0, 2, 1],
    ['multiFidelityGpAlgorithm', 2, 0, 1, 0],
    ['multiFidelityGp', 2, 0, 1, 1],
    ['gpRegression', 2, 0, 1, 1],
    ['gpRegression:held', 2, 0, 1, 1],
    ['gpClassifier', 2, 0, 2, 1],
    ['gpClassifier:ep', 2, 0, 2, 1],
    ['sparseGp', 2, 0, 2, 1],
    ['svgp', 3, 0, 3, 1],
    ['relevanceVectorMachine', 2, 0, 1, 1],
  ],
}
