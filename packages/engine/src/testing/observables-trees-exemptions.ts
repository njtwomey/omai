/**
 * The exemptions of the observability test of trees: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['growTreeAlgorithm', 2, 0, 2, 3],
    ['growTreeAlgorithm:regression', 2, 0, 2, 3],
    ['hoeffdingTreeAlgorithm', 1, 0, 0, 1],
    ['classicTreeAlgorithm', 0, 0, 0, 1],
    ['classicTreeAlgorithm:chaid', 0, 0, 0, 2],
    ['obliqueGrowAlgorithm', 2, 0, 0, 0],
    ['weakestLinkAlgorithm', 1, 0, 0, 1],
    ['reducedErrorAlgorithm', 1, 0, 0, 1],
    ['softTreeAlgorithm', 2, 0, 2, 0],
    ['bayesGrowAlgorithm', 1, 0, 0, 0],
    ['streamAlgorithm', 0, 0, 1, 0],
    ['treeSampler', 1, 0, 0, 0],
    ['classicTreeClassifier', 0, 0, 0, 3],
    ['decisionTreeClassifier', 2, 0, 2, 4],
    ['decisionTreeRegressor', 2, 0, 2, 4],
    ['extraTreeClassifier', 2, 0, 2, 4],
    ['extraTreeRegressor', 2, 0, 2, 4],
    ['hoeffdingTreeClassifier', 1, 0, 0, 2],
    ['obliqueTreeClassifier', 2, 0, 0, 1],
    ['obliqueTreeRegressor', 2, 0, 0, 1],
    ['softTreeClassifier', 2, 0, 2, 1],
    ['softTreeRegressor', 2, 0, 2, 1],
    ['growTree', 2, 0, 2, 3],
    ['costComplexityPath', 1, 0, 0, 1],
    ['pruneTree', 1, 0, 0, 1],
    ['reducedErrorPrune', 1, 0, 0, 1],
    ['growBayesTree', 1, 0, 0, 0],
    ['sampleTrees', 1, 0, 0, 0],
  ],
}
