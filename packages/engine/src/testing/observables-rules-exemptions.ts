/**
 * The exemptions of the observability test of rules: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['coveringAlgorithm', 1, 0, 0, 1],
    ['coveringAlgorithm:prism', 1, 0, 0, 1],
    ['ripperAlgorithm', 2, 2, 0, 1],
    ['oneRAlgorithm', 2, 0, 0, 1],
    ['decisionTableAlgorithm', 1, 0, 0, 1],
    ['corelsAlgorithm', 2, 0, 0, 1],
    ['bayesianRuleListAlgorithm', 2, 0, 0, 1],
    ['cn2Classifier', 2, 0, 0, 2],
    ['prismClassifier', 2, 0, 0, 2],
    ['ripperClassifier', 3, 2, 0, 2],
    ['oneRClassifier', 4, 0, 0, 2],
    ['decisionTableClassifier', 2, 0, 0, 2],
    ['corelsClassifier', 4, 0, 0, 2],
    ['bayesianRuleListClassifier', 3, 0, 0, 2],
  ],
}
