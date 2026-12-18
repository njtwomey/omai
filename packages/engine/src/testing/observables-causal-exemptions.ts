/**
 * The exemptions of the observability test of causal: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['causalForestAlgorithm', 0, 0, 0, 0],
    ['doubleMachineLearningAlgorithm', 1, 0, 0, 0],
    ['placeboInSpaceAlgorithm', 0, 0, 0, 0],
    ['entropyBalancingAlgorithm', 2, 0, 0, 0],
    ['policyTreeAlgorithm', 1, 0, 2, 0],
    ['causalPolicyTree', 1, 0, 4, 1],
    ['policyTree', 1, 0, 2, 0],
    ['causalForest', 0, 0, 0, 0],
    ['doubleMachineLearning', 1, 0, 0, 0],
    ['placeboInSpace', 0, 0, 0, 0],
    ['entropyBalancing', 2, 0, 0, 0],
    ['tmle', 2, 0, 0, 0],
  ],
}
