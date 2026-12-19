/**
 * The exemptions of the observability test of rl: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['gittinsAlgorithm', 1, 0, 1, 0],
    ['gittinsIndicesAlgorithm', 1, 0, 3, 0],
    ['valueIterationAlgorithm', 2, 0, 1, 0],
    ['policyEvaluationAlgorithm', 1, 0, 1, 0],
    ['policyIterationAlgorithm', 2, 0, 1, 0],
    ['modifiedPolicyIterationAlgorithm', 3, 0, 1, 0],
    ['tabularFqeAlgorithm', 1, 0, 1, 0],
    ['fittedQEvaluationAlgorithm', 1, 0, 0, 0],
    ['fittedQIterationAlgorithm', 1, 0, 0, 0],
    ['pointBasedValueIterationAlgorithm', 2, 0, 2, 0],
    ['pomdpValueIterationAlgorithm', 2, 0, 2, 0],
    ['primalDualPolicyGradientAlgorithm', 5, 0, 1, 0],
    ['cemPlannerAlgorithm', 2, 0, 0, 0],
    ['rolloutAlgorithm', 0, 0, 0, 0],
    ['rolloutPlannerAlgorithm', 0, 0, 2, 0],
    ['mctsAlgorithm', 1, 0, 2, 1],
    ['treeSearch', 1, 0, 2, 1],
    ['trainingAlgorithm', 1, 0, 0, 1],
    ['valueIteration', 2, 0, 1, 0],
    ['policyEvaluation', 1, 0, 1, 0],
    ['policyIteration', 2, 0, 1, 0],
    ['pomdpValueIteration', 2, 0, 2, 0],
    ['pointBasedValueIteration', 2, 0, 2, 0],
    ['tabularFqe', 1, 0, 1, 0],
    ['fittedQIteration', 1, 0, 0, 0],
    ['fittedQEvaluation', 1, 0, 0, 0],
    ['mcts', 1, 0, 2, 1],
    ['rolloutPlanner', 0, 0, 2, 0],
    ['cem', 2, 0, 0, 0],
    ['evaluatePolicy', 0, 0, 0, 0],
    ['trainAgent', 1, 0, 0, 1],
  ],
}
