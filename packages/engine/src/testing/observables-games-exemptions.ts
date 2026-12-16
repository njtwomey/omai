/**
 * The exemptions of the observability test of games: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['replicatorDynamicsAlgorithm', 0, 0, 3, 0],
    ['asymmetricReplicatorDynamicsAlgorithm', 0, 0, 3, 0],
    ['projectedReplicatorDynamicsAlgorithm', 1, 0, 2, 0],
    ['sampledShapleyAlgorithm', 0, 0, 3, 0],
    ['fictitiousPlayAlgorithm', 1, 0, 2, 0],
    ['stochasticFictitiousPlayAlgorithm', 1, 0, 2, 0],
    ['bestResponseDynamicsAlgorithm', 0, 0, 0, 0],
    ['regretMatchingAlgorithm', 2, 0, 6, 0],
    ['multiplicativeWeightsAlgorithm', 2, 0, 6, 0],
    ['psroAlgorithm', 1, 0, 1, 0],
    ['mccfrAlgorithm', 2, 0, 2, 0],
    ['cfrAlgorithm', 2, 0, 2, 0],
    ['iteratedEliminationAlgorithm', 0, 0, 2, 0],
    ['lemkeHowsonAlgorithm', 0, 0, 2, 1],
    ['replicatorDynamics', 0, 0, 3, 0],
    ['asymmetricReplicatorDynamics', 0, 0, 3, 0],
    ['projectedReplicatorDynamics', 1, 0, 2, 0],
    ['sampledShapley', 0, 0, 3, 0],
    ['fictitiousPlay', 1, 0, 2, 0],
    ['stochasticFictitiousPlay', 1, 0, 2, 0],
    ['bestResponseDynamics', 0, 0, 0, 0],
    ['regretMatching', 2, 0, 6, 0],
    ['multiplicativeWeights', 2, 0, 6, 0],
    ['psro', 1, 0, 1, 0],
    ['mccfr', 2, 0, 2, 0],
    ['cfr', 2, 0, 2, 0],
    ['iteratedElimination', 0, 0, 2, 0],
    ['lemkeHowson', 0, 0, 2, 1],
  ],
}
