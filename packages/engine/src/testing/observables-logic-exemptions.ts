/**
 * The exemptions of the observability test of logic: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['diffIlpAlgorithm', 3, 0, 1, 0],
    ['fuzzyTheoryAlgorithm', 3, 0, 2, 0],
    ['ntpAlgorithm', 4, 0, 1, 0],
    ['mlnPseudoLikelihoodAlgorithm', 2, 0, 1, 0],
    ['mlnPerceptronAlgorithm', 1, 0, 2, 0],
    ['probLogEmAlgorithm', 1, 0, 1, 0],
    ['hingeMrfAdmmAlgorithm', 3, 0, 1, 0],
    ['softLogicWeightsAlgorithm', 1, 0, 1, 0],
    ['maxsatAlgorithm', 1, 0, 0, 2],
    ['foilAlgorithm:stuck', 0, 0, 0, 3],
    ['metagolAlgorithm:failed', 0, 0, 0, 1],
    ['learnFromFailuresAlgorithm:failed', 0, 0, 0, 1],
    ['resolutionAlgorithm:capped', 0, 0, 0, 3],
    ['alcTableauAlgorithm', 0, 0, 0, 1],
    ['cdclAlgorithm', 0, 0, 1, 6],
    ['cdclAlgorithm:unsatisfiable', 0, 0, 1, 6],
    ['datalogAlgorithm', 0, 0, 0, 1],
    ['datalogAlgorithm:capped', 0, 0, 0, 1],
    ['dpllAlgorithm', 0, 0, 0, 6],
    ['dpllAlgorithm:capped', 0, 0, 0, 6],
    ['evidenceAlgorithm', 0, 0, 0, 1],
    ['groundedAlgorithm', 0, 0, 0, 1],
    ['mlnGibbsAlgorithm', 1, 0, 3, 0],
    ['mlnMcSatAlgorithm', 1, 0, 3, 0],
    ['productionSystemAlgorithm', 0, 0, 0, 1],
    ['quineMcCluskeyAlgorithm', 0, 0, 0, 0],
    ['resolutionAlgorithm', 0, 0, 0, 3],
    ['resolutionAlgorithm:saturated', 0, 0, 0, 3],
    ['sampleSatAlgorithm', 1, 0, 1, 0],
    ['sampleSatAlgorithm:unsatisfiable', 1, 0, 1, 0],
    ['sldAlgorithm', 0, 0, 0, 8],
    ['sldAlgorithm:error', 0, 0, 0, 8],
    ['stableModelsAlgorithm', 0, 0, 0, 1],
    ['unificationAlgorithm', 0, 0, 0, 3],
    ['unificationAlgorithm:clash', 0, 0, 0, 3],
    ['unifyAlgorithm', 0, 0, 0, 1],
    ['unifyAlgorithm:clash', 0, 0, 0, 1],
    ['walksatAlgorithm', 1, 0, 0, 2],
    ['walksatAlgorithm:unsatisfiable', 1, 0, 0, 2],
    ['candidateEliminationAlgorithm', 0, 0, 0, 1],
    ['findSAlgorithm', 0, 0, 0, 1],
    ['foilAlgorithm', 0, 0, 0, 3],
    ['learnFromFailuresAlgorithm', 0, 0, 0, 1],
    ['metagolAlgorithm', 0, 0, 0, 1],
    ['progolAlgorithm', 0, 0, 0, 3],
  ],
}
