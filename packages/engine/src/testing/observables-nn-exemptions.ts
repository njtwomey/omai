/**
 * The exemptions of the observability test of nn: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [
    {
      rule: 'R3.objective',
      why: 'day one: no metric carries the quantity objective (O-F02)',
      cases: ['metaLearnAlgorithm'],
    },
  ],
  floors: [
    ['fitAlgorithm', 8, 0, 11, 0],
    ['fitAlgorithm:phases', 7, 0, 11, 0],
    ['alternatingAlgorithm', 2, 0, 0, 0],
    ['criticAlgorithm', 2, 0, 0, 0],
    ['ganAlgorithm', 0, 0, 2, 0],
    ['ganAlgorithm:penalties', 0, 0, 2, 0],
    ['cycleGanAlgorithm', 0, 0, 2, 0],
    ['cycleGanAlgorithm:identity', 0, 0, 2, 0],
    ['metaLearnAlgorithm', 3, 0, 0, 0],
    ['neuralProcessAlgorithm', 2, 0, 0, 0],
    ['truncatedBpttAlgorithm', 2, 0, 0, 0],
    ['pgdAlgorithm', 3, 0, 1, 0],
    ['carliniWagnerAlgorithm', 3, 0, 1, 0],
    ['deepFoolAlgorithm', 2, 0, 1, 0],
    ['squareAlgorithm', 3, 0, 1, 0],
    ['gptqAlgorithm', 2, 0, 1, 0],
    ['awqAlgorithm', 1, 0, 0, 0],
    ['iterativeMagnitudePruningAlgorithm', 1, 0, 1, 0],
    ['smoothingAlgorithm', 2, 0, 1, 0],
    ['ringAttentionAlgorithm', 0, 0, 1, 0],
    ['swagAlgorithm', 0, 0, 2, 0],
    ['lowRankFitAlgorithm', 3, 0, 1, 0],
    ['contrastiveDivergenceAlgorithm', 2, 0, 2, 0],
    ['hopfieldRecallAlgorithm', 3, 0, 1, 0],
    ['modernHopfieldAlgorithm', 3, 0, 1, 0],
    ['generationAlgorithm', 0, 3, 0, 0],
    ['decodingAlgorithm', 0, 3, 0, 0],
    ['decodingAlgorithm:sampled', 0, 3, 0, 0],
    ['beamSearchAlgorithm', 0, 0, 0, 0],
    ['speculativeAlgorithm', 0, 0, 0, 0],
    ['esnFit', 0, 0, 0, 0],
    ['lastLayerLaplace', 0, 0, 0, 0],
  ],
}
