/**
 * The exemptions of the observability test of sampling: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['samplerAlgorithm', 2, 0, 1, 0],
    ['samplerAlgorithm:nuts', 2, 0, 1, 0],
    ['rejectionAlgorithm', 1, 0, 1, 0],
    ['adaptiveRejectionAlgorithm', 1, 0, 2, 0],
    ['ratioOfUniformsAlgorithm', 1, 0, 2, 0],
    ['aisAlgorithm', 2, 0, 1, 0],
    ['smcAlgorithm', 1, 0, 1, 0],
    ['nestedAlgorithm', 4, 0, 1, 0],
    ['randomWalkAdaptationAlgorithm', 2, 0, 0, 0],
    ['windowAdaptationAlgorithm', 4, 0, 1, 2],
    ['windowAdaptationAlgorithm:nuts', 4, 0, 1, 2],
    ['mclmcAdaptationAlgorithm', 1, 0, 0, 0],
    ['cheesAdaptationAlgorithm', 2, 0, 0, 0],
    ['findReasonableStepSizeAlgorithm', 1, 0, 0, 0],
    ['svgdAlgorithm', 2, 0, 1, 0],
    ['varianceReductionAlgorithm', 4, 0, 0, 0],
    ['sampleChain', 2, 0, 1, 0],
    ['sampleChains', 0, 0, 0, 0],
    ['rejectionSample', 0, 0, 0, 0],
    ['adaptiveRejectionSample', 0, 0, 0, 0],
    ['ratioOfUniforms', 0, 0, 0, 0],
    ['annealedImportanceSampling', 0, 0, 0, 0],
    ['smcSampler', 1, 0, 1, 0],
    ['nestedSampler', 0, 0, 0, 0],
    ['svgd', 2, 0, 1, 0],
    ['findReasonableStepSize', 0, 0, 0, 0],
  ],
}
