/**
 * The exemptions of the observability test of information: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['informationBottleneckAlgorithm', 4, 3, 1, 1],
    ['brojaAlgorithm', 5, 5, 1, 1],
    ['rateDistortionAlgorithm', 2, 2, 1, 0],
    ['blahutArimotoAlgorithm', 1, 3, 1, 0],
    ['beliefPropagationAlgorithm', 1, 0, 1, 0],
    ['agglomerativeBottleneckAlgorithm', 1, 3, 0, 1],
    ['arithmeticDecoderAlgorithm', 0, 0, 2, 0],
    ['arithmeticEncoderAlgorithm', 0, 2, 2, 1],
    ['bottleneckCurveAlgorithm', 0, 2, 2, 0],
    ['huffmanAlgorithm', 0, 0, 0, 0],
    ['lempelZivComplexityAlgorithm', 1, 0, 0, 0],
    ['lz77Algorithm', 1, 0, 0, 0],
    ['mdlSelectionAlgorithm', 1, 3, 1, 0],
    ['prefixEncoderAlgorithm', 0, 0, 1, 1],
    ['rangeDecoderAlgorithm', 0, 0, 2, 0],
    ['rangeEncoderAlgorithm', 0, 2, 2, 1],
    ['rsDecodeAlgorithm', 0, 0, 2, 0],
    ['rsDecodeAlgorithm:too many errors', 0, 0, 2, 0],
    ['viterbiAlgorithm', 1, 0, 1, 0],
  ],
}
