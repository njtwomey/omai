/**
 * The exemptions of the observability test of explain: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['wachterAlgorithm', 4, 0, 1, 0],
    ['diverseCounterfactualsAlgorithm', 6, 0, 1, 0],
    ['faceCounterfactualAlgorithm', 1, 0, 3, 0],
    ['growingSpheresAlgorithm', 1, 0, 0, 0],
    ['prototypeCounterfactualAlgorithm', 4, 0, 1, 0],
    ['samplingShapleyAlgorithm', 0, 0, 3, 0],
    ['sageAlgorithm', 0, 0, 3, 0],
    ['dataShapleyAlgorithm', 0, 0, 3, 0],
    ['permutationImportanceAlgorithm', 1, 0, 0, 0],
    ['anchorsAlgorithm', 1, 0, 1, 0],
    ['trepanAlgorithm', 1, 0, 0, 0],
    ['randomisationTestAlgorithm', 0, 0, 2, 0],
    ['superpositionAlgorithm', 3, 0, 2, 0],
    ['saeAlgorithm', 7, 0, 2, 0],
    ['transcoderAlgorithm', 7, 0, 2, 0],
    ['crossLayerTranscoderAlgorithm', 7, 0, 0, 0],
    ['tunedLensAlgorithm', 3, 0, 3, 0],
    ['featureVisualisation', 4, 0, 2, 0],
    ['wachterCounterfactual', 4, 0, 1, 0],
    ['diverseCounterfactuals', 6, 0, 1, 0],
    ['faceCounterfactual', 1, 0, 3, 0],
    ['growingSpheres', 1, 0, 0, 0],
    ['pertinentNegative', 4, 0, 1, 0],
    ['pertinentPositive', 4, 0, 1, 0],
    ['prototypeCounterfactual', 4, 0, 1, 0],
    ['samplingShapley', 0, 0, 3, 0],
    ['sage', 0, 0, 3, 0],
    ['dataShapley', 0, 0, 3, 0],
    ['permutationImportance', 1, 0, 0, 0],
    ['anchors', 1, 0, 1, 0],
    ['trepan', 1, 0, 0, 0],
    ['superpositionToy', 3, 0, 2, 0],
    ['modelRandomisationTest', 0, 0, 2, 0],
    ['trainProbe', 3, 0, 2, 0],
    ['onlineCodelength', 0, 0, 0, 0],
  ],
}
