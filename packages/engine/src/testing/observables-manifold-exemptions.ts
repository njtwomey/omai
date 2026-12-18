/**
 * The exemptions of the observability test of manifold: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['smacofAlgorithm', 2, 0, 1, 0],
    ['perplexityCalibrationAlgorithm', 1, 0, 1, 0],
    ['smacofAlgorithm:nonmetric', 2, 0, 1, 0],
    ['classicalMdsAlgorithm', 0, 0, 1, 0],
    ['tsneAlgorithm', 2, 0, 1, 0],
    ['umapAlgorithm', 1, 0, 1, 0],
    ['pacmapAlgorithm', 2, 0, 1, 0],
    ['trimapAlgorithm', 3, 0, 1, 0],
    ['somAlgorithm', 1, 0, 2, 0],
    ['tsne', 2, 0, 2, 1],
    ['tsne:barnes-hut', 2, 0, 2, 1],
    ['umap', 1, 0, 3, 1],
    ['pacmap', 2, 0, 1, 1],
    ['trimap', 3, 0, 1, 1],
    ['mds', 2, 0, 1, 1],
    ['mds:classical', 1, 0, 1, 1],
    ['selfOrganisingMap', 1, 0, 2, 1],
    ['isomap', 0, 0, 0, 0],
    ['locallyLinearEmbedding', 0, 0, 0, 0],
    ['spectralEmbedding', 0, 0, 0, 0],
    ['diffusionMap', 0, 0, 0, 0],
  ],
}
