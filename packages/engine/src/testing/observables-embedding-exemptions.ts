/**
 * The exemptions of the observability test of embedding: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['gloveAdaGradAlgorithm', 2, 0, 0, 0],
    ['word2vecSgdAlgorithm', 2, 0, 0, 0],
    ['trainGlove', 2, 0, 0, 0],
    ['trainWord2vec', 2, 0, 0, 0],
    ['trainKg', 2, 0, 2, 0],
    ['node2vec', 2, 0, 0, 1],
    ['hyperbolicEmbedding', 1, 0, 1, 1],
    ['poincareAlgorithm', 1, 0, 0, 0],
    ['node2vecEmbedding', 2, 0, 0, 0],
    ['poincareEmbedding', 1, 0, 0, 0],
  ],
}
