/**
 * The exemptions of the observability test of sketches: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['bloomFilterAlgorithm', 0, 0, 0, 0],
    ['countMinAlgorithm', 2, 0, 0, 0],
    ['cuckooFilterAlgorithm', 0, 0, 0, 0],
    ['cuckooFilterAlgorithm:full', 0, 0, 0, 0],
    ['gkSummaryAlgorithm', 1, 0, 1, 0],
    ['hyperLogLogAlgorithm', 1, 0, 1, 0],
    ['kllSketchAlgorithm', 1, 0, 1, 0],
    ['p2Algorithm', 1, 0, 1, 0],
    ['reservoirAlgorithm', 0, 0, 0, 0],
    ['skipListAlgorithm', 0, 0, 0, 0],
    ['spaceSavingAlgorithm', 1, 0, 0, 0],
  ],
}
