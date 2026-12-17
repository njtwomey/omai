/**
 * The exemptions of the observability test of graphics: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['pathTracerAlgorithm', 0, 0, 1, 0],
    ['raycastAlgorithm', 0, 0, 0, 1],
    ['whittedAlgorithm', 0, 0, 1, 0],
    ['pathTrace', 0, 0, 1, 0],
    ['castColumns', 0, 0, 0, 1],
    ['renderWhitted', 0, 0, 1, 0],
    ['progressiveRender', 0, 0, 1, 0],
  ],
}
