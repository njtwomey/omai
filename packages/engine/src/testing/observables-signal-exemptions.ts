/**
 * The exemptions of the observability test of signal: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['adaptiveFilterAlgorithm:lms', 0, 0, 1, 0],
    ['adaptiveFilterAlgorithm:rls', 0, 0, 1, 0],
    ['dtwAlgorithm', 1, 0, 2, 0],
    ['emdAlgorithm', 2, 0, 3, 0],
    ['eemdAlgorithm', 2, 0, 1, 0],
    ['ceemdanAlgorithm', 1, 0, 2, 0],
    ['vmdAlgorithm', 1, 0, 1, 0],
    ['hornSchunckAlgorithm', 1, 0, 0, 0],
    ['lttbAlgorithm', 1, 0, 2, 0],
    ['watershedAlgorithm', 0, 0, 2, 0],
    ['felzenszwalbAlgorithm', 0, 0, 1, 0],
    ['adaptiveFilter', 0, 0, 1, 0],
    ['vmd', 1, 0, 1, 0],
    ['hornSchunck', 1, 0, 0, 0],
  ],
}
