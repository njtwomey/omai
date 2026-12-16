/**
 * The exemptions of the observability test of timeseries: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [
    {
      rule: 'R1.never-emitted',
      why: 'day one: declared and never emitted (O-F06)',
      cases: ['nonlinearFilter', 'particleFilter'],
    },
    {
      rule: 'R1.schema',
      why: 'day one: the tape differs from the declaration, or there is none',
      cases: ['nonlinearFilter', 'particleFilter'],
    },
  ],
  floors: [
    ['bocpdDetector', 1, 0, 1, 1],
    ['nonlinearFilter', 3, 0, 12, 1],
    ['particleFilter', 3, 0, 8, 1],
    ['arOrderAlgorithm', 1, 0, 0, 0],
    ['cointegrationRankAlgorithm', 0, 0, 0, 0],
    ['cusumAlgorithm', 0, 0, 0, 0],
    ['pageHinkleyAlgorithm', 0, 0, 0, 0],
    ['etsAlgorithm', 1, 0, 1, 0],
    ['flossAlgorithm', 1, 0, 1, 0],
    ['garchFilterAlgorithm', 1, 0, 0, 0],
    ['innovationsAlgorithm', 1, 0, 1, 0],
    ['learnedShapeletsAlgorithm', 4, 0, 2, 0],
    ['mstumpAlgorithm', 0, 0, 1, 0],
    ['stampAlgorithm', 2, 0, 1, 0],
    ['stompAlgorithm', 2, 0, 1, 0],
    ['stumpAlgorithm', 2, 0, 1, 0],
    ['scrumpAlgorithm', 2, 0, 1, 0],
    ['stimpAlgorithm', 0, 0, 1, 0],
    ['stlAlgorithm', 1, 0, 2, 0],
    ['mstlAlgorithm', 1, 0, 1, 0],
    ['stumpiAlgorithm', 2, 0, 1, 0],
    ['vecmAlgorithm', 3, 0, 1, 0],
    ['vecmAlgorithm:lbfgs', 3, 0, 1, 0],
    ['shapeletDiscoveryAlgorithm', 3, 0, 0, 0],
    ['arimaFitAlgorithm', 3, 0, 2, 0],
    ['etsFitAlgorithm', 3, 0, 2, 0],
    ['garchFitAlgorithm', 3, 0, 2, 0],
    ['asymmetricFitAlgorithm', 4, 0, 1, 0],
    ['arimaFit', 3, 0, 2, 0],
    ['asymmetricFit', 4, 0, 1, 0],
    ['cusum', 0, 0, 0, 0],
    ['pageHinkley', 0, 0, 0, 0],
    ['etsFit', 3, 0, 2, 0],
    ['findShapelets', 3, 0, 0, 0],
    ['fitLearnedShapelets', 4, 0, 2, 0],
    ['garchFit', 3, 0, 2, 0],
    ['innovations', 1, 0, 1, 0],
    ['mstl', 1, 0, 1, 0],
    ['mstump', 0, 0, 1, 0],
    ['scrump', 2, 0, 1, 0],
    ['selectArOrder', 1, 0, 0, 0],
    ['selectCointegrationRank', 0, 0, 0, 0],
    ['stamp', 2, 0, 1, 0],
    ['stimp', 0, 0, 1, 0],
    ['stl', 1, 0, 2, 0],
    ['stomp', 2, 0, 1, 0],
    ['stump', 2, 0, 1, 0],
    ['vecmFit', 3, 0, 1, 0],
  ],
}
