/**
 * The exemptions of the observability test of worlds: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['caveAlgorithm', 0, 0, 1, 0],
    ['mazeAlgorithm', 1, 0, 1, 0],
    ['mazeAlgorithm:prim', 1, 0, 1, 0],
    ['mazeAlgorithm:kruskal', 1, 0, 1, 0],
    ['mazeAlgorithm:wilson', 1, 0, 1, 0],
    ['mazeAlgorithm:aldousBroder', 1, 0, 1, 0],
    ['mazeAlgorithm:eller', 1, 0, 1, 0],
    ['mazeAlgorithm:binaryTree', 1, 0, 1, 0],
    ['mazeAlgorithm:sidewinder', 1, 0, 1, 0],
    ['mazeAlgorithm:division', 1, 0, 1, 0],
    ['cave', 0, 0, 1, 0],
    ['generateMaze', 1, 0, 1, 0],
  ],
}
