/**
 * The exemptions of the observability test of fields: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [
    {
      rule: 'R11',
      why: 'D1 (F8): a module built without a key takes its weights from the process-wide counter, so two runs on one seed start from different weights',
      cases: ['fitNerfAlgorithm', 'fitNerf'],
    },
    {
      rule: 'R12',
      why: 'D1 (F8): a module built without a key takes its weights from the process-wide counter, so two runs on one seed start from different weights',
      cases: ['fitNerfAlgorithm'],
    },
  ],
  floors: [
    ['fitFieldAlgorithm', 4, 0, 0, 0],
    ['fitNerfAlgorithm', 4, 0, 0, 0],
    ['fitSplatsAlgorithm', 4, 0, 0, 0],
    ['fitSplatsAlgorithm:densify', 4, 0, 0, 0],
    ['fitFieldMethod', 4, 0, 0, 0],
    ['fitNerfMethod', 4, 0, 0, 0],
    ['fitSplatsMethod', 4, 0, 0, 0],
    ['fitField', 4, 0, 0, 0],
    ['fitNerf', 4, 0, 0, 0],
    ['fitSplats', 4, 0, 0, 0],
  ],
}
