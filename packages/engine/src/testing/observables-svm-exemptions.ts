/**
 * The exemptions of the observability test of svm: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['svc', 4, 0, 1, 2],
    ['svc:probability', 4, 0, 1, 2],
    ['svc:lbfgs', 4, 0, 1, 2],
    ['nuSvc', 4, 0, 1, 2],
    ['invCal', 4, 0, 1, 1],
    ['svr', 4, 0, 1, 1],
    ['svr:lbfgs', 4, 0, 1, 1],
    ['nuSvr', 4, 0, 1, 1],
    ['oneClassSvm', 4, 0, 1, 1],
    ['svdd', 4, 0, 1, 1],
    ['svdd:lbfgs', 4, 0, 1, 1],
    ['linearSvc', 3, 0, 1, 1],
    ['linearSvc:owlqn', 3, 0, 1, 1],
    ['linearSvc:lbfgs', 3, 0, 1, 1],
    ['linearSvr', 3, 0, 1, 1],
    ['linearSvr:lbfgs', 3, 0, 1, 1],
  ],
}
