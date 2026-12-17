/**
 * The exemptions of the observability test of survival: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['kaplanMeierAlgorithm', 0, 0, 0, 0],
    ['survivalForestAlgorithm', 0, 0, 0, 0],
    ['coxRegression', 3, 0, 2, 1],
    ['coxRegression:late', 3, 0, 2, 1],
    ['randomSurvivalForest', 0, 0, 0, 1],
    ['coxAlgorithm', 2, 0, 0, 0],
    ['aftAlgorithm', 2, 0, 0, 0],
    ['coxAlgorithm:gradient', 2, 0, 0, 0],
    ['coxPh', 2, 0, 0, 0],
    ['aft', 2, 0, 0, 0],
    ['coxPath', 1, 0, 0, 0],
    ['cvCoxPath', 2, 0, 0, 0],
    ['fineGray', 2, 0, 0, 0],
    ['discreteHazard', 2, 0, 0, 0],
  ],
}
