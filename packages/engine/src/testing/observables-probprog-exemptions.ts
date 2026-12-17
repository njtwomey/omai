/**
 * The exemptions of the observability test of probprog: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['initialParamsAlgorithm', 1, 0, 0, 0],
    ['abcSmcAlgorithm', 1, 0, 0, 0],
    ['emAlgorithm', 2, 0, 0, 0],
    ['gibbsAlgorithm', 0, 0, 0, 0],
    ['inferDiscreteAlgorithm', 0, 0, 0, 0],
    ['particleFilterAlgorithm', 0, 0, 0, 0],
    ['mcmcAlgorithm', 1, 0, 4, 0],
    ['rwmMethod', 1, 0, 9, 1],
    ['malaMethod', 1, 0, 9, 1],
    ['barkerMethod', 1, 0, 9, 1],
    ['hmcMethod', 1, 0, 9, 1],
    ['sliceMethod', 1, 0, 9, 1],
    ['ellipticalSliceMethod', 1, 0, 9, 1],
    ['sgldMethod', 1, 0, 9, 1],
    ['sghmcMethod', 1, 0, 9, 1],
    ['mclmcMethod', 1, 0, 9, 1],
    ['nutsMethod', 1, 0, 9, 1],
    ['cheesMethod', 1, 0, 10, 1],
    ['aiesMethod', 1, 0, 9, 1],
    ['ensembleSliceMethod', 1, 0, 10, 1],
    ['temperingMethod', 1, 0, 13, 1],
    ['gibbsMethod', 1, 0, 1, 0],
    ['hybridMethod', 0, 0, 5, 0],
    ['abcRejectionMethod', 0, 0, 0, 0],
    ['abcSmcMethod', 2, 0, 1, 0],
    ['importanceMethod', 1, 0, 0, 0],
    ['temperedSmcMethod', 1, 0, 1, 0],
    ['particleFilterMethod', 0, 0, 0, 0],
    ['nestedMethod', 4, 0, 1, 0],
    ['steppingStoneMethod', 2, 0, 0, 0],
    ['thermodynamicIntegrationMethod', 2, 0, 0, 0],
    ['bridgeSamplingMethod', 3, 0, 0, 0],
    ['importanceEvidenceMethod', 4, 0, 0, 0],
    ['stateSpaceFilterMethod', 1, 0, 4, 0],
    ['pmmhMethod', 1, 0, 1, 0],
    ['particleGibbsMethod', 1, 0, 2, 0],
    ['conjugateMethod', 0, 0, 0, 0],
    ['gaussianMethod', 0, 0, 0, 0],
    ['enumerationMethod', 0, 0, 0, 0],
    ['chainMethod', 0, 0, 0, 0],
    ['emMethod', 2, 0, 1, 0],
    ['epSpecMethod', 2, 0, 0, 2],
    ['vmpSpecMethod', 2, 0, 0, 2],
    ['bpSpecMethod', 2, 0, 0, 2],
    ['epGridMethod', 0, 0, 0, 0],
    ['epMultiStartMethod', 0, 0, 0, 0],
    ['bayesianGamMethod', 1, 0, 9, 1],
    ['sbcMethod', 0, 0, 0, 0],
  ],
}
