/**
 * The exemptions of the observability test of kernel-methods: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['klmsAlgorithm', 2, 0, 1, 0],
    ['klmsAlgorithm:quantised', 2, 0, 1, 0],
    ['kernelPerceptronAlgorithm', 2, 0, 1, 0],
    ['kernelPerceptronAlgorithm:projectron', 2, 0, 1, 0],
    ['kernelPassiveAggressiveAlgorithm', 2, 0, 1, 0],
    ['krlsAlgorithm', 2, 0, 1, 0],
    ['krlsAlgorithm:sliding-window', 2, 0, 1, 0],
    ['normaAlgorithm', 2, 0, 1, 0],
    ['kernelPlsAlgorithm', 1, 0, 0, 0],
    ['mklAlgorithm', 2, 0, 1, 0],
    ['approximateKernelRidge', 3, 0, 0, 1],
    ['approximateKernelRidge:lbfgs', 3, 0, 0, 1],
    ['kernelLogisticRegression', 3, 0, 0, 1],
    ['kernelLogisticRegression:lbfgs', 3, 0, 0, 1],
    ['lssvm', 3, 0, 0, 1],
    ['lssvm:lbfgs', 3, 0, 0, 1],
    ['kernelRidgeClassifier', 3, 0, 0, 1],
    ['kernelExpectileRegression', 3, 0, 0, 1],
    ['kernelExpectileRegression:lbfgs', 3, 0, 0, 1],
    ['importVectorMachine', 1, 0, 0, 1],
    ['kernelRidge', 2, 0, 0, 1],
    ['kernelPlsRegression', 1, 0, 0, 1],
    ['krls', 2, 0, 1, 1],
    ['norma', 2, 0, 1, 1],
    ['klms', 2, 0, 1, 1],
    ['qklms', 2, 0, 1, 1],
    ['kernelPerceptron', 2, 0, 1, 1],
    ['kernelPassiveAggressive', 2, 0, 1, 1],
    ['kernelQuantileRegression', 2, 0, 1, 0],
    ['tuneKernelRidge', 2, 0, 2, 0],
    ['fitMultipleKernel', 2, 0, 1, 0],
    ['steinGoodnessOfFit', 0, 0, 0, 0],
  ],
}
