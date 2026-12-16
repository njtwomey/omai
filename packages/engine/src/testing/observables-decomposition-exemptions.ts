/**
 * The exemptions of the observability test of decomposition: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [
    {
      rule: 'R1.schema',
      why: 'day one: the tape differs from the declaration, or there is none',
      cases: ['fastIcaDeflationAlgorithm'],
    },
    {
      rule: 'R3.objective',
      why: 'day one: no metric carries the quantity objective (O-F02)',
      cases: ['fastIcaDeflationAlgorithm', 'fastIca'],
    },
    {
      rule: 'R3.stop',
      why: 'day one: no metric carries the quantity stationarity or change (O-F02)',
      cases: ['ldaAlgorithm', 'factorAnalysis', 'nmf', 'latentDirichletAllocation'],
    },
  ],
  floors: [
    ['pcaSvdAlgorithm', 0, 0, 1, 0],
    ['powerPcaAlgorithm', 0, 0, 1, 0],
    ['truncatedSvdAlgorithm', 0, 0, 1, 0],
    ['plsAlgorithm', 0, 0, 1, 0],
    ['fastIcaDeflationAlgorithm', 0, 0, 1, 0],
    ['miniBatchNmfAlgorithm', 1, 0, 2, 0],
    ['ldaAlgorithm', 2, 0, 2, 0],
    ['pca', 0, 0, 1, 1],
    ['incrementalPca', 0, 0, 1, 1],
    ['sparsePca', 0, 0, 1, 1],
    ['truncatedSvd', 0, 0, 1, 1],
    ['probabilisticPca', 0, 0, 1, 1],
    ['ojaPca', 1, 0, 1, 1],
    ['factorAnalysis', 1, 0, 1, 1],
    ['robustPca', 1, 0, 2, 1],
    ['randomProjection', 0, 0, 0, 0],
    ['fastIca', 0, 0, 1, 1],
    ['nmf', 1, 0, 2, 1],
    ['miniBatchNmf', 1, 0, 2, 1],
    ['latentDirichletAllocation', 2, 0, 2, 1],
    ['dictionaryLearning', 2, 0, 2, 1],
    ['miniBatchDictionaryLearning', 2, 0, 2, 1],
    ['sparseCoder', 0, 0, 0, 0],
    ['convolutionalDictionaryMethod', 1, 0, 0, 0],
    ['plsRegression', 0, 0, 1, 1],
    ['plsCanonical', 0, 0, 1, 1],
    ['cca', 0, 0, 1, 1],
    ['plsSvd', 0, 0, 0, 0],
    ['pcr', 0, 0, 0, 0],
    ['reducedRankRegression', 0, 0, 0, 0],
  ],
}
