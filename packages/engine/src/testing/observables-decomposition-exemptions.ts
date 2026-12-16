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
      rule: 'R2.direction',
      why: 'day one: an objective or stationarity scalar has no direction (O-F09)',
      cases: ['ojaPca', 'robustPca', 'convolutionalDictionaryMethod'],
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
    {
      rule: 'R4.end',
      why: 'day one: the run leaves no end event on the tape (O-F04, O-F05)',
      cases: ['randomProjection', 'sparseCoder', 'plsSvd', 'pcr', 'reducedRankRegression'],
    },
    {
      rule: 'R4.reason',
      why: 'day one: a run that did not converge ends with no reason (O-F01)',
      cases: [
        'pcaSvdAlgorithm',
        'powerPcaAlgorithm',
        'truncatedSvdAlgorithm',
        'plsAlgorithm',
        'fastIcaDeflationAlgorithm',
        'pca',
        'incrementalPca',
        'sparsePca',
        'truncatedSvd',
        'ojaPca',
        'plsRegression',
        'plsCanonical',
        'cca',
      ],
    },
    {
      rule: 'R7.budget',
      why: 'day one: a run that ran out of its budget ends with no reason (O-F01)',
      cases: [
        'pcaSvdAlgorithm',
        'powerPcaAlgorithm',
        'truncatedSvdAlgorithm',
        'plsAlgorithm',
        'fastIcaDeflationAlgorithm',
        'pca',
        'sparsePca',
        'truncatedSvd',
        'plsRegression',
        'plsCanonical',
        'cca',
      ],
    },
    {
      rule: 'R7.failure',
      why: 'day one: the failure fixture does not end diverged or failed with a reason (O-F08)',
      cases: [
        'pcaSvdAlgorithm',
        'powerPcaAlgorithm',
        'truncatedSvdAlgorithm',
        'miniBatchNmfAlgorithm',
        'pca',
        'truncatedSvd',
        'factorAnalysis',
        'nmf',
        'miniBatchNmf',
      ],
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
    ['ojaPca', 0, 0, 1, 1],
    ['factorAnalysis', 1, 0, 1, 1],
    ['robustPca', 0, 0, 2, 1],
    ['randomProjection', 0, 0, 0, 0],
    ['fastIca', 0, 0, 1, 1],
    ['nmf', 1, 0, 2, 1],
    ['miniBatchNmf', 1, 0, 2, 1],
    ['latentDirichletAllocation', 2, 0, 2, 1],
    ['dictionaryLearning', 2, 0, 2, 1],
    ['miniBatchDictionaryLearning', 2, 0, 2, 1],
    ['sparseCoder', 0, 0, 0, 0],
    ['convolutionalDictionaryMethod', 0, 0, 0, 0],
    ['plsRegression', 0, 0, 1, 1],
    ['plsCanonical', 0, 0, 1, 1],
    ['cca', 0, 0, 1, 1],
    ['plsSvd', 0, 0, 0, 0],
    ['pcr', 0, 0, 0, 0],
    ['reducedRankRegression', 0, 0, 0, 0],
  ],
}
