/**
 * The exemptions of the observability test of cluster: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [
    {
      rule: 'R3.objective',
      why: 'day one: no metric carries the quantity objective (O-F02)',
      cases: ['affinityPropagation', 'spectralBiclustering'],
    },
    {
      rule: 'R3.stop',
      why: 'day one: no metric carries the quantity stationarity or change (O-F02)',
      cases: [
        'pamAlgorithm',
        'kernelKMeans',
        'copKMeans',
        'kMedoids',
        'meanShift',
        'affinityPropagation',
        'spectralBiclustering',
      ],
    },
    {
      rule: 'R4.end',
      why: 'day one: the run leaves no end event on the tape (O-F04, O-F05)',
      cases: ['kmeansElbow', 'gapStatistic', 'stabilityIndex', 'clusterwiseStability'],
    },
    {
      rule: 'R4.reason',
      why: 'day one: a run that did not converge ends with no reason (O-F01)',
      cases: ['agglomerativeAlgorithm', 'bisectingKMeans', 'dbscan', 'optics', 'agglomerativeClustering', 'birch'],
    },
    {
      rule: 'R7.budget',
      why: 'day one: a run that ran out of its budget ends with no reason (O-F01)',
      cases: ['bisectingKMeans'],
    },
    {
      rule: 'R7.failure',
      why: 'day one: the failure fixture does not end diverged or failed with a reason (O-F08)',
      cases: [
        'lloydAlgorithm',
        'miniBatchKMeansAlgorithm',
        'pamAlgorithm',
        'claraAlgorithm',
        'agglomerativeAlgorithm',
        'kMeans',
        'miniBatchKMeans',
        'elkanKMeans',
        'copKMeans',
        'fuzzyCMeans',
        'kMedoids',
      ],
    },
  ],
  floors: [
    ['lloydAlgorithm', 1, 0, 2, 0],
    ['miniBatchKMeansAlgorithm', 1, 0, 2, 0],
    ['pamAlgorithm', 1, 0, 2, 0],
    ['claraAlgorithm', 1, 0, 2, 0],
    ['agglomerativeAlgorithm', 0, 0, 2, 0],
    ['bistochasticNormalizeAlgorithm', 1, 0, 1, 0],
    ['kMeans', 1, 0, 2, 1],
    ['miniBatchKMeans', 1, 0, 2, 1],
    ['elkanKMeans', 1, 0, 3, 1],
    ['bisectingKMeans', 1, 0, 2, 1],
    ['kernelKMeans', 1, 0, 1, 1],
    ['copKMeans', 1, 0, 2, 1],
    ['fuzzyCMeans', 1, 0, 2, 1],
    ['kMedoids', 1, 0, 2, 1],
    ['dbscan', 0, 0, 1, 1],
    ['optics', 0, 0, 2, 1],
    ['hdbscanEstimator', 0, 0, 2, 1],
    ['hdbscanClustering', 0, 0, 2, 1],
    ['meanShift', 0, 0, 1, 1],
    ['agglomerativeClustering', 0, 0, 2, 1],
    ['birch', 0, 0, 1, 1],
    ['affinityPropagation', 0, 0, 1, 1],
    ['spectralClustering', 1, 0, 2, 1],
    ['spectralCoclustering', 1, 0, 2, 1],
    ['spectralBiclustering', 2, 0, 2, 1],
    ['kmeansElbow', 0, 0, 0, 0],
    ['gapStatistic', 0, 0, 0, 0],
    ['stabilityIndex', 0, 0, 0, 0],
    ['clusterwiseStability', 0, 0, 0, 0],
  ],
}
