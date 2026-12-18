/**
 * The exemptions of the observability test of cluster: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['lloydAlgorithm', 1, 0, 2, 0],
    ['miniBatchKMeansAlgorithm', 1, 0, 2, 0],
    ['pamAlgorithm', 2, 0, 2, 0],
    ['claraAlgorithm', 1, 0, 2, 0],
    ['kPrototypesAlgorithm', 2, 0, 2, 0],
    ['deepEmbeddedClusteringAlgorithm', 3, 0, 5, 0],
    ['consensusAlgorithm', 2, 0, 2, 0],
    ['sparseSubspaceAlgorithm', 4, 0, 1, 0],
    ['agglomerativeAlgorithm', 0, 0, 2, 0],
    ['bistochasticNormalizeAlgorithm', 1, 0, 1, 0],
    ['kMeans', 1, 0, 2, 1],
    ['miniBatchKMeans', 1, 0, 2, 1],
    ['elkanKMeans', 1, 0, 3, 1],
    ['bisectingKMeans', 1, 0, 2, 1],
    ['kernelKMeans', 2, 0, 1, 1],
    ['copKMeans', 2, 0, 2, 1],
    ['fuzzyCMeans', 1, 0, 2, 1],
    ['kPrototypes', 2, 0, 2, 1],
    ['kModes', 2, 0, 2, 1],
    ['consensusClustering', 2, 0, 2, 1],
    ['sparseSubspaceClustering', 4, 0, 1, 1],
    ['deepEmbeddedClustering', 3, 0, 5, 1],
    ['kMedoids', 2, 0, 2, 1],
    ['dbscan', 0, 0, 1, 1],
    ['optics', 0, 0, 4, 1],
    ['optics:xi', 0, 0, 4, 1],
    ['opticsXiAlgorithm', 0, 0, 1, 0],
    ['hdbscanEstimator', 0, 0, 2, 1],
    ['hdbscanClustering', 0, 0, 2, 1],
    ['meanShift', 1, 0, 1, 1],
    ['agglomerativeClustering', 0, 0, 2, 1],
    ['birch', 0, 0, 1, 1],
    ['affinityPropagation', 2, 0, 1, 1],
    ['spectralClustering', 1, 0, 2, 1],
    ['spectralCoclustering', 1, 0, 2, 1],
    ['spectralBiclustering', 4, 0, 2, 1],
    ['kmeansElbow', 1, 0, 0, 0],
    ['gapStatistic', 3, 0, 0, 0],
    ['consensusSweep', 2, 0, 0, 0],
    ['stabilityIndex', 1, 0, 0, 0],
    ['clusterwiseStability', 3, 0, 0, 0],
  ],
}
