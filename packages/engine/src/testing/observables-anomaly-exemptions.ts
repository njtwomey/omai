/**
 * The exemptions of the observability test of anomaly: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [
    {
      rule: 'R14',
      why: 'D1 (F1): fitAlgorithm draws its minibatch order and dropout from the key the estimator was made with, which a fork on another seed keeps',
      cases: ['deepSvdd'],
    },
  ],
  bases: [
    {
      rule: 'R14',
      base: 'observableTrainer',
      why: 'D1 (F1): the trainer base makes fitAlgorithm with a key from make(), and its minibatch order and dropout come from that key, which a fork on another seed keeps',
    },
  ],
  floors: [
    ['lofAlgorithm', 0, 0, 3, 0],
    ['cofAlgorithm', 0, 0, 2, 0],
    ['knnAlgorithm', 0, 0, 1, 0],
    ['isolationForestAlgorithm', 1, 0, 2, 0],
    ['extendedIsolationForestAlgorithm', 1, 0, 2, 0],
    ['localOutlierFactor', 0, 0, 3, 1],
    ['connectivityOutlierFactor', 0, 0, 2, 1],
    ['knnDetector', 0, 0, 1, 1],
    ['isolationForest', 2, 0, 2, 1],
    ['extendedIsolationForest', 2, 0, 2, 1],
    ['kernelDensityDetector', 2, 0, 1, 1],
    ['pcaDetector', 0, 0, 0, 0],
    ['hbos', 0, 0, 0, 0],
    ['ecod', 0, 0, 0, 0],
    ['copod', 0, 0, 0, 0],
    ['deepSvddAlgorithm', 5, 0, 7, 0],
    ['deepSvdd', 5, 0, 7, 1],
    ['autoencoderDetector', 4, 0, 14, 3],
    ['halfSpaceTreesAlgorithm', 0, 0, 0, 0],
    ['halfSpaceTrees', 0, 0, 0, 1],
    ['forecastResidualDetector', 3, 0, 2, 1],
    ['matrixProfileDetector', 0, 0, 0, 1],
    ['changePointDetector', 0, 0, 0, 1],
    ['compareDetectorsAlgorithm', 6, 0, 5, 0],
  ],
}
