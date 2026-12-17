/**
 * The table of the observability test of anomaly: one row per indexed algorithm and estimator and the exported stepped
 * algorithms. The data are thirty rows of two features, two of them far from the rest; the failures are rows so large that
 * their squared distances overflow. Not part of the public API: `lib/anomaly/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import * as A from '../lib/anomaly/index.ts'
import { add, arange, cos, greater, mul, sin, stack, where } from '../lib/tensor/index.ts'
import { estimatorCase, failureFixture, type ObservableCase, solverCase } from '../lib/trace/index.ts'

const i = arange(30)
const far = where(greater(i, 27), 8, 0)
const x = stack([add(sin(mul(i, 1.3)), far), add(cos(mul(i, 0.7)), far)], 1)
const data = { x }
const huge = mul(x, 1e200)

// Detectors score rows against one another: there is no objective and nothing stops on a test.
const scored = { R3: 'it scores rows by a fixed computation or a set number of trees: nothing is optimised' }
// The base declares `solver/trees` beside `forest/trees`, which reads the same observation (and so for the change).
const forest = {
  ...scored,
  'R1.never-emitted': 'the forest paths read the same observations as solver/trees and solver/scoreChange',
}
const closed = (what: string) => ({ plain: `${what}: it has no steps of its own`, skip: scored })

/** The cases of anomaly. */
export const cases: readonly ObservableCase[] = [
  solverCase('lofAlgorithm', () => A.lofAlgorithm(x, { nNeighbors: 5 }), {
    steps: 3,
    skip: scored,
    failure: failureFixture(() => A.lofAlgorithm(huge, { nNeighbors: 5 })),
  }),
  solverCase('cofAlgorithm', () => A.cofAlgorithm(x, { nNeighbors: 5 }), {
    steps: 3,
    skip: scored,
    failure: failureFixture(() => A.cofAlgorithm(huge, { nNeighbors: 5 })),
  }),
  solverCase('knnAlgorithm', () => A.knnAlgorithm(x, { nNeighbors: 5 }), {
    steps: 2,
    skip: scored,
    failure: failureFixture(() => A.knnAlgorithm(huge, { nNeighbors: 5 })),
  }),
  solverCase('isolationForestAlgorithm', () => A.isolationForestAlgorithm(x, { nEstimators: 5, maxSamples: 16 }), {
    steps: 5,
    skip: scored,
  }),
  solverCase(
    'extendedIsolationForestAlgorithm',
    () => A.extendedIsolationForestAlgorithm(x, { nEstimators: 5, maxSamples: 16 }),
    { steps: 5, skip: scored },
  ),
  estimatorCase('localOutlierFactor', () => A.localOutlierFactor({ nNeighbors: 5 }), data, { steps: 3, skip: scored }),
  estimatorCase('connectivityOutlierFactor', () => A.connectivityOutlierFactor({ nNeighbors: 5 }), data, {
    steps: 3,
    skip: scored,
  }),
  estimatorCase('knnDetector', () => A.knnDetector({ nNeighbors: 5 }), data, { steps: 2, skip: scored }),
  estimatorCase('isolationForest', () => A.isolationForest({ nEstimators: 5, maxSamples: 16 }), data, {
    steps: 5,
    skip: forest,
  }),
  estimatorCase('extendedIsolationForest', () => A.extendedIsolationForest({ nEstimators: 5 }), data, {
    steps: 5,
    skip: forest,
  }),
  estimatorCase('pcaDetector', () => A.pcaDetector({ nComponents: 1 }), data, closed('one eigendecomposition')),
  estimatorCase('hbos', () => A.hbos(), data, closed('a histogram per feature')),
  estimatorCase('ecod', () => A.ecod(), data, closed('the empirical tail probabilities of each feature')),
  estimatorCase('copod', () => A.copod(), data, closed('the empirical tail probabilities of each feature')),
]

/** Indexed methods of anomaly with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
