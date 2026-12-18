/**
 * The table of the observability test of anomaly: one row per indexed algorithm and estimator and the exported stepped
 * algorithms. The data are thirty rows of two features, two of them far from the rest; the failures are rows so large that
 * their squared distances overflow. Not part of the public API: `lib/anomaly/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import * as A from '../lib/anomaly/index.ts'
import { mlp } from '../lib/nn/index.ts'
import { key } from '../lib/random/index.ts'
import { add, arange, cos, greater, mul, sin, stack, where } from '../lib/tensor/index.ts'
import { arimaForecaster } from '../lib/timeseries/index.ts'
import {
  estimatorCase,
  failureFixture,
  type ObservableCase,
  onlineCase,
  solverCase,
  trainerCase,
} from '../lib/trace/index.ts'

const i = arange(30)
const far = where(greater(i, 27), 8, 0)
const x = stack([add(sin(mul(i, 1.3)), far), add(cos(mul(i, 0.7)), far)], 1)
const data = { x }
const series = { x: add(sin(mul(i, 0.6)), mul(far, 0.25)) }
const huge = mul(x, 1e200)

// Detectors score rows against one another: there is no objective and nothing stops on a test.
const scored = { R3: 'it scores rows by a fixed computation or a set number of trees: nothing is optimised' }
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
    randomSteps: true,
    steps: 5,
    skip: scored,
  }),
  solverCase(
    'extendedIsolationForestAlgorithm',
    () => A.extendedIsolationForestAlgorithm(x, { nEstimators: 5, maxSamples: 16 }),
    { randomSteps: true, steps: 5, skip: scored },
  ),
  estimatorCase('localOutlierFactor', () => A.localOutlierFactor({ nNeighbors: 5 }), data, { steps: 3, skip: scored }),
  estimatorCase('connectivityOutlierFactor', () => A.connectivityOutlierFactor({ nNeighbors: 5 }), data, {
    steps: 3,
    skip: scored,
  }),
  estimatorCase('knnDetector', () => A.knnDetector({ nNeighbors: 5 }), data, { steps: 2, skip: scored }),
  estimatorCase('isolationForest', () => A.isolationForest({ nEstimators: 5, maxSamples: 16 }), data, {
    randomSteps: true,
    steps: 5,
    skip: scored,
  }),
  estimatorCase('extendedIsolationForest', () => A.extendedIsolationForest({ nEstimators: 5 }), data, {
    randomSteps: true,
    steps: 5,
    skip: scored,
  }),
  estimatorCase('kernelDensityDetector', () => A.kernelDensityDetector(), data, { steps: 3, skip: scored }),
  estimatorCase('pcaDetector', () => A.pcaDetector({ nComponents: 1 }), data, closed('one eigendecomposition')),
  estimatorCase('hbos', () => A.hbos(), data, closed('a histogram per feature')),
  estimatorCase('ecod', () => A.ecod(), data, closed('the empirical tail probabilities of each feature')),
  estimatorCase('copod', () => A.copod(), data, closed('the empirical tail probabilities of each feature')),
  trainerCase(
    'deepSvddAlgorithm',
    () => A.deepSvddAlgorithm(x, { model: mlp([2, 4, 2], { key: key(0), bias: false }), epochs: 6, batchSize: 10 }),
    { steps: 6, failure: failureFixture(() => A.deepSvddAlgorithm(huge, { model: mlp([2, 1]), epochs: 6 })) },
  ),
  estimatorCase('deepSvdd', () => A.deepSvdd({ hidden: [4], epochs: 6 }), data, { randomSteps: true, steps: 6 }),
  estimatorCase('autoencoderDetector', () => A.autoencoderDetector({ code: 1, hidden: [4], epochs: 6 }), data, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 6,
  }),
  onlineCase('halfSpaceTreesAlgorithm', () => A.halfSpaceTreesAlgorithm(x, { trees: 5, height: 4, window: 10 }), {
    steps: 30,
    skip: scored,
  }),
  estimatorCase('halfSpaceTrees', () => A.halfSpaceTrees({ trees: 5, height: 4, window: 10 }), data, {
    startOnly: true,
    steps: 30,
    skip: scored,
  }),
  estimatorCase(
    'forecastResidualDetector',
    () => A.forecastResidualDetector(arimaForecaster({ order: [1, 0, 0] })),
    series,
    { steps: 6 },
  ),
  estimatorCase('matrixProfileDetector', () => A.matrixProfileDetector({ window: 6 }), series, {
    steps: 10,
    skip: scored,
  }),
  estimatorCase('changePointDetector', () => A.changePointDetector({ delay: 3 }), series, { steps: 30, skip: scored }),
  solverCase(
    'compareDetectorsAlgorithm',
    () => A.compareDetectorsAlgorithm({ ecod: A.ecod(), hbos: A.hbos() }, { x, y: greater(i, 27) }),
    {
      skip: {
        'R3.objective': 'it judges detectors in turn: it has no objective',
        'R3.stop': 'it judges every detector: there is no distance to its end',
      },
    },
  ),
]

/** Indexed methods of anomaly with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
