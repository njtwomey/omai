/**
 * The table of the observability test of covariance: one row per indexed algorithm and estimator, the other algorithms of
 * the area, and each function that runs one of them in a single call. The data are twenty rows of three normal draws and a
 * small correlation matrix; the failures hold an entry that is not a number. Not part of the public API:
 * `lib/covariance/observables.test.ts` reads it, with the exemptions beside it.
 */

import * as covariance from '../lib/covariance/index.ts'
import { key, normal } from '../lib/random/index.ts'
import { toArray } from '../lib/tensor/index.ts'
import {
  estimatorCase,
  failureFixture,
  type ObservableCase,
  pathCase,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'

const nan = Number.NaN

const x = toArray(normal(key(1), [20, 3])) as number[][]
const s = [
  [1, 0.5, 0.2],
  [0.5, 1, 0.3],
  [0.2, 0.3, 1],
]
const lostS = s.map((r, i) => (i === 0 ? [r[0] as number, nan, r[2] as number] : r))
const indefinite = [
  [1, 0.9, 0.2],
  [0.9, 1, 0.9],
  [0.2, 0.9, 1],
]
const data = { x }
const closed = 'a closed form: one step, nothing is minimised along it'
const grid = 'a search over a list: it ends when every entry has been scored'
const once = { skip: { 'R3.objective': closed, 'R3.stop': closed } }
const fixed = {
  plain: 'one call runs the fixed point: no session',
  skip: { 'R3.objective': 'a fixed-point iteration: no objective is computed' },
}
// Finite entries whose squares overflow: the input is accepted and the estimates leave the finite numbers.
const huge = x.map((r) => r.map((v) => v * 1e200))
const huber = { weight: (d2: number) => Math.min(1, 4 / d2) }

/**
 * The rows.
 *
 * @returns One case per method and configuration.
 */
export const cases: readonly ObservableCase[] = [
  solverCase('graphicalLassoAlgorithm', () => covariance.graphicalLassoAlgorithm(s, 0.1), {
    failure: failureFixture(() => covariance.graphicalLassoAlgorithm(lostS, 0.1)),
  }),
  simulationCase(
    'graphicalLassoSelectionAlgorithm',
    () => covariance.graphicalLassoSelectionAlgorithm(x, { method: 'ebic', alphas: 4 }),
    { steps: 30 },
  ),
  solverCase('adaptiveGraphicalLassoAlgorithm', () => covariance.adaptiveGraphicalLassoAlgorithm(s, 0.1), {
    failure: failureFixture(() => covariance.adaptiveGraphicalLassoAlgorithm(lostS, 0.1)),
  }),
  simulationCase('neighbourhoodSelectionAlgorithm', () => covariance.neighbourhoodSelectionAlgorithm(x)),
  simulationCase('climeAlgorithm', () => covariance.climeAlgorithm(s), {
    failure: failureFixture(() => covariance.climeAlgorithm(lostS)),
  }),
  solverCase('glassoNonparanormalAlgorithm', () => covariance.glassoNonparanormalAlgorithm(x, 0.1)),
  solverCase('nearestCorrelationAlgorithm', () => covariance.nearestCorrelationAlgorithm(indefinite), {
    steps: 200,
    failure: failureFixture(() => covariance.nearestCorrelationAlgorithm(lostS)),
  }),
  solverCase('cStepAlgorithm', () => covariance.cStepAlgorithm(x, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), {
    failure: failureFixture(() => covariance.cStepAlgorithm(huge, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])),
  }),
  solverCase('fastMcdAlgorithm', () => covariance.fastMcdAlgorithm(x, { nTrials: 5 }), {
    failure: failureFixture(() => covariance.fastMcdAlgorithm(huge, { nTrials: 5 })),
  }),
  solverCase('multivariateStudentTAlgorithm', () => covariance.multivariateStudentTAlgorithm(x), {
    failure: failureFixture(() => covariance.multivariateStudentTAlgorithm(huge)),
  }),
  simulationCase('shrinkageAlgorithm', () => covariance.shrinkageAlgorithm(x, { method: 'oas' }), {
    failure: failureFixture(() => covariance.shrinkageAlgorithm(huge, { method: 'oas' })),
  }),
  simulationCase('targetShrinkageAlgorithm', () => covariance.targetShrinkageAlgorithm(x), {
    failure: failureFixture(() => covariance.targetShrinkageAlgorithm(huge)),
  }),
  simulationCase('shrinkagePathAlgorithm', () => covariance.shrinkagePathAlgorithm(x, { intensities: [0, 0.5, 1] }), {
    failure: failureFixture(() => covariance.shrinkagePathAlgorithm(huge, { intensities: [0, 0.5, 1] })),
  }),
  simulationCase('spectralCleaningAlgorithm', () => covariance.spectralCleaningAlgorithm(x), {
    failure: failureFixture(() => covariance.spectralCleaningAlgorithm(huge)),
  }),
  simulationCase('poetAlgorithm', () => covariance.poetAlgorithm(x), {
    failure: failureFixture(() => covariance.poetAlgorithm(huge)),
  }),
  simulationCase('nonlinearShrinkageAlgorithm', () => covariance.nonlinearShrinkageAlgorithm(x), {
    failure: failureFixture(() => covariance.nonlinearShrinkageAlgorithm(huge)),
  }),
  simulationCase('selectCovarianceAlgorithm', () => covariance.selectCovarianceAlgorithm(x, undefined, { folds: 3 }), {
    steps: 20,
    failure: failureFixture(() => covariance.selectCovarianceAlgorithm(huge, undefined, { folds: 3 })),
  }),
  estimatorCase('covarianceEstimator', () => covariance.covarianceEstimator({ method: 'oas' }), data, once),
  estimatorCase('covarianceSelectionEstimator', () => covariance.covarianceSelectionEstimator({ folds: 4 }), data, {
    skip: { 'R3.objective': grid, 'R3.stop': grid },
  }),
  estimatorCase('ellipticEnvelope', () => covariance.ellipticEnvelope({ nTrials: 5 }), data),
  estimatorCase(
    'ellipticEnvelope:ledoit-wolf',
    () => covariance.ellipticEnvelope({ method: 'ledoit-wolf' }),
    data,
    once,
  ),
  estimatorCase('graphicalLassoEstimator', () => covariance.graphicalLassoEstimator({ alpha: 0.05 }), data),
  estimatorCase('graphicalLassoSelectionEstimator', () => covariance.graphicalLassoSelectionEstimator(), data, {
    steps: 40,
    skip: { 'R3.objective': grid, 'R3.stop': grid },
  }),
  estimatorCase('minCovDet', () => covariance.minCovDet({ nTrials: 5 }), data),
  estimatorCase('mEstimatorScatterEstimator', () => covariance.mEstimatorScatterEstimator(huber), data, fixed),
  estimatorCase('tylerScatterEstimator', () => covariance.tylerScatterEstimator(), data, fixed),
  estimatorCase('multivariateStudentTEstimator', () => covariance.multivariateStudentTEstimator(), data),
  estimatorCase('nonlinearShrinkageEstimator', () => covariance.nonlinearShrinkageEstimator(), data, once),
  estimatorCase('poetEstimator', () => covariance.poetEstimator(), data, once),
  estimatorCase('spectralCleaningEstimator', () => covariance.spectralCleaningEstimator(), data, once),
  estimatorCase('targetShrinkageEstimator', () => covariance.targetShrinkageEstimator(), data, once),
  pathCase('graphicalLasso', (tracer, policy) => covariance.graphicalLasso(s, 0.1, { tracer, policy })),
  pathCase('adaptiveGraphicalLasso', (tracer, policy) => covariance.adaptiveGraphicalLasso(s, 0.1, { tracer, policy })),
  pathCase('neighbourhoodSelection', (tracer, policy) => covariance.neighbourhoodSelection(x, { tracer, policy })),
  pathCase('clime', (tracer, policy) => covariance.clime(s, { tracer, policy })),
  pathCase('glassoNonparanormal', (tracer, policy) => covariance.glassoNonparanormal(x, 0.1, { tracer, policy })),
  pathCase('nearestCorrelation', (tracer, policy) => covariance.nearestCorrelation(indefinite, { tracer, policy })),
  pathCase('nearestCovariance', (tracer, policy) =>
    covariance.nearestCovariance(indefinite, { method: 'nearest', tracer, policy }),
  ),
  pathCase('selectGraphicalLassoPenalty', (tracer, policy) =>
    covariance.selectGraphicalLassoPenalty(x, { method: 'ebic', alphas: 4, tracer, policy }),
  ),
  pathCase('shrinkagePath', (tracer, policy) =>
    covariance.shrinkagePath(x, { intensities: [0, 0.5, 1], tracer, policy }),
  ),
  pathCase('selectCovariance', (tracer, policy) =>
    covariance.selectCovariance(x, undefined, { folds: 3, tracer, policy }),
  ),
  pathCase('tylerScatter', (tracer, policy) => covariance.tylerScatter(x, { tracer, policy })),
  pathCase('mEstimatorScatter', (tracer, policy) => covariance.mEstimatorScatter(x, { ...huber, tracer, policy })),
]

/** Indexed algorithms and estimators of the area that no row covers, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {}
