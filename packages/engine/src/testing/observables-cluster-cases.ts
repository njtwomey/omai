/**
 * The table of the observability test of cluster: one row per indexed algorithm and estimator, each a small problem that runs
 * in a few milliseconds. The data are built with the tensor library: twelve points in three blobs (row i belongs to blob
 * i mod 3), and a block matrix of eight rows and six columns for the biclustering methods. Not part of the public API:
 * `lib/cluster/observables.test.ts` reads it, with the exemptions beside it.
 */

import { toRows } from '../lib/base/index.ts'
import * as C from '../lib/cluster/index.ts'
import { key } from '../lib/random/index.ts'
import {
  add,
  arange,
  cos,
  div,
  equal,
  floor,
  mod,
  mul,
  reshape,
  sin,
  stack,
  take,
  tensor,
  toFlat,
  where,
} from '../lib/tensor/index.ts'
import { estimatorCase, failureFixture, type ObservableCase, pathCase, solverCase } from '../lib/trace/index.ts'

// The data. Row i lies near the blob i mod 3: the blobs are 6 apart on the first axis and 4 on the second.
const N = 12
const i = arange(N)
const blob = mod(i, 3)
const blobs = stack([add(mul(blob, 6), mul(sin(mul(i, 5)), 0.6)), add(mul(blob, 4), mul(cos(mul(i, 3)), 0.6))], 1)
// Three starting centres that are all in the first blob (rows 0, 3 and 6), so that the fit has steps to take.
const start = toRows(toFlat(take(blobs, tensor([0, 3, 6]), 0)), 3, 2)
const points = { x: blobs }
// A matrix with a block structure for the biclustering methods: the rows and the columns of one parity are high together.
const rowIndex = reshape(arange(8), [8, 1])
const columnIndex = reshape(arange(6), [1, 6])
const checker = add(
  where(equal(mod(rowIndex, 2), mod(columnIndex, 2)), 9, 1),
  mul(sin(mul(rowIndex, columnIndex)), 0.3),
)
const blocks = { x: checker }
const positive = toRows(toFlat(add(mod(arange(12), 5), 1)), 4, 3)

// Mixed rows for k-prototypes (two numbers and a level) and rows of levels for k-modes.
const mixed = stack([add(mul(blob, 6), mul(sin(mul(i, 5)), 0.6)), add(mul(blob, 4), mul(cos(mul(i, 3)), 0.6)), blob], 1)
const levels = stack([blob, mod(add(blob, floor(div(i, 9))), 3), mod(i, 2)], 1)
// The failure fixtures: the same points scaled by 1e200, so that every squared distance overflows to infinity.
const hugeBlobs = mul(blobs, 1e200)
const hugeStart = toRows(toFlat(take(hugeBlobs, tensor([0, 3, 6]), 0)), 3, 2)

// Why a method has no objective or stop-test metric: the judgement of the audit, by group of methods.
const greedyHierarchy =
  'a greedy hierarchy or tree built one merge or insertion per step: it minimises nothing and has no stop test, it ends when every row is placed'
const graphExpansion = 'a graph expansion that visits every row once: it minimises nothing and has no stop test'
const densityTree = 'a tree built in phases (tree, condense, select, label): it minimises nothing and has no stop test'
const modeSeeking = 'mode seeking: the seeds climb a density that is never evaluated, so there is no objective value'
const scaling = 'a scaling of a matrix to equal row and column sums: it minimises nothing'
const fixedSamples = 'a fixed number of samples by design: there is no stop test'
const splitsToK = 'one split per step until the requested number of clusters is reached: there is no stop test'

/** The cases of cluster. */
export const cases: readonly ObservableCase[] = [
  // algorithms
  solverCase('lloydAlgorithm', () => C.lloydAlgorithm(blobs, start), {
    steps: 30,
    failure: failureFixture(() => C.lloydAlgorithm(hugeBlobs, hugeStart)),
  }),
  solverCase('miniBatchKMeansAlgorithm', () => C.miniBatchKMeansAlgorithm(blobs, start, 6), {
    randomSteps: true,
    steps: 10,
    failure: failureFixture(() => C.miniBatchKMeansAlgorithm(hugeBlobs, hugeStart, 6)),
  }),
  solverCase('pamAlgorithm', () => C.pamAlgorithm(blobs, { nClusters: 3 }), {
    steps: 20,
    failure: failureFixture(() => C.pamAlgorithm(hugeBlobs, { nClusters: 3 })),
  }),
  solverCase('claraAlgorithm', () => C.claraAlgorithm(blobs, { nClusters: 3, sampleSize: 6 }), {
    randomSteps: true,
    steps: 5,
    skip: { 'R3.stop': fixedSamples },
    failure: failureFixture(() => C.claraAlgorithm(hugeBlobs, { nClusters: 3, sampleSize: 6 })),
  }),
  solverCase(
    'kPrototypesAlgorithm',
    () => C.kPrototypesAlgorithm(mixed, { nClusters: 3, categorical: [2], init: [0, 3, 6] }),
    {
      steps: 20,
      failure: failureFixture(() => C.kPrototypesAlgorithm(hugeBlobs, { nClusters: 3, gamma: 1, init: [0, 3, 6] })),
    },
  ),
  solverCase(
    'deepEmbeddedClusteringAlgorithm',
    () => C.deepEmbeddedClusteringAlgorithm(blobs, { nClusters: 3, encoder: [8, 2], pretrain: 4, steps: 6 }),
    {
      startOnly: true,
      steps: 12,
      failure: failureFixture(() =>
        C.deepEmbeddedClusteringAlgorithm(hugeBlobs, { nClusters: 3, encoder: [8, 2], pretrain: 4, steps: 6 }),
      ),
    },
  ),
  solverCase('consensusAlgorithm', () => C.consensusAlgorithm(blobs, { nClusters: 3, runs: 6 }), {
    randomSteps: true,
    steps: 8,
    skip: {
      R3: 'resampling minimises nothing: it counts how often two rows share a cluster',
      R7: 'it counts labels, which stay finite whatever the rows hold, so there is no run that fails',
    },
  }),
  solverCase('sparseSubspaceAlgorithm', () => C.sparseSubspaceAlgorithm(mixed, { alpha: 20 }), {
    startOnly: true,
    steps: 30,
    failure: failureFixture(() => C.sparseSubspaceAlgorithm(hugeBlobs, { lambda: 1e10, normalise: false })),
  }),
  solverCase('agglomerativeAlgorithm', () => C.agglomerativeAlgorithm(blobs, { linkage: 'single' }), {
    steps: 20,
    skip: { R3: greedyHierarchy },
    failure: failureFixture(() => C.agglomerativeAlgorithm(hugeBlobs, { linkage: 'ward' })),
  }),
  solverCase('bistochasticNormalizeAlgorithm', () => C.bistochasticNormalizeAlgorithm(positive), {
    steps: 30,
    skip: { 'R3.objective': scaling },
  }),
  // estimators: k-means and its variants
  estimatorCase('kMeans', () => C.kMeans.with({ nClusters: 3, init: start }), points, {
    steps: 30,
    failure: failureFixture(() => C.lloydAlgorithm(hugeBlobs, hugeStart)),
  }),
  estimatorCase(
    'miniBatchKMeans',
    () => C.miniBatchKMeans.with({ nClusters: 3, init: start, batchSize: 6, maxIter: 8 }),
    points,
    {
      randomSteps: true,
      steps: 10,
      failure: failureFixture(() => C.miniBatchKMeansAlgorithm(hugeBlobs, hugeStart, 6)),
    },
  ),
  estimatorCase('elkanKMeans', () => C.elkanKMeans.with({ nClusters: 3, init: 'random' }), points, {
    startOnly: true,
    steps: 30,
    failure: failureFixture(() => C.elkanAlgorithm(hugeBlobs, hugeStart)),
  }),
  estimatorCase('bisectingKMeans', () => C.bisectingKMeans.with({ nClusters: 3 }), points, {
    randomSteps: true,
    steps: 10,
    skip: { 'R3.stop': splitsToK },
  }),
  estimatorCase('kernelKMeans', () => C.kernelKMeans.with({ nClusters: 3, gamma: 0.1, nInit: 1 }), points, {
    randomSteps: true,
    steps: 30,
  }),
  estimatorCase(
    'copKMeans',
    () => C.copKMeans.with({ nClusters: 3, mustLink: [[0, 3]], cannotLink: [[0, 1]] }),
    points,
    { randomSteps: true, steps: 30, failure: failureFixture(() => C.copKMeansAlgorithm(hugeBlobs, hugeStart, {})) },
  ),
  estimatorCase('fuzzyCMeans', () => C.fuzzyCMeans.with({ nClusters: 3 }), points, {
    startOnly: true,
    steps: 30,
    failure: failureFixture(() => C.fuzzyCMeansAlgorithm(hugeBlobs, hugeStart)),
  }),
  estimatorCase(
    'kPrototypes',
    () => C.kPrototypes.with({ nClusters: 3, categorical: [2], init: [0, 3, 6] }),
    {
      x: mixed,
    },
    {
      steps: 20,
      failure: failureFixture(() => C.kPrototypesAlgorithm(hugeBlobs, { nClusters: 3, gamma: 1, init: [0, 3, 6] })),
    },
  ),
  estimatorCase(
    'kModes',
    () => C.kModes.with({ nClusters: 3, init: [0, 3, 6] }),
    { x: levels },
    {
      steps: 20,
      skip: { R7: 'a mismatch count cannot overflow, so there is no run that fails' },
    },
  ),
  estimatorCase('consensusClustering', () => C.consensusClustering.with({ nClusters: 3, runs: 6 }), points, {
    randomSteps: true,
    steps: 8,
    skip: {
      R3: 'resampling minimises nothing: it counts how often two rows share a cluster',
      R7: 'it counts labels, which stay finite whatever the rows hold, so there is no run that fails',
    },
  }),
  estimatorCase('sparseSubspaceClustering', () => C.sparseSubspaceClustering.with({ nClusters: 3 }), points, {
    startOnly: true,
    steps: 30,
    failure: failureFixture(() => C.sparseSubspaceAlgorithm(hugeBlobs, { lambda: 1e10, normalise: false })),
  }),
  estimatorCase(
    'deepEmbeddedClustering',
    () => C.deepEmbeddedClustering.with({ nClusters: 3, encoder: [8, 2], pretrain: 4, steps: 6 }),
    points,
    {
      steps: 12,
      failure: failureFixture(() =>
        C.deepEmbeddedClusteringAlgorithm(hugeBlobs, { nClusters: 3, encoder: [8, 2], pretrain: 4, steps: 6 }),
      ),
    },
  ),
  estimatorCase('kMedoids', () => C.kMedoids.with({ nClusters: 3 }), points, {
    steps: 20,
    failure: failureFixture(() => C.pamAlgorithm(hugeBlobs, { nClusters: 3 })),
  }),
  // estimators: density, hierarchical, exemplar and spectral
  estimatorCase('dbscan', () => C.dbscan.with({ eps: 1.5, minSamples: 2 }), points, {
    steps: 10,
    skip: { R3: graphExpansion },
  }),
  estimatorCase('optics', () => C.optics.with({ minSamples: 2, eps: 2 }), points, {
    steps: 20,
    skip: { R3: graphExpansion },
  }),
  estimatorCase('optics:xi', () => C.optics.with({ minSamples: 2, clusterMethod: 'xi' }), points, {
    steps: 20,
    skip: { R3: graphExpansion },
  }),
  solverCase(
    'opticsXiAlgorithm',
    () => C.opticsXiAlgorithm(C.opticsOrdering(blobs, { minSamples: 2 }), { minSamples: 2 }),
    {
      steps: 20,
      skip: {
        R3: 'a single scan of the reachability plot: it minimises nothing',
        R7: 'no input can make a scan of a finished ordering fail',
      },
    },
  ),
  estimatorCase('hdbscanEstimator', () => C.hdbscanEstimator.with({ minClusterSize: 3 }), points, {
    steps: 40,
    skip: { R3: densityTree },
    failure: failureFixture(() => C.hdbscanAlgorithm(hugeBlobs, { minClusterSize: 3 })),
  }),
  estimatorCase('hdbscanClustering', () => C.hdbscanClustering({ minClusterSize: 3 }), points, {
    steps: 40,
    skip: { R3: densityTree },
  }),
  estimatorCase('meanShift', () => C.meanShift.with({ bandwidth: 3 }), points, {
    steps: 20,
    skip: { 'R3.objective': modeSeeking },
  }),
  estimatorCase(
    'agglomerativeClustering',
    () => C.agglomerativeClustering.with({ nClusters: 3, linkage: 'average' }),
    points,
    {
      steps: 20,
      skip: { R3: greedyHierarchy },
    },
  ),
  estimatorCase('birch', () => C.birch.with({ threshold: 1, nClusters: 3 }), points, {
    steps: 20,
    skip: { R3: greedyHierarchy },
  }),
  estimatorCase('affinityPropagation', () => C.affinityPropagation.with({ maxIter: 30, convergenceIter: 5 }), points, {
    startOnly: true,
    steps: 40,
  }),
  estimatorCase('spectralClustering', () => C.spectralClustering.with({ nClusters: 3, gamma: 0.2 }), points, {
    randomSteps: true,
    steps: 30,
  }),
  estimatorCase('spectralCoclustering', () => C.spectralCoclustering.with({ nClusters: 2, nInit: 2 }), blocks, {
    startOnly: true,
    steps: 30,
  }),
  estimatorCase(
    'spectralBiclustering',
    () => C.spectralBiclustering.with({ nClusters: 2, nBest: 2, nComponents: 3 }),
    blocks,
    {
      steps: 30,
    },
  ),
  // the choice of the number of clusters: functions that return a grid of fits
  pathCase('kmeansElbow', (tracer, policy) => C.kmeansElbow(blobs, [1, 2, 3], key(0), 1, { tracer, policy })),
  pathCase('gapStatistic', (tracer, policy) =>
    C.gapStatistic(blobs, [1, 2, 3], key(0), { references: 2, nInit: 1, tracer, policy }),
  ),
  pathCase('consensusSweep', (tracer, policy) => C.consensusSweep(blobs, [2, 3], key(0), { runs: 4, tracer, policy })),
  pathCase('stabilityIndex', (tracer, policy) =>
    C.stabilityIndex(blobs, [2, 3], key(0), { pairs: 2, nInit: 1, tracer, policy }),
  ),
  pathCase('clusterwiseStability', (tracer, policy) =>
    C.clusterwiseStability(
      blobs,
      (rows, k) => C.kMeans.with({ nClusters: 3 }).fit({ x: rows }, { key: k }).params.labels,
      { key: key(0), reps: 3, tracer, policy },
    ),
  ),
]

/** The indexed algorithms and estimators with no case, each with why. */
export const notCovered: Readonly<Record<string, string>> = {}
