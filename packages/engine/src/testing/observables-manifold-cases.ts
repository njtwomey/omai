/**
 * The table of the observability test of manifold: one row per indexed algorithm and estimator, the exported layout
 * algorithms, and one more row where a knob takes another path through the fit. The data are twenty-four rows of three
 * features in two groups; the failures are rows so large that their squared distances overflow. Not part of the public API:
 * `lib/manifold/observables.test.ts` reads it, with the exemptions beside it.
 */

import { distanceMatrix } from '../lib/distances/index.ts'
import * as M from '../lib/manifold/index.ts'
import { key } from '../lib/random/index.ts'
import { add, arange, cos, greater, mul, sin, stack, toArray, where } from '../lib/tensor/index.ts'
import { estimatorCase, failureFixture, type ObservableCase, solverCase } from '../lib/trace/index.ts'

const i = arange(24)
const group = where(greater(i, 11), 1, 0)
// Two groups, five apart, each a small knot.
const x = stack(
  [add(mul(group, 5), sin(mul(i, 1.3))), add(mul(group, 5), cos(mul(i, 0.7))), add(mul(group, 5), sin(mul(i, 2.9)))],
  1,
)
const data = { x }
const huge = { x: mul(x, 1e200) }
const rows = toArray(x) as number[][]
const start = rows.map((r) => [(r[0] ?? 0) * 0.01, (r[1] ?? 0) * 0.01])
const grid = Array.from({ length: 9 }, (_, u) => rows[(u * 5) % 24] as number[])
const d = distanceMatrix(x, 'euclidean').data

// A layout that runs a fixed schedule of stochastic updates has no first-order measure to stop on.
const epochs = 'it runs a fixed number of epochs of sampled updates: there is no stop test'
const tsneHyper = { perplexity: 5, maxIter: 100, exaggerationIter: 25 }
const pairs = () => M.pacmapPairs(x, key(0), { nNeighbors: 5 })
const picked = () => M.trimapTriplets(x, key(0), { nInliers: 5, nOutliers: 3, nRandom: 2 })
const trimap = (options: M.TrimapOptions) => {
  const { triplets, weights } = picked()
  return M.trimapAlgorithm(triplets, weights, start, options)
}
const fuzzy = () => M.fuzzySimplicialSet(x, 5).weights

/** The cases of manifold. */
export const cases: readonly ObservableCase[] = [
  solverCase('smacofAlgorithm', () => M.smacofAlgorithm(d, start), {
    steps: 100,
    failure: failureFixture(() =>
      M.smacofAlgorithm(
        Float64Array.from(d, (v) => v * 1e200),
        start,
      ),
    ),
  }),
  solverCase('perplexityCalibrationAlgorithm', () => M.perplexityCalibrationAlgorithm(mul(i, i), 5, { self: 0 }), {
    steps: 30,
    skip: { 'R3.objective': 'a bisection for a root: the error is its residual, and there is no objective to lower' },
  }),
  solverCase('smacofAlgorithm:nonmetric', () => M.smacofAlgorithm(d, start, { metric: false }), { steps: 100 }),
  solverCase('classicalMdsAlgorithm', () => M.classicalMdsAlgorithm(d, 24, 2), {
    steps: 1,
    skip: { R3: 'a closed form: one eigendecomposition, nothing to lower and no stop test' },
  }),
  solverCase(
    'tsneAlgorithm',
    () =>
      M.tsneAlgorithm(M.jointProbabilities(x, 5).p, start, {
        learningRate: 50,
        exaggerationIter: 25,
      }),
    {
      steps: 100,
      failure: failureFixture(() =>
        M.tsneAlgorithm(M.jointProbabilities(x, 5).p, start, { learningRate: 1e200, exaggerationIter: 2 }),
      ),
    },
  ),
  solverCase('umapAlgorithm', () => M.umapAlgorithm(fuzzy(), start, { a: 1.6, b: 0.9, nEpochs: 30 }), {
    randomSteps: true,
    steps: 40,
    skip: { 'R3.stop': epochs },
  }),
  solverCase('pacmapAlgorithm', () => M.pacmapAlgorithm(pairs(), start, { phases: [10, 10, 20] }), {
    steps: 50,
    failure: failureFixture(() => M.pacmapAlgorithm(pairs(), start, { phases: [10, 10, 20], learningRate: 1e300 })),
  }),
  solverCase('trimapAlgorithm', () => trimap({ nIters: 40 }), {
    steps: 50,
    failure: failureFixture(() => trimap({ nIters: 40, learningRate: 1e300 })),
  }),
  solverCase('somAlgorithm', () => M.somAlgorithm(x, grid, [3, 3], { epochs: 5 }), {
    randomSteps: true,
    steps: 10,
    skip: { 'R3.stop': epochs },
    failure: failureFixture(() => M.somAlgorithm(huge.x, grid, [3, 3], { epochs: 5 })),
  }),
  estimatorCase('tsne', () => M.tsne.with(tsneHyper), data, { steps: 100 }),
  estimatorCase('tsne:barnes-hut', () => M.tsne.with({ ...tsneHyper, method: 'barnes-hut' }), data, { steps: 100 }),
  estimatorCase('umap', () => M.umap.with({ nNeighbors: 5, nEpochs: 30 }), data, {
    randomSteps: true,
    steps: 40,
    skip: { 'R3.stop': epochs },
  }),
  estimatorCase('pacmap', () => M.pacmap.with({ nNeighbors: 5, phases: [10, 10, 20] }), data, {
    startOnly: true,
    steps: 50,
  }),
  estimatorCase('trimap', () => M.trimap.with({ nInliers: 5, nOutliers: 3, nRandom: 2, nIters: 40 }), data, {
    startOnly: true,
    steps: 50,
  }),
  estimatorCase('mds', () => M.mds, data, { startOnly: true, steps: 300 }),
  estimatorCase('mds:classical', () => M.mds.with({ variant: 'classical' }), data, {
    steps: 1,
    skip: { R3: 'a closed form: one eigendecomposition, nothing to lower and no stop test' },
  }),
  estimatorCase('selfOrganisingMap', () => M.selfOrganisingMap.with({ rows: 3, cols: 3, epochs: 5 }), data, {
    randomSteps: true,
    steps: 10,
    skip: { 'R3.stop': epochs },
  }),
  estimatorCase(
    'isomap',
    () => M.isomap({ nNeighbors: 14 }),
    { x: toArray(mul(x, 1)) as number[][] },
    {
      plain: 'a shortest-path matrix and one eigendecomposition: it has no steps of its own',
      skip: { R3: 'a closed form: nothing is optimised step by step' },
    },
  ),
  estimatorCase('locallyLinearEmbedding', () => M.locallyLinearEmbedding({ nNeighbors: 6 }), data, {
    plain: 'local weights and one eigendecomposition: it has no steps of its own',
    skip: { R3: 'a closed form: nothing is optimised step by step' },
  }),
  estimatorCase('spectralEmbedding', () => M.spectralEmbedding(), data, {
    plain: 'one eigendecomposition of the graph Laplacian: it has no steps of its own',
    skip: { R3: 'a closed form: nothing is optimised step by step' },
  }),
  estimatorCase('diffusionMap', () => M.diffusionMap(), data, {
    plain: 'one eigendecomposition of the diffusion operator: it has no steps of its own',
    skip: { R3: 'a closed form: nothing is optimised step by step' },
  }),
]

/** Indexed methods of manifold with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
