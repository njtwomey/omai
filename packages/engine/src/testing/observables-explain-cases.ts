/**
 * The table of the observability test of explain: one row per indexed algorithm and one for each function that runs one
 * of them in a single call. The models are small functions of one or two features and the data a handful of rows; the
 * failures are models whose output is not a number and training that leaves the finite range. Not part of the public
 * API: `lib/explain/observables.test.ts` reads it, with the exemptions beside it.
 */

import { defineEstimator, NOTHING_TO_OBSERVE, rowsOf } from '../lib/estimator/index.ts'
import * as explain from '../lib/explain/index.ts'
import { blocks } from '../lib/nn/index.ts'
import { key } from '../lib/random/index.ts'
import { full, item, matmul, mean, mul, sigmoid, type Tensor, tensor, type Value } from '../lib/tensor/index.ts'
import {
  failureFixture,
  type ObservableCase,
  pathCase,
  simulationCase,
  solverCase,
  trainerCase,
} from '../lib/trace/index.ts'

const nan = Number.NaN

const score = (v: Value): Value => matmul(v, [[1], [2]])
const lostScore = (v: Value): Value => mul(score(v), nan)
const proba = (v: Value): Value => sigmoid(matmul(v, [[2], [2]]))
const lostProba = (v: Value): Value => mul(proba(v), nan)
const classes = (v: Value): Value =>
  matmul(v, [
    [1, -1],
    [-1, 1],
  ])
const lostClasses = (v: Value): Value => mul(classes(v), nan)
const prototypes = [
  [2, 0],
  [3, 1],
  [0, 2],
  [1, 3],
]
const labels = [0, 0, 1, 1]
const short = { kPrototype: 2, rounds: 2, iterations: 20 }

const outputs = (n: number, f: (i: number) => number): Tensor => tensor(Array.from({ length: n }, (_, i) => f(i)))
const rowsIn = (x: Tensor): number => x.shape[0] ?? 0
const above = (x: Tensor): Tensor => outputs(rowsIn(x), (i) => (Number(x.data[i]) > 2 ? 1 : 0))
const firstOfTwo = (x: Tensor): Tensor => outputs(rowsIn(x), (i) => Number(x.data[2 * i]))
const linear = (x: Tensor): Tensor => outputs(rowsIn(x), (i) => 2 * Number(x.data[2 * i]) + Number(x.data[2 * i + 1]))
const positive = (x: Tensor): Tensor => outputs(rowsIn(x), (i) => (Number(x.data[2 * i]) > 0 ? 1 : 0))
const half = (x: Tensor): Tensor => outputs(rowsIn(x), (i) => (Number(x.data[i]) > 0.5 ? 1 : 0))
const lost = (x: Tensor): Tensor => full([rowsIn(x)], nan) as Tensor

const line = [[0], [0.5], [1], [1.5], [2], [2.5], [3]]
const face = { accept: (p: number) => p === 1, kNeighbors: 2 }
const spheres = { accept: (p: number) => p > 1 }
const pairs = [
  [0, 5],
  [2, -5],
]
const train = Array.from({ length: 40 }, (_, i) => [((i * 7) % 20) - 10, (i * 3) % 5])
const unit = [[0.1], [0.4], [0.6], [0.9]]

const meanModel = defineEstimator(
  {
    name: 'mean',
    kind: 'regressor',
    channels: NOTHING_TO_OBSERVE,
    fit: (d) => ({ m: item(mean(d.y as Tensor)) }),
    methods: (p) => ({ predict: (x) => full([rowsOf(x)], p.m) }),
  },
  {},
)
const valued = { x: [[0], [0], [0]], y: [1, 1, 9] }
const judged = { x: [[0]], y: [1] }
const lostJudged = { x: [[0]], y: [nan] }
const valuation = { scoring: 'neg_mean_absolute_error', nPermutations: 6, emptyUtility: -5 } as const

const columns = [
  [1, 9],
  [2, 8],
  [3, 7],
  [4, 6],
]
const fitted = (predict: (x: Tensor) => Tensor) =>
  ({ estimator: 'f', kind: 'regressor', params: {}, predict }) as unknown as Parameters<
    typeof explain.permutationImportance
  >[0]
const importanceData = { x: columns, y: [1, 2, 3, 4] }
const importance = { scoring: 'neg_mean_squared_error', permutations: [[3, 2, 1, 0]] } as const

const sparse = Array.from({ length: 20 }, (_, i) => (i % 2 === 0 ? [1, 0, 0] : [0, 1, 0]))
const blockIn = Array.from({ length: 20 }, (_, i) => (i % 2 === 0 ? [1, 0] : [0, 1]))
const blockOut = blockIn.map(([a, b]) => [2 * (a ?? 0), 3 * (b ?? 0)])
const amounts = [[0], [0.5], [1], [0.25], [0.75]]
const wild = 1e308

const transformer = explain.residualModel(new blocks.TransformerLM(7, 8, 2, 2, { key: key(0) }))
const corpus = [
  [1, 2, 3, 4],
  [4, 3, 2, 1],
]

const brightness = (x: Value): Value => mean(x, [1, 2, 3], true)
const picture = {
  shape: [1, 4, 4],
  steps: 8,
  objective: explain.unitObjective(0),
  parametrisation: 'pixel',
  optimiser: 'sgd',
  learningRate: 5,
} as const

const maps = () => [3, 1, 2]
const lostMaps = () => [nan, nan, nan]
const layers = [tensor([1, 2]), tensor([3, 4])]

/**
 * The rows.
 *
 * @returns One case per method and configuration.
 */
export const cases: readonly ObservableCase[] = [
  solverCase('wachterAlgorithm', () => explain.wachterAlgorithm(score, [0, 0], { target: 2, tolerance: 0.01 }), {
    failure: failureFixture(() => explain.wachterAlgorithm(lostScore, [0, 0], { target: 2 })),
  }),
  solverCase(
    'diverseCounterfactualsAlgorithm',
    () => explain.diverseCounterfactualsAlgorithm(proba, [-1, -1], { count: 3 }),
    {
      steps: 10,
      failure: failureFixture(() => explain.diverseCounterfactualsAlgorithm(lostProba, [-1, -1], { count: 3 })),
    },
  ),
  simulationCase('faceCounterfactualAlgorithm', () => explain.faceCounterfactualAlgorithm(above, [0.1], line, face), {
    failure: failureFixture(() => explain.faceCounterfactualAlgorithm(lost, [0.1], line, face)),
  }),
  simulationCase('growingSpheresAlgorithm', () => explain.growingSpheresAlgorithm(firstOfTwo, [0, 0], spheres), {
    steps: 200,
    failure: failureFixture(() => explain.growingSpheresAlgorithm(lost, [0, 0], { ...spheres, maxLayers: 3 })),
  }),
  solverCase(
    'prototypeCounterfactualAlgorithm',
    () => explain.prototypeCounterfactualAlgorithm(classes, [2, 1], prototypes, labels, short),
    {
      steps: 40,
      skip: { 'R3.objective': 'the weight of the class loss changes between rounds, so no one number is minimised' },
      failure: failureFixture(() =>
        explain.prototypeCounterfactualAlgorithm(lostClasses, [2, 1], prototypes, labels, short),
      ),
    },
  ),
  simulationCase(
    'samplingShapleyAlgorithm',
    () => explain.samplingShapleyAlgorithm(linear, [1, 1], [[0, 0]], { nPermutations: 10 }),
    {
      failure: failureFixture(() => explain.samplingShapleyAlgorithm(lost, [1, 1], [[0, 0]], { nPermutations: 4 })),
    },
  ),
  simulationCase(
    'sageAlgorithm',
    () => explain.sageAlgorithm(firstOfTwo, { x: pairs, y: [0, 2] }, pairs, { nPermutations: 8 }),
    {
      failure: failureFixture(() => explain.sageAlgorithm(lost, { x: pairs, y: [0, 2] }, pairs, { nPermutations: 4 })),
    },
  ),
  simulationCase('dataShapleyAlgorithm', () => explain.dataShapleyAlgorithm(meanModel, valued, judged, valuation), {
    failure: failureFixture(() => explain.dataShapleyAlgorithm(meanModel, valued, lostJudged, valuation)),
  }),
  simulationCase(
    'permutationImportanceAlgorithm',
    () => explain.permutationImportanceAlgorithm(fitted(firstOfTwo), importanceData, importance),
    { failure: failureFixture(() => explain.permutationImportanceAlgorithm(fitted(lost), importanceData, importance)) },
  ),
  simulationCase('anchorsAlgorithm', () => explain.anchorsAlgorithm(positive, [8, 1], train), {
    randomSteps: true,
    failure: failureFixture(() => explain.anchorsAlgorithm(lost, [8, 1], train)),
  }),
  simulationCase('trepanAlgorithm', () => explain.trepanAlgorithm(half, unit, { sMin: 20 }), {
    failure: failureFixture(() => explain.trepanAlgorithm(lost, unit, { sMin: 20 })),
  }),
  simulationCase('randomisationTestAlgorithm', () => explain.randomisationTestAlgorithm(maps, layers, {}), {
    failure: failureFixture(() => explain.randomisationTestAlgorithm(lostMaps, layers, {})),
  }),
  trainerCase('superpositionAlgorithm', () => explain.superpositionAlgorithm(amounts, { hidden: 1, steps: 5 }), {
    startOnly: true,
    failure: failureFixture(() => explain.superpositionAlgorithm(amounts, { hidden: 1, steps: 5, learningRate: wild })),
  }),
  trainerCase('saeAlgorithm', () => explain.saeAlgorithm(sparse, { features: 2, steps: 5 }), {
    startOnly: true,
    failure: failureFixture(() => explain.saeAlgorithm(sparse, { features: 2, steps: 5, learningRate: wild })),
  }),
  trainerCase('transcoderAlgorithm', () => explain.transcoderAlgorithm(blockIn, blockOut, { features: 4, steps: 5 }), {
    startOnly: true,
    failure: failureFixture(() =>
      explain.transcoderAlgorithm(blockIn, blockOut, { features: 4, steps: 5, learningRate: wild }),
    ),
  }),
  trainerCase(
    'crossLayerTranscoderAlgorithm',
    () => explain.crossLayerTranscoderAlgorithm([blockIn, blockIn], [blockOut, blockOut], { features: 3, steps: 5 }),
    {
      startOnly: true,
      failure: failureFixture(() =>
        explain.crossLayerTranscoderAlgorithm([blockIn, blockIn], [blockOut, blockOut], {
          features: 3,
          steps: 5,
          learningRate: wild,
        }),
      ),
    },
  ),
  trainerCase('tunedLensAlgorithm', () => explain.tunedLensAlgorithm(transformer, corpus, { steps: 4 }), {
    failure: failureFixture(() => explain.tunedLensAlgorithm(transformer, corpus, { steps: 4, learningRate: wild })),
  }),
  solverCase('featureVisualisation', () => explain.featureVisualisation(brightness, picture), {
    startOnly: true,
    failure: failureFixture(() => explain.featureVisualisation((x) => mul(brightness(x), nan), picture)),
  }),

  pathCase('wachterCounterfactual', (tracer, policy) =>
    explain.wachterCounterfactual(score, [0, 0], { target: 2, tolerance: 0.01, tracer, policy }),
  ),
  pathCase('diverseCounterfactuals', (tracer, policy) =>
    explain.diverseCounterfactuals(proba, [-1, -1], { count: 3, maxIterations: 10, tracer, policy }),
  ),
  pathCase('faceCounterfactual', (tracer, policy) =>
    explain.faceCounterfactual(above, [0.1], line, { ...face, tracer, policy }),
  ),
  pathCase('growingSpheres', (tracer, policy) =>
    explain.growingSpheres(firstOfTwo, [0, 0], { ...spheres, tracer, policy }),
  ),
  pathCase('pertinentNegative', (tracer, policy) =>
    explain.pertinentNegative(classes, [1, 0.5], { rounds: 2, iterations: 20, tracer, policy }),
  ),
  pathCase('pertinentPositive', (tracer, policy) =>
    explain.pertinentPositive(classes, [2, 1], { rounds: 2, iterations: 20, tracer, policy }),
  ),
  pathCase('prototypeCounterfactual', (tracer, policy) =>
    explain.prototypeCounterfactual(classes, [2, 1], prototypes, labels, { ...short, tracer, policy }),
  ),
  pathCase('samplingShapley', (tracer, policy) =>
    explain.samplingShapley(linear, [1, 1], [[0, 0]], { nPermutations: 6, tracer, policy }),
  ),
  pathCase('sage', (tracer, policy) =>
    explain.sage(firstOfTwo, { x: pairs, y: [0, 2] }, pairs, { nPermutations: 6, tracer, policy }),
  ),
  pathCase('dataShapley', (tracer, policy) =>
    explain.dataShapley(meanModel, valued, judged, { ...valuation, tracer, policy }),
  ),
  pathCase('permutationImportance', (tracer, policy) =>
    explain.permutationImportance(fitted(firstOfTwo), importanceData, { ...importance, tracer, policy }),
  ),
  pathCase('anchors', (tracer, policy) => explain.anchors(positive, [8, 1], train, { tracer, policy })),
  pathCase('trepan', (tracer, policy) => explain.trepan(half, unit, { sMin: 20, tracer, policy })),
  pathCase('superpositionToy', (tracer, policy) =>
    explain.superpositionToy({ features: 2, hidden: 1, steps: 4, rows: 16, restarts: 2, tracer, policy }),
  ),
  pathCase('modelRandomisationTest', (tracer, policy) =>
    explain.modelRandomisationTest(maps, layers, { key: key(0), tracer, policy }),
  ),
  pathCase('trainProbe', (tracer, policy) =>
    explain.trainProbe(
      sparse,
      sparse.map((_, i) => i % 2),
      { classes: 2, key: key(0), tracer, policy },
    ),
  ),
  pathCase('onlineCodelength', (tracer, policy) =>
    explain.onlineCodelength(
      sparse,
      sparse.map((_, i) => i % 2),
      { classes: 2, key: key(0), tracer, policy },
    ),
  ),
]

/** Indexed algorithms and estimators of the folder that no case covers, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {}
