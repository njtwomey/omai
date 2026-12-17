import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { defineEstimator, NOTHING_TO_OBSERVE, rowsOf } from '../learn/index.ts'
import { blocks } from '../nn/index.ts'
import { key } from '../random/index.ts'
import { full, item, matmul, mean, sigmoid, type Tensor, tensor, type Value } from '../tensor/index.ts'
import {
  diverseCounterfactualsChannels,
  faceCounterfactualChannels,
  growingSpheresChannels,
  prototypeCounterfactualChannels,
  wachterChannels,
} from './counterfactuals.ts'
import * as explain from './index.ts'
import { permutationImportanceChannels } from './inspection.ts'
import { tunedLensChannels } from './lens.ts'
import { saeChannels } from './sae.ts'
import { randomisationTestChannels } from './sanity.ts'
import { shapleyChannels } from './shapley.ts'
import { superpositionChannels } from './superposition.ts'
import { anchorsChannels } from './surrogates.ts'
import { crossLayerTranscoderChannels, transcoderChannels } from './transcoder.ts'
import { trepanChannels } from './trepan.ts'
import { dataShapleyChannels } from './valuation.ts'
import { featureVisualisationChannels } from './visualisation.ts'

const score = (v: Value): Value => matmul(v, [[1], [2]])
const proba = (v: Value): Value => sigmoid(matmul(v, [[2], [2]]))
const classes = (v: Value): Value =>
  matmul(v, [
    [1, -1],
    [-1, 1],
  ])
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
const layers = [tensor([1, 2]), tensor([3, 4])]

describeAlgorithmChannels([
  algorithmRow(() => explain.wachterAlgorithm(score, [0, 0], { target: 2, tolerance: 0.01 }), wachterChannels, 30),
  algorithmRow(
    () => explain.diverseCounterfactualsAlgorithm(proba, [-1, -1], { count: 3 }),
    diverseCounterfactualsChannels,
    10,
  ),
  algorithmRow(() => explain.faceCounterfactualAlgorithm(above, [0.1], line, face), faceCounterfactualChannels, 30),
  algorithmRow(() => explain.growingSpheresAlgorithm(firstOfTwo, [0, 0], spheres), growingSpheresChannels, 60),
  algorithmRow(
    () => explain.prototypeCounterfactualAlgorithm(classes, [2, 1], prototypes, labels, short),
    prototypeCounterfactualChannels,
    40,
  ),
  algorithmRow(
    () => explain.permutationImportanceAlgorithm(fitted(firstOfTwo), importanceData, importance),
    permutationImportanceChannels,
    30,
  ),
  algorithmRow(() => explain.tunedLensAlgorithm(transformer, corpus, { steps: 4 }), tunedLensChannels, 30),
  algorithmRow(() => explain.saeAlgorithm(sparse, { features: 2, steps: 5 }), saeChannels, 30),
  algorithmRow(() => explain.randomisationTestAlgorithm(maps, layers, { key: key(0) }), randomisationTestChannels, 30),
  algorithmRow(
    () => explain.samplingShapleyAlgorithm(linear, [1, 1], [[0, 0]], { nPermutations: 10 }),
    shapleyChannels,
    30,
  ),
  algorithmRow(
    () => explain.sageAlgorithm(firstOfTwo, { x: pairs, y: [0, 2] }, pairs, { nPermutations: 8 }),
    shapleyChannels,
    30,
  ),
  algorithmRow(() => explain.superpositionAlgorithm(amounts, { hidden: 1, steps: 5 }), superpositionChannels, 30),
  algorithmRow(() => explain.anchorsAlgorithm(positive, [8, 1], train), anchorsChannels, 30),
  algorithmRow(() => explain.transcoderAlgorithm(blockIn, blockOut, { features: 4, steps: 5 }), transcoderChannels, 30),
  algorithmRow(
    () => explain.crossLayerTranscoderAlgorithm([blockIn, blockIn], [blockOut, blockOut], { features: 3, steps: 5 }),
    crossLayerTranscoderChannels,
    30,
  ),
  algorithmRow(() => explain.trepanAlgorithm(half, unit, { sMin: 20 }), trepanChannels, 30),
  algorithmRow(() => explain.dataShapleyAlgorithm(meanModel, valued, judged, valuation), dataShapleyChannels, 30),
  algorithmRow(() => explain.featureVisualisation(brightness, picture), featureVisualisationChannels, 30),
])
