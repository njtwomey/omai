import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { adam } from '../optim/index.ts'
import { type Key, key, normal } from '../random/index.ts'
import {
  add,
  arange,
  cos,
  item,
  matmul,
  mean,
  mod,
  mul,
  reshape,
  sin,
  sliceAxis,
  softmax,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  tensor,
  treeMap,
  type Value,
} from '../tensor/index.ts'
import { carliniWagnerChannels, deepFoolChannels, pgdChannels, squareChannels } from './adversarial.ts'
import { hopfieldRecallChannels, modernHopfieldChannels } from './blocks/hopfield.ts'
import { contrastiveDivergenceChannels } from './blocks/rbm.ts'
import { generationChannels } from './blocks/sequence-generation.ts'
import { smoothingChannels } from './certify.ts'
import { beamSearchChannels } from './decoding/beam.ts'
import { decodingChannels } from './decoding/generate.ts'
import { speculativeChannels } from './decoding/speculative.ts'
import * as Nn from './index.ts'
import { lowRankFitChannels } from './low-rank-fit.ts'
import { iterativeMagnitudePruningChannels } from './pruning-iterative.ts'
import { awqChannels, gptqChannels } from './quantise.ts'
import { ringAttentionChannels } from './ring-attention.ts'
import { swagChannels } from './swag.ts'
import { alternatingChannels, ganChannels } from './training/alternating.ts'
import { criticChannels } from './training/critic.ts'
import { cycleGanChannels } from './training/cycle-gan.ts'
import { metaLearnChannels } from './training/meta-learning.ts'
import { neuralProcessChannels } from './training/neural-process.ts'
import { truncatedBpttChannels } from './training/truncated-bptt.ts'

const logits = (x: Value): Value =>
  matmul(
    x,
    tensor([
      [1, -1],
      [0.5, -0.5],
      [0, 0],
    ]),
  )
const cubed = (x: Value): Value => logits(mul(mul(x, x), x))
const points = stack([tensor([0.3, 0.4, -0.3, -0.4]), tensor([0.1, 0.1, 0.1, 0.1]), tensor([0, 0, 0, 0])], 1)
const labels = tensor([0, 0, 1, 1])
const weight = reshape(sin(arange(12)), [3, 4])
const calibration = reshape(cos(mul(arange(32), 0.9)), [8, 4])
const queries = reshape(sin(arange(8)), [4, 2])
const keys = reshape(cos(arange(8)), [4, 2])
const values = reshape(sin(mul(arange(4), 0.5)), [4, 1])
const half = mod(arange(8), 2)
const bits = stack([half, half, sub(1, half), sub(1, half)], 1)
const stored = tensor([[1, -1, 1, -1, 1, -1]])
const corrupted = tensor([1, 1, 1, -1, 1, -1])
const bigram = Nn.bigramLanguageModel(
  tensor([
    [0, 2, 1],
    [1, 0, 2],
    [2, 1, 0],
  ]),
)
const drafter = Nn.bigramLanguageModel(
  tensor([
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
  ]),
)
const lineTask = (k: Key): { support: { x: Value; y: Value }; query: { x: Value; y: Value } } => {
  const x = normal(k, [4, 1])
  return { support: { x, y: mul(x, 2) }, query: { x, y: mul(x, 2) } }
}
const decay = (p: Nn.Params, x: Value, h: Value): { output: Value; state: Value } => {
  const state = add(mul(p['a'] as Value, h), x)
  return { output: state, state }
}
const sequence = sin(arange(6))

describeAlgorithmChannels([
  algorithmRow(() => Nn.pgdAlgorithm(logits, points, labels, { epsilon: 0.4, steps: 5 }), pgdChannels, 7),
  algorithmRow(() => Nn.carliniWagnerAlgorithm(logits, points, labels, { steps: 6, c: 10 }), carliniWagnerChannels, 8),
  algorithmRow(() => Nn.deepFoolAlgorithm(cubed, points), deepFoolChannels, 9),
  algorithmRow(
    () => Nn.squareAlgorithm(logits, points, labels, { epsilon: 0.5, queries: 12, key: key(14) }),
    squareChannels,
    14,
  ),
  algorithmRow(
    () =>
      Nn.smoothingAlgorithm((x) => matmul(x, tensor([[1, -1]])), tensor([3]), {
        sigma: 1,
        nSelect: 20,
        perStep: 20,
        steps: 4,
      }),
    smoothingChannels,
    6,
  ),
  algorithmRow(
    () =>
      Nn.iterativeMagnitudePruningAlgorithm(
        { w: reshape(sin(arange(8)), [2, 4]) },
        (p) => treeMap((w) => mul(w, 0.9), p),
        {
          finalSparsity: 0.5,
          rounds: 3,
          evaluate: (trained) => item(sum(square(trained['w'] as Value))),
        },
      ),
    iterativeMagnitudePruningChannels,
    5,
  ),
  algorithmRow(() => Nn.gptqAlgorithm(weight, calibration, { bits: 4 }), gptqChannels, 6),
  algorithmRow(() => Nn.lowRankFitAlgorithm(weight, { rank: 2, steps: 6, every: 2, alpha: 2 }), lowRankFitChannels, 8),
  algorithmRow(() => Nn.awqAlgorithm(weight, calibration, { bits: 3, gridSize: 4 }), awqChannels, 8),
  algorithmRow(
    () => Nn.ringAttentionAlgorithm(queries, keys, values, { devices: 4, causal: true }),
    ringAttentionChannels,
    6,
  ),
  algorithmRow(
    () =>
      Nn.swagAlgorithm(
        { init: () => ({ w: tensor([0, 0]) }), step: (p) => ({ w: add(p['w'] as Value, 1) }) },
        { burnIn: 2, rank: 3 },
      ),
    swagChannels,
    8,
  ),
  algorithmRow(
    () =>
      Nn.blocks.hopfieldRecallAlgorithm(Nn.blocks.classicalMemory(Nn.blocks.hopfieldWeights(stored)), corrupted, {
        patterns: stored,
      }),
    hopfieldRecallChannels,
    20,
  ),
  algorithmRow(
    () =>
      Nn.blocks.modernHopfieldAlgorithm(
        tensor([
          [1, 0, 0],
          [0, 1, 0],
        ]),
        tensor([0.8, 0.3, 0.1]),
        20,
      ),
    modernHopfieldChannels,
    20,
  ),
  algorithmRow(
    () =>
      Nn.blocks.contrastiveDivergenceAlgorithm(bits, {
        hidden: 2,
        batchSize: 4,
        learningRate: 0.2,
        steps: 4,
        validation: sliceAxis(bits, 0, 0, 2),
        exactLogPartition: true,
      }),
    contrastiveDivergenceChannels,
    4,
  ),
  algorithmRow(
    () =>
      Nn.blocks.generationAlgorithm(Nn.blocks.mambaModel(7, 8, 1, { stateSize: 4, key: key(17) }), undefined, [1, 2], {
        maxNewTokens: 3,
      }),
    generationChannels,
    5,
  ),
  algorithmRow(() => Nn.beamSearchAlgorithm(bigram, [0], { beamWidth: 2, maxNewTokens: 3 }), beamSearchChannels, 5),
  algorithmRow(() => Nn.decodingAlgorithm(bigram, [0], { maxNewTokens: 4 }), decodingChannels, 6),
  algorithmRow(
    () => Nn.speculativeAlgorithm(bigram, drafter, [0], { gamma: 2, maxNewTokens: 12 }),
    speculativeChannels,
    6,
  ),
  algorithmRow(
    () =>
      Nn.ganAlgorithm({
        generator: Nn.mlp([2, 4, 2], { key: key(0) }),
        discriminator: Nn.mlp([2, 4, 1], { key: key(1) }),
        generatorOptimizer: adam({ learningRate: 1e-3 }),
        discriminatorOptimizer: adam({ learningRate: 1e-3 }),
        noiseDim: 2,
        sampleReal: (n, k) => normal(k, [n, 2]),
        batchSize: 8,
        rounds: 2,
        gradientPenalty: 1,
        r1: 0.1,
        r2: 0.1,
      }),
    ganChannels,
    4,
    [
      () =>
        Nn.ganAlgorithm({
          generator: Nn.mlp([2, 4, 2], { key: key(0) }),
          discriminator: Nn.mlp([2, 4, 1], { key: key(1) }),
          generatorOptimizer: adam({ learningRate: 1e-3 }),
          discriminatorOptimizer: adam({ learningRate: 1e-3 }),
          noiseDim: 2,
          sampleReal: (n, k) => normal(k, [n, 2]),
          batchSize: 8,
          rounds: 2,
          coverage: {
            truth: { logProb: (x) => mean(x, 1), posterior: (x) => softmax(x, 1) },
            reference: normal(key(7), [8, 2]),
          },
        }),
    ],
  ),
  algorithmRow(
    () =>
      Nn.criticAlgorithm(Nn.mlp([2, 16, 1], { key: key(4) }), normal(key(5), [8, 2]), add(normal(key(6), [8, 2]), 2), {
        steps: 4,
        every: 2,
        batchSize: 8,
      }),
    criticChannels,
    6,
  ),
  algorithmRow(
    () =>
      Nn.cycleGanAlgorithm({
        generatorAB: Nn.mlp([2, 4, 2], { key: key(2) }),
        generatorBA: Nn.mlp([2, 4, 2], { key: key(3) }),
        discriminatorA: Nn.mlp([2, 4, 1], { key: key(4) }),
        discriminatorB: Nn.mlp([2, 4, 1], { key: key(5) }),
        sampleA: (n, k) => normal(k, [n, 2]),
        sampleB: (n, k) => normal(k, [n, 2]),
        optimizers: { generator: adam({ learningRate: 1e-3 }), discriminator: adam({ learningRate: 1e-3 }) },
        batchSize: 8,
        rounds: 2,
        identityWeight: 1,
      }),
    cycleGanChannels,
    4,
  ),
  algorithmRow(
    () =>
      Nn.metaLearnAlgorithm({
        model: new Nn.Linear(1, 1, { key: key(11) }),
        sampleTask: lineTask,
        iterations: 3,
        metaBatch: 2,
        innerRate: 0.1,
      }),
    metaLearnChannels,
    5,
    [
      () =>
        Nn.metaLearnAlgorithm({
          model: new Nn.Linear(1, 1, { key: key(11) }),
          sampleTask: () => ({ support: { x: [[1]], y: [[1]] }, query: { x: [[1]], y: [[1]] } }),
          iterations: 3,
          method: 'reptile',
        }),
    ],
  ),
  algorithmRow(
    () =>
      Nn.neuralProcessAlgorithm({
        model: Nn.neuralProcess({ xDim: 1, yDim: 1, hidden: 4, key: key(12) }),
        sampleTask: () => ({ x: reshape(arange(6), [6, 1]), y: reshape(sin(arange(6)), [6, 1]) }),
        iterations: 3,
        batch: 2,
        contextSize: 3,
      }),
    neuralProcessChannels,
    5,
  ),
  algorithmRow(
    () =>
      Nn.truncatedBpttAlgorithm(decay, { a: tensor(0.5) }, sequence, sequence, {
        truncate: { k1: 2, k2: 4 },
        loss: (o, t) => square(sub(o, t)),
        state0: tensor(0),
        epochs: 2,
      }),
    truncatedBpttChannels,
    8,
  ),
  algorithmRow(
    () =>
      Nn.alternatingAlgorithm({
        players: [
          {
            name: 'a',
            module: new Nn.Linear(1, 1, { key: key(13) }),
            optimizer: adam({ learningRate: 0.1 }),
            loss: (own, _all, _batch, scope) => sum(square(scope.apply('a', own, tensor([[1]])) as Tensor)),
          },
        ],
        batch: () => 0,
        rounds: 3,
      }),
    alternatingChannels(['a']),
    5,
  ),
])
