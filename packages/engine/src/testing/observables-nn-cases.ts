/**
 * The table of the observability test of nn: one row per indexed algorithm and estimator, and the two run loops of the
 * domain that the index leaves out (`fitAlgorithm`, the training loop of a module, and `beamSearchAlgorithm`), each a small
 * problem that runs in a few milliseconds. The networks are a handful of units wide and see sixteen rows; the data are
 * built with the tensor library (smooth columns, a target that is a fixed combination of them, a linear map for the
 * attacks). Not part of the public API: `lib/nn/observables.test.ts` reads it, with the exemptions beside it.
 */

import { xy } from '../lib/data/index.ts'
import { mse } from '../lib/losses/index.ts'
import * as Nn from '../lib/nn/index.ts'
import { adam, sgd } from '../lib/optim/index.ts'
import { type Key, key, normal } from '../lib/random/index.ts'
import {
  add,
  arange,
  cos,
  item,
  matmul,
  mod,
  mul,
  reshape,
  sin,
  sliceAxis,
  square,
  stack,
  sub,
  sum,
  tensor,
  treeMap,
  type Value,
} from '../lib/tensor/index.ts'
import {
  contractCase,
  failureFixture,
  type ObservableCase,
  onlineCase,
  pathCase,
  solverCase,
  trainerCase,
} from '../lib/trace/index.ts'

// Sixteen rows of three smooth columns and a target that is a fixed combination of them.
const N = 16
const i = arange(N)
const c0 = sin(mul(i, 0.7))
const c1 = cos(mul(i, 1.3))
const c2 = sin(add(mul(i, 2.1), 1))
const x3 = stack([c0, c1, c2], 1)
const y1 = reshape(add(sub(mul(c0, 2), c1), mul(c2, 0.5)), [N, 1])
const rows = xy(x3, y1)
const heldOut = xy(sliceAxis(x3, 0, 0, 6), sliceAxis(y1, 0, 0, 6))
const nan = Number.NaN

const net = (): Nn.Sequential => Nn.mlp([3, 4, 1], { key: key(1) })

// A linear classifier of three inputs into two classes, four points it gets right and a label for each.
const logits = (x: Value): Value =>
  matmul(
    x,
    tensor([
      [1, -1],
      [0.5, -0.5],
      [0, 0],
    ]),
  )
// A cubed input takes DeepFool seven linearisations, where the linear map takes one.
const cubed = (x: Value): Value => logits(mul(mul(x, x), x))
const brokenLogits = (x: Value): Value => mul(logits(x), nan)
const points = stack([tensor([0.3, 0.4, -0.3, -0.4]), tensor([0.1, 0.1, 0.1, 0.1]), tensor([0, 0, 0, 0])], 1)
const labels = tensor([0, 0, 1, 1])

// Calibration inputs and a weight for the quantisers, and a small attention problem for the ring.
const weight = reshape(sin(arange(12)), [3, 4])
const calibration = reshape(cos(mul(arange(32), 0.9)), [8, 4])
const queries = reshape(sin(arange(8)), [4, 2])
const keys = reshape(cos(arange(8)), [4, 2])
const values = reshape(sin(mul(arange(4), 0.5)), [4, 1])

// Binary rows for the RBM: two prototypes, repeated.
const half = mod(arange(8), 2)
const bits = stack([half, half, sub(1, half), sub(1, half)], 1)

// A pattern to store and a corrupted copy of it, for the Hopfield networks.
const stored = tensor([[1, -1, 1, -1, 1, -1]])
const corrupted = tensor([1, 1, 1, -1, 1, -1])

// A bigram language model over three tokens, and a second one to draft with.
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

// A task for the meta-learners: a line through the origin, the same points as support and as query.
const lineTask = (k: Key): { support: { x: Value; y: Value }; query: { x: Value; y: Value } } => {
  const x = normal(k, [4, 1])
  return { support: { x, y: mul(x, 2) }, query: { x, y: mul(x, 2) } }
}

// A recurrent step with one weight: the state decays towards the input.
const decay = (p: Nn.Params, x: Value, h: Value): { output: Value; state: Value } => {
  const state = add(mul(p['a'] as Value, h), x)
  return { output: state, state }
}
const sequence = sin(arange(6))

const decoder =
  'a decoder takes one token a step: nothing is minimised, and the run ends by its length or at the end token'

const fixedBudget = 'an attack runs for a fixed budget of steps or queries by design: it has no stop test of its own'
const contrastive =
  'contrastive divergence is not the gradient of any function: it logs the reconstruction error and the free energy, which are proxies and not what it minimises'
const game = 'a game between players: each minimises its own loss and no one value is the objective of the run'

// A GAN and a CycleGAN on two-dimensional points, each with the knob a row turns on.
const gan = (extra: Partial<Nn.GanOptions> = {}) =>
  Nn.ganAlgorithm({
    generator: Nn.mlp([2, 4, 2], { key: key(7) }),
    discriminator: Nn.mlp([2, 4, 1], { key: key(8) }),
    generatorOptimizer: adam({ learningRate: 1e-3 }),
    discriminatorOptimizer: adam({ learningRate: 1e-3 }),
    noiseDim: 2,
    sampleReal: (n, k) => normal(k, [n, 2]),
    batchSize: 8,
    rounds: 3,
    nCritic: 1,
    evalBatch: 16,
    sampleCount: 8,
    ...extra,
  })
const cycleGan = (extra: Partial<Nn.CycleGanOptions> = {}) =>
  Nn.cycleGanAlgorithm({
    generatorAB: Nn.mlp([2, 2], { key: key(15) }),
    generatorBA: Nn.mlp([2, 2], { key: key(16) }),
    discriminatorA: Nn.mlp([2, 4, 1], { key: key(9) }),
    discriminatorB: Nn.mlp([2, 4, 1], { key: key(10) }),
    sampleA: (n, k) => normal(k, [n, 2]),
    sampleB: (n, k) => add(normal(k, [n, 2]), 1),
    optimizers: { generator: adam({ learningRate: 1e-3 }), discriminator: adam({ learningRate: 1e-3 }) },
    batchSize: 8,
    rounds: 3,
    evalBatch: 8,
    ...extra,
  })

export const cases: readonly ObservableCase[] = [
  // The training loop of a module: loss and gradient norm per step, the epoch loss and the validation loss.
  trainerCase(
    'fitAlgorithm',
    () =>
      Nn.fitAlgorithm(net(), rows, {
        loss: (p, t) => mse(p, t),
        optimizer: adam({ learningRate: 0.05 }),
        learningRate: 0.05,
        epochs: 3,
        batchSize: 8,
        validation: { data: heldOut },
      }),
    {
      steps: 8,
      failure: failureFixture(() =>
        Nn.fitAlgorithm(net(), rows, {
          loss: (p) => mul(sum(p), nan),
          optimizer: sgd({ learningRate: 0.1 }),
          epochs: 3,
        }),
      ),
    },
  ),
  // Adam for a few steps, then L-BFGS over the whole dataset: the phase is on the tape.
  trainerCase(
    'fitAlgorithm:phases',
    () =>
      Nn.fitAlgorithm(net(), rows, {
        loss: (p, t) => mse(p, t),
        phases: [
          { name: 'adam', optimizer: adam({ learningRate: 0.05 }), steps: 2 },
          { lbfgs: {}, steps: 4 },
        ],
      }),
    { steps: 8 },
  ),
  trainerCase(
    'alternatingAlgorithm',
    () => {
      const a = new Nn.Linear(1, 1, { key: key(3) })
      return Nn.alternatingAlgorithm({
        players: [
          {
            name: 'a',
            module: a,
            optimizer: sgd({ learningRate: 0.1 }),
            loss: (own, _all, _batch, scope) => sum(square(scope.apply('a', own, tensor([[1]])))),
          },
        ],
        batch: () => 0,
        rounds: 3,
      })
    },
    {
      steps: 5,
      skip: { R3: game },
      failure: failureFixture(() => {
        const a = new Nn.Linear(1, 1, { key: key(3) })
        return Nn.alternatingAlgorithm({
          players: [
            {
              name: 'a',
              module: a,
              optimizer: sgd({ learningRate: 0.1 }),
              loss: (own, _all, _b, scope) => mul(sum(scope.apply('a', own, tensor([[1]]))), nan),
            },
          ],
          batch: () => 0,
          rounds: 3,
        })
      }),
    },
  ),
  contractCase(
    'trainer',
    'criticAlgorithm',
    () =>
      Nn.criticAlgorithm(Nn.mlp([2, 16, 1], { key: key(4) }), normal(key(5), [8, 2]), add(normal(key(6), [8, 2]), 2), {
        steps: 4,
        every: 2,
        batchSize: 8,
      }),
    Nn.criticContract,
    {
      randomSteps: true,
      steps: 6,
      // Real samples that are NaN: the critic's first loss is NaN.
      failure: failureFixture(() =>
        Nn.criticAlgorithm(
          Nn.mlp([2, 16, 1], { key: key(4) }),
          mul(normal(key(5), [8, 2]), nan),
          add(normal(key(6), [8, 2]), 2),
          {
            steps: 6,
            every: 2,
            batchSize: 8,
          },
        ),
      ),
    },
  ),
  contractCase('trainer', 'ganAlgorithm', () => gan(), Nn.ganContract, {
    randomSteps: true,
    steps: 5,
    skip: { R3: game },
    // Real samples that are NaN: the discriminator's first loss is NaN.
    failure: failureFixture(() => gan({ sampleReal: (n, k) => mul(normal(k, [n, 2]), nan) })),
  }),
  // The R1 and R2 penalties on: their two tracks are on the tape.
  contractCase('trainer', 'ganAlgorithm:penalties', () => gan({ r1: 1, r2: 1 }), Nn.ganContract, {
    randomSteps: true,
    steps: 5,
    skip: { R3: game },
  }),
  contractCase('trainer', 'cycleGanAlgorithm', () => cycleGan(), Nn.cycleGanContract, {
    randomSteps: true,
    steps: 5,
    skip: { R3: game },
    // Samples of A that are NaN: the first loss is NaN.
    failure: failureFixture(() => cycleGan({ sampleA: (n, k) => mul(normal(k, [n, 2]), nan) })),
  }),
  // The identity terms on: their two tracks are on the tape.
  contractCase('trainer', 'cycleGanAlgorithm:identity', () => cycleGan({ identityWeight: 0.5 }), Nn.cycleGanContract, {
    randomSteps: true,
    steps: 5,
    skip: { R3: game },
  }),
  contractCase(
    'trainer',
    'metaLearnAlgorithm',
    () =>
      Nn.metaLearnAlgorithm({
        model: new Nn.Linear(1, 1, { key: key(11) }),
        sampleTask: lineTask,
        iterations: 3,
        metaBatch: 2,
        innerRate: 0.1,
      }),
    Nn.metaContract,
    {
      randomSteps: true,
      steps: 5,
      failure: failureFixture(() =>
        Nn.metaLearnAlgorithm({
          model: new Nn.Linear(1, 1, { key: key(11) }),
          sampleTask: lineTask,
          iterations: 3,
          metaBatch: 2,
          loss: (p) => mul(sum(p), nan),
        }),
      ),
    },
  ),
  contractCase(
    'trainer',
    'neuralProcessAlgorithm',
    () =>
      Nn.neuralProcessAlgorithm({
        model: Nn.neuralProcess({ xDim: 1, yDim: 1, hidden: 4, key: key(12) }),
        sampleTask: () => ({ x: reshape(arange(6), [6, 1]), y: reshape(sin(arange(6)), [6, 1]) }),
        iterations: 3,
        batch: 2,
        contextSize: 3,
      }),
    Nn.neuralProcessContract,
    {
      steps: 5,
      // Targets that are NaN: the loss is NaN at the first iteration.
      failure: failureFixture(() =>
        Nn.neuralProcessAlgorithm({
          model: Nn.neuralProcess({ xDim: 1, yDim: 1, hidden: 4, key: key(12) }),
          sampleTask: () => ({ x: reshape(arange(6), [6, 1]), y: reshape(mul(sin(arange(6)), nan), [6, 1]) }),
          iterations: 3,
          batch: 2,
          contextSize: 3,
        }),
      ),
    },
  ),
  contractCase(
    'trainer',
    'truncatedBpttAlgorithm',
    () =>
      Nn.truncatedBpttAlgorithm(decay, { a: tensor(0.5) }, sequence, sequence, {
        truncate: { k1: 2, k2: 4 },
        loss: (o, t) => square(sub(o, t)),
        state0: tensor(0),
        epochs: 2,
      }),
    Nn.truncatedBpttContract,
    {
      steps: 8,
      failure: failureFixture(() =>
        Nn.truncatedBpttAlgorithm(decay, { a: tensor(0.5) }, sequence, sequence, {
          truncate: { k1: 2, k2: 4 },
          loss: (o) => mul(o, nan),
          state0: tensor(0),
        }),
      ),
    },
  ),
  // The attacks: a linear classifier, four points it gets right.
  contractCase(
    'solver',
    'pgdAlgorithm',
    () => Nn.pgdAlgorithm(logits, points, labels, { epsilon: 0.4, steps: 5 }),
    Nn.pgdContract,
    {
      startOnly: true,
      steps: 7,
      skip: { 'R3.stop': fixedBudget },
      failure: failureFixture(() => Nn.pgdAlgorithm(brokenLogits, points, labels, { epsilon: 0.4, steps: 5 })),
    },
  ),
  contractCase(
    'solver',
    'carliniWagnerAlgorithm',
    () => Nn.carliniWagnerAlgorithm(logits, points, labels, { steps: 6, c: 10 }),
    Nn.carliniWagnerContract,
    {
      steps: 8,
      skip: { 'R3.stop': fixedBudget },
      failure: failureFixture(() => Nn.carliniWagnerAlgorithm(brokenLogits, points, labels, { steps: 6, c: 10 })),
    },
  ),
  contractCase('solver', 'deepFoolAlgorithm', () => Nn.deepFoolAlgorithm(cubed, points), Nn.deepFoolContract, {
    steps: 9,
    skip: {
      R3: 'DeepFool linearises and steps to the nearest boundary: it evaluates no objective and ends when every input is fooled',
    },
    failure: failureFixture(() => Nn.deepFoolAlgorithm(brokenLogits, points)),
  }),
  contractCase(
    'solver',
    'squareAlgorithm',
    () => Nn.squareAlgorithm(logits, points, labels, { epsilon: 0.5, queries: 12 }),
    Nn.squareContract,
    {
      steps: 14,
      skip: { 'R3.stop': fixedBudget },
      failure: failureFixture(() => Nn.squareAlgorithm(brokenLogits, points, labels, { epsilon: 0.5, queries: 12 })),
    },
  ),
  // Compression: a layer quantised column by column or over a grid of scales, and a lottery-ticket search.
  contractCase('solver', 'gptqAlgorithm', () => Nn.gptqAlgorithm(weight, calibration, { bits: 4 }), Nn.gptqContract, {
    steps: 6,
    skip: { 'R3.stop': 'one step for each column: the run has a fixed length and no stop test' },
  }),
  contractCase(
    'solver',
    'awqAlgorithm',
    () => Nn.awqAlgorithm(weight, calibration, { bits: 3, gridSize: 4 }),
    Nn.awqContract,
    {
      steps: 8,
      skip: { 'R3.stop': 'a search over a fixed grid of exponents: it has no stop test' },
    },
  ),
  contractCase(
    'solver',
    'iterativeMagnitudePruningAlgorithm',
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
    Nn.pruneContract,
    {
      steps: 5,
      skip: {
        R3: 'the procedure prunes and rewinds: the training that minimises a loss is the caller’s, and the run logs the sparsity and the round’s evaluation',
      },
    },
  ),
  contractCase(
    'solver',
    'smoothingAlgorithm',
    () =>
      Nn.smoothingAlgorithm((x) => matmul(x, tensor([[1, -1]])), tensor([3]), {
        sigma: 1,
        nSelect: 20,
        perStep: 20,
        steps: 4,
      }),
    Nn.smoothingContract,
    {
      randomSteps: true,
      steps: 6,
      skip: { R3: 'a sampling estimate of a bound: it minimises nothing and converges to no point' },
    },
  ),
  contractCase(
    'solver',
    'ringAttentionAlgorithm',
    () => Nn.ringAttentionAlgorithm(queries, keys, values, { devices: 4, causal: true }),
    Nn.ringAttentionContract,
    { steps: 6, skip: { R3: 'a schedule of hops that computes exact attention: nothing is minimised' } },
  ),
  // A moment collector along a trajectory that walks one unit a step.
  onlineCase(
    'swagAlgorithm',
    () =>
      Nn.swagAlgorithm(
        { init: () => ({ w: tensor([0, 0]) }), step: (p) => ({ w: add(p['w'] as Value, 1) }) },
        { burnIn: 2, rank: 3 },
      ),
    {
      steps: 8,
      failure: failureFixture(() =>
        Nn.swagAlgorithm(
          { init: () => ({ w: tensor([0, 0]) }), step: (p) => ({ w: mul(p['w'] as Value, nan) }) },
          { burnIn: 0 },
        ),
      ),
    },
  ),
  // A thin product fitted to a matrix, by Adam from LoRA's start.
  solverCase('lowRankFitAlgorithm', () => Nn.lowRankFitAlgorithm(weight, { rank: 2, steps: 6, every: 2, alpha: 2 }), {
    startOnly: true,
    steps: 8,
    failure: failureFixture(() =>
      Nn.lowRankFitAlgorithm(weight, { rank: 2, steps: 4, learningRate: 1e300, optimiser: 'sgd' }),
    ),
  }),
  solverCase(
    'contrastiveDivergenceAlgorithm',
    () =>
      Nn.blocks.contrastiveDivergenceAlgorithm(bits, {
        hidden: 2,
        batchSize: 4,
        learningRate: 0.2,
        steps: 4,
        validation: sliceAxis(bits, 0, 0, 2),
        exactLogPartition: true,
      }),
    { randomSteps: true, steps: 4, skip: { R3: contrastive } },
  ),
  solverCase(
    'hopfieldRecallAlgorithm',
    () =>
      Nn.blocks.hopfieldRecallAlgorithm(Nn.blocks.classicalMemory(Nn.blocks.hopfieldWeights(stored)), corrupted, {
        patterns: stored,
      }),
    { steps: 20 },
  ),
  solverCase(
    'modernHopfieldAlgorithm',
    () =>
      Nn.blocks.modernHopfieldAlgorithm(
        tensor([
          [1, 0, 0],
          [0, 1, 0],
        ]),
        tensor([0.8, 0.3, 0.1]),
        20,
      ),
    {
      steps: 20,
    },
  ),
  // The decoders take one token a step: nothing is minimised and the run ends by its length.
  solverCase(
    'generationAlgorithm',
    () =>
      Nn.blocks.generationAlgorithm(Nn.blocks.mambaModel(7, 8, 1, { stateSize: 4, key: key(17) }), undefined, [1, 2], {
        maxNewTokens: 3,
      }),
    { steps: 5, skip: { R3: decoder } },
  ),
  solverCase('decodingAlgorithm', () => Nn.decodingAlgorithm(bigram, [0], { maxNewTokens: 4 }), {
    steps: 6,
    skip: { R3: decoder },
  }),
  solverCase(
    'decodingAlgorithm:sampled',
    () => Nn.decodingAlgorithm(bigram, [0], { maxNewTokens: 4, sample: true, temperature: 0.8, topK: 2 }),
    { randomSteps: true, steps: 6, skip: { R3: decoder } },
  ),
  solverCase('beamSearchAlgorithm', () => Nn.beamSearchAlgorithm(bigram, [0], { beamWidth: 2, maxNewTokens: 3 }), {
    steps: 5,
    skip: { R3: decoder },
  }),
  solverCase(
    'speculativeAlgorithm',
    () => Nn.speculativeAlgorithm(bigram, drafter, [0], { gamma: 2, maxNewTokens: 12 }),
    { randomSteps: true, steps: 6, skip: { R3: decoder } },
  ),
  // The fits that are one solve: a run each, with its end.
  pathCase('esnFit', (tracer, policy) =>
    Nn.esnFit(Nn.reservoir({ units: 4, spectralRadius: 0.9 }, key(18)), c0, c1, { washout: 2, tracer, policy }),
  ),
  pathCase('lastLayerLaplace', (tracer, policy) => {
    const model = net()
    const likelihood = Nn.gaussianLikelihood({ noise: 0.1 })
    return Nn.lastLayerLaplace(model, model.params, rows, { likelihood, tracer, policy })
  }),
]

export const notCovered: Readonly<Record<string, string>> = {}
