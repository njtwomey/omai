/**
 * The table of the observability test of networks: one row per indexed algorithm and estimator, each a small problem that
 * runs in a few milliseconds, on the data of the learn table (`observables-learn-cases.ts`). Not part of the public API:
 * `lib/networks/observables.test.ts` reads it, with the exemptions beside it.
 */

import { graphRecord, stackGraphs, xy } from '../lib/data/index.ts'
import { heatProblem, poissonProblem } from '../lib/dynamics/pde/index.ts'
import * as Net from '../lib/networks/index.ts'
import { gaussianLikelihood, Linear, mlp, reservoir } from '../lib/nn/index.ts'
import { sgd } from '../lib/optim/index.ts'
import { key, normal } from '../lib/random/index.ts'
import {
  add,
  arange,
  greater,
  matmul,
  mod,
  mul,
  reshape,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  take,
  tensor,
  where,
} from '../lib/tensor/index.ts'
import { contractCase, estimatorCase, failureFixture, type ObservableCase, solverCase } from '../lib/trace/index.ts'
import {
  binary,
  joined,
  multiOutput,
  N,
  noStop,
  regression,
  regressionOne,
  threeClasses,
  xBin,
  xCls3,
  xReg,
  xReg1,
  yBin,
  yCls3,
  yMulti,
  yReg,
} from './observables-learn-cases.ts'

// A differential equation with the points where its solution is known.
const poisson = poissonProblem()
const heat = heatProblem()

/** Two halves of the binary rows, as two clients or two tasks. */
const halves = [0, 1].map((h) =>
  xy(take(xBin, arange(h * 12, h * 12 + 12), 0) as Tensor, take(yBin, arange(h * 12, h * 12 + 12), 0) as Tensor),
)
const linear = () => new Linear(3, 2, { key: key(0) })
/** Six paths of two to seven nodes, stacked. */
const smallGraphs = stackGraphs([2, 3, 4, 5, 6, 7].map((n) => graphRecord(stack([arange(n - 1), arange(1, n)], 1))))
const federatedProblem = () => ({
  model: linear(),
  start: linear().params,
  clients: halves,
  classes: 2,
  optimiser: () => sgd({ learningRate: 0.1 }),
  localSteps: 2,
  mu: 0,
})
const continualProblem = () => ({
  model: linear(),
  start: linear().params,
  tasks: halves.map((h) => ({ train: h, test: h })),
  strategy: 'plain' as const,
  optimiser: () => sgd({ learningRate: 0.1 }),
  steps: 4,
  batchSize: 8,
  memory: 4,
  lambda: 1,
  fisherRows: 8,
  every: 2,
})
/** The runs of these two have a set length: neither tests for a stop, nor minimises one quantity over the run. */
const byRounds = {
  'R3.stop': 'a set number of rounds or tasks: nothing is tested',
  'R3.objective': 'each round or task trains on its own loss: nothing is minimised over the run as a whole',
}
const tokens = reshape(add(mod(arange(48), 5), 1), [8, 6])
const sequences = { x: tokens, y: tokens }
const fixedSteps = 'a fixed number of steps by design: there is no stop test'
// Differentially private SGD on a line, with the step length of the optimiser as the knob.
const dpSgd = (learningRate: number): ReturnType<typeof Net.dpSgdAlgorithm> =>
  Net.dpSgdAlgorithm(
    new Linear(1, 1, { key: key(0) }),
    { x: xReg1, y: reshape(yReg, [N, 1]) },
    {
      loss: (o, t) => sum(square(sub(o, t))),
      optimizer: sgd({ learningRate }),
      sampleRate: 0.5,
      clipNorm: 1,
      noiseMultiplier: 1,
      steps: 6,
      delta: 1e-5,
    },
  )

/** The cases of networks. */
export const cases: readonly ObservableCase[] = [
  // estimators of one call over the tensor library: reservoirs, a Laplace readout, noise contrast
  estimatorCase(
    'echoStateNetwork',
    () => Net.echoStateNetwork({ reservoir: reservoir({ units: 6, spectralRadius: 0.9 }, key(0)) }),
    regressionOne,
  ),
  estimatorCase(
    'lastLayerLaplaceEstimator',
    () => {
      const network = mlp([4, 3, 1], { key: key(0) })
      const likelihood = gaussianLikelihood({ noise: 0.5 })
      return Net.lastLayerLaplaceEstimator({ network, params: network.params, likelihood })
    },
    regression,
  ),
  // networks on the trainer base
  estimatorCase('mlpClassifier', () => Net.mlpClassifier({ hidden: [4], solver: 'gradient', epochs: 6 }), binary, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 6,
  }),
  estimatorCase('mlpRegressor', () => Net.mlpRegressor({ hidden: [4], solver: 'gradient', epochs: 6 }), regression, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 6,
  }),
  estimatorCase('autoencoder', () => Net.autoencoder({ code: 1, hidden: [4], epochs: 6 }), regression, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 6,
  }),
  estimatorCase(
    'variationalAutoencoder',
    () => Net.variationalAutoencoder({ latent: 2, hidden: [4], epochs: 6 }),
    regression,
    { base: 'observableTrainer', randomSteps: true, steps: 6 },
  ),
  estimatorCase(
    'vectorQuantisedAutoencoder',
    () => Net.vectorQuantisedAutoencoder({ codes: 4, slots: 2, codeWidth: 2, hidden: [4], epochs: 6 }),
    regression,
    { base: 'observableTrainer', randomSteps: true, steps: 6 },
  ),
  estimatorCase('simclr', () => Net.simclr({ code: 3, hidden: [4], projection: 2, epochs: 6 }), binary, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 6,
  }),
  estimatorCase('byol', () => Net.byol({ code: 3, hidden: [4], projection: 2, epochs: 6 }), binary, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 6,
  }),
  estimatorCase(
    'metricEncoder',
    () => Net.metricEncoder({ code: 3, hidden: [4], steps: 6, perClass: 4 }),
    { x: xCls3, y: yCls3 },
    { randomSteps: true, steps: 6, skip: noStop('a fixed number of steps: nothing is tested') },
  ),
  estimatorCase(
    'fewShotNetwork',
    () => Net.fewShotNetwork({ code: 3, hidden: [4], steps: 6, shots: 2, queries: 2 }),
    { x: xCls3, y: yCls3 },
    { randomSteps: true, steps: 6, skip: noStop('a fixed number of episodes: nothing is tested') },
  ),
  estimatorCase(
    'dualEncoder',
    () => Net.dualEncoder({ code: 3, steps: 6, batchSize: 8 }),
    { x: xReg, y: yMulti },
    { randomSteps: true, steps: 6, skip: noStop('a fixed number of steps: nothing is tested') },
  ),
  estimatorCase(
    'semiSupervisedClassifier',
    () => Net.semiSupervisedClassifier({ hidden: [4], steps: 6, batchSize: 8 }),
    // Four labelled rows of each class, the rest without.
    { x: xBin, y: where(greater(arange(N), 7), -1, yBin) },
    { randomSteps: true, steps: 6, skip: noStop('a fixed number of steps: nothing is tested') },
  ),
  estimatorCase(
    'conditionalVariationalAutoencoder',
    () => Net.conditionalVariationalAutoencoder({ latent: 2, hidden: [4], epochs: 6 }),
    threeClasses,
    { base: 'observableTrainer', randomSteps: true, steps: 6 },
  ),
  estimatorCase(
    'gcnClassifier',
    () => Net.gcnClassifier({ hidden: 3, steps: 4 }),
    { x: joined, y: [0, -1, -1, -1, -1, -1, -1, 1] },
    { startOnly: true, steps: 4, skip: noStop('a fixed number of steps: nothing is tested') },
  ),
  estimatorCase(
    'graphClassifier',
    () => Net.graphClassifier({ hidden: 3, layers: 2, epochs: 2, batchSize: 3 }),
    { x: smallGraphs, y: [0, 1, 0, 1, 0, 1] },
    { randomSteps: true, steps: 4, skip: noStop('a fixed number of epochs: nothing is tested') },
  ),
  estimatorCase(
    'graphRegressor',
    () => Net.graphRegressor({ hidden: 3, layers: 2, epochs: 2, batchSize: 3 }),
    { x: smallGraphs, y: [1, 2, 3, 4, 5, 6] },
    { randomSteps: true, steps: 4, skip: noStop('a fixed number of epochs: nothing is tested') },
  ),
  estimatorCase(
    'graphAutoencoder',
    () => Net.graphAutoencoder({ hidden: 3, latent: 2, steps: 4, validationFraction: 0.25 }),
    { x: joined },
    // With negatives 'all' (the default) every free pair is a negative: the steps draw nothing, the hold-out and weights do.
    { startOnly: true, steps: 4, skip: noStop('a fixed number of steps: nothing is tested') },
  ),
  estimatorCase(
    'variationalGraphAutoencoder',
    () => Net.variationalGraphAutoencoder({ hidden: 3, latent: 2, steps: 4, validationFraction: 0.25 }),
    { x: joined },
    { randomSteps: true, steps: 4, skip: noStop('a fixed number of steps: nothing is tested') },
  ),
  solverCase('federatedAveragingAlgorithm', () => Net.federatedAveragingAlgorithm(federatedProblem()), {
    steps: 3,
    skip: byRounds,
  }),
  solverCase('continualAlgorithm', () => Net.continualAlgorithm(continualProblem()), {
    randomSteps: true,
    steps: 2,
    skip: byRounds,
  }),
  estimatorCase(
    'physicsInformedOscillator',
    () => Net.physicsInformedOscillator({ hidden: [3], steps: 4, polish: 2, collocation: 8 }),
    { x: [[0], [0.5], [1]], y: [1, 0, -0.5] },
    { base: 'observableTrainer', randomSteps: true, steps: 6 },
  ),
  estimatorCase(
    'federatedClassifier',
    () => Net.federatedClassifier({ clients: 2, split: 'uniform', rounds: 4, localSteps: 2 }),
    binary,
    { startOnly: true, steps: 4, skip: noStop('a fixed number of rounds: nothing is tested') },
  ),
  estimatorCase(
    'continualClassifier',
    () => Net.continualClassifier({ tasks: 2, hidden: [3], steps: 4, batchSize: 8 }),
    binary,
    {
      randomSteps: true,
      steps: 2,
      skip: {
        ...noStop('one step a task: the run ends when the tasks do'),
        'R3.objective': 'each task is trained on its own loss: nothing is minimised over the run as a whole',
      },
    },
  ),
  estimatorCase(
    'neuralOdeClassifier',
    () => Net.neuralOdeClassifier({ hidden: [4], epochs: 6, batchSize: 12 }),
    binary,
    { base: 'observableTrainer', randomSteps: true, steps: 6 },
  ),
  estimatorCase('progressiveKan', () => Net.progressiveKan({ stepsPerStage: 3 }), regressionOne, {
    randomSteps: true,
    steps: 12,
  }),
  estimatorCase('bayesByBackpropClassifier', () => Net.bayesByBackpropClassifier({ hidden: [], epochs: 6 }), binary, {
    base: 'observableTrainer',
    randomSteps: true,
    kind: 'bayesian',
    steps: 6,
  }),
  estimatorCase(
    'bayesByBackpropRegressor',
    () => Net.bayesByBackpropRegressor({ hidden: [], noise: 0.1, epochs: 6 }),
    regression,
    { base: 'observableTrainer', randomSteps: true, kind: 'bayesian', steps: 6 },
  ),
  // Six 4 by 4 pictures: the digits of the class shift every pixel, so the classes separate.
  estimatorCase(
    'imageClassifier',
    () => Net.imageClassifier({ epochs: 3, batchSize: 8 }),
    { x: add(reshape(yBin, [N, 1]), mul(normal(key(21), [N, 16]), 0.1)), y: yBin },
    { base: 'observableTrainer', randomSteps: true, steps: 9 },
  ),
  estimatorCase('sequenceModelTrainer', () => Net.sequenceModelTrainer({ dim: 8, steps: 4, batchSize: 4 }), sequences, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 4,
  }),
  contractCase(
    'solver',
    'domainAdaptationAlgorithm',
    () =>
      Net.domainAdaptationAlgorithm({
        extractor: new Linear(3, 4, { key: key(0) }),
        head: new Linear(4, 2, { key: key(1) }),
        source: { x: xBin, y: yBin },
        target: { x: xCls3 },
        method: 'coral',
        steps: 6,
      }),
    Net.domainAdaptationContract,
    { randomSteps: true, steps: 6, skip: noStop(fixedSteps) },
  ),
  contractCase('solver', 'dpSgdAlgorithm', () => dpSgd(0.01), Net.dpSgdContract, {
    randomSteps: true,
    steps: 6,
    skip: noStop('a fixed number of noisy steps: the privacy budget, not convergence, bounds the run'),
    // A step so long that the loss overflows: the run ends diverged (L-B4).
    failure: failureFixture(() => dpSgd(1e200)),
  }),
  contractCase(
    'solver',
    'modelInversionAlgorithm',
    () =>
      Net.modelInversionAlgorithm(
        (x) =>
          matmul(
            x,
            tensor([
              [1, -1],
              [1, -1],
            ]),
          ),
        0,
        [2],
        { steps: 10 },
      ),
    Net.inversionContract,
    { steps: 10, skip: noStop(fixedSteps) },
  ),
  contractCase(
    'solver',
    'gradientLeakageAlgorithm',
    () => {
      const layer = new Linear(2, 2, { key: key(0) })
      return Net.gradientLeakageAlgorithm((p, x) => layer.apply(p, x), layer.params, layer.params, 0, [2], {
        steps: 6,
      })
    },
    Net.leakageContract,
    // Its randomness is the dummy input it starts from (the init key); the steps descend from there.
    { startOnly: true, steps: 6, skip: noStop(fixedSteps) },
  ),
  // physics-informed networks: a differential equation as the objective, the conditions as the data
  solverCase(
    'physicsInformedAlgorithm',
    () =>
      Net.physicsInformedAlgorithm(heat, heat.conditions(), {
        hidden: [4],
        points: 8,
        steps: 6,
        polish: 2,
        learn: ['nu'],
        causal: 1,
      }),
    {
      startOnly: true,
      steps: 8,
      failure: failureFixture(() =>
        Net.physicsInformedAlgorithm(heat, heat.conditions(), {
          hidden: [4],
          points: 8,
          steps: 4,
          learningRate: 1e300,
        }),
      ),
    },
  ),
  // a two-tower contrastive encoder on two views of the same rows: retrieval, alignment and the gap between the views
  solverCase(
    'contrastiveDualEncoderAlgorithm',
    () =>
      Net.contrastiveDualEncoderAlgorithm(
        { a: xReg, b: yMulti },
        { hidden: [4], dim: 2, batchSize: 8, steps: 6, loss: 'sigmoid', temperature: 0.2 },
      ),
    {
      randomSteps: true,
      steps: 8,
      failure: failureFixture(() =>
        Net.contrastiveDualEncoderAlgorithm(
          { a: xReg, b: yMulti },
          { hidden: [4], dim: 2, batchSize: 8, steps: 4, learningRate: 1e300 },
        ),
      ),
    },
  ),
  estimatorCase(
    'contrastiveDualEncoder',
    () => Net.contrastiveDualEncoder({ hidden: [4], dim: 2, batchSize: 8, steps: 6 }),
    multiOutput,
    { randomSteps: true, steps: 8 },
  ),
  estimatorCase(
    'physicsInformedNetwork',
    () => Net.physicsInformedNetwork({ problem: poisson, hidden: [4], points: 8, steps: 6 }),
    poisson.conditions(),
    { startOnly: true, steps: 8 },
  ),
]

/** Indexed exports with no case, and the reason for each. */
export const notCovered: Readonly<Record<string, string>> = {}
