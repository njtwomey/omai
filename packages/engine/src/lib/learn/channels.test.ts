import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { heatProblem } from '../dynamics/pde/index.ts'
import { defineEstimator, NOTHING_TO_OBSERVE } from '../estimator/index.ts'
import * as Lin from '../linear/index.ts'
import { contrastiveDualEncoderChannels } from '../networks/contrastive-dual-encoder.ts'
import { domainAdaptationChannels } from '../networks/domain-adaptation.ts'
import { dpSgdChannels } from '../networks/dp-sgd.ts'
import * as Networks from '../networks/index.ts'
import { physicsInformedChannels } from '../networks/physics-informed-network.ts'
import { gradientLeakageChannels, modelInversionChannels } from '../networks/privacy-attacks.ts'
import { Linear } from '../nn/index.ts'
import { sgd } from '../optim/index.ts'
import { key, normal } from '../random/index.ts'
import { svc } from '../svm/index.ts'
import * as tf from '../tensor/index.ts'
import {
  add,
  arange,
  cos,
  div,
  equal,
  floor,
  greater,
  matmul,
  mod,
  mul,
  sin,
  sliceAxis,
  stack,
  sub,
  tensor,
  toFlat,
  where,
  zeros,
} from '../tensor/index.ts'
import { activeLearningChannels } from './active-learning.ts'
import {
  coTeachingChannels,
  coTrainingChannels,
  dawidSkeneChannels,
  graphLabelChannels,
  labelModelChannels,
  laplacianRlsChannels,
  lmnnChannels,
  multipleInstanceChannels,
  naiveBayesChannels,
  ncaChannels,
  selfTrainingChannels,
  tanChannels,
  triTrainingChannels,
} from './channels.ts'
import { dbnChannels, positionBasedChannels } from './click-models.ts'
import { adaptiveConformalChannels, crossConformalChannels } from './conformal.ts'
import { bayesianCoresetChannels, herdingChannels, kCenterGreedyChannels } from './coresets.ts'
import { kliepChannels } from './density-ratio.ts'
import { ddmChannels } from './drift.ts'
import { rfeChannels, rfecvChannels } from './feature-selection-wrappers.ts'
import * as Learn from './index.ts'
import { knockoffScaleChannels } from './knockoffs.ts'
import { ladderChannels, thresholdoutChannels } from './model-selection/adaptive.ts'
import { bootstrap632Channels } from './model-selection/criteria.ts'
import {
  crossValidateChannels,
  crossValPredictChannels,
  learningCurveChannels,
  permutationTestChannels,
} from './model-selection/cross-validation.ts'
import * as Selection from './model-selection/index.ts'
import * as Sel from './model-selection/index.ts'
import { evaluateCandidatesChannels, nestedCrossValidationChannels } from './model-selection/search.ts'
import { mrmrChannels } from './mrmr.ts'
import { gaussianNaiveBayes } from './naive-bayes.ts'
import { pavaChannels } from './pava.ts'
import { hartCondensingChannels } from './preprocessing/hart-condensing.ts'
import * as Preprocessing from './preprocessing/index.ts'
import { reliefChannels } from './relief.ts'
import { selfPacedChannels } from './self-paced.ts'
import { s3vmChannels } from './semi-supervised.ts'
import { emPriorAdjustmentChannels } from './shift.ts'
import { lassoStabilityChannels } from './stability-selection.ts'
import { streamActiveLearningChannels } from './stream-active-learning.ts'
import { svfmChannels } from './svfm.ts'
import { biasVarianceChannels, degreesOfFreedomChannels, rademacherChannels } from './theory.ts'
import { deepEnsembleChannels, mcDropoutChannels } from './uncertainty.ts'

const exByColumnSum = defineEstimator(
  {
    name: 'sums',
    kind: 'regressor',
    channels: NOTHING_TO_OBSERVE,
    fit: (d) => ({ imp: tf.toFlat(tf.sum(d.x, 0)) }),
    methods: (p) => ({
      featureImportances: p.imp,
      predict: (x) => tf.full([tf.asTensor(x).shape[0] as number], 0),
    }),
  },
  {},
)
const exZero = defineEstimator(
  {
    name: 'exZero',
    kind: 'regressor',
    channels: NOTHING_TO_OBSERVE,
    fit: () => ({}),
    methods: () => ({ predict: (x) => tf.full([tf.asTensor(x).shape[0] as number], 0) }),
  },
  {},
)
const exCoin = defineEstimator(
  {
    name: 'coin',
    kind: 'classifier',
    channels: NOTHING_TO_OBSERVE,
    fit: () => ({}),
    methods: () => ({
      classes: [0, 1],
      predict: (x) => tf.full([tf.asTensor(x).shape[0] as number], 0),
      predictProba: (x) => tf.full([tf.asTensor(x).shape[0] as number, 2], 0.5),
    }),
  },
  {},
)
const exRegression = {
  x: [
    [1, 5, 2],
    [2, 5, 1],
    [3, 4, 2],
    [1, 4, 3],
  ],
  y: [0, 1, 0, 1],
}
const exBlobs = {
  x: [
    [0, 5],
    [0.2, 1],
    [0.1, -3],
    [3, 4],
    [3.1, 0],
    [2.9, -4],
  ],
  y: [0, 0, 0, 1, 1, 1],
}
const exBinary = {
  x: [
    [0, 0, 0],
    [0, 0, 1],
    [1, 1, 0],
    [1, 1, 1],
    [0, 0, 1],
    [1, 1, 0],
    [0, 0, 0],
    [1, 1, 1],
  ],
  y: [0, 0, 0, 0, 1, 1, 1, 1],
}
const exSemi = {
  x: [
    [0, 0],
    [0.2, 0.1],
    [0.1, 0.3],
    [5, 5],
    [5.2, 5.1],
    [5.1, 5.3],
  ],
  y: [0, -1, -1, 1, -1, -1],
}
const exVotes = [
  [0, 0, 1],
  [1, 1, 1],
  [0, 0, 0],
  [1, 0, 1],
  [1, 1, 0],
  [0, 0, 0],
]
const exLaplacian = {
  kernel: 'rbf',
  gamma: 1,
  degree: 3,
  coef0: 1,
  gammaA: 0.1,
  gammaI: 1,
  nNeighbors: 1,
  graphGamma: 1,
  normalised: false,
} as const
const exGraph = { kernel: 'rbf', gamma: 0.5, nNeighbors: 7, alpha: 0.2, maxIterations: 30, tol: 1e-3 } as const
const N = 24
const i = arange(N)
const c0 = sin(i)
const c1 = cos(mul(i, 2))
const c2 = sin(add(mul(i, 5), 1))
const c3 = sub(mod(i, 7), 3)
const wobble = sin(mul(i, 11))
const yBin = mod(i, 2)
const xBin = stack([add(c0, mul(yBin, 4)), add(c1, mul(yBin, 4)), c2], 1)
const yReg = add(add(sub(mul(c0, 3), mul(c3, 2)), 1), mul(wobble, 0.1))
const xReg = stack([c0, c1, c2, c3], 1)
const d0 = mod(i, 3)
const d1 = mod(floor(div(i, 3)), 2)
const d2 = mod(floor(div(i, 6)), 3)
const xDiscrete = stack([d0, d1, d2], 1)
const yDiscrete = mod(add(d0, d1), 2)
const binary = { x: xBin, y: yBin }
const regression = { x: xReg, y: yReg }
const gnb = Learn.gaussianNaiveBayes()
const ols = Lin.linearModel({ family: 'gaussian' })
const ramp = arange(80)
const shifted = add(where(greater(ramp, 39), 10, 0), mul(mod(ramp, 5), 0.1))
const errors = where(greater(ramp, 39), 1, where(equal(mod(ramp, 20), 0), 1, 0))
const flatBin = toFlat(yBin)
const predictions = toFlat(mul(yReg, 0.9))
const targets = toFlat(yReg)
const ladderLosses = [...toFlat(sub(0.5, mul(arange(N), 0.01)))]
const logLikelihoods = stack([where(equal(mod(i, 2), 0), 1, 0), where(equal(mod(i, 2), 0), 0, 1), c2], 1)
const rademacherInput = stack([c0, c1, c2], 0)
const targetProba = stack([sub(1, add(0.5, mul(c0, 0.4))), add(0.5, mul(c0, 0.4))], 1)
const covariance = tensor([
  [1, 0.9],
  [0.9, 1],
])
const noisyRamp = toFlat(add(arange(12), mul(sin(mul(arange(12), 5)), 4)))
const sessions = [...toFlat(arange(12))].map((s) => ({
  items: [...toFlat(mod(add(arange(3), s), 4))],
  clicks: [...toFlat(where(equal(mod(add(arange(3), s), 3), 0), 1, 0))],
}))

describeAlgorithmChannels([
  algorithmRow(
    () => {
      const problem = heatProblem()
      return Networks.physicsInformedAlgorithm(problem, problem.conditions(), {
        hidden: [4],
        points: 8,
        steps: 6,
        polish: 3,
        learn: ['nu'],
        causal: 1,
        balance: 'ntk',
        balanceEvery: 3,
      })
    },
    physicsInformedChannels,
    10,
  ),
  algorithmRow(
    () =>
      Networks.contrastiveDualEncoderAlgorithm(
        {
          a: [
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 1],
          ],
          b: [[1], [2], [3], [4]],
        },
        { hidden: [4], dim: 2, batchSize: 4, steps: 6 },
      ),
    contrastiveDualEncoderChannels,
    8,
  ),
  algorithmRow(
    () =>
      Learn.svfmAlgorithm(
        { x: [[0], [0.1], [-0.1], [0.05]], y: [1, -1, 1, -1] },
        { hidden: 4, grid: 2, steps: 6, selection: 'forward-filtering', losses: { transport: 0.1, variance: 0.1 } },
      ),
    svfmChannels,
    8,
  ),
  algorithmRow(
    () =>
      Learn.activeLearningAlgorithm(exCoin, {
        labeled: { x: [[0], [1]], y: [0, 1] },
        pool: [[0.2], [0.8]],
        oracle: () => [0],
        strategy: Learn.uncertaintySampling(),
        budget: 2,
        evaluation: { x: [[0], [1]], y: [0, 1] },
        scoring: 'accuracy',
      }),
    activeLearningChannels,
    5,
  ),
  algorithmRow(() => Learn.positionBasedAlgorithm(sessions, 4), positionBasedChannels, 30),
  algorithmRow(() => Learn.dbnAlgorithm(sessions, 4), dbnChannels, 30),
  algorithmRow(() => Learn.crossConformalAlgorithm(ols, regression, { cv: 3 }), crossConformalChannels, 10),
  algorithmRow(
    () => Learn.adaptiveConformalAlgorithm(predictions, targets, { alpha: 0.2, gamma: 0.1 }),
    adaptiveConformalChannels,
    24,
  ),
  algorithmRow(() => Learn.kCenterGreedyAlgorithm(xBin, 5), kCenterGreedyChannels, 10),
  algorithmRow(() => Learn.herdingAlgorithm(xBin, 5, { gamma: 1 }), herdingChannels, 10),
  algorithmRow(() => Learn.bayesianCoresetAlgorithm(logLikelihoods, 5), bayesianCoresetChannels, 10),
  algorithmRow(() => Learn.kliepAlgorithm([[0], [1], [2]], [[1], [2], [3]], { sigma: 1 }), kliepChannels, 20),
  algorithmRow(
    () =>
      Networks.domainAdaptationAlgorithm({
        extractor: new Linear(3, 4, { key: key(1) }),
        head: new Linear(4, 2, { key: key(2) }),
        source: {
          x: [
            [1, 0, 2],
            [5, 4, 1],
            [0, 1, 1],
            [4, 5, 2],
          ],
          y: [0, 1, 0, 1],
        },
        target: {
          x: [
            [2, 1, 2],
            [6, 5, 1],
            [1, 2, 1],
            [5, 6, 2],
          ],
        },
        method: 'coral',
        steps: 6,
      }),
    domainAdaptationChannels,
    6,
  ),
  algorithmRow(
    () =>
      Networks.dpSgdAlgorithm(
        new Linear(1, 1, { key: key(1) }),
        { x: [[1], [2], [3], [4]], y: [[1], [2], [3], [4]] },
        {
          loss: (o, t) => tf.sum(tf.square(tf.sub(o, t))),
          optimizer: sgd({ learningRate: 0.01 }),
          sampleRate: 0.5,
          clipNorm: 1,
          noiseMultiplier: 1,
          steps: 5,
          delta: 1e-5,
        },
      ),
    dpSgdChannels,
    5,
  ),
  algorithmRow(() => Learn.ddmAlgorithm(errors), ddmChannels, 60),
  algorithmRow(() => Learn.eddmAlgorithm(errors, { minErrors: 5 }), ddmChannels, 60),
  algorithmRow(() => Learn.adwinAlgorithm(shifted, { delta: 0.01 }), ddmChannels, 60),
  algorithmRow(() => Learn.kswinAlgorithm(shifted, { windowSize: 40, statSize: 15, alpha: 0.01 }), ddmChannels, 60),
  algorithmRow(() => Learn.rfeAlgorithm(exByColumnSum, exRegression, { nFeaturesToSelect: 1 }), rfeChannels, 10, [
    () =>
      Learn.rfeAlgorithm(exByColumnSum, exRegression, {
        nFeaturesToSelect: 1,
        evaluation: exRegression,
        scoring: 'neg_mean_squared_error',
      }),
  ]),
  algorithmRow(
    () => Learn.rfecvAlgorithm(exByColumnSum, exRegression, { cv: 2, scoring: 'neg_mean_squared_error' }, key(0)),
    rfecvChannels,
    10,
  ),
  algorithmRow(() => Learn.knockoffScaleAlgorithm(covariance), knockoffScaleChannels, 30),
  algorithmRow(
    () => Learn.ncaAlgorithm(exBlobs, { init: 'identity', maxIterations: 20, gradTol: 1e-6, nComponents: 1 }, key(0)),
    ncaChannels,
    20,
  ),
  algorithmRow(
    () =>
      Learn.lmnnAlgorithm(
        exBlobs,
        { nNeighbors: 1, mu: 0.5, init: 'identity', maxIterations: 10, learningRate: 1e-3, tol: 1e-9 },
        key(0),
      ),
    lmnnChannels,
    10,
  ),
  algorithmRow(() => Learn.mrmrAlgorithm(xDiscrete, yDiscrete, 2), mrmrChannels, 10),
  algorithmRow(
    () =>
      Learn.naiveBayesAlgorithm(
        { x: [[0], [1], [0], [1]], y: [0, 1, 0, 1] },
        { family: 'bernoulli', alpha: 1, varSmoothing: 1e-9, binarize: 0, norm: false, fitPrior: true },
      ),
    naiveBayesChannels,
    10,
  ),
  algorithmRow(() => Learn.tanAlgorithm(exBinary, {}), tanChannels, 10),
  algorithmRow(
    () =>
      Learn.coTeachingAlgorithm(
        { x: [[0], [1], [5], [6]], y: [0, 0, 1, 1] },
        { estimator: gaussianNaiveBayes(), forgetRate: 0.25, rampRounds: 2, maxRounds: 4 },
      ),
    coTeachingChannels,
    6,
  ),
  algorithmRow(() => Learn.pavaAlgorithm(noisyRamp), pavaChannels, 40),
  algorithmRow(
    () =>
      Networks.modelInversionAlgorithm(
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
    modelInversionChannels,
    10,
  ),
  algorithmRow(
    () => {
      const layer = new Linear(2, 2, { key: key(3) })
      return Networks.gradientLeakageAlgorithm((p, x) => layer.apply(p, x), layer.params, layer.params, 0, [2], {
        steps: 6,
      })
    },
    gradientLeakageChannels,
    6,
  ),
  algorithmRow(() => Learn.reliefAlgorithm(xBin, yBin, { k: 2 }), reliefChannels, 30),
  algorithmRow(
    () =>
      Learn.selfPacedAlgorithm(
        { x: [[0], [0.2], [0.4], [5], [5.2], [5.4], [5.1]], y: [0, 0, 0, 1, 1, 1, 0] },
        {
          estimator: gaussianNaiveBayes(),
          lambda0: 1,
          startFraction: 0.5,
          growth: 2,
          rounds: 4,
          weighting: 'hard',
          loss: null,
        },
      ),
    selfPacedChannels,
    6,
  ),
  algorithmRow(
    () =>
      Learn.selfTrainingAlgorithm(
        { x: [[0], [0.2], [0.4], [5], [5.2], [5.4]], y: [0, -1, -1, 1, -1, -1] },
        { estimator: gaussianNaiveBayes(), criterion: 'threshold', threshold: 0.75, kBest: 10, maxIterations: 10 },
      ),
    selfTrainingChannels,
    10,
  ),
  algorithmRow(
    () =>
      Learn.coTrainingAlgorithm(exSemi, {
        estimator: gaussianNaiveBayes(),
        viewA: null,
        viewB: null,
        growth: 2,
        pool: 10,
        threshold: 0.5,
        maxRounds: 5,
      }),
    coTrainingChannels,
    10,
  ),
  algorithmRow(
    () =>
      Learn.triTrainingAlgorithm(
        { x: [[0], [1], [2], [5], [6], [7]], y: [0, 0, -1, 1, 1, -1] },
        { estimator: gaussianNaiveBayes(), maxRounds: 3 },
      ),
    triTrainingChannels,
    10,
  ),
  algorithmRow(
    () => Learn.labelPropagationAlgorithm({ x: [[0], [1], [10], [11]], y: [0, -1, 1, -1] }, exGraph),
    graphLabelChannels,
    30,
  ),
  algorithmRow(
    () => Learn.labelSpreadingAlgorithm({ x: [[0], [1], [10], [11]], y: [0, -1, 1, -1] }, exGraph),
    graphLabelChannels,
    30,
  ),
  algorithmRow(
    () => Learn.laplacianRlsAlgorithm({ x: [[0], [1], [5]], y: [0, -1, 1] }, exLaplacian),
    laplacianRlsChannels,
    3,
  ),
  algorithmRow(
    () =>
      Learn.s3vmAlgorithm(
        { x: [[0], [1], [5], [6]], y: [0, -1, -1, 1] },
        {
          estimator: svc({ kernel: 'linear' }),
          unlabelledWeight: 1,
          startWeight: 0.1,
          positiveFraction: null,
          maxIterations: 50,
        },
      ),
    s3vmChannels,
    20,
  ),
  algorithmRow(() => Learn.emPriorAdjustmentAlgorithm(tensor([0.5, 0.5]), targetProba), emPriorAdjustmentChannels, 50),
  algorithmRow(() => Learn.lassoStabilityAlgorithm(xReg, yReg, { q: 2 }), lassoStabilityChannels, 30),
  algorithmRow(
    () =>
      Learn.streamActiveLearningAlgorithm(gnb, {
        labeled: { x: sliceAxis(xBin, 0, 0, 6), y: sliceAxis(yBin, 0, 0, 6) },
        stream: sliceAxis(xBin, 0, 6, N),
        oracle: (row) => flatBin[row + 6] ?? 0,
        threshold: 0.1,
      }),
    streamActiveLearningChannels,
    30,
    [
      () =>
        Learn.streamActiveLearningAlgorithm(exCoin, {
          labeled: { x: [[0], [1]], y: [0, 1] },
          stream: [[0.2], [0.8], [0.5]],
          oracle: () => 0,
          threshold: 0,
          evaluation: { x: [[0], [1]], y: [0, 1] },
          scoring: 'accuracy',
        }),
    ],
  ),
  algorithmRow(() => Learn.rademacherAlgorithm(rademacherInput, { draws: 6 }), rademacherChannels, 6),
  algorithmRow(
    () =>
      Learn.biasVarianceAlgorithm({
        sample: (k) => ({ x: [Float64Array.from([0])], y: Float64Array.from(toFlat(normal(k, [4]))) }),
        fit: (_x, y) => {
          const m = y.reduce((a, b) => a + b, 0) / y.length
          return () => m
        },
        testX: [Float64Array.from([0])],
        truth: [0],
        repeats: 6,
        key: key(0),
      }),
    biasVarianceChannels,
    6,
  ),
  algorithmRow(
    () => Learn.degreesOfFreedomAlgorithm((y) => y, toFlat(zeros([6])), 1, { draws: 6 }),
    degreesOfFreedomChannels,
    6,
  ),
  algorithmRow(() => Learn.deepEnsembleAlgorithm(ols, regression, { members: 3 }), deepEnsembleChannels, 10),
  algorithmRow(() => Learn.mcDropoutAlgorithm((k) => normal(k, [2]), { passes: 6 }), mcDropoutChannels, 6),
  algorithmRow(
    () =>
      Learn.dawidSkeneAlgorithm(exVotes, {
        mode: 'one-coin',
        classes: null,
        smoothing: 0,
        maxIterations: 50,
        tol: 1e-10,
        mSteps: 5,
      }),
    dawidSkeneChannels,
    50,
  ),
  algorithmRow(
    () =>
      Learn.labelModelAlgorithm(exVotes, {
        classes: null,
        ignore: [],
        classBalance: null,
        maxIterations: 50,
        tol: 1e-12,
      }),
    labelModelChannels,
    50,
  ),
  algorithmRow(
    () =>
      Learn.multipleInstanceAlgorithm(Learn.bagData([[0], [0.1], [3], [0.2]], [0, 0, 1, 1], { y: [0, 0, 1, 1] }), {
        estimator: gaussianNaiveBayes(),
        mode: 'instance',
        maxIterations: 10,
      }),
    multipleInstanceChannels,
    10,
  ),
  algorithmRow(
    () => Sel.thresholdoutAlgorithm(binary, binary, [(row) => row[0] ?? 0, (row) => row[1] ?? 0]),
    thresholdoutChannels,
    4,
  ),
  algorithmRow(() => Sel.ladderAlgorithm(ladderLosses, { step: 0.05 }), ladderChannels, 24),
  algorithmRow(() => Sel.bootstrap632Algorithm(ols, regression, { nBootstraps: 6 }), bootstrap632Channels, 10),
  algorithmRow(
    () =>
      Selection.crossValidateAlgorithm(
        exZero,
        { x: [[0], [1], [2], [3]], y: [1, 1, 1, 1] },
        { cv: 2, scoring: 'neg_mean_squared_error' },
      ),
    crossValidateChannels,
    5,
    [
      () =>
        Selection.crossValidateAlgorithm(
          exZero,
          { x: [[0], [1], [2], [3]], y: [1, 1, 1, 1] },
          { cv: 2, scoring: 'neg_mean_squared_error', returnTrainScore: true },
        ),
    ],
  ),
  algorithmRow(() => Sel.crossValPredictAlgorithm(ols, regression, { cv: 3 }), crossValPredictChannels, 10),
  algorithmRow(
    () => Sel.learningCurveAlgorithm(ols, regression, { cv: 2, trainSizes: [0.5, 1] }),
    learningCurveChannels,
    10,
  ),
  algorithmRow(
    () =>
      Selection.permutationTestAlgorithm(
        exZero,
        { x: [[0], [1], [2], [3]], y: [1, 2, 3, 4] },
        { cv: 2, nPermutations: 5 },
      ),
    permutationTestChannels,
    10,
  ),
  algorithmRow(
    () => Sel.evaluateCandidatesAlgorithm(ols, [{ alpha: 0.1 }, { alpha: 1 }], regression, { cv: 2 }),
    evaluateCandidatesChannels,
    10,
  ),
  algorithmRow(
    () => Sel.nestedCrossValidationAlgorithm(ols, { alpha: [0.1, 1] }, regression, { outerCv: 2, innerCv: 2 }),
    nestedCrossValidationChannels,
    10,
  ),
  algorithmRow(
    () => Preprocessing.hartCondensingAlgorithm({ x: [[0], [1], [2], [3], [4], [5]], y: [0, 0, 0, 1, 1, 1] }),
    hartCondensingChannels,
    60,
  ),
])
