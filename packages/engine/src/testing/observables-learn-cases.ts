/**
 * The table of the observability test of learn: one row per indexed algorithm and estimator, each a small problem that runs in
 * a few milliseconds. The data are built with the tensor library: twenty-four rows of smooth columns, with the class
 * shifting the columns so that the classes separate, for each kind of task (two classes, three classes, a regression, a
 * multilabel target, a target with unlabelled rows, discrete features, votes, bags). Not part of the public API:
 * `lib/learn/observables.test.ts` reads it, with the exemptions beside it.
 */

import { normal as gaussian } from '../lib/dists/index.ts'
import type { LearnData, Resampler } from '../lib/estimator/index.ts'
import { adjacencyMatrix, barbellGraph } from '../lib/graph/index.ts'
import * as Learn from '../lib/learn/index.ts'
import * as Sel from '../lib/learn/model-selection/index.ts'
import * as Pre from '../lib/learn/preprocessing/index.ts'
import * as Lin from '../lib/linear/index.ts'
import { key, normal } from '../lib/random/index.ts'
import { dict, real } from '../lib/space/index.ts'
import * as Svm from '../lib/svm/index.ts'
import {
  add,
  arange,
  cos,
  div,
  equal,
  exp,
  floor,
  greater,
  log,
  mod,
  mul,
  sin,
  sliceAxis,
  square,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../lib/tensor/index.ts'
import {
  contractCase,
  defineMethod,
  estimatorCase,
  failureFixture,
  methodCase,
  type ObservableCase,
  onlineCase,
  scalar,
  solverCase,
} from '../lib/trace/index.ts'

// The data. Row i has the columns sin(i), cos(2i), sin(5i + 1) and (i mod 7) - 3.
export const N = 24
export const i: Value = arange(N)
const c0 = sin(i)
const c1 = cos(mul(i, 2))
const c2 = sin(add(mul(i, 5), 1))
const c3 = sub(mod(i, 7), 3)
const wobble = sin(mul(i, 11))
// Labels that alternate, so every fold and every subsample sees every class; the class moves the first two columns.
export const yBin: Value = mod(i, 2)
export const yCls3: Value = mod(i, 3)
export const xBin: Value = stack([add(c0, mul(yBin, 4)), add(c1, mul(yBin, 4)), c2], 1)
export const xCls3: Value = stack([add(c0, mul(yCls3, 4)), add(c1, mul(yCls3, 2)), c2], 1)
export const yReg: Value = add(add(sub(mul(c0, 3), mul(c3, 2)), 1), mul(wobble, 0.1))
export const xReg: Value = stack([c0, c1, c2, c3], 1)
export const xReg1: Value = stack([c0], 1)
// Two labels at once, and two real targets.
const yLabels = stack([yBin, where(greater(c0, 0), 1, 0)], 1)
const yLabels3 = stack([yBin, where(greater(c0, 0), 1, 0), where(greater(c1, 0), 1, 0)], 1)
export const yMulti: Value = stack([yReg, mul(yReg, 2)], 1)
const yMultiClass = stack([yBin, yCls3], 1)
// A target with every third row labelled: -1 marks the others.
const labelled = equal(mod(i, 3), 0)
const ySemi = where(labelled, yBin, -1)
// Discrete features: three columns of small integers, and a class that depends on the first two together.
const d0 = mod(i, 3)
const d1 = mod(floor(div(i, 3)), 2)
const d2 = mod(floor(div(i, 6)), 3)
const xDiscrete = stack([d0, d1, d2], 1)
const yDiscrete = mod(add(d0, d1), 2)
// Votes of three labelling functions on two classes, -1 for an abstention.
const flipEvery = (period: number, y: Value): Value => where(equal(mod(i, period), 0), sub(1, y), y)
const votes = stack([yBin, flipEvery(5, yBin), where(equal(mod(i, 7), 0), -1, flipEvery(4, yBin))], 1)
// Positive and unlabelled rows: a third of the positives are known.
const yPositiveUnlabelled = where(equal(mod(i, 4), 1), 1, 0)
const bags = [...toFlat(floor(div(i, 6)))]
// A bag label for every instance of the bag, as multiple-instance learning has it.
const bagLabels = mod(floor(div(i, 6)), 2)

export const binary: { readonly x: Value; readonly y: Value } = { x: xBin, y: yBin }
export const threeClasses: { readonly x: Value; readonly y: Value } = { x: xCls3, y: yCls3 }
export const regression: { readonly x: Value; readonly y: Value } = { x: xReg, y: yReg }

/** Two cliques of four nodes joined by one edge, as an adjacency matrix. */
export const joined: Tensor = adjacencyMatrix(barbellGraph(4, 0), { weighted: false })
export const regressionOne: { readonly x: Value; readonly y: Value } = { x: xReg1, y: yReg }
const multiLabel = { x: xBin, y: yLabels }
const multiLabel3 = { x: xBin, y: yLabels3 }
// Every fourth label flipped, so that a metric-learning fit has something left to optimise at its start.
const noisyBinary = { x: xBin, y: flipEvery(4, yBin) }
export const multiOutput: { readonly x: Value; readonly y: Value } = { x: xReg, y: yMulti }
const multiClass = { x: xCls3, y: yMultiClass }
const semi = { x: xBin, y: ySemi }
// A regression target with every third row labelled: NaN marks the others.
const semiRegression = { x: xReg1, y: where(labelled, yReg, Number.NaN) }
const discrete = { x: xDiscrete, y: yDiscrete }
const voteData = { x: votes }
const positiveUnlabelled = { x: xBin, y: yPositiveUnlabelled }
// Why a method has no stop-test or objective metric: the judgement of the audit, by group of methods.
const lazyLearner =
  'a learner whose model is a function of the rows seen: the rows arrive one per step, no objective is minimised and nothing converges'
export const noStop = (why: string): Record<string, string> => ({ 'R3.stop': why })
export const countedOnce: string =
  'a count in one call: the one-call base writes its channel to fitted.run, nothing to the tracer (O-F04)'

const gnb = Learn.gaussianNaiveBayes()
const ols = Lin.linearModel({ family: 'gaussian' })
const greedy = 'a greedy selection, one choice per step: it has no objective of its own and no stop test'
const resampling = 'a sampled estimate, one draw per step: it has no objective and no stop test'
const study = 'a study that fits again and again, one fit or one fold per step: it has no objective and no stop test'
const selfLabelling = 'a wrapper that labels or fits in rounds on a base estimator: no objective of its own'
const selfPacing =
  'the rows the objective is taken over change from round to round, and a fixed number of rounds is run'
const composition = 'a composition of fits: its tape has one step per stage and no objective of its own'
const wrapperSearch = 'a search over feature subsets by a base estimator: no objective of its own'
const staged = 'an ensemble of base fits, one problem solved per step: no objective of its own and nothing converges'
const knn1 = Learn.kNeighboursClassifier({ nNeighbors: 1 })
const knnReg1 = Learn.kNeighboursRegressor({ nNeighbors: 1 })

// Rows with missing values, and classes of unequal size for the resamplers.
const xMissing = stack([c0, where(equal(mod(i, 5), 0), Number.NaN, c1), c2], 1)
const yImbalanced = where(equal(mod(i, 4), 0), 1, 0)
const xImbalanced = stack([add(c0, mul(yImbalanced, 4)), add(c1, mul(yImbalanced, 4)), mod(i, 3)], 1)

// A resampler has fitResample where an estimator has fit, and a session of one step as a fit of one call has.
function resamplerCase(id: string, make: () => Resampler, data: LearnData): ObservableCase {
  return estimatorCase(
    id,
    () => {
      const r = make()
      return {
        fit: (d: LearnData, options) => r.fitResample(d, options),
        method: (d: LearnData) => r.method(d),
        session: (d: LearnData, options) => r.session(d, options),
      }
    },
    data,
  )
}

// Streams for the drift detectors: a step change at row 40, and a run of errors that turns bad.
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
const bowl = defineMethod({
  name: 'bowl',
  config: dict({ a: real(0, 1, { default: 0.5 }) }),
  make: (c: { a: number }) => ({
    name: 'bowl',
    config: {},
    init: () => 0,
    step: (s: number, ctx: { log(p: string, v: number): void }) => {
      ctx.log('loss', (c.a - 0.3) ** 2)
      return s + 1
    },
    done: (s: number) => (s >= 1 ? 'completed' : undefined),
  }),
  contract: { loss: scalar() },
})

// The logs of an unnormalised normal density with its precision to be found, for noise-contrastive estimation.
const nceSpec = {
  logModel: (theta: Value, at: TensorLike): Value => mul(mul(square(at as Value), theta), -0.5),
  theta0: [2],
  noise: gaussian(0, 2),
}

/** The cases of learn. */
export const cases: readonly ObservableCase[] = [
  estimatorCase('nceEstimator', () => Learn.nceEstimator(nceSpec), { x: c0 }, { startOnly: true }),
  estimatorCase('rankingNceEstimator', () => Learn.rankingNceEstimator(nceSpec), { x: c0 }, { startOnly: true }),
  // estimators that reveal their rows one per step: nearest neighbours, discriminants, naive Bayes
  estimatorCase('kNeighboursClassifier', () => Learn.kNeighboursClassifier({ nNeighbors: 3 }), binary, {
    skip: { R3: lazyLearner },
  }),
  estimatorCase('kNeighboursRegressor', () => Learn.kNeighboursRegressor({ nNeighbors: 3 }), regression, {
    skip: { R3: lazyLearner },
  }),
  estimatorCase('radiusNeighboursClassifier', () => Learn.radiusNeighboursClassifier({ radius: 10 }), binary, {
    skip: { R3: lazyLearner },
  }),
  estimatorCase('radiusNeighboursRegressor', () => Learn.radiusNeighboursRegressor({ radius: 10 }), regression, {
    skip: { R3: lazyLearner },
  }),
  estimatorCase('nearestCentroid', () => Learn.nearestCentroid(), binary, { skip: { R3: lazyLearner } }),
  estimatorCase('prototypeClassifier', () => Learn.prototypeClassifier(), binary),
  estimatorCase('dummyClassifier', () => Learn.dummyClassifier(), binary),
  estimatorCase('dummyRegressor', () => Learn.dummyRegressor(), regression),
  estimatorCase('discriminantAnalysis', () => Learn.discriminantAnalysis(), binary, { skip: { R3: lazyLearner } }),
  estimatorCase(
    'kernelFisherDiscriminant',
    () => Learn.kernelFisherDiscriminant({ kernelOptions: { gamma: 0.5 } }),
    binary,
    {
      skip: { R3: lazyLearner },
    },
  ),
  estimatorCase('naiveBayes', () => Learn.naiveBayes(), binary, { skip: { R3: lazyLearner } }),
  estimatorCase('aode', () => Learn.aode({ alpha: 0.5 }), discrete, { skip: { R3: lazyLearner } }),
  estimatorCase('treeAugmentedNaiveBayes', () => Learn.treeAugmentedNaiveBayes({ alpha: 0.5 }), discrete, {
    skip: { R3: lazyLearner },
  }),
  estimatorCase('mlKnn', () => Learn.mlKnn({ k: 3 }), multiLabel, { skip: { R3: lazyLearner } }),
  // metric learning
  estimatorCase(
    'neighbourhoodComponentsAnalysis',
    () => Learn.neighbourhoodComponentsAnalysis({ nComponents: 1 }),
    noisyBinary,
    {
      steps: 20,
    },
  ),
  estimatorCase('relevantComponentAnalysis', () => Learn.relevantComponentAnalysis(), noisyBinary),
  estimatorCase(
    'largeMarginNearestNeighbour',
    () => Learn.largeMarginNearestNeighbour({ nNeighbors: 1 }),
    noisyBinary,
    {
      steps: 20,
    },
  ),
  // reductions to binary problems: one problem per step
  estimatorCase('oneVsRest', () => Learn.oneVsRest({ estimator: Learn.linearDiscriminant() }), threeClasses, {
    skip: { R3: staged },
  }),
  estimatorCase('oneVsOne', () => Learn.oneVsOne({ estimator: Learn.linearDiscriminant() }), threeClasses, {
    skip: { R3: staged },
  }),
  estimatorCase(
    'oneVsOne:dag',
    () => Learn.oneVsOne({ estimator: Learn.linearDiscriminant(), combine: 'dag' }),
    threeClasses,
    {
      skip: { R3: staged },
    },
  ),
  estimatorCase(
    'oneVsOne:coupling',
    () => Learn.oneVsOne({ estimator: Learn.linearDiscriminant(), combine: 'coupling' }),
    threeClasses,
    { skip: { R3: staged } },
  ),
  estimatorCase(
    'outputCode',
    () => Learn.outputCode({ estimator: Learn.linearDiscriminant(), codeSize: 2 }),
    threeClasses,
    {
      startOnly: true,
      skip: { R3: staged },
    },
  ),
  estimatorCase(
    'nestedDichotomies',
    () => Learn.nestedDichotomies({ estimator: Learn.naiveBayes(), trees: 2 }),
    threeClasses,
    {
      startOnly: true,
      skip: { R3: staged },
    },
  ),
  estimatorCase('binaryRelevance', () => Learn.binaryRelevance({ estimator: knn1 }), multiLabel, {
    skip: { R3: staged },
  }),
  estimatorCase('classifierChain', () => Learn.classifierChain({ estimator: knn1, order: [1, 0] }), multiLabel, {
    skip: { R3: staged },
  }),
  estimatorCase('labelPowerset', () => Learn.labelPowerset({ estimator: knn1 }), multiLabel, { skip: { R3: staged } }),
  estimatorCase(
    'ensembleOfChains',
    () =>
      Learn.ensembleOfChains({
        estimator: knn1,
        orders: [
          [0, 1],
          [1, 0],
        ],
      }),
    multiLabel,
    {
      skip: { R3: staged },
    },
  ),
  estimatorCase(
    'rakel',
    () =>
      Learn.rakel({
        estimator: knn1,
        sets: [
          [0, 1],
          [1, 2],
          [0, 2],
        ],
      }),
    multiLabel3,
    {
      skip: { R3: staged },
    },
  ),
  estimatorCase('multiOutputClassifier', () => Learn.multiOutputClassifier({ estimator: knn1 }), multiClass, {
    skip: { R3: staged },
  }),
  estimatorCase('multiOutputRegressor', () => Learn.multiOutputRegressor({ estimator: knnReg1 }), multiOutput, {
    skip: { R3: staged },
  }),
  estimatorCase('regressorChain', () => Learn.regressorChain({ estimator: knnReg1, order: [1, 0] }), multiOutput, {
    skip: { R3: staged },
  }),
  estimatorCase('independentOutputs', () => Learn.independentOutputs('twins', knnReg1, 'regression'), multiOutput, {
    skip: { R3: staged },
  }),

  // semi-supervised: rows that carry a label alternate with rows that do not, and the method labels them in rounds
  // rows weighted by their loss, easy ones first
  estimatorCase(
    'selfPacedLearning',
    () => Learn.selfPacedLearning({ estimator: gnb, rounds: 4 }),
    { x: xBin, y: yBin },
    {
      skip: { R3: selfPacing },
    },
  ),
  solverCase(
    'selfPacedAlgorithm',
    () =>
      Learn.selfPacedAlgorithm(
        { x: xBin, y: yBin },
        { estimator: gnb, lambda0: null, startFraction: 0.5, growth: 1.3, rounds: 4, weighting: 'hard', loss: null },
      ),
    { skip: { R3: selfPacing } },
  ),
  estimatorCase('selfTraining', () => Learn.selfTraining({ estimator: gnb, threshold: 0.6 }), semi, {
    skip: { R3: selfLabelling },
  }),
  estimatorCase('coTraining', () => Learn.coTraining({ estimator: gnb, growth: 2, threshold: 0.6 }), semi, {
    startOnly: true,
    skip: { R3: selfLabelling },
  }),
  estimatorCase('triTraining', () => Learn.triTraining({ estimator: gnb }), semi, {
    startOnly: true,
    skip: { R3: selfLabelling },
  }),
  estimatorCase(
    's3vm',
    () => Learn.s3vm({ estimator: Svm.svc({ kernel: 'linear', C: 10 }), maxIterations: 20 }),
    semi,
    {
      steps: 20,
    },
  ),
  estimatorCase('labelPropagation', () => Learn.labelPropagation({ gamma: 0.5 }), semi, { steps: 40 }),
  estimatorCase('labelSpreading', () => Learn.labelSpreading({ gamma: 0.5 }), semi, { steps: 40 }),
  estimatorCase('laplacianRlsClassifier', () => Learn.laplacianRlsClassifier({ gamma: 0.5, nNeighbors: 3 }), semi, {
    skip: { R3: lazyLearner },
  }),
  // Unlabelled rows are NaN targets: the decision surface draws them without target colours (L-B1).
  estimatorCase(
    'laplacianRlsRegressor',
    () => Learn.laplacianRlsRegressor({ gamma: 0.5, nNeighbors: 3 }),
    semiRegression,
    {
      skip: { R3: lazyLearner },
    },
  ),
  // weak supervision and noisy labels
  estimatorCase('dawidSkene', () => Learn.dawidSkene({ mode: 'one-coin' }), voteData, { steps: 50 }),
  estimatorCase('labelModel', () => Learn.labelModel(), voteData, { steps: 50 }),
  estimatorCase('puClassifier', () => Learn.puClassifier({ prior: 0.4, nonNegative: true }), positiveUnlabelled, {
    steps: 50,
  }),
  // Three stages: the base fit, the label frequency on the held-out positives, the prior (the base is not fitted at step 0, L-B2).
  estimatorCase('elkanNoto', () => Learn.elkanNoto({ estimator: gnb, holdout: 0.3 }), positiveUnlabelled, {
    startOnly: true,
    skip: { R3: composition },
  }),
  estimatorCase(
    'labelProportionClassifier',
    () => Learn.labelProportionClassifier({ l2: 0.01 }),
    Learn.bagData(xBin, bags, {
      proportions: [
        [0.2, 0.8],
        [0.8, 0.2],
        [0.4, 0.6],
        [0.6, 0.4],
      ],
    }),
    { steps: 50 },
  ),
  estimatorCase(
    'entropyMinimisation',
    () => Learn.entropyMinimisation(),
    { x: xBin, y: where(greater(arange(bags.length), 3), -1, mod(arange(bags.length), 2)) },
    { steps: 50 },
  ),
  estimatorCase(
    'meanMapClassifier',
    () => Learn.meanMapClassifier({ l2: 0.01 }),
    Learn.bagData(xBin, bags, {
      proportions: [
        [0.2, 0.8],
        [0.8, 0.2],
        [0.4, 0.6],
        [0.6, 0.4],
      ],
    }),
    { steps: 50 },
  ),
  estimatorCase(
    'multipleInstanceSvm',
    () => Learn.multipleInstanceSvm({ estimator: gnb }),
    Learn.bagData(xBin, bags, { y: bagLabels }),
    {
      skip: { R3: selfLabelling },
    },
  ),
  estimatorCase('coTeaching', () => Learn.coTeaching({ estimator: gnb, forgetRate: 0.2 }), binary, {
    skip: { R3: selfLabelling },
  }),
  estimatorCase(
    'attributeClassifier',
    () =>
      Learn.attributeClassifier({
        attributes: [
          [0, 0],
          [1, 0],
          [0, 1],
        ],
        estimator: Lin.linearModel({ family: 'binomial', alpha: 0.01 }),
      }),
    threeClasses,
    { skip: { R3: composition } },
  ),

  // calibration and thresholds on a fitted classifier
  estimatorCase('calibratedClassifierCV', () => Learn.calibratedClassifierCV({ estimator: gnb, cv: 2 }), binary),
  estimatorCase(
    'fixedThresholdClassifier',
    () => Sel.fixedThresholdClassifier({ estimator: gnb, threshold: 0.4 }),
    binary,
  ),
  estimatorCase('tunedThresholdClassifierCV', () => Sel.tunedThresholdClassifierCV({ estimator: gnb, cv: 3 }), binary),
  // composition
  estimatorCase(
    'pipeline',
    () =>
      Learn.pipeline([
        ['scale', Pre.standardScaler()],
        ['bayes', gnb],
      ]),
    binary,
    {
      skip: { R3: composition },
    },
  ),
  estimatorCase('makePipeline', () => Learn.makePipeline(Pre.standardScaler(), Pre.minMaxScaler(), gnb), binary, {
    skip: { R3: composition },
  }),
  estimatorCase(
    'columnTransformer',
    () =>
      Learn.columnTransformer(
        [
          ['scale', Pre.standardScaler(), [0, 1]],
          ['onehot', Pre.oneHotEncoder(), [2]],
        ],
        { remainder: 'passthrough' },
      ),
    { x: xDiscrete },
  ),
  estimatorCase(
    'featureUnion',
    () =>
      Learn.featureUnion({
        transformers: [
          ['z', Pre.standardScaler()],
          ['m', Pre.minMaxScaler()],
        ],
      }),
    { x: xReg },
  ),
  estimatorCase(
    'transformedTargetRegressor',
    () =>
      Learn.transformedTargetRegressor({
        estimator: Lin.linearModel({ family: 'gaussian' }),
        func: (y) => y + 100,
        inverseFunc: (y) => y - 100,
      }),
    regression,
  ),
  // feature selection
  estimatorCase('varianceThreshold', () => Learn.varianceThreshold({ threshold: 0.1 }), { x: xReg }),
  estimatorCase('selectKBest', () => Learn.selectKBest({ scoreFunc: Learn.fRegression, k: 2 }), regression),
  estimatorCase(
    'selectPercentile',
    () => Learn.selectPercentile({ scoreFunc: Learn.fRegression, percentile: 50 }),
    regression,
  ),
  estimatorCase(
    'selectByPValue',
    () => Learn.selectByPValue({ control: 'fwe', scoreFunc: Learn.fRegression }),
    regression,
  ),
  estimatorCase('selectFromModel', () => Learn.selectFromModel({ estimator: ols }), regression),
  estimatorCase('rfe', () => Learn.rfe({ estimator: ols, nFeaturesToSelect: 2 }), regression, {
    skip: { R3: wrapperSearch },
  }),
  estimatorCase('rfecv', () => Learn.rfecv({ estimator: ols, cv: 2, scoring: 'neg_mean_squared_error' }), regression, {
    skip: { R3: wrapperSearch },
  }),
  estimatorCase(
    'sequentialFeatureSelector',
    () =>
      Learn.sequentialFeatureSelector({
        estimator: ols,
        nFeaturesToSelect: 2,
        cv: 2,
        scoring: 'neg_mean_squared_error',
      }),
    regression,
    { skip: { R3: wrapperSearch } },
  ),
  estimatorCase(
    'stabilitySelection',
    () =>
      Learn.stabilitySelection({
        estimator: Learn.selectKBest({ scoreFunc: Learn.fRegression, k: 1 }),
        nSubsamples: 6,
      }),
    regression,
    { randomSteps: true, skip: { R3: resampling } },
  ),
  estimatorCase(
    'neighbourhoodLinkPredictor',
    () => Learn.neighbourhoodLinkPredictor(),
    { x: joined },
    { skip: { 'R4.end': countedOnce } },
  ),
  estimatorCase('kanClassifier', () => Learn.kanClassifier({ hidden: [], epochs: 6 }), binary, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 6,
  }),
  estimatorCase('kanRegressor', () => Learn.kanRegressor({ hidden: [], epochs: 6 }), regressionOne, {
    base: 'observableTrainer',
    randomSteps: true,
    steps: 6,
  }),
  // preprocessing: scalers, encoders, features, imputers
  estimatorCase('standardScaler', () => Pre.standardScaler(), { x: xReg }),
  estimatorCase('minMaxScaler', () => Pre.minMaxScaler(), { x: xReg }),
  estimatorCase('maxAbsScaler', () => Pre.maxAbsScaler(), { x: xReg }),
  estimatorCase('robustScaler', () => Pre.robustScaler(), { x: xReg }),
  estimatorCase('normalizer', () => Pre.normalizer(), { x: xReg }),
  estimatorCase('quantileTransformer', () => Pre.quantileTransformer({ nQuantiles: 10 }), { x: xReg }),
  estimatorCase('powerTransformer', () => Pre.powerTransformer(), { x: xReg }),
  estimatorCase('whitening', () => Pre.whitening({ method: 'zca' }), { x: xReg }),
  estimatorCase('oneHotEncoder', () => Pre.oneHotEncoder(), { x: xDiscrete }),
  estimatorCase('ordinalEncoder', () => Pre.ordinalEncoder(), { x: xDiscrete }),
  estimatorCase('labelEncoder', () => Pre.labelEncoder(), { x: xDiscrete, y: yCls3 }),
  estimatorCase('labelBinarizer', () => Pre.labelBinarizer(), { x: xDiscrete, y: yCls3 }),
  estimatorCase('targetEncoder', () => Pre.targetEncoder({ targetType: 'continuous', nSplits: 2 }), {
    x: xDiscrete,
    y: yReg,
  }),
  estimatorCase('weightOfEvidenceEncoder', () => Pre.weightOfEvidenceEncoder(), { x: xDiscrete, y: yBin }),
  estimatorCase('leaveOneOutEncoder', () => Pre.leaveOneOutEncoder(), { x: xDiscrete, y: yReg }),
  estimatorCase('quantileEncoder', () => Pre.quantileEncoder(), { x: xDiscrete, y: yReg }),
  estimatorCase('datePartsEncoder', () => Pre.datePartsEncoder(), { x: xReg }),
  estimatorCase('cyclicalEncoder', () => Pre.cyclicalEncoder(), { x: xReg }),
  estimatorCase('polynomialFeatures', () => Pre.polynomialFeatures({ degree: 2 }), { x: xReg }),
  estimatorCase('interactionFeatures', () => Pre.interactionFeatures(), { x: xReg }),
  estimatorCase('splineFeatures', () => Pre.splineFeatures({ nKnots: 4 }), { x: xReg1 }),
  estimatorCase('kBinsDiscretizer', () => Pre.kBinsDiscretizer({ nBins: 3 }), { x: xReg }),
  estimatorCase('binarizer', () => Pre.binarizer({ threshold: 0 }), { x: xReg }),
  estimatorCase('functionTransformer', () => Pre.functionTransformer({ func: exp, inverseFunc: log }), { x: xReg }),
  estimatorCase('simpleImputer', () => Pre.simpleImputer(), { x: xMissing }),
  estimatorCase('knnImputer', () => Pre.knnImputer({ nNeighbors: 3 }), { x: xMissing }),
  estimatorCase(
    'iterativeImputer',
    () => Pre.iterativeImputer({ maxIterations: 3 }),
    { x: xMissing },
    {
      skip: {
        'R3.objective':
          'a round of regressions, one per feature: it minimises nothing as a whole, its stop is the change',
      },
    },
  ),
  estimatorCase('missingIndicator', () => Pre.missingIndicator(), { x: xMissing }),
  // resamplers: they change the rows, and have fitResample instead of fit
  resamplerCase('smoten', () => Pre.smoten({ kNeighbors: 2 }), { x: xDiscrete, y: yImbalanced }),
  resamplerCase('smotenc', () => Pre.smotenc({ categorical: [2], kNeighbors: 2 }), { x: xImbalanced, y: yImbalanced }),
  resamplerCase('svmSmote', () => Pre.svmSmote({ svm: Svm.svc({ kernel: 'rbf' }), kNeighbors: 2, mNeighbors: 4 }), {
    x: xImbalanced,
    y: yImbalanced,
  }),
  resamplerCase('kMeansSmote', () => Pre.kMeansSmote({ nClusters: 2, kNeighbors: 2 }), {
    x: xImbalanced,
    y: yImbalanced,
  }),
  resamplerCase('smoteEnn', () => Pre.smoteEnn({ smote: Pre.smote({ kNeighbors: 2 }) }), {
    x: xImbalanced,
    y: yImbalanced,
  }),
  resamplerCase('smoteTomek', () => Pre.smoteTomek({ smote: Pre.smote({ kNeighbors: 2 }) }), {
    x: xImbalanced,
    y: yImbalanced,
  }),
  resamplerCase('editedNearestNeighbours', () => Pre.editedNearestNeighbours({ nNeighbors: 2 }), {
    x: xImbalanced,
    y: yImbalanced,
  }),

  // algorithms: drift detectors and online conformal prediction read a stream, one observation per step
  onlineCase('adwinAlgorithm', () => Learn.adwinAlgorithm(shifted, { delta: 0.01 }), { steps: 80 }),
  onlineCase('ddmAlgorithm', () => Learn.ddmAlgorithm(errors), { steps: 80 }),
  onlineCase('eddmAlgorithm', () => Learn.eddmAlgorithm(errors, { minErrors: 5 }), { steps: 80 }),
  onlineCase('kswinAlgorithm', () => Learn.kswinAlgorithm(shifted, { windowSize: 40, statSize: 15, alpha: 0.01 }), {
    steps: 80,
  }),
  onlineCase(
    'adaptiveConformalAlgorithm',
    () => Learn.adaptiveConformalAlgorithm(predictions, targets, { alpha: 0.2, gamma: 0.1 }),
    {
      steps: 24,
    },
  ),
  onlineCase('ladderAlgorithm', () => Sel.ladderAlgorithm(ladderLosses, { step: 0.05 }), { steps: 24 }),
  onlineCase(
    'thresholdoutAlgorithm',
    () => Sel.thresholdoutAlgorithm(binary, binary, [(row) => row[0] ?? 0, (row) => row[1] ?? 0]),
    { startOnly: true, steps: 4 },
  ),
  onlineCase(
    'streamActiveLearningAlgorithm',
    () =>
      Learn.streamActiveLearningAlgorithm(gnb, {
        labeled: { x: sliceAxis(xBin, 0, 0, 6), y: sliceAxis(yBin, 0, 0, 6) },
        stream: sliceAxis(xBin, 0, 6, N),
        oracle: (row) => flatBin[row + 6] ?? 0,
        threshold: 0.1,
      }),
    { steps: 30, skip: { R3: 'a stream learner: it buys labels row by row and has no objective of its own' } },
  ),
  // algorithms: selection of rows and features by a greedy rule, one choice per step
  solverCase('kCenterGreedyAlgorithm', () => Learn.kCenterGreedyAlgorithm(xBin, 5), {
    steps: 10,
    skip: { R3: greedy },
  }),
  solverCase('herdingAlgorithm', () => Learn.herdingAlgorithm(xBin, 5, { gamma: 1 }), {
    steps: 10,
    skip: { R3: greedy },
  }),
  solverCase('bayesianCoresetAlgorithm', () => Learn.bayesianCoresetAlgorithm(logLikelihoods, 5), {
    steps: 10,
    skip: { R3: greedy },
  }),
  solverCase('mrmrAlgorithm', () => Learn.mrmrAlgorithm(xDiscrete, yDiscrete, 2), { steps: 10, skip: { R3: greedy } }),
  solverCase('reliefAlgorithm', () => Learn.reliefAlgorithm(xBin, yBin, { k: 2 }), {
    startOnly: true,
    steps: 30,
    skip: { R3: resampling },
  }),
  solverCase('lassoStabilityAlgorithm', () => Learn.lassoStabilityAlgorithm(xReg, yReg, { q: 2 }), {
    steps: 30,
    skip: { R3: resampling },
  }),
  // algorithms: studies that fit a model again and again, one fit or one fold per step
  contractCase(
    'solver',
    'crossConformalAlgorithm',
    () => Learn.crossConformalAlgorithm(ols, regression, { cv: 3 }),
    Learn.crossConformalContract,
    { steps: 10, skip: { R3: study } },
  ),
  solverCase('deepEnsembleAlgorithm', () => Learn.deepEnsembleAlgorithm(ols, regression, { members: 3 }), {
    steps: 10,
    skip: { R3: study },
  }),
  solverCase(
    'degreesOfFreedomAlgorithm',
    () => Learn.degreesOfFreedomAlgorithm((y) => y, toFlat(zeros([6])), 1, { draws: 6 }),
    { randomSteps: true, steps: 6, skip: { R3: study } },
  ),
  solverCase('rademacherAlgorithm', () => Learn.rademacherAlgorithm(rademacherInput, { draws: 6 }), {
    randomSteps: true,
    steps: 6,
    skip: { R3: study },
  }),
  solverCase('mcDropoutAlgorithm', () => Learn.mcDropoutAlgorithm((k) => normal(k, [2]), { passes: 6 }), {
    steps: 6,
    skip: { R3: study },
    // A model whose output is not a number: the running mean turns NaN and the run ends diverged (L-B5).
    failure: failureFixture(() => Learn.mcDropoutAlgorithm(() => tensor([Number.NaN, 1]), { passes: 4 })),
  }),
  // The first observation is of the initial state, before any fit (L-B3).
  solverCase(
    'biasVarianceAlgorithm',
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
    { randomSteps: true, steps: 6, skip: { R3: study } },
  ),
  solverCase('bootstrap632Algorithm', () => Sel.bootstrap632Algorithm(ols, regression, { nBootstraps: 6 }), {
    steps: 10,
    skip: { R3: study },
  }),
  contractCase(
    'solver',
    'crossValPredictAlgorithm',
    () => Sel.crossValPredictAlgorithm(ols, regression, { cv: 3 }),
    Sel.crossValPredictContract,
    { steps: 10, skip: { R3: study } },
  ),
  solverCase(
    'evaluateCandidatesAlgorithm',
    () => Sel.evaluateCandidatesAlgorithm(ols, [{ alpha: 0.1 }, { alpha: 1 }], regression, { cv: 2 }),
    { steps: 10, skip: { R3: study } },
  ),
  solverCase(
    'learningCurveAlgorithm',
    () => Sel.learningCurveAlgorithm(ols, regression, { cv: 2, trainSizes: [0.5, 1] }),
    {
      steps: 10,
      skip: { R3: study },
    },
  ),
  solverCase(
    'nestedCrossValidationAlgorithm',
    () => Sel.nestedCrossValidationAlgorithm(ols, { alpha: [0.1, 1] }, regression, { outerCv: 2, innerCv: 2 }),
    { steps: 10, skip: { R3: study } },
  ),
  methodCase(
    'solver',
    'sweep',
    () => Learn.sweepMethod({ method: bowl, vary: dict({ a: real(0, 1) }), metrics: ['loss'] }),
    { startOnly: true, config: { points: 4 }, steps: 6, skip: { R3: study } },
  ),
  // algorithms: fits with a stop test of their own
  solverCase('emPriorAdjustmentAlgorithm', () => Learn.emPriorAdjustmentAlgorithm(tensor([0.5, 0.5]), targetProba), {
    steps: 50,
  }),
  solverCase('knockoffScaleAlgorithm', () => Learn.knockoffScaleAlgorithm(covariance), { steps: 30 }),
  solverCase('pavaAlgorithm', () => Learn.pavaAlgorithm(noisyRamp), {
    steps: 40,
    skip: { R3: 'one pass of exact pooling: nothing is minimised along the way and there is no stop test' },
  }),
  solverCase('positionBasedAlgorithm', () => Learn.positionBasedAlgorithm(sessions, 4), { steps: 30 }),
  solverCase('dbnAlgorithm', () => Learn.dbnAlgorithm(sessions, 4), { steps: 30 }),
  // stochastic vector field mixtures: the weights over the fields and where each field takes each row
  solverCase(
    'svfmAlgorithm',
    () =>
      Learn.svfmAlgorithm(regressionOne, {
        hidden: 4,
        grid: 2,
        batchSize: 12,
        steps: 6,
        selection: 'forward-filtering',
        losses: { transport: 0.1, variance: 0.1 },
      }),
    {
      randomSteps: true,
      steps: 8,
      failure: failureFixture(() =>
        Learn.svfmAlgorithm(regressionOne, { hidden: 4, grid: 2, steps: 4, learningRate: 1e300 }),
      ),
    },
  ),
  estimatorCase('svfm', () => Learn.svfm({ hidden: 4, grid: 2, batchSize: 12, steps: 6 }), regressionOne, {
    randomSteps: true,
    steps: 8,
  }),
]

/** The indexed algorithms and estimators with no case, each with why. */
export const notCovered: Readonly<Record<string, string>> = {}
