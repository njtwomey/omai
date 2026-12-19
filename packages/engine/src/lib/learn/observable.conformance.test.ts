/**
 * The estimators of learn with typed observables, held to the channels they list (`testing/channels.ts`): one row per
 * model. A converted estimator with no row here fails the last test. The trees and the folders of learn have
 * conformance tests of their own.
 */

import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { type ChannelRow, describeChannels, type Sum } from '../../testing/channels.ts'
import { leastSquares, logisticRegression } from '../../testing/learn.ts'
import { graphRecord, stackGraphs } from '../data/index.ts'
import { multivariateNormal } from '../dists/multivariate/normal.ts'
import { poissonProblem } from '../dynamics/pde/index.ts'
import type { LearnData } from '../estimator/index.ts'
import { adjacencyMatrix, barbellGraph } from '../graph/index.ts'
import * as Networks from '../networks/index.ts'
import { mlp } from '../nn/module/containers.ts'
import { reservoir } from '../nn/reservoir.ts'
import { gaussianLikelihood } from '../nn/variational/elbo.ts'
import { key, normal } from '../random/index.ts'
import * as Recommenders from '../recommenders/index.ts'
import { mul, square, sum, type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { policies, recorder, runTree, type Stepped, startRun } from '../trace/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/index.ts'
import * as learn from './index.ts'
import { predefinedSplit } from './model-selection/splitters.ts'
import { fixedThresholdClassifier, tunedThresholdClassifierCV } from './model-selection/threshold.ts'
import { standardScaler } from './preprocessing/index.ts'

const x = toArray(normal(key(1), [30, 2])) as number[][]
const queries = toArray(normal(key(2), [5, 2])) as number[][]
const classes: LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0.5 ? 2 : a > 0 ? 1 : 0)) }
const values: LearnData = { x, y: x.map(([a = 0, b = 0]) => a - 2 * b) }

/** 4 by 4 pictures whose brightness is their class, for the image networks. */
const pictureRows = toArray(normal(key(9), [24, 16])) as number[][]
const pictures: LearnData = {
  x: pictureRows.map((r, i) => r.map((v) => (i % 2) + 0.1 * v)),
  y: pictureRows.map((_, i) => i % 2),
}
const pictureQueries = (pictures.x as number[][]).slice(0, 5)

/** Three features, for the wrappers that drop one or more. */
const wide = toArray(normal(key(3), [40, 3])) as number[][]
const wideQueries = toArray(normal(key(4), [5, 3])) as number[][]
const wideClasses: LearnData = { x: wide, y: wide.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0)) }
const wideValues: LearnData = { x: wide, y: wide.map(([a = 0, b = 0]) => 1 + 2 * a - b) }
const tree = decisionTreeClassifier({ maxDepth: 3 })

/** Six paths of two to seven nodes, stacked. */
const smallGraphs = stackGraphs(
  [2, 3, 4, 5, 6, 7].map((n) => graphRecord(Array.from({ length: n - 1 }, (_, v) => [v, v + 1]))),
)

// The rows of a query are whole graphs, so the queries are three-dimensional.
const queryGraphs = smallGraphs as unknown as number[][]

// A query of a link predictor is pairs of node indices.
const somePairs = [
  [0, 1],
  [3, 4],
  [0, 7],
]

/** Two cliques of four nodes joined by one edge, as an adjacency matrix. */
const joined = toArray(adjacencyMatrix(barbellGraph(4, 0), { weighted: false })) as number[][]

const row = (name: string, make: () => unknown, data: LearnData, rest: Partial<ChannelRow> = {}): ChannelRow => ({
  name,
  make,
  data,
  queries,
  ...rest,
})

/** Who took what: eight users and five items. */
const taken: LearnData = { x: Array.from({ length: 24 }, (_, i) => [i % 8, (i * 3) % 5]) }

/** A label matrix of two labels, and two targets. */
const labelled: LearnData = { x, y: x.map(([a = 0, b = 0]) => [a > 0 ? 1 : 0, b > 0 ? 1 : 0]) }
const targets: LearnData = { x, y: x.map(([a = 0, b = 0]) => [a - 2 * b, a * b]) }
const regressor = decisionTreeRegressor({ maxDepth: 3 })

/** The signs of the features, for the estimators of discrete features. */
const signsOf = (rows: readonly (readonly number[])[]): number[][] => rows.map((r) => r.map((v) => (v > 0 ? 1 : 0)))
const signs: LearnData = { x: signsOf(x), y: classes.y as number[] }
const signQueries = signsOf(queries)
/** Two attributes of the three classes of `classes` and of one never seen. */
const ATTRIBUTES = [
  [0, 0],
  [1, 0],
  [0, 1],
  [1, 1],
]

/** Token rows and the next token of each position (0 where there is none), for the sequence model. */
const tokenRows = x.map((_, i) => [1 + (i % 3), 1 + ((i + 1) % 3), 1 + ((i + 2) % 3), 1 + (i % 2)])
const tokens: LearnData = { x: tokenRows, y: tokenRows.map((t) => [...t.slice(1), 0]) }
const tokenQueries = tokenRows.slice(0, 3)

/** Two classes of the rows of `x`, for the estimators that need exactly two. */
const twoClasses: LearnData = { x, y: x.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0)) }

/** One feature and a value that splits into two branches, for the vector-field mixture. */
const oneFeature: LearnData = { x: x.map(([a = 0]) => [a]), y: x.map(([a = 0, b = 0]) => Math.sign(a) + 0.1 * b) }
const oneFeatureQueries = queries.map(([a = 0]) => [a])

/** The equation of the physics-informed network: Poisson in one dimension, with its conditions as the data. */
const poisson = poissonProblem()

/** The same rows with most labels hidden (-1, or NaN for a real target), for the semi-supervised estimators. */
const hidden = (y: readonly number[], mark: number): number[] => y.map((v, i) => (i % 3 === 0 ? v : mark))
const partly: LearnData = { x, y: hidden(classes.y as number[], -1) }
const partlyTwo: LearnData = {
  x,
  y: hidden(
    x.map(([a = 0, b = 0]) => (a + b > 0 ? 1 : 0)),
    -1,
  ),
}
const partlyValued: LearnData = { x, y: hidden(values.y as number[], Number.NaN) }

/** The votes of three sources, one of which abstains now and then, for the label models. */
const votes: LearnData = {
  x: x.map(([a = 0, b = 0], i) => [a > 0 ? 1 : 0, b > 0 ? 1 : 0, i % 5 === 0 ? -1 : a + b > 0 ? 1 : 0]),
}
const voteQueries = [
  [1, 1, 1],
  [0, 0, 0],
  [1, 0, -1],
  [-1, -1, -1],
  [0, 1, 1],
]
const logPriors: Sum['intercept'] = (p) => (p['priors'] as number[]).map((v) => Math.log(Math.max(v, 1e-300)))
/** Some of the rows of one side labelled positive, the rest unlabelled. */
const positives: LearnData = { x, y: x.map(([a = 0, b = 0], i) => (a + b > 0 && i % 3 !== 0 ? 1 : 0)) }
/** Six bags of five rows, with the class proportions of each, or with a label for each. */
const bagOf = x.map((_, i) => Math.floor(i / 5))
const proportioned = learn.bagData(x, bagOf, {
  proportions: [0.2, 0.4, 0.6, 0.8, 0.4, 0.6].map((p) => [1 - p, p]),
})
const instances = learn.bagData(x, bagOf, { y: bagOf.map((b) => b % 2) })

/** The score of each class is its intercept plus what each feature adds. */
const scoreSum = (intercept: Sum['intercept']): Sum => ({
  contributions: 'query/contributions',
  score: 'query/score',
  intercept,
})
/** A linear map of the row is what each feature adds. */
const MAP_SUM: Sum = { contributions: 'query/contributions', score: 'transformed', intercept: () => 0 }

/** An unnormalised Gaussian of one precision, and a wider noise, for the noise-contrastive estimators. */
const logModel: learn.NceHyper['logModel'] = (theta, rows) => mul(sum(square(rows), 1), mul(theta, -0.5))
const noise = multivariateNormal([0, 0], {
  covariance: [
    [4, 0],
    [0, 4],
  ],
})
const network = mlp([2, 4, 1], { key: key(6) })

const ROWS: readonly ChannelRow[] = [
  row(
    'echoStateNetwork',
    () =>
      Networks.echoStateNetwork({
        reservoir: reservoir({ units: 8, spectralRadius: 0.9, inputSize: 2 }, key(5)),
        washout: 3,
      }),
    values,
  ),
  row(
    'lastLayerLaplaceEstimator',
    () =>
      Networks.lastLayerLaplaceEstimator({
        network,
        params: network.params,
        likelihood: gaussianLikelihood({ noise: 0.1 }),
      }),
    values,
  ),
  row(
    'nceEstimator',
    () => learn.nceEstimator({ logModel, theta0: [1], noise }),
    { x },
    {
      answers: { logDensity: 'logDensity' },
    },
  ),
  row(
    'rankingNceEstimator',
    () => learn.rankingNceEstimator({ logModel, theta0: [1], noise }),
    { x },
    {
      answers: { scores: 'scores' },
    },
  ),
  row('kNeighboursClassifier', () => learn.kNeighboursClassifier({ nNeighbors: 3 }), classes),
  row('kNeighboursRegressor', () => learn.kNeighboursRegressor({ nNeighbors: 3 }), values),
  row('radiusNeighboursClassifier', () => learn.radiusNeighboursClassifier({ radius: 3 }), classes),
  row('radiusNeighboursRegressor', () => learn.radiusNeighboursRegressor({ radius: 3 }), values),
  row('rfe', () => learn.rfe({ estimator: tree, nFeaturesToSelect: 2 }), wideClasses, { queries: wideQueries }),
  row('rfecv', () => learn.rfecv({ estimator: leastSquares(), cv: 3 }), wideValues, { queries: wideQueries }),
  row(
    'pipeline',
    () =>
      learn.pipeline([
        ['scale', standardScaler()],
        ['model', tree],
      ]),
    wideClasses,
    { queries: wideQueries },
  ),
  row('makePipeline', () => learn.makePipeline(standardScaler(), leastSquares()), wideValues, { queries: wideQueries }),
  row(
    'transformedTargetRegressor',
    () => learn.transformedTargetRegressor({ estimator: leastSquares(), transformer: standardScaler() }),
    values,
  ),
  row('calibratedClassifierCV', () => learn.calibratedClassifierCV({ estimator: tree, cv: 3 }), classes),
  row('fixedThresholdClassifier', () => fixedThresholdClassifier({ estimator: tree }), wideClasses, {
    queries: wideQueries,
  }),
  row('tunedThresholdClassifierCV', () => tunedThresholdClassifierCV({ estimator: tree, cv: 3 }), wideClasses, {
    queries: wideQueries,
  }),
  row('oneVsRest', () => learn.oneVsRest({ estimator: tree }), classes),
  row('oneVsOne', () => learn.oneVsOne({ estimator: tree }), classes),
  row('outputCode', () => learn.outputCode({ estimator: tree }), classes),
  row('nestedDichotomies', () => learn.nestedDichotomies({ estimator: tree }), classes),
  row('binaryRelevance', () => learn.binaryRelevance({ estimator: tree }), labelled),
  row('classifierChain', () => learn.classifierChain({ estimator: tree }), labelled),
  row('labelPowerset', () => learn.labelPowerset({ estimator: tree }), labelled, { atOnce: true }),
  row('ensembleOfChains', () => learn.ensembleOfChains({ estimator: tree, nChains: 3 }), labelled),
  row('rakel', () => learn.rakel({ estimator: tree, k: 2, nSets: 2 }), labelled),
  row('independentOutputs', () => learn.independentOutputs('outputs', tree, 'classification'), labelled),
  row('multiOutputClassifier', () => learn.multiOutputClassifier({ estimator: tree }), labelled),
  row('multiOutputRegressor', () => learn.multiOutputRegressor({ estimator: regressor }), targets),
  row('regressorChain', () => learn.regressorChain({ estimator: regressor }), targets),
  row('mlKnn', () => learn.mlKnn({ k: 3 }), labelled),
  row('discriminantAnalysis', () => learn.discriminantAnalysis(), classes, {
    sums: [scoreSum((p) => p['intercept'] as number[])],
  }),
  row('kernelFisherDiscriminant', () => learn.kernelFisherDiscriminant(), classes),
  row('naiveBayes', () => learn.naiveBayes(), classes, {
    sums: [scoreSum((p) => (p['classCount'] as number[]).map((n) => Math.log(n / x.length)))],
  }),
  row('treeAugmentedNaiveBayes', () => learn.treeAugmentedNaiveBayes(), signs, {
    queries: signQueries,
    sums: [scoreSum((p) => p['logPrior'] as number[])],
  }),
  row('aode', () => learn.aode(), signs, { queries: signQueries }),
  row('nearestCentroid', () => learn.nearestCentroid(), classes),
  row('prototypeClassifier', () => learn.prototypeClassifier(), classes),
  row('attributeClassifier', () => learn.attributeClassifier({ attributes: ATTRIBUTES, estimator: tree }), classes),
  row('relevantComponentAnalysis', () => learn.relevantComponentAnalysis(), classes, { sums: [MAP_SUM] }),
  row('largeMarginNearestNeighbour', () => learn.largeMarginNearestNeighbour({ maxIterations: 4 }), classes, {
    sums: [MAP_SUM],
  }),
  row('neighbourhoodComponentsAnalysis', () => learn.neighbourhoodComponentsAnalysis({ maxIterations: 4 }), classes, {
    sums: [MAP_SUM],
  }),
  // The networks. A fit of one records its training curves with nothing switched on.
  row('mlpClassifier', () => Networks.mlpClassifier({ hidden: [4], epochs: 2, batchSize: 10 }), classes, {
    defaults: ['train/loss'],
  }),
  row('mlpRegressor', () => Networks.mlpRegressor({ hidden: [4], epochs: 2, batchSize: 10 }), values, {
    defaults: ['train/loss'],
  }),
  // The trainer base answers `transformed` too, where the model has `transform`; the code is also a channel, held to the
  // same verb.
  row('autoencoder', () => Networks.autoencoder({ code: 1, hidden: [3], epochs: 2, batchSize: 10 }), values, {
    defaults: ['train/loss'],
    answers: { predicted: 'predict', transformed: 'transform' },
    same: { transform: 'query/code' },
  }),
  row(
    'variationalAutoencoder',
    () => Networks.variationalAutoencoder({ latent: 2, hidden: [3], epochs: 2, batchSize: 10 }),
    values,
    {
      defaults: ['train/loss'],
      answers: { predicted: 'predict', transformed: 'transform' },
      same: { transform: 'query/mean' },
    },
  ),
  row('simclr', () => Networks.simclr({ code: 3, hidden: [4], projection: 2, epochs: 2, batchSize: 10 }), values, {
    defaults: ['train/loss'],
    answers: { predicted: 'predict', transformed: 'transform' },
    same: { transform: 'query/code', project: 'query/projection' },
  }),
  row('byol', () => Networks.byol({ code: 3, hidden: [4], projection: 2, epochs: 2, batchSize: 10 }), values, {
    defaults: ['train/loss'],
    answers: { predicted: 'predict', transformed: 'transform' },
    same: { transform: 'query/code', project: 'query/projection' },
  }),
  row('metricEncoder', () => Networks.metricEncoder({ code: 3, hidden: [4], steps: 3, perClass: 4 }), classes, {
    queries: classes.x as number[][],
    answers: { predicted: 'predict' },
    same: { transform: 'query/code' },
  }),
  row(
    'fewShotNetwork',
    () => Networks.fewShotNetwork({ code: 3, hidden: [4], steps: 3, shots: 1, queries: 1 }),
    classes,
    {
      queries: classes.x as number[][],
      answers: { predicted: 'predict' },
      same: { transform: 'query/code' },
    },
  ),
  row(
    'dualEncoder',
    () => Networks.dualEncoder({ code: 3, steps: 3, batchSize: 10 }),
    { x, y: x.map((r) => [r[1] as number, r[0] as number]) },
    { answers: { predicted: 'predict' }, same: { transform: 'query/code' } },
  ),
  row(
    'contrastiveDualEncoder',
    () => Networks.contrastiveDualEncoder({ dim: 3, steps: 3, batchSize: 10 }),
    { x, y: x.map((r) => [r[1] as number, r[0] as number]) },
    { same: { transform: 'query/embedding' } },
  ),
  row(
    'vectorQuantisedAutoencoder',
    () =>
      Networks.vectorQuantisedAutoencoder({ codes: 4, slots: 2, codeWidth: 2, hidden: [3], epochs: 2, batchSize: 10 }),
    values,
    {
      defaults: ['train/loss'],
      answers: { predicted: 'predict', transformed: 'transform' },
      same: { codes: 'query/codes' },
    },
  ),
  row(
    'conditionalVariationalAutoencoder',
    () => Networks.conditionalVariationalAutoencoder({ latent: 2, hidden: [3], epochs: 2, batchSize: 10 }),
    classes,
    {
      // A query of this model is a row followed by its condition: the class of each, as a one-hot row.
      queries: queries.map((q, i) => [...q, ...[0, 1, 2].map((c) => (c === i % 3 ? 1 : 0))]),
      defaults: ['train/loss'],
      answers: { predicted: 'predict', transformed: 'transform' },
      same: { transform: 'query/mean' },
    },
  ),
  row(
    'continualClassifier',
    () => Networks.continualClassifier({ tasks: 2, hidden: [3], steps: 3, batchSize: 8 }),
    classes,
    {
      answers: { predicted: 'predict', proba: 'predictProba' },
    },
  ),
  row(
    'semiSupervisedClassifier',
    () => Networks.semiSupervisedClassifier({ hidden: [3], steps: 3, batchSize: 4 }),
    { x: classes.x, y: (classes.y as number[]).map((c, i) => (i % 2 === 0 ? c : -1)) },
    { queries: classes.x as number[][], answers: { predicted: 'predict', proba: 'predictProba' } },
  ),
  row(
    'gcnClassifier',
    () => Networks.gcnClassifier({ hidden: 3, steps: 3 }),
    { x: joined, y: [0, -1, -1, -1, -1, -1, -1, 1] },
    { queries: joined, answers: { predicted: 'predict', proba: 'predictProba' } },
  ),
  row(
    'physicsInformedOscillator',
    () => Networks.physicsInformedOscillator({ hidden: [3], steps: 3, polish: 2, collocation: 8 }),
    { x: [[0], [0.5], [1]], y: [1, 0, -0.5] },
    { queries: [[0.3], [1.1], [2.5]], defaults: ['train/loss'], answers: { predicted: 'predict' } },
  ),
  row(
    'physicsInformedNetwork',
    () => Networks.physicsInformedNetwork({ problem: poisson, hidden: [4], points: 16, steps: 3 }),
    poisson.conditions(),
    { queries: [[0.25], [0.5], [0.8]], answers: { predicted: 'predict' } },
  ),
  row(
    'graphClassifier',
    () => Networks.graphClassifier({ hidden: 3, layers: 2, epochs: 2, batchSize: 3 }),
    { x: smallGraphs, y: [0, 1, 0, 1, 0, 1] },
    { queries: queryGraphs, answers: { predicted: 'predict', proba: 'predictProba' } },
  ),
  row(
    'graphRegressor',
    () => Networks.graphRegressor({ hidden: 3, layers: 2, epochs: 2, batchSize: 3 }),
    { x: smallGraphs, y: [1, 2, 3, 4, 5, 6] },
    { queries: queryGraphs, answers: { predicted: 'predict' } },
  ),
  row(
    'graphAutoencoder',
    () => Networks.graphAutoencoder({ hidden: 3, latent: 2, steps: 3, validationFraction: 0.25 }),
    { x: joined },
    { queries: somePairs, answers: { predicted: 'predict', decision: 'decisionFunction' } },
  ),
  row(
    'variationalGraphAutoencoder',
    () => Networks.variationalGraphAutoencoder({ hidden: 3, latent: 2, steps: 3, validationFraction: 0.25 }),
    { x: joined },
    { queries: somePairs, answers: { predicted: 'predict', decision: 'decisionFunction' } },
  ),
  row(
    'neighbourhoodLinkPredictor',
    () => learn.neighbourhoodLinkPredictor(),
    { x: joined },
    {
      queries: somePairs,
      answers: { predicted: 'predict' },
      // Each row of the terms adds up to its pair's score.
      sums: [{ contributions: 'query/contributions', score: 'predicted', intercept: () => 0 }],
    },
  ),
  row(
    'federatedClassifier',
    () => Networks.federatedClassifier({ clients: 3, split: 'uniform', rounds: 2, localSteps: 2 }),
    classes,
    {
      answers: { predicted: 'predict', proba: 'predictProba' },
    },
  ),
  row('kanClassifier', () => learn.kanClassifier({ hidden: [2], epochs: 2, batchSize: 10 }), classes, {
    defaults: ['train/loss'],
  }),
  row('kanRegressor', () => learn.kanRegressor({ hidden: [2], epochs: 2, batchSize: 10 }), values, {
    defaults: ['train/loss'],
  }),
  row('progressiveKan', () => Networks.progressiveKan({ hidden: [2], grids: [3, 4], stepsPerStage: 4 }), values, {
    defaults: ['solver/loss', 'solver/parameters', 'solver/activeEdges', 'solver/grid'],
  }),
  row(
    'bayesByBackpropClassifier',
    () => Networks.bayesByBackpropClassifier({ hidden: [3], epochs: 2, batchSize: 10 }),
    classes,
    { defaults: ['train/loss'] },
  ),
  row(
    'bayesByBackpropRegressor',
    () => Networks.bayesByBackpropRegressor({ hidden: [3], epochs: 2, batchSize: 10 }),
    values,
    { defaults: ['train/loss'] },
  ),
  row('imageClassifier', () => Networks.imageClassifier({ epochs: 1, batchSize: 8 }), pictures, {
    queries: pictureQueries,
    defaults: ['train/loss'],
  }),
  row('neuralOdeClassifier', () => Networks.neuralOdeClassifier({ epochs: 1, batchSize: 10, frames: 2 }), twoClasses, {
    defaults: ['train/loss'],
  }),
  row('svfm', () => learn.svfm({ components: 2, steps: 3, hidden: 6, grid: 4 }), oneFeature, {
    queries: oneFeatureQueries,
  }),
  row('sequenceModelTrainer', () => Networks.sequenceModelTrainer({ steps: 3, batchSize: 4, dim: 8 }), tokens, {
    queries: tokenQueries,
    defaults: ['train/loss'],
  }),
  row('coTeaching', () => learn.coTeaching({ estimator: learn.gaussianNaiveBayes(), maxRounds: 3 }), classes),
  // The semi-supervised estimators.
  row('selfTraining', () => learn.selfTraining({ estimator: learn.gaussianNaiveBayes() }), partly),
  row('coTraining', () => learn.coTraining({ estimator: learn.gaussianNaiveBayes(), growth: 2 }), partly),
  row('triTraining', () => learn.triTraining({ estimator: learn.gaussianNaiveBayes() }), partly),
  row('labelPropagation', () => learn.labelPropagation({ gamma: 0.5, maxIterations: 20 }), partly),
  row('labelSpreading', () => learn.labelSpreading({ kernel: 'knn', nNeighbors: 5, maxIterations: 5 }), partly),
  row('laplacianRlsClassifier', () => learn.laplacianRlsClassifier({ nNeighbors: 3 }), partly),
  row('laplacianRlsRegressor', () => learn.laplacianRlsRegressor({ nNeighbors: 3 }), partlyValued),
  row('s3vm', () => learn.s3vm({ estimator: logisticRegression({ C: 1 }), maxIterations: 6 }), partlyTwo),
  row('entropyMinimisation', () => learn.entropyMinimisation({ maxIterations: 5 }), partlyTwo, {
    // The last row of the weights is the bias of each class.
    sums: [scoreSum((p) => (p['weights'] as number[]).slice((p['d'] as number) * 2))],
  }),
  row(
    'selfPacedLearning',
    () => learn.selfPacedLearning({ estimator: learn.gaussianNaiveBayes(), rounds: 2 }),
    classes,
  ),
  // The estimators of weak labels.
  row('dawidSkene', () => learn.dawidSkene(), votes, { queries: voteQueries, sums: [scoreSum(logPriors)] }),
  row('labelModel', () => learn.labelModel(), votes, { queries: voteQueries, sums: [scoreSum(logPriors)] }),
  row('puClassifier', () => learn.puClassifier({ prior: 0.4, maxIterations: 20 }), positives, {
    sums: [scoreSum((p) => p['bias'] as number)],
  }),
  row('elkanNoto', () => learn.elkanNoto({ estimator: learn.gaussianNaiveBayes() }), positives),
  row('labelProportionClassifier', () => learn.labelProportionClassifier({ maxIterations: 20 }), proportioned, {
    // The last row of the weights is the bias of each class.
    sums: [scoreSum((p) => (p['weights'] as number[]).slice((p['d'] as number) * 2))],
  }),
  row('multipleInstanceSvm', () => learn.multipleInstanceSvm({ estimator: learn.gaussianNaiveBayes() }), instances),
  row('meanMapClassifier', () => learn.meanMapClassifier({ maxIterations: 20 }), proportioned, {
    sums: [scoreSum((p) => (p['weights'] as number[]).slice((p['d'] as number) * 2))],
  }),
  // A recommender answers about a user of its fit, so nothing lies behind a query of rows.
  row('popularityRecommender', () => Recommenders.popularityRecommender(), taken),
  row('itemKnnRecommender', () => Recommenders.itemKnnRecommender({ neighbours: 2 }), taken),
  row('implicitAlsRecommender', () => Recommenders.implicitAlsRecommender({ rank: 2, sweeps: 2 }), taken),
  row('userKnnRecommender', () => Recommenders.userKnnRecommender({ neighbours: 2 }), taken),
  row('easeRecommender', () => Recommenders.easeRecommender({ lambda: 1 }), taken),
  row('slimRecommender', () => Recommenders.slimRecommender({ l1: 0.1, l2: 1, maxSweeps: 6 }), taken),
  row('svdppRecommender', () => Recommenders.svdppRecommender({ rank: 2, epochs: 4 }), taken),
  row('lightGcnRecommender', () => Recommenders.lightGcnRecommender({ rank: 4, epochs: 6 }), taken),
  // A selector's query only keeps columns, so it has an answer and no channel behind it.
  row(
    'sequentialFeatureSelector',
    () => learn.sequentialFeatureSelector({ estimator: leastSquares(), cv: 3 }),
    wideValues,
    { queries: wideQueries, answers: {} },
  ),
  row(
    'stabilitySelection',
    () =>
      learn.stabilitySelection({
        estimator: learn.selectKBest({ scoreFunc: learn.fRegression, k: 1 }),
        nSubsamples: 6,
      }),
    wideValues,
    { queries: wideQueries, answers: {} },
  ),
]

describeChannels(ROWS)

/** The estimators of these folders with nothing between the input and the answer: empty channel sets. */
const SILENT = {
  columnTransformer: () => learn.columnTransformer([['all', learn.dummyRegressor(), [0]]]),
  dummyClassifier: () => learn.dummyClassifier(),
  dummyRegressor: () => learn.dummyRegressor(),
  featureUnion: () => learn.featureUnion({ transformers: [['constant', learn.dummyRegressor()]] }),
  selectByPValue: () => learn.selectByPValue({ control: 'fpr', scoreFunc: learn.fRegression }),
  selectFromModel: () => learn.selectFromModel({ estimator: leastSquares() }),
  selectKBest: () => learn.selectKBest({ scoreFunc: learn.fRegression }),
  selectPercentile: () => learn.selectPercentile({ scoreFunc: learn.fRegression }),
  varianceThreshold: () => learn.varianceThreshold(),
}

it.each(Object.entries(SILENT))('%s lists no channel of its own', (_name, make) => {
  const { fit, predict } = make().channels
  expect([...Object.keys(fit), ...Object.keys(predict)].filter((name) => name !== 'timing')).toEqual([])
})

it('has a row for every indexed estimator, or lists it as silent', () => {
  const index = JSON.parse(readFileSync(new URL('../../../index/index.json', import.meta.url), 'utf8')) as {
    readonly entries: readonly { readonly kind: string; readonly name: string; readonly folder: string }[]
  }
  // The estimators of the root of learn and of model selection, and of the networks and recommenders that moved out of
  // learn (code review P2-D5), whose rows stay in this table.
  const indexed = index.entries
    .filter(
      (e) =>
        e.kind === 'estimator' && ['learn', 'learn/model-selection', 'networks', 'recommenders'].includes(e.folder),
    )
    .map((e) => e.name)
  expect(indexed.sort()).toEqual([...ROWS.map((r) => r.name), ...Object.keys(SILENT)].sort())
})

describe('the composers', () => {
  it('report what each step of a pipeline makes of the rows, in fit and in a query', () => {
    const model = learn.pipeline([
      ['scale', standardScaler()],
      ['model', tree],
    ])
    const fitted = model.withObservables({ fit: 'all', predict: 'all' }).fit(wideClasses)
    const scaled = fitted.namedSteps['scale']?.transform?.(wideQueries) as Tensor
    const q = fitted.query(wideQueries)
    const outputs = q.observed['query/outputs'] as { readonly values: Tensor; readonly offsets: Tensor }
    expect(toArray(outputs.values)).toEqual(toArray(scaled))
    expect(toFlat(outputs.offsets)).toEqual([0, 3])
    const rows = fitted.observed['output'] as Stepped<readonly { readonly values: Tensor }[]>
    expect(toFlat(rows.steps)).toEqual([1, 2])
    expect(toArray(rows.values[0]?.values as Tensor)).toEqual(
      toArray(fitted.namedSteps['scale']?.transform?.(wide) as Tensor),
    )
  })

  it('average the members of a calibrated classifier into the answer', () => {
    const fitted = learn
      .calibratedClassifierCV({ estimator: tree, cv: 3 })
      .withObservables({ predict: 'all' })
      .fit(classes)
    const q = fitted.query(queries)
    const members = toArray(q.observed['query/members'] as Tensor) as number[][][]
    const mean = queries.map((_, i) => [0, 1, 2].map((c) => members.reduce((a, m) => a + (m[i]?.[c] ?? 0), 0) / 3))
    ;(toArray(q.proba) as number[][]).forEach((r, i) => {
      r.forEach((p, c) => {
        expect(p).toBeCloseTo(mean[i]?.[c] as number, 12)
      })
    })
    const scores = q.observed['query/score'] as { readonly values: Tensor }
    expect(scores.values.shape).toEqual([3, 5, 3])
  })

  it('mark the classes a member never saw with NaN', () => {
    // The first fold holds out every row of the third class, so its member has two columns and the others three.
    const y = x.map((_, i) => (i < 4 ? 2 : i % 2))
    const folds = x.map((_, i) => (i < 4 ? 0 : i % 4 < 2 ? 1 : 2))
    const fitted = learn
      .calibratedClassifierCV({ estimator: tree, cv: predefinedSplit(folds) })
      .withObservables({ predict: 'all' })
      .fit({ x, y })
    const scores = fitted.query(queries).observed['query/score'] as { readonly values: Tensor }
    const first = (toArray(scores.values) as number[][][])[0]
    expect(first?.every((r) => Number.isNaN(r[2]) && !Number.isNaN(r[0]))).toBe(true)
  })

  it('compare the score of each row with the threshold', () => {
    const fitted = fixedThresholdClassifier({ estimator: tree, threshold: 0.3 })
      .withObservables({ predict: 'all' })
      .fit(wideClasses)
    const q = fitted.query(wideQueries)
    const score = toFlat(q.observed['query/score'] as Tensor)
    expect(toFlat(q.predicted)).toEqual(score.map((s) => (s >= 0.3 ? 1 : 0)))
  })
})

describe('the feature selection wrappers', () => {
  it('ask the final model about the columns it was fitted on', () => {
    const fitted = learn
      .rfe({ estimator: tree, nFeaturesToSelect: 2 })
      .withObservables({ fit: 'all', predict: 'all' })
      .fit(wideClasses)
    const q = fitted.query(wideQueries)
    const columns = fitted.params.estimatorSupport as boolean[]
    const selected = q.observed['query/selected'] as { readonly values: Tensor }
    expect(toArray(selected.values)).toEqual(wideQueries.map((r) => r.filter((_, j) => columns[j])))
    const dropped = fitted.observed['rfe/dropped'] as Stepped<Tensor>
    expect(toFlat(dropped.values).reduce((a, b) => a + b, 0)).toBe(1)
  })

  it('report the score of each step of a sequential search, as its run inside the fit says', () => {
    const model = learn.sequentialFeatureSelector({ estimator: leastSquares(), nFeaturesToSelect: 2, cv: 3 })
    const fitted = model.withObservables({ fit: 'all' }).fit(wideValues)
    const rec = recorder()
    const caller = startRun(rec, { name: 'caller', seed: 0, config: {}, policy: policies.debug })
    model.fit(wideValues, { parent: caller, inner: policies.debug })
    // The search is the run inside the fit's; the folds' own runs are under it.
    const search = runTree(rec.run())[0]?.children[0]?.children[0]
    const traced = rec.events.flatMap((e) =>
      e.type === 'metric' && e.name === 'score' && e.runId === search?.run.runId ? [e.value] : [],
    )
    expect(toFlat((fitted.observed['score'] as Stepped<Tensor>).values)).toEqual(traced)
    expect(fitted.query(wideQueries).transformed.shape).toEqual([5, 2])
  })
})

describe('what lies behind a probabilistic classifier', () => {
  it('is the distances under a class covariance, and the parents AODE averages over', () => {
    const quadratic = learn.discriminantAnalysis({ covariance: 'class' }).fit(classes).query(queries)
    const observed = learn
      .discriminantAnalysis({ covariance: 'class' })
      .withObservables({ predict: 'all' })
      .fit(classes)
      .query(queries).observed
    expect(observed['query/contributions']).toBeNull()
    expect((observed['query/distances'] as Tensor).shape).toEqual([5, 3])
    expect(quadratic.observed).toEqual({})

    const counted = learn.aode({ minCount: 1 }).withObservables({ predict: 'all' }).fit(signs).query(signQueries)
    const { values: terms } = counted.observed['query/terms'] as { readonly values: Tensor }
    const { values: score } = counted.observed['query/score'] as { readonly values: Tensor }
    const parents = toArray(counted.observed['query/parents'] as Tensor) as boolean[][]
    for (const [i, row] of (toArray(terms) as number[][][]).entries())
      for (const c of [0, 1, 2]) {
        const used = row.filter((_, j) => parents[i]?.[j]).map((t) => t[c] as number)
        const mean = used.reduce((total, t) => total + Math.exp(t), 0) / used.length
        expect((toArray(score) as number[][])[i]?.[c]).toBeCloseTo(Math.log(mean), 10)
      }
  })
})
