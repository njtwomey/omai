/**
 * ML-kNN (Zhang and Zhou, 2007), the multilabel k-nearest-neighbour classifier: for each label the number of a row's k
 * nearest training rows that carry it is turned into a posterior by Bayes' rule, with the prior and the two count
 * likelihoods (label present, label absent) estimated on the training rows themselves, each counted over its own
 * neighbours with itself left out. On the iterative base the training rows arrive one per step like the other neighbour
 * learners', so `fittedAt(t)` is the model on the first `t + 1` rows (the start holds the first).
 */

import { OmaiError } from '../base/index.ts'
import { type Chain, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView, rowsOf } from '../estimator/validation.ts'
import type { DistanceMetric, MetricOptions } from '../numerics/geometry/index.ts'
import { kNearest } from '../numerics/spatial/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  bincount,
  cast,
  div,
  equal,
  greaterEqual,
  mean,
  mul,
  primalOf,
  promoteFloat,
  reshape,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type ChannelTable, onceChannel, steps as querySteps, valueTypes } from '../trace/index.ts'
import { prefixOf, type RowsState, rowsAlgorithm } from './_classify.ts'
import { ROWS_FIT, type RowsFitChannels } from './channels.ts'
import { K_CLASSIFIER_CHANNELS, type Neighbours } from './neighbours.ts'

/** The hyperparameters of {@link mlKnn}. */
export interface MlKnnHyper {
  /** The number of neighbours counted (default 10). */
  readonly k: number
  /** The additive smoothing of the prior and the count likelihoods, above 0 (default 1, Laplace). */
  readonly smoothing: number
  /** The distance of the neighbour search (default `euclidean`). */
  readonly metric: DistanceMetric
  /** The metric's parameters (`p`, `w`, ...). */
  readonly metricOptions: MetricOptions
  /** A label is predicted when its posterior reaches this (default 0.5, the maximum a posteriori rule). */
  readonly threshold: number
}

/** The fitted parameters of ML-kNN: the statistics of each label, and the memory. */
export type MlKnnParams = {
  /** The prior probability of each label, `[L]`. */
  readonly prior: number[]
  /** `P(count = c | label present)`, `[L][k + 1]`. */
  readonly present: number[][]
  /** `P(count = c | label absent)`, `[L][k + 1]`. */
  readonly absent: number[][]
  /** `P(label present | count = c)`, `[L][k + 1]`. */
  readonly posterior: number[][]
  readonly x: number[][]
  readonly y: number[][]
}

/** The answers of an ML-kNN query. */
export interface MlKnnAnswers {
  readonly predicted: Tensor
  readonly proba: Tensor
}

/** What a query of ML-kNN can report. */
export interface MlKnnPredictChannels {
  readonly 'query/neighbours': Neighbours
  /** How many of the neighbours carry each label `[queries, labels]`. */
  readonly 'query/counts': Tensor<'float64'>
}

const ML_KNN_PREDICT: ChannelTable<MlKnnPredictChannels> = {
  'query/neighbours': K_CLASSIFIER_CHANNELS['query/neighbours'],
  'query/counts': onceChannel('how many of the neighbours carry each label', valueTypes.float64(['queries', 'labels'])),
}

/**
 * ML-kNN with typed observables: a query reports the neighbours and how many of them carry each label. Nothing is
 * recorded unless switched on.
 */
export type MlKnnEstimator = ObservableEstimator<
  MlKnnHyper,
  RowsState,
  MlKnnParams,
  MlKnnVerbs,
  never,
  MlKnnAnswers,
  RowsFitChannels,
  MlKnnPredictChannels
>

/** What a fitted ML-kNN offers. */
export interface MlKnnVerbs {
  readonly nFeaturesIn: number
  /** The labels predicted for each row, `[m, L]` of 0 and 1. */
  readonly predict: (x: TensorLike) => Tensor
  /** The posterior of each label for each row, `[m, L]`. */
  readonly predictProba: (x: TensorLike) => Tensor
  /** For each row, how many of its neighbours carry each label, `[m, L]`: the count its posterior is read at. */
  readonly neighbourCounts: (x: TensorLike) => Tensor
  /** The subset accuracy: the share of rows whose whole label vector is predicted right. */
  readonly score: (data: LearnData) => number
}

const DEFAULTS: MlKnnHyper = { k: 10, smoothing: 1, metric: 'euclidean', metricOptions: {}, threshold: 0.5 }

const tensorOf = (x: TensorLike): Tensor => primalOf(promoteFloat(x)[0] as Value)

/**
 * For each query row, how many of its `k` nearest rows of `x` carry each label: the rows of `y` at the neighbours,
 * summed. Without queries the rows are their own queries and each is left out of its neighbours.
 */
function countsOf(x: Tensor, y: Tensor, queries: Tensor | undefined, k: number, h: MlKnnHyper): Tensor {
  const q = (queries ?? x).shape[0] ?? 0
  const labels = y.shape[1] ?? 0
  if (k === 0) return zeros([q, labels])
  const hits = kNearest(x, queries, k, { ...h.metricOptions, metric: h.metric, excludeSelf: queries === undefined })
  const carried = take(y, reshape(hits.indices, [-1]), 0)
  return primalOf(sum(reshape(carried, [q, k, labels]), 1))
}

/** The position of each (label, count) pair in a table with a row per label and `k + 1` columns, flattened. */
const cellsOf = (counts: Tensor, k: number): Value =>
  cast(reshape(add(counts, mul(arange(counts.shape[1] ?? 0), k + 1)), [-1]), 'int32')

/** The prior, the two count likelihoods and the posterior of every label, from the leave-one-out counts. */
function statistics(x: Tensor, y: Tensor, h: MlKnnHyper): Omit<MlKnnParams, 'x' | 'y'> {
  const [n = 0, labels = 0] = y.shape
  const { k, smoothing: s } = h
  const counts = countsOf(x, y, undefined, Math.min(k, n - 1), h)
  // How many rows with the label, and how many without it, have each count of neighbours with it.
  const cells = cellsOf(counts, k)
  const histogram = (weights: Value): Value =>
    reshape(bincount(cells, labels * (k + 1), reshape(weights, [-1])), [labels, k + 1])
  const present = histogram(y)
  const absent = histogram(sub(1, y))
  const prior = div(add(reshape(sum(y, 0), [labels, 1]), s), 2 * s + n)
  const likelihood = (table: Value): Value => div(add(table, s), add(sum(table, 1, true), s * (k + 1)))
  const e1 = likelihood(present)
  const e0 = likelihood(absent)
  const joint = mul(prior, e1)
  const posterior = div(joint, add(joint, mul(sub(1, prior), e0)))
  return {
    prior: Array.from(toFlat(prior)),
    present: toArray(e1) as number[][],
    absent: toArray(e0) as number[][],
    posterior: toArray(posterior) as number[][],
  }
}

function checkHyper(h: MlKnnHyper): void {
  if (!Number.isInteger(h.k) || h.k < 1) throw new OmaiError('value', `mlKnn: k must be a positive integer, got ${h.k}`)
  if (!(h.smoothing > 0)) throw new OmaiError('value', `mlKnn: smoothing must be above 0, got ${h.smoothing}`)
  if (!(h.threshold >= 0 && h.threshold <= 1))
    throw new OmaiError('value', `mlKnn: threshold must be in [0, 1], got ${h.threshold}`)
}

/** The features and the 0/1 label matrix of the first rows of the data. */
function memoryOf(data: LearnData, n: number): { readonly x: Tensor; readonly y: Tensor } {
  if (data.y === undefined) throw new OmaiError('value', 'mlKnn: needs a label matrix y [n, labels]')
  const head = prefixOf(data, n)
  const x = matrixView(head.x, 'mlKnn')
  const y = matrixView(head.y ?? [], 'mlKnn')
  if (x.n !== y.n) throw new OmaiError('shape', `mlKnn: x has ${x.n} rows and y ${y.n}`)
  if (y.data.some((v) => v !== 0 && v !== 1)) throw new OmaiError('value', 'mlKnn: the labels must be 0 or 1')
  return { x: tensorOf(head.x), y: tensorOf(head.y ?? []) }
}

/** The verbs of a fitted ML-kNN, and its queries as steps: the neighbours, the labels among them, the answers. */
function readingOf(
  p: MlKnnParams,
  h: MlKnnHyper,
): { readonly verbs: MlKnnVerbs; readonly chain: Chain<MlKnnAnswers, MlKnnPredictChannels> } {
  const x = tensorOf(p.x)
  const y = tensorOf(p.y)
  const posterior = tensorOf(p.posterior)
  const [n = 0, d = 0] = x.shape
  const labels = y.shape[1] ?? 0
  const k = Math.min(h.k, n)
  const counts = (queries: TensorLike): Tensor => {
    matrixView(queries, 'mlKnn', { nFeatures: d })
    return countsOf(x, y, tensorOf(queries), k, h)
  }
  /** The posterior of each label given how many of the neighbours carry it. */
  const probabilities = (c: Tensor): Tensor =>
    primalOf(reshape(take(reshape(posterior, [-1]), cellsOf(c, h.k), 0), [c.shape[0] ?? 0, labels]))
  const chain: Chain<MlKnnAnswers, MlKnnPredictChannels> = (queries, step) => {
    const hits = step('search', () => {
      matrixView(queries, 'mlKnn', { nFeatures: d })
      return kNearest(x, tensorOf(queries), k, { ...h.metricOptions, metric: h.metric })
    })
    const carried = step('counts', () => {
      const q = hits().indices.shape[0] ?? 0
      const rows = take(y, reshape(hits().indices, [-1]), 0)
      return primalOf(sum(reshape(rows, [q, k, labels]), 1))
    })
    const proba = step('proba', () => probabilities(carried()))
    return {
      answers: {
        proba,
        predicted: step('predicted', () => primalOf(cast(greaterEqual(proba(), h.threshold), 'float64'))),
      },
      channels: {
        'query/neighbours': step('query/neighbours', () => ({
          indices: hits().indices as Tensor<'int32'>,
          distances: hits().distances as Tensor<'float64'>,
        })),
        'query/counts': step('query/counts', () => carried() as Tensor<'float64'>),
      },
    }
  }
  const predictProba = (queries: TensorLike): Tensor => chain(queries, querySteps()).answers.proba()
  const predict = (queries: TensorLike): Tensor => chain(queries, querySteps()).answers.predicted()
  const verbs: MlKnnVerbs = {
    nFeaturesIn: d,
    predict,
    predictProba,
    neighbourCounts: counts,
    score: (data) => {
      if (data.y === undefined) throw new OmaiError('value', 'mlKnn: score needs a label matrix y')
      const right = sum(cast(equal(predict(data.x), tensorOf(data.y)), 'float64'), 1)
      return toFlat(mean(cast(equal(right, labels), 'float64')))[0] ?? Number.NaN
    },
  }
  return { verbs, chain }
}

const space = (h: MlKnnHyper) =>
  dict({
    k: int(1, Math.max(50, h.k), { default: h.k, label: 'neighbours' }),
    smoothing: real(0.01, 10, { default: h.smoothing, log: true }),
    threshold: real(0, 1, { default: h.threshold }),
  })

/**
 * ML-kNN (Zhang and Zhou 2007): for each label, the number `c` of a row's `k` nearest training rows that carry it, and
 * Bayes' rule `P(label | c) = P(label) P(c | label) / (P(label) P(c | label) + P(no label) P(c | no label))`, the prior and
 * the two likelihoods counted on the training rows (each over its own neighbours, itself left out) with additive
 * smoothing. `predictProba` is that posterior, `predict` thresholds it, `neighbourCounts` gives the counts it is read at.
 * Neighbours are searched by brute force ({@link kNearest}); the training rows arrive one per step, so a session's
 * `fittedAt(t)` is the model on the first `t + 1` rows (with `k` capped at the rows less one while counting).
 *
 * @param hyper - `k` (10), `smoothing` (1), `metric` and `metricOptions`, `threshold` (0.5).
 * @returns The estimator on a 0/1 label matrix `y` of shape `[n, labels]`.
 * @throws OmaiError with code `value` for a `k` below 1, a smoothing not above 0, a threshold outside [0, 1], labels that
 *   are not 0 or 1 or no `y`.
 * @reference M.-L. Zhang and Z.-H. Zhou, ML-KNN: a lazy learning approach to multi-label learning, Pattern Recognition
 * 40 (2007).
 * @index estimator ML-kNN: multilabel k-nearest neighbours with Bayesian count posteriors.
 * @example
 * ```ts
 * import { mlKnn } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[0], [0.1], [0.2], [5], [5.1], [5.2]]
 * const y = [[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]]
 * const f = mlKnn({ k: 2 }).fit({ x, y })
 * toArray(f.predictProba([[0.05]])).map((row) => row.map((v) => Number(v.toFixed(4)))) // => [[0.8, 0.2]]
 * toArray(f.predict([[0.05], [5.05]])) // => [[1, 0], [0, 1]]
 * ```
 */
export function mlKnn(hyper: Partial<MlKnnHyper> = {}): MlKnnEstimator {
  checkOptions('ml-knn', hyper, {
    k: 'number',
    smoothing: 'number',
    metric: [
      'euclidean',
      'chebyshev',
      'minkowski',
      'seuclidean',
      'cosine',
      'correlation',
      'mahalanobis',
      'hamming',
      'jaccard',
      'canberra',
      'braycurtis',
      'haversine',
      'cityblock',
      'sqeuclidean',
    ],
    metricOptions: 'any',
    threshold: 'number',
  })
  // The queries and the verbs of one set of parameters read the same training tensors.
  const readings = new WeakMap<MlKnnParams, ReturnType<typeof readingOf>>()
  const reading = (p: MlKnnParams, h: MlKnnHyper): ReturnType<typeof readingOf> => {
    let found = readings.get(p)
    if (found === undefined) {
      found = readingOf(p, h)
      readings.set(p, found)
    }
    return found
  }
  return observable<
    MlKnnHyper,
    RowsState,
    MlKnnParams,
    MlKnnVerbs,
    never,
    MlKnnAnswers,
    RowsFitChannels,
    MlKnnPredictChannels
  >(
    {
      channels: { fit: ROWS_FIT, predict: ML_KNN_PREDICT },
      chain: (p, h) => reading(p, h).chain,
      name: 'ml-knn',
      kind: 'other',
      defaults: DEFAULTS,
      hyperSpace: space,
      algorithm: (data, h) => {
        checkHyper(h)
        return rowsAlgorithm('ml-knn', rowsOf(data.x), { k: h.k })
      },
      maxSteps: (_h, data) => rowsOf(data.x),
      params: (s, data, h) => {
        const { x, y } = memoryOf(data, s.n)
        return { ...statistics(x, y, h), x: toArray(x) as number[][], y: toArray(y) as number[][] }
      },
      verbs: (p, h, chain) => ({
        ...reading(p, h).verbs,
        predict: (x) => chain(x).answers.predicted(),
        predictProba: (x) => chain(x).answers.proba(),
      }),
    },
    { ...DEFAULTS, ...hyper },
  )
}
