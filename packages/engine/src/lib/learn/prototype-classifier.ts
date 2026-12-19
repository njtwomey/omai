/**
 * The prototype classifier of metric-based few-shot learning (prototypical networks, Snell et al., 2017, on a fixed
 * embedding): each class is the mean of its examples, and the class probabilities of a point are the softmax of minus the
 * scaled distance to each prototype, squared Euclidean or cosine. It differs from `nearestCentroid`, which standardises by
 * the pooled within-class deviation and so has no such softmax. `scoreEpisode` runs it on a few-shot episode through an
 * embedding.
 */

import { OmaiError } from '../base/index.ts'
import { type ClassifierAnswers, NO_CHANNELS, type NoChannels } from '../estimator/bases/observable.ts'
import {
  type DirectValue,
  type ObservableDirectEstimator,
  observableEstimator,
} from '../estimator/bases/observable-direct.ts'
import type { FittedFacts, LearnData, Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { encodeLabels, matrixView } from '../estimator/validation.ts'
import { type PrototypeMetric, prototypeDistances } from '../losses/index.ts'
import { choice, dict, real } from '../space/index.ts'
import {
  argmax,
  asTensor,
  div,
  fromStorage,
  logSoftmax,
  matmul,
  mul,
  neg,
  oneHot,
  primalOf,
  reshape,
  sliceAxis,
  softmax,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
} from '../tensor/index.ts'
import { PROTOTYPE_PREDICT, type PrototypePredictChannels } from './channels.ts'

/** The hyperparameters of {@link prototypeClassifier}. */
export interface PrototypeClassifierHyper {
  /** The distance to the prototypes (default 'sqeuclidean'). */
  readonly metric: PrototypeMetric
  /** The logits are minus this times the distance (default 1; use ten or so for cosine distances). */
  readonly scale: number
}

/** The fitted parameters of {@link prototypeClassifier}. */
export type PrototypeClassifierParams = {
  readonly classes: number[]
  /** The class means `[k][d]`. */
  readonly prototypes: number[][]
}

/** The verbs of a fitted prototype classifier. */
export interface PrototypeClassifierVerbs extends Verbs, FittedFacts {
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  readonly predictLogProba: (x: TensorLike) => Tensor
  /** The logits, minus the scaled distances: `[m]` (class 1 over class 0) for two classes, else `[m, k]`. */
  readonly decisionFunction: (x: TensorLike) => Tensor
}

/**
 * `prototypeClassifier` with typed observables: a query reports the distance to each prototype and each class's score.
 * Nothing is recorded unless switched on.
 */
export type PrototypeClassifierEstimator = ObservableDirectEstimator<
  PrototypeClassifierHyper,
  DirectValue<PrototypeClassifierParams, PrototypeClassifierVerbs>,
  ClassifierAnswers,
  NoChannels,
  PrototypePredictChannels
>

/**
 * The prototype classifier: the class means and a softmax over minus the scaled distance to them.
 *
 * @param hyper - The metric and the scale.
 * @returns The estimator.
 * @throws OmaiError with code `shape` or `value` for malformed data at fit time.
 * @concept few-shot-learning
 * @index estimator Class-mean prototypes with a softmax over scaled distances, squared Euclidean or cosine.
 * @example
 * ```ts
 * import { prototypeClassifier } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * const f = prototypeClassifier().fit({ x: [[0, 0], [2, 0], [10, 0], [12, 0]], y: [0, 0, 1, 1] })
 * toArray(f.predict([[3, 0], [9, 1]])) // => [0, 1]
 * ```
 */
export function prototypeClassifier(hyper: Partial<PrototypeClassifierHyper> = {}): PrototypeClassifierEstimator {
  checkOptions('prototype-classifier', hyper, { metric: ['cosine', 'sqeuclidean'], scale: 'number' })
  const full: PrototypeClassifierHyper = { metric: hyper.metric ?? 'sqeuclidean', scale: hyper.scale ?? 1 }
  return observableEstimator<
    PrototypeClassifierHyper,
    PrototypeClassifierParams,
    PrototypeClassifierVerbs,
    ClassifierAnswers,
    NoChannels,
    PrototypePredictChannels
  >(
    {
      name: 'prototype-classifier',
      kind: 'classifier',
      defaults: full,
      channels: { fit: NO_CHANNELS, predict: PROTOTYPE_PREDICT },
      hyperSpace: (h) =>
        dict({
          metric: choice(['sqeuclidean', 'cosine'] as const, { default: h.metric }),
          scale: real(1e-3, 100, { default: h.scale, log: true }),
        }),
      fit: (data: LearnData): PrototypeClassifierParams => {
        if (data.y === undefined) throw new OmaiError('value', 'prototypeClassifier: needs class labels y')
        const m = matrixView(data.x, 'prototypeClassifier')
        const { classes, codes } = encodeLabels(data.y, 'prototypeClassifier', m.n)
        const x = fromStorage(m.data, [m.n, m.d], 'float64')
        const member = oneHot(Array.from(codes), classes.length)
        const weighted = data.weights === undefined ? member : mul(member, reshape(asTensor(data.weights), [m.n, 1]))
        const totals = sum(weighted, 0, true)
        const prototypes = div(matmul(transpose(weighted), x), transpose(totals))
        return { classes: [...classes], prototypes: toArray(prototypes) as number[][] }
      },
      chain: (p, h) => {
        const protos = tensor(p.prototypes)
        const d = protos.shape[1] ?? 0
        return (x, step) => {
          const distances = step('distances', () => {
            const m = matrixView(x, 'prototypeClassifier', { nFeatures: d })
            return prototypeDistances(fromStorage(m.data, [m.n, m.d], 'float64'), protos, h.metric)
          })
          const logits = step('score', () => neg(mul(distances(), h.scale)))
          return {
            answers: {
              predicted: step('predicted', () => take(tensor(p.classes), argmax(logits(), 1)) as Tensor),
              proba: step('proba', () => softmax(logits(), 1) as Tensor),
            },
            channels: {
              'query/distances': step('query/distances', () => ({
                values: primalOf(distances()) as Tensor<'float64'>,
              })),
              'query/score': step('query/score', () => ({ values: primalOf(logits()) as Tensor<'float64'> })),
            },
          }
        }
      },
      verbs: (p, _h, chain) => {
        const d = tensor(p.prototypes).shape[1] ?? 0
        const k = p.classes.length
        // The verbs that have no answer of their own read the logits behind the answer.
        const logits = (x: TensorLike): Tensor => chain(x).channels['query/score']().values
        return {
          classes: p.classes,
          nFeaturesIn: d,
          predict: (x) => chain(x).answers.predicted(),
          predictProba: (x) => chain(x).answers.proba(),
          predictLogProba: (x) => logSoftmax(logits(x), 1) as Tensor,
          decisionFunction: (x) => {
            const z = logits(x)
            return (k === 2 ? reshape(sub(sliceAxis(z, 1, 1, 2), sliceAxis(z, 1, 0, 1)), [-1]) : z) as Tensor
          },
        }
      },
    },
    full,
  )
}

/** The support and query sets of an episode, what {@link scoreEpisode} reads. */
export interface EpisodeSets {
  readonly support: { readonly x: TensorLike; readonly y: TensorLike }
  readonly query: { readonly x: TensorLike; readonly y: TensorLike }
}

/** What {@link scoreEpisode} returns. */
export interface EpisodeScore {
  /** The fraction of queries assigned to their class. */
  readonly accuracy: number
  /** The predicted label of each query `[q]`. */
  readonly predictions: Tensor
  /** The class probabilities of each query `[q, ways]`. */
  readonly probabilities: Tensor
}

/**
 * Score a few-shot episode: embed the support and query examples (the identity by default), build the class prototypes
 * from the support, and classify the queries by the softmax over their distances.
 *
 * @param episode - The support and query sets, with class labels.
 * @param options - An embedding of the examples, the metric and the scale.
 * @returns The accuracy, the predictions and the probabilities.
 * @concept few-shot-learning
 * @index function Score a few-shot episode.
 * @example
 * ```ts
 * import { scoreEpisode } from 'omai-engine/learn'
 * const episode = {
 *   support: { x: [[0, 0], [10, 0]], y: [0, 1] },
 *   query: { x: [[1, 1], [9, -1], [8, 0]], y: [0, 1, 0] },
 * }
 * scoreEpisode(episode).accuracy.toFixed(3) // => '0.667'
 * ```
 */
export function scoreEpisode(
  episode: EpisodeSets,
  options: {
    readonly embed?: (x: Tensor) => TensorLike
    readonly metric?: PrototypeMetric
    readonly scale?: number
  } = {},
): EpisodeScore {
  const embed = (x: TensorLike): TensorLike => (options.embed === undefined ? x : options.embed(asTensor(x) as Tensor))
  const fitted = prototypeClassifier({
    ...(options.metric === undefined ? {} : { metric: options.metric }),
    ...(options.scale === undefined ? {} : { scale: options.scale }),
  }).fit({ x: embed(episode.support.x), y: episode.support.y })
  const q = embed(episode.query.x)
  const predictions = fitted.predict(q)
  const truth = toFlat(asTensor(episode.query.y))
  const got = toFlat(predictions)
  let right = 0
  for (const [i, v] of got.entries()) if (v === truth[i]) right++
  return { accuracy: right / Math.max(1, got.length), predictions, probabilities: fitted.predictProba(q) }
}
