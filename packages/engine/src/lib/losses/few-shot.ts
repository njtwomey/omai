/**
 * The loss of prototypical networks (Snell et al., 2017) and its pieces: the class prototypes of an episode's embedded
 * support set (the mean embedding of each class), the logits of the queries (the negative scaled distance to each
 * prototype, squared Euclidean or cosine), and the cross-entropy of those logits against the queries' classes. Matching
 * networks (Vinyals et al., 2016) have no prototypes: each query attends to every support example and takes the class
 * weights the attention gathers. All are differentiable in the embeddings, so an embedding network trains by episodes.
 */

import { OmaiError } from '../base/index.ts'
import {
  arange,
  div,
  equal,
  greater,
  logsumexp,
  mean,
  mul,
  neg,
  oneHot,
  primalOf,
  promoteFloat,
  repeat,
  reshape,
  softmax,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  type Value,
  where,
} from '../tensor/index.ts'
import { crossEntropy } from './classification.ts'

/** The distance between a query and a prototype. */
export type PrototypeMetric = 'sqeuclidean' | 'cosine'

/** Options of {@link prototypeLogits} and {@link prototypicalLoss}. */
export interface PrototypeOptions {
  /** Squared Euclidean distance or cosine distance, 1 - cos (default 'sqeuclidean'). */
  readonly metric?: PrototypeMetric
  /** The logits are minus this times the distance (default 1; cosine distances are small, so ten or so is usual). */
  readonly scale?: number
}

const flatRows = (x: TensorLike, who: string): Value => {
  const v = promoteFloat(x)[0] as Value
  if (v.shape.length < 2)
    throw new OmaiError('shape', `${who}: embeddings must be [n, ...features], got [${v.shape.join(', ')}]`)
  return reshape(v, [v.shape[0] ?? 1, -1])
}

/**
 * The class prototypes of an episode: the mean embedding of each class in the support set, whose rows are ordered by
 * class in blocks of `shots`.
 *
 * @param embeddedSupport - Support embeddings `[ways * shots, ...]`.
 * @param ways - The number of classes.
 * @param shots - Support examples per class.
 * @returns The prototypes `[ways, features]`.
 * @throws OmaiError with code `shape` when the support has not `ways * shots` rows.
 * @concept few-shot-learning
 * @index function Class prototypes of a few-shot episode.
 * @example
 * ```ts
 * import { classPrototypes } from 'omai-engine/losses'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(classPrototypes([[0, 0], [2, 2], [10, 0], [10, 4]], 2, 2)) // => [[1, 1], [10, 2]]
 * ```
 */
export function classPrototypes(embeddedSupport: TensorLike, ways: number, shots: number): Value {
  const s = flatRows(embeddedSupport, 'classPrototypes')
  if (s.shape[0] !== ways * shots) {
    throw new OmaiError(
      'shape',
      `classPrototypes: expected ${ways * shots} support rows (${ways} ways x ${shots} shots), got ${s.shape[0]}`,
    )
  }
  return mean(reshape(s, [ways, shots, s.shape[1] ?? 1]), 1)
}

/**
 * The distances from each query to each prototype.
 *
 * @param queries - Query embeddings `[q, ...]`.
 * @param prototypes - Prototypes `[ways, ...]`.
 * @param metric - Squared Euclidean (default) or cosine distance. A zero vector is at cosine distance 1 from everything.
 * @returns The distances `[q, ways]`.
 * @concept few-shot-learning
 * @index function Distances from each query to each class prototype.
 * @example
 * ```ts
 * import { prototypeDistances } from 'omai-engine/losses'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(prototypeDistances([[1, 0]], [[0, 0], [1, 2]])) // => [[1, 4]]
 * ```
 */
export function prototypeDistances(
  queries: TensorLike,
  prototypes: TensorLike,
  metric: PrototypeMetric = 'sqeuclidean',
): Value {
  const q = flatRows(queries, 'prototypeDistances')
  const c = flatRows(prototypes, 'prototypeDistances')
  const d = q.shape[1] ?? 1
  if (c.shape[1] !== d) throw new OmaiError('shape', 'prototypeDistances: queries and prototypes differ in width')
  const qb = reshape(q, [q.shape[0] ?? 1, 1, d])
  const cb = reshape(c, [1, c.shape[0] ?? 1, d])
  if (metric === 'sqeuclidean') return sum(square(sub(qb, cb)), -1)
  // A zero vector has no direction. Its unit vector is taken as zero, so its cosine distance to anything is 1, as in
  // `cdist` and scikit-learn.
  const unit = (v: Value): Value => {
    const squared = sum(square(v), -1, true)
    return div(v, sqrt(where(equal(primalOf(squared), 0), 1, squared)))
  }
  return sub(1, sum(mul(unit(qb), unit(cb)), -1))
}

/**
 * The logits of an episode's queries: minus the scaled distance to each class prototype. A softmax of them is the
 * prototypical network's class probability.
 *
 * @param embeddedSupport - Support embeddings `[ways * shots, ...]`, ordered by class.
 * @param ways - The number of classes.
 * @param shots - Support examples per class.
 * @param embeddedQueries - Query embeddings `[q, ...]`.
 * @param options - The metric and the scale.
 * @returns The logits `[q, ways]`.
 * @throws OmaiError with code `shape` for a support set of the wrong size or embeddings of different widths.
 * @concept few-shot-learning
 * @index function Prototypical-network logits of an episode's queries.
 * @example
 * ```ts
 * import { prototypeLogits } from 'omai-engine/losses'
 * import { toArray } from 'omai-engine/tensor'
 * // Prototypes (0, 0) and (4, 0); the query (1, 0) is at squared distances 1 and 9.
 * toArray(prototypeLogits([[0, 0], [4, 0]], 2, 1, [[1, 0]])) // => [[-1, -9]]
 * ```
 */
export function prototypeLogits(
  embeddedSupport: TensorLike,
  ways: number,
  shots: number,
  embeddedQueries: TensorLike,
  options: PrototypeOptions = {},
): Value {
  const distances = prototypeDistances(embeddedQueries, classPrototypes(embeddedSupport, ways, shots), options.metric)
  return neg(mul(distances, options.scale ?? 1))
}

/**
 * The prototypical-network loss (Snell et al., 2017): the mean cross-entropy of the query logits against the queries'
 * classes. The queries are ordered by class in equal blocks unless `labels` names the class (0 to ways - 1) of each.
 *
 * @param embeddedSupport - Support embeddings `[ways * shots, ...]`, ordered by class.
 * @param ways - The number of classes.
 * @param shots - Support examples per class.
 * @param embeddedQueries - Query embeddings `[q, ...]`.
 * @param options - The metric, the scale and the queries' classes.
 * @returns The scalar loss, differentiable in both embeddings.
 * @throws OmaiError with code `shape` for a support set of the wrong size, or queries that do not split into equal class blocks when no labels are given.
 * @concept few-shot-learning
 * @index function Prototypical-network loss: cross-entropy of the distances to class-mean embeddings.
 * @example
 * ```ts
 * import { prototypicalLoss } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * // Both queries sit on their prototype: logits (0, -16), loss log(1 + e^-16).
 * item(prototypicalLoss([[0, 0], [4, 0]], 2, 1, [[0, 0], [4, 0]])).toFixed(6) // => '0.000000'
 * ```
 */
export function prototypicalLoss(
  embeddedSupport: TensorLike,
  ways: number,
  shots: number,
  embeddedQueries: TensorLike,
  options: PrototypeOptions & { readonly labels?: TensorLike } = {},
): Value {
  const logits = prototypeLogits(embeddedSupport, ways, shots, embeddedQueries, options)
  const q = logits.shape[0] ?? 0
  if (options.labels !== undefined) return crossEntropy(logits, options.labels)
  if (q % ways !== 0) {
    throw new OmaiError('shape', `prototypicalLoss: ${q} queries do not split into ${ways} class blocks; pass labels`)
  }
  return crossEntropy(logits, repeat(arange(ways), q / ways))
}

/** What a matching network gives each query. */
export interface Matches {
  /** The attention of each query over the support examples `[q, support]`; each row sums to 1. */
  readonly attention: Value
  /** The logarithm of each query's class probabilities `[q, ways]`: the attention gathered by each class. */
  readonly logProbabilities: Value
}

/**
 * Matching networks' prediction (Vinyals et al., 2016): a softmax of the scaled similarity of each query to every
 * support example, its weight then summed over the examples of each class. The similarity is minus the distance, so with
 * `cosine` the softmax is the paper's softmax of scaled cosines. Every class needs a support example.
 *
 * @param embeddedSupport - Support embeddings `[support, ...]`, in any order.
 * @param supportLabels - The class of each, 0 to ways - 1 `[support]`.
 * @param ways - The number of classes.
 * @param embeddedQueries - Query embeddings `[q, ...]`.
 * @param options - The metric (default cosine) and the scale (default 10).
 * @returns The attention and the class log probabilities, differentiable in both embeddings.
 * @throws OmaiError with code `shape` without one label for each support example, or for embeddings of different widths.
 * @concept few-shot-learning
 * @index function Matching-network attention over the support set and its class probabilities.
 * @example
 * ```ts
 * import { matchingPrediction } from 'omai-engine/losses'
 * import { toFlat } from 'omai-engine/tensor'
 * // The query points as the first support example does, so it takes that example's class.
 * const found = matchingPrediction([[1, 0], [0, 1]], [1, 0], 2, [[5, 0]], { scale: 20 })
 * toFlat(found.attention).map((a) => Math.round(a)) // => [1, 0]
 * toFlat(found.logProbabilities).map((v) => Math.round(Math.exp(v))) // => [0, 1]
 * ```
 */
export function matchingPrediction(
  embeddedSupport: TensorLike,
  supportLabels: TensorLike,
  ways: number,
  embeddedQueries: TensorLike,
  options: PrototypeOptions = {},
): Matches {
  const distances = prototypeDistances(embeddedQueries, embeddedSupport, options.metric ?? 'cosine')
  const [q, n] = [distances.shape[0] ?? 0, distances.shape[1] ?? 0]
  const labels = promoteFloat(supportLabels)[0] as Value
  if (labels.shape.length !== 1 || labels.shape[0] !== n)
    throw new OmaiError('shape', 'matchingPrediction: one label for each support example')
  const logits = mul(distances, -(options.scale ?? 10))
  const member = greater(oneHot(primalOf(labels) as Tensor, ways), 0)
  const gathered = logsumexp(where(member, reshape(logits, [q, n, 1]), -1e300), 1)
  return {
    attention: softmax(logits, 1) as Value,
    logProbabilities: sub(gathered, logsumexp(logits, 1, true)),
  }
}

/**
 * The matching-network loss: the mean cross-entropy of {@link matchingPrediction} against the queries' classes.
 *
 * @param embeddedSupport - Support embeddings `[support, ...]`, in any order.
 * @param supportLabels - The class of each, 0 to ways - 1 `[support]`.
 * @param ways - The number of classes.
 * @param embeddedQueries - Query embeddings `[q, ...]`.
 * @param options - The metric, the scale and the queries' classes; without `labels` the queries are ordered by class in
 *   equal blocks.
 * @returns The scalar loss, differentiable in both embeddings.
 * @throws OmaiError with code `shape` as {@link matchingPrediction}, or for queries that do not split into equal blocks.
 * @concept few-shot-learning
 * @index function Matching-network loss: cross-entropy of attention gathered by class.
 * @example
 * ```ts
 * import { matchingLoss } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * const loss = item(matchingLoss([[1, 0], [-1, 0]], [0, 1], 2, [[1, 0], [-1, 0]], { scale: 1 }))
 * Math.abs(loss - Math.log(1 + Math.exp(-2))) < 1e-12 // => true
 * ```
 */
export function matchingLoss(
  embeddedSupport: TensorLike,
  supportLabels: TensorLike,
  ways: number,
  embeddedQueries: TensorLike,
  options: PrototypeOptions & { readonly labels?: TensorLike } = {},
): Value {
  const { logProbabilities } = matchingPrediction(embeddedSupport, supportLabels, ways, embeddedQueries, options)
  const q = logProbabilities.shape[0] ?? 0
  if (options.labels === undefined && q % ways !== 0)
    throw new OmaiError('shape', `matchingLoss: ${q} queries do not split into ${ways} class blocks; pass labels`)
  return crossEntropy(logProbabilities, options.labels ?? repeat(arange(ways), q / ways))
}
