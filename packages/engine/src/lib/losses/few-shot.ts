/**
 * The loss of prototypical networks (Snell et al., 2017) and its pieces: the class prototypes of an episode's embedded
 * support set (the mean embedding of each class), the logits of the queries (the negative scaled distance to each
 * prototype, squared Euclidean or cosine), and the cross-entropy of those logits against the queries' classes. All are
 * differentiable in the embeddings, so an embedding network trains by episodes.
 */

import { OmaiError } from '../base/index.ts'
import {
  arange,
  div,
  equal,
  mean,
  mul,
  neg,
  primalOf,
  promoteFloat,
  repeat,
  reshape,
  sqrt,
  square,
  sub,
  sum,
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
