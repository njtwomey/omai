/**
 * What a network learning a metric is trained with beyond the pair and triplet losses of `contrastive.ts`: miners that
 * pick the triplets of a batch worth learning from, the two proxy losses (ProxyNCA and Proxy-Anchor), in which each
 * class is a learnt vector so that nothing has to be mined, and a sampler of batches with several rows of each class,
 * without which a batch may hold no pair at all.
 */

import { OmaiError } from '../base/index.ts'
import { foldIn, type Key, permutation } from '../random/index.ts'
import {
  add,
  arange,
  argmax,
  argmin,
  asTensor,
  cast,
  concat,
  div,
  equal,
  eye,
  floor,
  greater,
  logsumexp,
  matmul,
  maximum,
  mean,
  mul,
  nonzero,
  oneHot,
  primalOf,
  promoteFloat,
  relu,
  reshape,
  sliceAxis,
  softplus,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  transpose,
  unique,
  type Value,
  where,
} from '../tensor/index.ts'
import { l2Normalise } from './_vectors.ts'
import { crossEntropy } from './classification.ts'

/**
 * Which triplets of a batch are mined: every one (`all`), for each anchor its farthest positive and nearest negative
 * (`hard`, Hermans, Beyer and Leibe 2017), or for each anchor and positive the nearest negative that is farther than
 * the positive (`semiHard`, Schroff, Kalenichenko and Philbin 2015; where every negative is nearer than the positive,
 * the farthest of them, so that such a pair still teaches).
 */
export type MiningStrategy = 'all' | 'hard' | 'semiHard'

/** The rows of mined triplets: anchor, positive of its class and negative of another, one of each per triplet. */
export interface Triplets {
  readonly anchor: Tensor
  readonly positive: Tensor
  readonly negative: Tensor
}

/** Options of {@link mineTriplets}. */
export interface MiningOptions {
  /** Which triplets (default `semiHard`). */
  readonly strategy?: MiningStrategy
}

const rowsOfCodes = (x: TensorLike, who: string): Value => {
  const [v] = promoteFloat(x) as [Value]
  if (v.shape.length !== 2) throw new OmaiError('shape', `${who}: embeddings must be a matrix [n, d]`)
  return v
}

/** The squared Euclidean distances between the rows of `z`, differentiable. */
function squaredDistances(z: Value): Value {
  const lengths = sum(square(z), 1, true)
  return sub(add(lengths, transpose(lengths)), mul(matmul(z, transpose(z)), 2))
}

/**
 * Pick triplets from a batch by the distances of its embeddings. Only the choice is made here: no gradient passes
 * through it. A batch with no two rows of a class, or only one class, gives none.
 *
 * @param embeddings - Embeddings `[n, d]`.
 * @param labels - The class of each row `[n]`.
 * @param options - The strategy.
 * @returns The rows of each triplet `[t]`.
 * @concept metric-learning
 * @index function Mine triplets from a batch: all, batch-hard or semi-hard.
 * @example
 * ```ts
 * import { mineTriplets } from 'omai-engine/losses'
 * import { toFlat } from 'omai-engine/tensor'
 * // Rows 0 and 1 are one class, 2 and 3 another; the hardest negative of row 1 is row 2.
 * const mined = mineTriplets([[0], [1], [1.5], [4]], [0, 0, 1, 1], { strategy: 'hard' })
 * toFlat(mined.positive) // => [1, 0, 3, 2]
 * toFlat(mined.negative) // => [2, 2, 1, 1]
 * ```
 */
export function mineTriplets(embeddings: TensorLike, labels: TensorLike, options: MiningOptions = {}): Triplets {
  const z = primalOf(rowsOfCodes(embeddings, 'mineTriplets')) as Tensor
  const n = z.shape[0] ?? 0
  const y = asTensor(labels) as Tensor
  if (y.shape.length !== 1 || y.shape[0] !== n) throw new OmaiError('shape', 'mineTriplets: one label for each row')
  const d = sqrt(maximum(squaredDistances(z), 0)) as Tensor
  const alike = cast(equal(reshape(y, [n, 1]), reshape(y, [1, n])), 'float64')
  const positives = mul(alike, sub(1, eye(n))) as Tensor
  const negatives = sub(1, alike) as Tensor
  const strategy = options.strategy ?? 'semiHard'
  if (strategy === 'hard') {
    const farthest = argmax(where(greater(positives, 0), d, -1), 1) as Tensor
    const nearest = argmin(where(greater(negatives, 0), d, Number.POSITIVE_INFINITY), 1) as Tensor
    const [anchor] = nonzero(greater(mul(sum(positives, 1), sum(negatives, 1)), 0)) as [Tensor]
    return { anchor, positive: take(farthest, anchor, 0) as Tensor, negative: take(nearest, anchor, 0) as Tensor }
  }
  const [anchor, positive] = nonzero(greater(positives, 0)) as [Tensor, Tensor]
  const allowed = take(negatives, anchor, 0) as Tensor
  if (strategy === 'all') {
    const [pair, negative] = nonzero(greater(allowed, 0)) as [Tensor, Tensor]
    return { anchor: take(anchor, pair, 0) as Tensor, positive: take(positive, pair, 0) as Tensor, negative }
  }
  const from = take(d, anchor, 0) as Tensor
  const near = take(reshape(d, [-1]), add(mul(cast(anchor, 'int32'), n), cast(positive, 'int32')), 0) as Tensor
  const beyond = mul(allowed, cast(greater(from, reshape(near, [-1, 1])), 'float64')) as Tensor
  const nearestBeyond = argmin(where(greater(beyond, 0), from, Number.POSITIVE_INFINITY), 1) as Tensor
  const farthest = argmax(where(greater(allowed, 0), from, -1), 1) as Tensor
  const negative = where(greater(sum(beyond, 1), 0), nearestBeyond, farthest) as Tensor
  // A pair with no row of another class in the batch gives no triplet.
  const [kept] = nonzero(greater(sum(allowed, 1), 0)) as [Tensor]
  return {
    anchor: take(anchor, kept, 0) as Tensor,
    positive: take(positive, kept, 0) as Tensor,
    negative: cast(take(negative, kept, 0), 'int32') as Tensor,
  }
}

/**
 * The amount by which each triplet breaks the margin, `max(0, |a - p| - |a - n| + margin)`: 0 for a triplet with
 * nothing to teach.
 *
 * @param embeddings - Embeddings `[n, d]`.
 * @param triplets - The rows of each triplet.
 * @param margin - The margin (default 0.2).
 * @returns One value per triplet `[t]`, differentiable in the embeddings.
 * @example
 * ```ts
 * import { mineTriplets, tripletViolations } from 'omai-engine/losses'
 * import { toFlat } from 'omai-engine/tensor'
 * const z = [[0], [1], [1.5], [4]]
 * const mined = mineTriplets(z, [0, 0, 1, 1], { strategy: 'hard' })
 * toFlat(tripletViolations(z, mined, 0.4)).map((v) => Math.round(v * 1e6) / 1e6) // => [0, 0.9, 2.4, 0]
 * ```
 */
export function tripletViolations(embeddings: TensorLike, triplets: Triplets, margin = 0.2): Value {
  const z = rowsOfCodes(embeddings, 'tripletViolations')
  const n = z.shape[0] ?? 0
  // The distances are worked out once and each triplet reads two of them. The floor keeps the gradient of a row's
  // distance to itself finite.
  const flat = reshape(sqrt(add(maximum(squaredDistances(z), 0), 1e-12)), [-1])
  const starts = mul(cast(triplets.anchor, 'int32'), n)
  const at = (other: Tensor): Value => take(flat, add(starts, cast(other, 'int32')) as Tensor, 0) as Value
  return relu(add(sub(at(triplets.positive), at(triplets.negative)), margin))
}

/**
 * The triplet loss on the triplets mined from a batch: the mean violation over those that break the margin (over
 * none, 0). With `hard` mining the loss can stay at the margin while every embedding collapses to one point: watch
 * the spread of the embeddings.
 *
 * @param embeddings - Embeddings `[n, d]`.
 * @param labels - The class of each row `[n]`.
 * @param options - The strategy, the margin (default 0.2) and `normalise` (default true: distances between unit
 *   vectors).
 * @returns The scalar loss, differentiable in the embeddings.
 * @concept metric-learning
 * @index function Triplet loss over triplets mined from a batch.
 * @example
 * ```ts
 * import { minedTripletLoss } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * const z = [[0], [1], [1.5], [4]]
 * item(minedTripletLoss(z, [0, 0, 1, 1], { strategy: 'hard', margin: 0.4, normalise: false })).toFixed(2) // => '1.65'
 * ```
 */
export function minedTripletLoss(
  embeddings: TensorLike,
  labels: TensorLike,
  options: MiningOptions & { readonly margin?: number; readonly normalise?: boolean } = {},
): Value {
  const given = rowsOfCodes(embeddings, 'minedTripletLoss')
  const z = (options.normalise ?? true) ? l2Normalise(given) : given
  const margin = options.margin ?? 0.2
  const violations = tripletViolations(z, mineTriplets(z, labels, options), margin)
  const broken = sum(cast(greater(primalOf(violations), 0), 'float64'))
  return div(sum(violations), maximum(broken, 1))
}

/** Unit embeddings, unit proxies and the class of each row as a one-hot matrix. */
function withProxies(embeddings: TensorLike, proxies: TensorLike, labels: TensorLike, who: string) {
  const z = l2Normalise(rowsOfCodes(embeddings, who))
  const p = l2Normalise(rowsOfCodes(proxies, who))
  if (p.shape[1] !== z.shape[1]) throw new OmaiError('shape', `${who}: proxies and embeddings differ in width`)
  return { cosine: matmul(z, transpose(p)), classes: p.shape[0] ?? 0, y: asTensor(labels) as Tensor }
}

/**
 * The proxy loss of neighbourhood components (Movshovitz-Attias et al., 2017, in the form of ProxyNCA++, Teh, DeVries
 * and Taylor 2020): each class has a learnt vector, its proxy, and every row is classified among the proxies by a
 * softmax of minus the scaled squared distances between unit vectors.
 *
 * @param embeddings - Embeddings `[n, d]`.
 * @param proxies - One vector per class `[classes, d]`.
 * @param labels - The class of each row, a row of `proxies` `[n]`.
 * @param options - `scale` (default 9).
 * @returns The scalar loss, differentiable in the embeddings and the proxies.
 * @concept metric-learning
 * @index function ProxyNCA loss: rows classified among one learnt vector per class.
 * @example
 * ```ts
 * import { proxyNca } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * // Each row on its own proxy, at squared distance 4 from the other: log(1 + e^-4).
 * const loss = item(proxyNca([[1, 0], [-1, 0]], [[1, 0], [-1, 0]], [0, 1], { scale: 1 }))
 * Math.abs(loss - Math.log(1 + Math.exp(-4))) < 1e-12 // => true
 * ```
 */
export function proxyNca(
  embeddings: TensorLike,
  proxies: TensorLike,
  labels: TensorLike,
  options: { readonly scale?: number } = {},
): Value {
  const { cosine, y } = withProxies(embeddings, proxies, labels, 'proxyNca')
  return crossEntropy(mul(sub(2, mul(cosine, 2)), -(options.scale ?? 9)), y)
}

/**
 * The Proxy-Anchor loss (Kim et al., 2020): each proxy is an anchor that pulls the rows of its class in and pushes all
 * others out, the hardest of them most, through a log-sum-exp over the batch:
 * `mean over classes present of log(1 + sum exp(-a (s - m)))` plus
 * `mean over all classes of log(1 + sum exp(a (s + m)))` over the rows of other classes, with `s` the cosine.
 *
 * @param embeddings - Embeddings `[n, d]`.
 * @param proxies - One vector per class `[classes, d]`.
 * @param labels - The class of each row `[n]`.
 * @param options - `margin` m (default 0.1) and `scale` a (default 32).
 * @returns The scalar loss, differentiable in the embeddings and the proxies.
 * @concept metric-learning
 * @index function Proxy-Anchor loss: each class vector pulls its rows and pushes the rest.
 * @example
 * ```ts
 * import { proxyAnchor } from 'omai-engine/losses'
 * import { item } from 'omai-engine/tensor'
 * // One row on its proxy and opposite the other: log(1 + e^-1) pulling, and nothing but log(1 + e^-1) / 2 pushing.
 * const loss = item(proxyAnchor([[1, 0]], [[1, 0], [-1, 0]], [0], { scale: 1, margin: 0 }))
 * Math.abs(loss - 1.5 * Math.log(1 + Math.exp(-1))) < 1e-12 // => true
 * ```
 */
export function proxyAnchor(
  embeddings: TensorLike,
  proxies: TensorLike,
  labels: TensorLike,
  options: { readonly margin?: number; readonly scale?: number } = {},
): Value {
  const { cosine, classes, y } = withProxies(embeddings, proxies, labels, 'proxyAnchor')
  const margin = options.margin ?? 0.1
  const scale = options.scale ?? 32
  const own = greater(oneHot(y, classes), 0)
  // log(1 + sum exp(v)) over the chosen rows of each class; the rest sit at a value whose exponential is 0.
  const pooled = (chosen: Value, v: Value): Value => softplus(logsumexp(where(chosen, v, -1e300), 0))
  const pull = pooled(own, mul(sub(cosine, margin), -scale))
  const others = greater(sub(1, cast(own, 'float64')), 0)
  const push = pooled(others, mul(add(cosine, margin), scale))
  const present = cast(greater(sum(cast(own, 'float64'), 0), 0), 'float64')
  return add(div(sum(mul(pull, present)), maximum(sum(present), 1)), mean(push))
}

/** Options of {@link classBalancedBatch}. */
export interface BalancedBatchOptions {
  /** How many classes (all of them if there are fewer). */
  readonly classes: number
  /** How many rows of each. */
  readonly perClass: number
  readonly key: Key
}

/**
 * The rows of a batch with `perClass` rows of each of `classes` classes drawn at random: what triplet and supervised
 * contrastive losses need, since a plain random batch over many classes may have no two rows alike. A class with fewer
 * rows than asked for gives all of them, some more than once.
 *
 * @param labels - The class of every row `[n]`.
 * @param options - The number of classes, of rows of each, and the key.
 * @returns The chosen rows `[classes * perClass]`, a class at a time.
 * @concept metric-learning
 * @index function Sample a batch with several rows of each of several classes.
 * @example
 * ```ts
 * import { classBalancedBatch } from 'omai-engine/losses'
 * import { key } from 'omai-engine/random'
 * const labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
 * classBalancedBatch(labels, { classes: 2, perClass: 3, key: key(0) }).shape // => [6]
 * ```
 */
export function classBalancedBatch(labels: TensorLike, options: BalancedBatchOptions): Tensor {
  const y = asTensor(labels) as Tensor
  const present = unique(y).values as Tensor
  const count = present.shape[0] ?? 0
  const wanted = Math.min(options.classes, count)
  if (!(wanted >= 1 && options.perClass >= 1))
    throw new OmaiError('value', 'classBalancedBatch: needs rows, at least one class and one row of each')
  const order = sliceAxis(permutation(foldIn(options.key, 0), count), 0, 0, wanted)
  const parts = arange(wanted)
  const chosen = Array.from({ length: parts.shape[0] ?? 0 }, (_, i) => {
    const which = take(present, take(order, i, 0) as Tensor, 0) as Tensor
    const [rows] = nonzero(equal(y, which)) as [Tensor]
    const size = rows.shape[0] ?? 0
    // The rows in a random order, gone round again when the class has fewer than asked.
    const turn = arange(options.perClass)
    const place = cast(sub(turn, mul(floor(div(turn, size)), size)), 'int32') as Tensor
    const picked = take(permutation(foldIn(options.key, i + 1), size), place, 0) as Tensor
    return take(rows, picked, 0) as Value
  })
  return cast(concat(chosen, 0), 'int32') as Tensor
}
