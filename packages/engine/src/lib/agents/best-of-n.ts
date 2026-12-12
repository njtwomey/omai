/**
 * Selection by a score from a finite pool of equally likely candidates, in closed form: the exact law of the best of n
 * draws (with or without replacement), and the KL-regularised optimum that tilts the pool's base distribution by
 * exp(score / beta). Both come with their KL divergence from the base and with expectations of other quantities (a gold
 * reward, a length), which is what an over-optimisation curve plots: how much a proxy score gains, and what the true
 * reward does, as the selection gets sharper.
 *
 * @index function Best-of-n selection law over a finite pool, with its KL from the pool.
 */

import { OmaiError } from '../base/index.ts'
import { lgamma } from '../numerics/special/index.ts'
import {
  add,
  arange,
  argsort,
  asTensor,
  cast,
  concat,
  cumsum,
  div,
  exp,
  expm1,
  full,
  greater,
  greaterEqual,
  item,
  log,
  log1p,
  logSoftmax,
  logsumexp,
  maximum,
  mul,
  neg,
  notEqual,
  ones,
  segmentSum,
  sliceAxis,
  softmax,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  where,
  zeros,
} from '../tensor/index.ts'

/** A distribution over the candidates of a pool, as {@link bestOfN} and {@link tilted} return it. */
export interface PoolDistribution {
  /** The probability of each candidate, in the order the scores were given `[M]`; they sum to 1. */
  readonly weights: Tensor
  /** The KL divergence from the base distribution of the pool (uniform unless a base was given), in nats. */
  readonly kl: number
  /** The expectation of a value per candidate `[M]` under the distribution. */
  expect(values: TensorLike): number
}

/** The scores of a pool as a float vector, refusing an empty pool and NaN. */
function poolScores(who: string, scores: TensorLike): Tensor {
  const s = asTensor(scores, 'float64') as Tensor
  if (s.shape.length !== 1 || (s.shape[0] ?? 0) < 1)
    throw new OmaiError('shape', `${who}: scores must be a non-empty vector`)
  if (toFlat(s).some(Number.isNaN)) throw new OmaiError('value', `${who}: scores must not be NaN`)
  return s
}

/** The distribution with the given weights: the expectations and the KL from a base with log-probabilities logBase. */
function distribution(weights: Tensor, logBase: TensorLike): PoolDistribution {
  const m = weights.shape[0] ?? 0
  const positive = greater(weights, 0)
  const terms = where(positive, mul(weights, sub(log(where(positive, weights, 1)), logBase)), 0)
  return {
    weights,
    kl: Math.max(0, item(sum(terms))),
    expect: (values) => {
      const v = asTensor(values, 'float64') as Tensor
      if (v.shape.length !== 1 || v.shape[0] !== m)
        throw new OmaiError('shape', `expect: values must have one entry per candidate (${m}), got shape [${v.shape}]`)
      return item(sum(mul(weights, v)))
    },
  }
}

/** A pool size or draw count: a positive integer. */
function checkCount(who: string, name: string, value: number): void {
  if (!Number.isInteger(value) || value < 1)
    throw new OmaiError('value', `${who}: ${name} must be a positive integer, got ${value}`)
}

/**
 * The probability that the candidate of each rank, from the lowest score to the highest, is the best of n drawn from a
 * pool of equally likely candidates whose scores are all different. With replacement it is (k/M)^n - ((k-1)/M)^n for
 * rank k of M; without replacement (n distinct candidates, a uniformly random subset) it is C(k-1, n-1) / C(M, n), zero
 * below rank n. It depends on the pool only through its size.
 *
 * @param poolSize - The number of candidates M.
 * @param n - How many are drawn (at most M without replacement).
 * @param options - `replacement` (default true).
 * @returns The probabilities by ascending rank `[M]`, summing to 1.
 * @throws OmaiError with code `value` when M or n is not a positive integer or n exceeds M without replacement.
 * @index function Probability that the best of n candidates has each rank.
 * @example
 * ```ts
 * import { bestOfNRankWeights } from 'omai-engine/agents'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(bestOfNRankWeights(4, 2)).map((p) => Math.round(p * 16)) // => [1, 3, 5, 7]
 * toFlat(bestOfNRankWeights(4, 2, { replacement: false })).map((p) => Math.round(p * 6)) // => [0, 1, 2, 3]
 * ```
 */
export function bestOfNRankWeights(
  poolSize: number,
  n: number,
  options: { readonly replacement?: boolean } = {},
): Tensor {
  checkCount('bestOfNRankWeights', 'poolSize', poolSize)
  checkCount('bestOfNRankWeights', 'n', n)
  const rank = arange(1, poolSize + 1)
  if (options.replacement ?? true) {
    // (k/M)^n (1 - ((k-1)/k)^n), written with log1p and expm1 so that a large n or M does not cancel.
    const top = exp(mul(log(div(rank, poolSize)), n))
    return asTensor(mul(top, neg(expm1(mul(log1p(neg(div(1, rank))), n))))) as Tensor
  }
  if (n > poolSize)
    throw new OmaiError('value', `bestOfNRankWeights: n = ${n} exceeds the pool of ${poolSize} without replacement`)
  // C(k-1, n-1) is proportional to Gamma(k) / Gamma(k - n + 1); the normalisation is C(M, n).
  const below = sub(add(rank, 1), n)
  const logits = where(greaterEqual(rank, n), sub(lgamma(rank), lgamma(maximum(below, 1))), -Infinity)
  return asTensor(softmax(logits)) as Tensor
}

/**
 * The KL divergence log n - (n - 1) / n of the best of n from the base distribution, for a continuous score: the limit of
 * the exact value of {@link bestOfN} as the pool grows, and an upper bound on it with replacement.
 *
 * @param n - The number of draws (at least 1).
 * @returns The divergence in nats.
 * @throws OmaiError with code `value` when n is below 1.
 * @index function KL divergence of best-of-n sampling from the base distribution.
 * @example
 * ```ts
 * import { bestOfNKlBound } from 'omai-engine/agents'
 * bestOfNKlBound(1) // => 0
 * Math.abs(bestOfNKlBound(2) - (Math.LN2 - 0.5)) < 1e-12 // => true
 * ```
 */
export function bestOfNKlBound(n: number): number {
  if (!(n >= 1)) throw new OmaiError('value', `bestOfNKlBound: n must be at least 1, got ${n}`)
  return Math.log(n) - (n - 1) / n
}

/**
 * The exact law of the best of n responses drawn uniformly from a pool and picked by their score: the probability that
 * each candidate is the one selected, the KL divergence of that law from the uniform draw, and expectations of any other
 * per-candidate value under it. Equal scores share their mass equally (a tie is broken at random among the distinct
 * candidates tied, so the expectation of a value that differs inside a tie is its average there). The law depends on the
 * scores only through their order.
 *
 * @param scores - The score of each candidate `[M]`.
 * @param n - How many candidates are drawn (a positive integer; at most M without replacement).
 * @param options - `replacement` (default true): drawn independently, so a candidate can appear twice; false draws n
 * distinct candidates.
 * @returns The selection probabilities in the order of `scores`, their KL from uniform and `expect`.
 * @throws OmaiError with code `value` for NaN scores, a non-integer n, or n above the pool without replacement.
 * @index function Best-of-n selection law over a finite pool, with its KL from the pool.
 * @example
 * ```ts
 * import { bestOfN } from 'omai-engine/agents'
 * import { toFlat } from 'omai-engine/tensor'
 * const best = bestOfN([0.2, 1.5, -1, 0.7], 2)
 * // The candidate of rank k of 4 wins with probability (2k - 1) / 16: 0.2 is second, 1.5 fourth, -1 first, 0.7 third.
 * toFlat(best.weights).map((p) => Math.round(p * 16)) // => [3, 7, 1, 5]
 * Math.abs(best.expect([0.2, 1.5, -1, 0.7]) - 0.85) < 1e-12 // => true
 * ```
 */
export function bestOfN(
  scores: TensorLike,
  n: number,
  options: { readonly replacement?: boolean } = {},
): PoolDistribution {
  const s = poolScores('bestOfN', scores)
  const m = s.shape[0] as number
  const byRank = bestOfNRankWeights(m, n, options)
  const order = argsort(s)
  // Candidates with the same score share the mass of their ranks: group the sorted scores and average within each group.
  const sorted = take(s, order)
  const group =
    m === 1
      ? zeros([1], { dtype: 'int32' })
      : cast(
          concat([
            zeros([1]),
            cumsum(cast(notEqual(sliceAxis(sorted, 0, 1, m), sliceAxis(sorted, 0, 0, m - 1)), 'float64')),
          ]),
          'int32',
        )
  const shared = div(segmentSum(byRank, group, m), maximum(segmentSum(ones([m]), group, m), 1))
  const weights = asTensor(take(take(shared, group), argsort(order))) as Tensor
  return distribution(weights, full([m], -Math.log(m)))
}

/**
 * The KL-regularised optimum over a pool: the distribution that maximises the expected score minus beta times its KL
 * divergence from the base, w proportional to base * exp(score / beta). The base is uniform unless `logBase` is given. A
 * large beta stays at the base; a small beta concentrates on the highest scores. Of all distributions with the same KL from
 * the base it has the largest expected score, which is the curve that best-of-n falls below.
 *
 * @param scores - The score of each candidate `[M]`, finite.
 * @param beta - The regularisation strength (positive; Infinity returns the base).
 * @param options - `logBase`: log-probabilities of a non-uniform base `[M]` (normalised for you; -Infinity removes a candidate).
 * @returns The tilted probabilities in the order of `scores`, their KL from the base and `expect`.
 * @throws OmaiError with code `value` for a non-finite score or a beta that is not positive, and code `shape` when logBase
 * does not match the scores.
 * @index function KL-regularised optimum over a pool: base times exp(score / beta), with its KL.
 * @example
 * ```ts
 * import { tilted } from 'omai-engine/agents'
 * import { toFlat } from 'omai-engine/tensor'
 * // Two candidates scoring 0 and 1 at beta 1: the better one gets e / (1 + e).
 * const t = tilted([0, 1], 1)
 * Math.abs(toFlat(t.weights)[1] - Math.E / (1 + Math.E)) < 1e-12 // => true
 * ```
 */
export function tilted(
  scores: TensorLike,
  beta: number,
  options: { readonly logBase?: TensorLike } = {},
): PoolDistribution {
  const s = poolScores('tilted', scores)
  const m = s.shape[0] as number
  if (toFlat(s).some((v) => !Number.isFinite(v))) throw new OmaiError('value', 'tilted: scores must be finite')
  if (!(beta > 0)) throw new OmaiError('value', `tilted: beta must be positive, got ${beta}`)
  let logBase: Tensor
  if (options.logBase === undefined) logBase = full([m], -Math.log(m))
  else {
    const raw = asTensor(options.logBase, 'float64') as Tensor
    if (raw.shape.length !== 1 || raw.shape[0] !== m)
      throw new OmaiError('shape', `tilted: logBase must have one entry per candidate (${m}), got shape [${raw.shape}]`)
    logBase = asTensor(sub(raw, logsumexp(raw))) as Tensor
  }
  const logWeights = logSoftmax(add(logBase, div(s, beta)))
  return distribution(asTensor(exp(logWeights)) as Tensor, logBase)
}
