/**
 * Logistic and log-domain helpers, scipy.special style, computed without overflow: the sigmoid `expit` and `logit`,
 * softplus and log-sigmoid, `log1mexp`, `logaddexp`, and the entropy terms `xlogy`, `xlog1py`, `entr`, `relEntr` and
 * `klDiv` that are defined as 0 where x is 0, and the Gaussian average of the logistic function (`logisticNormalMean`).
 */

import { OmaiError } from '../../base/index.ts'
import {
  abs,
  add,
  div,
  equal,
  exp,
  expm1,
  greater,
  greaterEqual,
  isnan,
  log,
  log1p,
  logicalAnd,
  logicalNot,
  matmul,
  maximum,
  mul,
  neg,
  primalOf,
  promoteFloat,
  reshape,
  sigmoid,
  softplus as softplusOp,
  sqrt,
  sub,
  type TensorLike,
  toFlat,
  type Value,
  where,
} from '../../tensor/index.ts'
import { gaussHermite } from '../quadrature/gauss.ts'

/**
 * The logistic sigmoid 1 / (1 + exp(-x)) (scipy `expit`).
 *
 * @param x - Input.
 * @returns expit(x), differentiable.
 * @example
 * ```ts
 * import { expit } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(expit(0)) // => 0.5
 * ```
 */
export function expit(x: TensorLike): Value {
  return sigmoid(x)
}

/**
 * The log-odds log(p / (1 - p)), the inverse of {@link expit}.
 *
 * @param p - Probability.
 * @returns logit(p), differentiable.
 * @example
 * ```ts
 * import { logit } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(logit(0.5)) // => 0
 * ```
 */
export function logit(p: TensorLike): Value {
  const [q] = promoteFloat(p) as [Value]
  return sub(log(q), log1p(neg(q)))
}

/**
 * softplus(x) = log(1 + exp(x)), without overflow.
 *
 * @param x - Input.
 * @returns softplus(x), differentiable.
 * @example
 * ```ts
 * import { softplus } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(softplus(0)) === Math.LN2 // => true
 * ```
 */
export function softplus(x: TensorLike): Value {
  return softplusOp(x)
}

/**
 * log(1 + exp(x)), the same function as {@link softplus} under its scipy-style name.
 *
 * @param x - Input.
 * @returns log1pexp(x), differentiable.
 * @example
 * ```ts
 * import { log1pexp } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(log1pexp(-1000)) // => 0
 * ```
 */
export function log1pexp(x: TensorLike): Value {
  return softplusOp(x)
}

/**
 * The log of the sigmoid, -softplus(-x), accurate for very negative x.
 *
 * @param x - Input.
 * @returns log(expit(x)), differentiable.
 * @example
 * ```ts
 * import { logSigmoid } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(logSigmoid(-1000)) // => -1000
 * ```
 */
export function logSigmoid(x: TensorLike): Value {
  return neg(softplusOp(neg(promoteFloat(x)[0] as Value)))
}

/**
 * log(1 - exp(x)) for x <= 0, choosing between `log(-expm1(x))` and `log1p(-exp(x))` for accuracy (Machler 2012).
 *
 * @param x - Input (non-positive).
 * @returns log1mexp(x), differentiable.
 * @example
 * ```ts
 * import { log1mexp } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(log1mexp(-Math.LN2)) === Math.log(0.5) // => true
 * ```
 */
export function log1mexp(x: TensorLike): Value {
  const [v] = promoteFloat(x) as [Value]
  const near = greater(v, -Math.LN2)
  // Each branch gets an argument where it is finite, so the unselected branch never contributes NaN gradients.
  const a = where(near, v, -1)
  const b = where(near, -1, v)
  return where(near, log(neg(expm1(a))), log1p(neg(exp(b))))
}

/**
 * log(exp(a) + exp(b)), without overflow.
 *
 * @param a - First input.
 * @param b - Second input.
 * @returns logaddexp(a, b), differentiable.
 * @example
 * ```ts
 * import { logaddexp } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(logaddexp(0, 0)) === Math.LN2 // => true
 * ```
 */
export function logaddexp(a: TensorLike, b: TensorLike): Value {
  const [x, y] = promoteFloat(a, b) as [Value, Value]
  // x - y is NaN for two equal infinities, whose log-sum is the infinity itself: the gap is 0 whenever x equals y.
  return add(maximum(x, y), log1p(exp(neg(abs(where(equal(x, y), 0, sub(x, y)))))))
}

/**
 * x log(y), defined as 0 when x = 0 (whatever y is, except NaN, which is kept).
 *
 * @param x - Multiplier.
 * @param y - Argument of the logarithm.
 * @returns xlogy(x, y), differentiable.
 * @example
 * ```ts
 * import { xlogy } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(xlogy(0, 0)) // => 0
 * item(xlogy(0, NaN)) // => NaN
 * ```
 */
export function xlogy(x: TensorLike, y: TensorLike): Value {
  const [a, b] = promoteFloat(x, y) as [Value, Value]
  // A NaN y is kept (scipy: xlogy(0, nan) is nan): the zero is only taken where y is a number.
  const zero = logicalAnd(equal(a, 0), logicalNot(isnan(b)))
  return where(zero, 0, mul(a, log(where(zero, 1, b))))
}

/**
 * x log(1 + y), defined as 0 when x = 0 (a NaN y is kept).
 *
 * @param x - Multiplier.
 * @param y - Argument.
 * @returns xlog1py(x, y), differentiable.
 * @example
 * ```ts
 * import { xlog1py } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(xlog1py(0, -1)) // => 0
 * ```
 */
export function xlog1py(x: TensorLike, y: TensorLike): Value {
  const [a, b] = promoteFloat(x, y) as [Value, Value]
  const zero = logicalAnd(equal(a, 0), logicalNot(isnan(b)))
  return where(zero, 0, mul(a, log1p(where(zero, 0, b))))
}

/**
 * Elementwise entropy -x log(x) (0 at 0, -inf for negative x).
 *
 * @param x - Input.
 * @returns entr(x), differentiable for x > 0.
 * @example
 * ```ts
 * import { entr } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(entr(1)) // => 0
 * ```
 */
export function entr(x: TensorLike): Value {
  const [v] = promoteFloat(x) as [Value]
  const pos = greater(v, 0)
  const safe = where(pos, v, 1)
  return where(pos, neg(mul(safe, log(safe))), where(equal(v, 0), 0, Number.NEGATIVE_INFINITY))
}

/**
 * Elementwise relative entropy x log(x / y) (0 when x = 0 and y >= 0, inf otherwise outside the domain).
 *
 * @param x - First input.
 * @param y - Second input.
 * @returns relEntr(x, y), differentiable on x, y > 0.
 * @example
 * ```ts
 * import { relEntr } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(relEntr(1, 1)) // => 0
 * ```
 */
export function relEntr(x: TensorLike, y: TensorLike): Value {
  const [a, b] = promoteFloat(x, y) as [Value, Value]
  const inside = logicalAnd(greater(a, 0), greater(b, 0))
  const sa = where(inside, a, 1)
  const sb = where(inside, b, 1)
  const edge = where(logicalAnd(equal(a, 0), greaterEqual(b, 0)), 0, Number.POSITIVE_INFINITY)
  return where(inside, mul(sa, log(div(sa, sb))), edge)
}

/**
 * The elementwise Kullback-Leibler term x log(x / y) - x + y (scipy `kl_div`), non-negative everywhere.
 *
 * @param x - First input.
 * @param y - Second input.
 * @returns klDiv(x, y), differentiable on x, y > 0.
 * @example
 * ```ts
 * import { klDiv } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(klDiv(2, 2)) // => 0
 * ```
 */
export function klDiv(x: TensorLike, y: TensorLike): Value {
  const [a, b] = promoteFloat(x, y) as [Value, Value]
  return add(sub(relEntr(a, b), a), b)
}

/** How {@link logisticNormalMean} evaluates the average: MacKay's probit approximation or Gauss-Hermite quadrature. */
export type LogisticNormalMethod = 'probit' | 'quadrature'

/**
 * The average of the logistic function over a Gaussian, E[sigmoid(a)] for a ~ N(mean, variance): what a classifier's
 * predictive probability is when its latent value is uncertain. `'probit'` is MacKay's approximation
 * sigmoid(mean / sqrt(1 + pi variance / 8)), within about 0.02 of the integral at any variance (0.002 at a variance of 9); `'quadrature'` is Gauss-Hermite
 * with 40 nodes, accurate to about 1e-5 up to a variance of 10 but not for a very wide Gaussian (a step function of the
 * latent value, where 40 nodes miss by 5e-3 at a variance of 100: use `'probit'` there).
 *
 * @param mean - The Gaussian mean.
 * @param variance - The Gaussian variance (not negative); broadcast with the mean.
 * @param method - `'probit'` (default) or `'quadrature'`.
 * @returns The expected probability, in (0, 1), of the broadcast shape.
 * @throws OmaiError with code `domain` for a negative variance.
 * @index function Mean of the logistic function under a Gaussian.
 * @example
 * ```ts
 * import { logisticNormalMean } from 'omai-engine/numerics/special'
 * import { toArray, toFlat } from 'omai-engine/tensor'
 * toArray(logisticNormalMean([0, 0], [0, 4], 'quadrature')) // => [0.5, 0.5]
 * Math.round((toFlat(logisticNormalMean([2], [0]))[0] as number) * 1e6) / 1e6 // => 0.880797
 * ```
 */
export function logisticNormalMean(
  mean: TensorLike,
  variance: TensorLike,
  method: LogisticNormalMethod = 'probit',
): Value {
  const [m, v] = promoteFloat(mean, variance) as [Value, Value]
  if (toFlat(primalOf(v)).some((x) => x < 0))
    throw new OmaiError('domain', 'logisticNormalMean: variance must not be negative')
  if (method === 'probit') return expit(div(m, sqrt(add(mul(v, Math.PI / 8), 1))))
  const rule = gaussHermite(40)
  const nodes = reshape(rule.nodes, [1, -1])
  const weights = reshape(mul(rule.weights, 1 / Math.sqrt(Math.PI)), [-1, 1])
  // Broadcast the two by adding zeros of the other's shape, then evaluate every (mean, variance) pair against the nodes.
  const meanFull = add(m, mul(v, 0))
  const varianceFull = add(v, mul(m, 0))
  const scale = reshape(sqrt(mul(varianceFull, 2)), [-1, 1])
  const values = matmul(expit(add(reshape(meanFull, [-1, 1]), mul(scale, nodes))), weights)
  return reshape(values, meanFull.shape)
}
