/**
 * Partial and limited expectations of a distribution: E[X 1(X <= b)] (the mean below a cap) and E[min(X, b)] (the mean
 * of a value cut off at b, as in the mean thinking tokens under a token budget or the expected payout of a capped
 * claim). Closed forms for the normal, log-normal, gamma, exponential and Weibull families; for any other
 * distribution whose support has a finite lower end, the integral of the survival function by Gauss-Legendre
 * quadrature.
 */
import { OmaiError } from '../base/index.ts'
import { gaussLegendre } from '../numerics/quadrature/index.ts'
import { gamma as gammaFn, gammainc, ndtr, normalPdf } from '../numerics/special/index.ts'
import {
  add,
  asTensor,
  div,
  expandDims,
  greater,
  isfinite,
  less,
  log,
  maximum,
  minimum,
  mul,
  pow,
  reshape,
  sub,
  sum,
  type TensorLike,
  type Value,
  where,
} from '../tensor/index.ts'
import type { Distribution } from './distribution.ts'

/** The parameter `name` of `dist`. */
const param = (dist: Distribution, name: string): Value => dist.params[name] as Value

/** Quadrature nodes of the fallback. */
const NODES = 64

/**
 * The lower end of the support when it is finite, and the upper end (infinite when the support is unbounded).
 */
function bounds(dist: Distribution): { low: Value; high: Value } | undefined {
  const s = dist.support
  switch (s.kind) {
    case 'positive':
    case 'nonNegative':
      return { low: asTensor(0), high: asTensor(Number.POSITIVE_INFINITY) }
    case 'unitInterval':
      return { low: asTensor(0), high: asTensor(1) }
    case 'greaterThan':
      return { low: s.low, high: asTensor(Number.POSITIVE_INFINITY) }
    case 'interval':
      return { low: s.low, high: s.high }
    default:
      return undefined
  }
}

/** E[min(X, b)] for a distribution whose support starts at a finite point: low + the integral of the survival function from low to b. */
function limitedByQuadrature(dist: Distribution, b: Value): Value {
  const range = bounds(dist)
  if (range === undefined)
    throw new OmaiError(
      'not-implemented',
      `partialMean: ${dist.name} has no closed form and its support has no finite lower end`,
    )
  const { low, high } = range
  const end = minimum(maximum(b, low), high)
  const rule = gaussLegendre(NODES)
  // Nodes along a new leading axis, ones for every axis of the cap.
  const ones = end.shape.map(() => 1)
  const t = reshape(mul(add(rule.nodes, 1), 0.5), [NODES, ...ones])
  const w = reshape(mul(rule.weights, 0.5), [NODES, ...ones])
  const width = sub(end, low)
  const points = add(low, mul(expandDims(width, 0), t))
  const integral = mul(width, sum(mul(w, dist.sf(points)), 0))
  return where(less(b, low), b, add(low, integral))
}

/** E[X 1(X <= b)] in closed form, or undefined for a family without one. */
function partialClosedForm(dist: Distribution, b: Value): Value | undefined {
  switch (dist.name) {
    case 'normal': {
      const mu = param(dist, 'loc')
      const sigma = param(dist, 'scale')
      const z = div(sub(b, mu), sigma)
      return sub(mul(mu, ndtr(z)), mul(sigma, normalPdf(z)))
    }
    case 'logNormal': {
      const mu = param(dist, 'mu')
      const sigma = param(dist, 'sigma')
      const positive = greater(b, 0)
      const z = div(sub(sub(log(where(positive, b, 1)), mu), mul(sigma, sigma)), sigma)
      return where(positive, mul(dist.mean(), ndtr(where(isfinite(b), z, b))), 0)
    }
    case 'gamma': {
      const alpha = param(dist, 'concentration')
      const beta = param(dist, 'rate')
      return mul(div(alpha, beta), gammainc(add(alpha, 1), mul(beta, maximum(b, 0))))
    }
    case 'exponential': {
      const rate = param(dist, 'rate')
      return mul(div(1, rate), gammainc(2, mul(rate, maximum(b, 0))))
    }
    case 'weibull': {
      const k = param(dist, 'concentration')
      const lambda = param(dist, 'scale')
      const a = add(div(1, k), 1)
      return mul(mul(lambda, gammaFn(a)), gammainc(a, pow(div(maximum(b, 0), lambda), k)))
    }
    default:
      return undefined
  }
}

/**
 * The partial expectation E[X 1(X <= b)]: the part of the mean that comes from values at or below `b`. Closed forms
 * for the normal (mu Phi(z) - sigma phi(z)), log-normal (E[X] Phi((ln b - mu - sigma^2) / sigma)), gamma (E[X] times the
 * regularised incomplete gamma P(alpha + 1, beta b)), exponential and Weibull; for any other distribution whose support
 * has a finite lower end, via the integral of the survival function ({@link limitedMean}) minus `b` times it.
 *
 * @param dist - The distribution (batched parameters broadcast against `b`).
 * @param b - The cap (a number or tensor; at most infinite for the closed forms).
 * @returns E[X 1(X <= b)], one value per element of `b`.
 * @throws OmaiError with code `not-implemented` for a distribution with neither a closed form nor a finite lower end of its support.
 * @concept distributions
 * @index function Partial expectation E[X 1(X <= b)] of a distribution, closed form where the family has one.
 * @example
 * ```ts
 * import { partialMean, uniform } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * // Uniform(0, 1): the part of the mean below one half is the integral of x up to 1/2.
 * item(partialMean(uniform(0, 1), 0.5)) // => 0.125
 * ```
 */
export function partialMean(dist: Distribution, b: TensorLike): Value {
  const cap = asTensor(b)
  return partialClosedForm(dist, cap) ?? sub(limitedByQuadrature(dist, cap), limitedTail(dist, cap))
}

/** b * P(X > b), zero where b is infinite. */
function limitedTail(dist: Distribution, b: Value): Value {
  return where(isfinite(b), mul(b, dist.sf(b)), 0)
}

/**
 * The limited expectation E[min(X, b)]: the mean of the value cut off at `b`, which is the partial expectation plus
 * `b` times the chance of exceeding it, and the integral of the survival function up to `b` for a non-negative
 * value. As `b` grows it tends to the mean.
 *
 * @param dist - The distribution (batched parameters broadcast against `b`).
 * @param b - The cap (a number or tensor).
 * @returns E[min(X, b)], one value per element of `b`.
 * @throws OmaiError with code `not-implemented` for a distribution with neither a closed form nor a finite lower end of its support.
 * @concept distributions
 * @index function Limited expectation E[min(X, b)] of a distribution: the mean under a cap.
 * @example
 * ```ts
 * import { exponential, limitedMean } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * // Unit exponential capped at 1: the integral of exp(-x) from 0 to 1.
 * item(limitedMean(exponential(1), 1)) // => 0.6321205588285577
 * ```
 */
export function limitedMean(dist: Distribution, b: TensorLike): Value {
  const cap = asTensor(b)
  const closed = partialClosedForm(dist, cap)
  if (closed !== undefined) return add(closed, limitedTail(dist, cap))
  return limitedByQuadrature(dist, cap)
}
