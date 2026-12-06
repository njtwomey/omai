/**
 * The Box-Cox Cole-Green distribution BCCG(mu, sigma, nu) of gamlss.dist, the LMS method of growth charts (Cole and
 * Green 1992): the response y is positive and `z = ((y / mu)^nu - 1) / (nu sigma)` (`log(y / mu) / sigma` at `nu = 0`)
 * is a standard normal truncated to the values that `y > 0` allows. Densities, the CDF and the quantile function are in
 * closed form, with the normal truncation kept exact in the tails; moments and entropy come from quadrature.
 */

import { LOG_SQRT_2PI } from '../../base/index.ts'
import { logNdtr, ndtr, ndtri } from '../../numerics/special/index.ts'
import type { Key } from '../../random/index.ts'
import {
  abs,
  add,
  clip,
  div,
  exp,
  expm1,
  greater,
  greaterEqual,
  less,
  log,
  logicalAnd,
  maximum,
  mul,
  neg,
  promoteFloat,
  sqrt,
  square,
  sub,
  type TensorLike,
  type Value,
  where,
} from '../../tensor/index.ts'
import { expectation, numericEntropy } from '../_numeric.ts'
import { uniformOpen } from '../_sampling.ts'
import { batchShapeOf, broadcastBatch, type Distribution, defineDistribution, validateParams } from '../distribution.ts'

/** A power `nu` this close to zero is the logarithmic limit `nu = 0`. */
const NU_ZERO = 1e-7

/** Below this `|nu log(y / mu)|`, `expm1(nu r) / nu` is its series in `nu`, which is exact to rounding and keeps every derivative in `nu`. */
const SERIES = 0.02

/** Beyond this truncation point `1 / (sigma |nu|)` the normal keeps all its mass, to the last bit. */
const EDGE_ALL = 40

/**
 * The Box-Cox Cole-Green distribution BCCG(mu, sigma, nu) in gamlss.dist's parameterisation: `mu` is close to the
 * median, `sigma` to the coefficient of variation and `nu` is the Box-Cox power, so `y = mu (1 + nu sigma z)^(1/nu)`
 * for a standard normal `z` truncated to `1 + nu sigma z > 0`. The density is
 * `y^(nu - 1) / (mu^nu sigma sqrt(2 pi)) exp(-z^2 / 2) / Phi(1 / (sigma |nu|))`. `nu = 0` is the log-normal
 * `LN(log mu, sigma)`, and `nu = 1` the normal `N(mu, (mu sigma)^2)` truncated to positive values.
 *
 * The mean exists for `nu >= 0`, or `nu < -1` (a negative `nu` makes a Pareto tail of index `|nu|`), and the
 * variance for `nu >= 0` or `nu < -2`; elsewhere the mean is NaN and the variance infinite for `-1 > nu >= -2`,
 * NaN for `-1 <= nu < 0`, as for the Student-t. Moments and entropy are found by quadrature.
 *
 * @param mu - The median-like location (positive).
 * @param sigma - The scale, near the coefficient of variation (positive).
 * @param nu - The Box-Cox power (any real).
 * @returns The distribution; `rsample` is the quantile function at uniform noise.
 * @throws OmaiError with code `value` for a non-positive `mu` or `sigma`.
 * @concept distributional-regression
 * @index distribution Box-Cox Cole-Green (LMS) distribution of gamlss.dist.
 * @example
 * ```ts
 * import { boxCoxColeGreen } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * item(boxCoxColeGreen(10, 0.1, 0).ppf(0.5)) // => 10
 * ```
 */
export function boxCoxColeGreen(mu: TensorLike, sigma: TensorLike, nu: TensorLike): Distribution {
  const [m, s, v] = promoteFloat(mu, sigma, nu) as [Value, Value, Value]
  validateParams('boxCoxColeGreen', { mu: [m, 'positive'], sigma: [s, 'positive'], nu: [v, 'real'] })
  const batchShape = batchShapeOf(m, s, v)
  const b = (x: Value): Value => broadcastBatch(x, batchShape)
  // nu below NU_ZERO takes the log-normal limit; the other branch then sees nu = 1, so nothing divides by zero.
  const flat = less(abs(v), NU_ZERO)
  const power = where(flat, 0, v)
  const safe = where(flat, 1, v)
  const logMu = log(m)
  // The truncation point 1 / (sigma |nu|) of z, the log of the mass the normal keeps and the mass cut off below it.
  const edge = where(flat, 0, div(1, mul(s, abs(safe))))
  const logKept = where(flat, 0, logNdtr(edge))
  const kept = exp(logKept)
  const cutBelow = where(logicalAnd(greater(v, 0), less(NU_ZERO, v)), ndtr(neg(edge)), 0)
  const cutAbove = where(less(v, -NU_ZERO), ndtr(neg(edge)), 0)
  const positive = (y: Value): Value => greater(y, 0)
  const logRatio = (y: Value): Value => sub(log(where(positive(y), y, 1)), logMu)
  const zOf = (y: Value): Value => {
    const r = logRatio(y)
    return where(flat, div(r, s), div(expm1(mul(safe, r)), mul(safe, s)))
  }
  // The response at a value z of the truncated normal.
  const response = (z: Value): Value => {
    const w = maximum(add(1, mul(mul(safe, s), z)), Number.MIN_VALUE)
    return mul(m, where(flat, exp(mul(s, z)), exp(div(log(w), safe))))
  }
  const fromLower = (q: Value): Value => response(ndtri(add(cutBelow, mul(q, kept))))
  const fromUpper = (q: Value): Value => response(neg(ndtri(add(mul(q, kept), cutAbove))))
  const self: Distribution = defineDistribution({
    name: 'boxCoxColeGreen',
    params: { mu: m, sigma: s, nu: v },
    support: { kind: 'positive' },
    batchShape,
    // The density is smooth in nu through nu = 0: z is `expm1(nu r) / (nu s)` written as the series `r (1 + u / 2 + u^2 / 6 + ...) / s`
    // (u = nu r) where u is small, and the truncation term is zero where the truncation point is far out, so the derivatives
    // in nu are the true ones at nu = 0 (the score is r - r^3 / (2 sigma^2)) and no cancellation spoils the second one near it.
    logProb: (y) => {
      const r = logRatio(y)
      const u = mul(v, r)
      const uc = clip(u, -SERIES, SERIES)
      const poly = add(
        1,
        mul(uc, add(0.5, mul(uc, add(1 / 6, mul(uc, add(1 / 24, mul(uc, add(1 / 120, mul(uc, 1 / 720))))))))),
      )
      const near = less(abs(u), SERIES)
      const z = div(where(near, mul(r, poly), div(expm1(u), where(less(abs(v), 1e-200), 1, v))), s)
      const reach = div(1, mul(s, abs(where(less(abs(v), 1e-200), 1e-200, v))))
      const far = greater(reach, EDGE_ALL)
      const logKeptSmooth = where(far, 0, logNdtr(where(far, 0, reach)))
      const out = sub(
        sub(sub(sub(mul(v, r), log(where(positive(y), y, 1))), log(s)), add(mul(square(z), 0.5), LOG_SQRT_2PI)),
        logKeptSmooth,
      )
      return where(positive(y), out, Number.NEGATIVE_INFINITY)
    },
    cdf: (y) => where(positive(y), clip(div(sub(ndtr(zOf(y)), cutBelow), kept), 0, 1), 0),
    sf: (y) => where(positive(y), clip(div(sub(ndtr(neg(zOf(y))), cutAbove), kept), 0, 1), 1),
    ppf: fromLower,
    isf: fromUpper,
    rsample: (key: Key, shape: readonly number[]) => fromLower(uniformOpen(key, [...shape, ...batchShape])),
    mean: () => {
      const bulk = { kind: 'halfLine', low: 0, scale: b(m) } as const
      const finite = expectation(self, (y) => y, bulk)
      return where(logicalAnd(less(v, 0), greaterEqual(v, -1)), Number.NaN, b(finite))
    },
    variance: () => {
      const bulk = { kind: 'halfLine', low: 0, scale: b(m) } as const
      const first = expectation(self, (y) => y, bulk)
      const second = expectation(self, (y) => square(sub(y, first)), bulk)
      const noMean = logicalAnd(less(v, 0), greaterEqual(v, -1))
      const noVariance = logicalAnd(less(v, 0), greaterEqual(v, -2))
      return b(where(noMean, Number.NaN, where(noVariance, Number.POSITIVE_INFINITY, second)))
    },
    // The score is zero where w = (y / mu)^nu solves w^2 - w - nu (nu - 1) sigma^2 = 0; with no root the density only falls.
    mode: () => {
      const discriminant = add(1, mul(mul(mul(power, sub(power, 1)), square(s)), 4))
      const w = mul(add(1, sqrt(maximum(discriminant, 0))), 0.5)
      const interior = mul(m, where(flat, exp(neg(square(s))), exp(div(log(w), safe))))
      return b(where(less(discriminant, 0), 0, interior))
    },
    entropy: () => numericEntropy(self, { kind: 'halfLine', low: 0, scale: b(m) }),
  })
  return self
}
