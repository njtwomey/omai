/**
 * Incomplete gamma and beta functions, the CDFs of the gamma and beta distributions: the regularised lower and upper
 * incomplete gamma functions with log forms that stay finite where they underflow, their inverses, and the regularised
 * incomplete beta function with its inverse.
 */

import {
  add,
  div,
  exp,
  log,
  log1p,
  type MaybeZero,
  mul,
  neg,
  sub,
  type TensorLike,
  type Value,
} from '../../tensor/index.ts'
import { special } from './_elementwise.ts'
import * as inc from './_incomplete.ts'
import { betaincDa, betaincDab, betaincDb, gammaincDa, logGammainccDa, logGammaincDa } from './_partials.ts'
import { lbeta, lgamma } from './gamma.ts'

// Densities written with operations, so their own derivatives are exact.
const gammaDensity = (a: Value, x: Value): Value => exp(sub(sub(mul(sub(a, 1), log(x)), x), lgamma(a)))
const logGammaDensity = (a: Value, x: Value): Value => sub(sub(mul(sub(a, 1), log(x)), x), lgamma(a))
const betaDensity = (a: Value, b: Value, x: Value): Value =>
  exp(sub(add(mul(sub(a, 1), log(x)), mul(sub(b, 1), log1p(neg(x)))), lbeta(a, b)))

const gammaincP = special('gammainc', inc.gammainc, [
  ([a, x]) => gammaincDa(a as Value, x as Value),
  ([a, x]) => gammaDensity(a as Value, x as Value),
])
const gammainccP = special('gammaincc', inc.gammaincc, [
  ([a, x]) => neg(gammaincDa(a as Value, x as Value)),
  ([a, x]) => neg(gammaDensity(a as Value, x as Value)),
])
const logGammaincP = special('logGammainc', inc.logGammainc, [
  ([a, x]) => logGammaincDa(a as Value, x as Value),
  ([a, x], out) => exp(sub(logGammaDensity(a as Value, x as Value), out)),
])
const logGammainccP = special('logGammaincc', inc.logGammaincc, [
  ([a, x]) => logGammainccDa(a as Value, x as Value),
  ([a, x], out) => neg(exp(sub(logGammaDensity(a as Value, x as Value), out))),
])
// Inverses by the implicit function theorem: with F(a, x) = p, dx/dp = 1 / F_x and dx/da = -F_a / F_x.
const gammaincinvP = special('gammaincinv', inc.gammaincinv, [
  ([a], x) => neg(div(gammaincDa(a as Value, x), gammaDensity(a as Value, x))),
  ([a], x) => div(1, gammaDensity(a as Value, x)),
])
const gammainccinvP = special('gammainccinv', inc.gammainccinv, [
  ([a], x) => neg(div(gammaincDa(a as Value, x), gammaDensity(a as Value, x))),
  ([a], x) => neg(div(1, gammaDensity(a as Value, x))),
])
// dI/da and dI/db, each only when asked, and both from one continued fraction when both are.
const betaincShape = (a: Value, b: Value, x: Value, needs: readonly boolean[]): readonly MaybeZero[] => {
  if (needs[0] === true && needs[1] === true) return betaincDab(a, b, x)
  return [needs[0] === true ? betaincDa(a, b, x) : null, needs[1] === true ? betaincDb(a, b, x) : null]
}
const betaincP = special('betainc', inc.betainc, ([a, b, x], _out, needs) => {
  const [da, db] = betaincShape(a as Value, b as Value, x as Value, needs)
  return [da ?? null, db ?? null, needs[2] === true ? betaDensity(a as Value, b as Value, x as Value) : null]
})
// The density is formed for each partial (as each partial's own expression), which keeps second derivatives unchanged.
const betaincinvP = special('betaincinv', inc.betaincinv, ([a, b], x, needs) => {
  const [da, db] = betaincShape(a as Value, b as Value, x, needs)
  const density = (): Value => betaDensity(a as Value, b as Value, x)
  return [
    da === null || da === undefined ? null : neg(div(da, density())),
    db === null || db === undefined ? null : neg(div(db, density())),
    needs[2] === true ? div(1, density()) : null,
  ]
})

/**
 * The regularised lower incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a), the CDF of a unit-scale gamma
 * distribution.
 *
 * Differentiable in both arguments; the derivative in the shape `a` is computed by differentiating the series and
 * continued fraction term by term, so it stays accurate in both tails (it drives implicit reparameterisation of gamma
 * samples).
 *
 * @param a - Shape (positive; at a = 0 the value is 1 for x > 0, as scipy).
 * @param x - Argument (non-negative).
 * @returns P(a, x).
 * @concept special-functions
 * @index function Regularised lower incomplete gamma function.
 * @example
 * ```ts
 * import { gammainc } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(gammainc(1, 2)) - (1 - Math.exp(-2))) < 1e-15 // => true
 * ```
 */
export function gammainc(a: TensorLike, x: TensorLike): Value {
  return gammaincP(a, x)
}

/**
 * The regularised upper incomplete gamma function Q(a, x) = 1 - P(a, x), accurate where it is tiny.
 *
 * @param a - Shape (positive).
 * @param x - Argument (non-negative).
 * @returns Q(a, x), differentiable in both arguments.
 * @example
 * ```ts
 * import { gammaincc } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(gammaincc(1, 2)) - Math.exp(-2)) < 1e-15 // => true
 * // A small shape keeps its digits (mpmath: 2.9356390501013525e-9).
 * Math.abs(item(gammaincc(1e-10, 1e-13)) / 2.9356390501013525e-9 - 1) < 1e-12 // => true
 * ```
 */
export function gammaincc(a: TensorLike, x: TensorLike): Value {
  return gammainccP(a, x)
}

/**
 * log P(a, x), finite where P underflows.
 *
 * @param a - Shape.
 * @param x - Argument.
 * @returns log P(a, x), differentiable.
 * @example
 * ```ts
 * import { logGammainc } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(logGammainc(500, 1)) < -2000 // => true
 * ```
 */
export function logGammainc(a: TensorLike, x: TensorLike): Value {
  return logGammaincP(a, x)
}

/**
 * log Q(a, x), finite where Q underflows.
 *
 * @param a - Shape.
 * @param x - Argument.
 * @returns log Q(a, x), differentiable.
 * @example
 * ```ts
 * import { logGammaincc } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(logGammaincc(1, 1000)) // => -1000
 * ```
 */
export function logGammaincc(a: TensorLike, x: TensorLike): Value {
  return logGammainccP(a, x)
}

/**
 * The inverse of P in its second argument: the x with P(a, x) = p.
 *
 * @param a - Shape.
 * @param p - Probability.
 * @returns x, differentiable in a and p (implicit function theorem).
 * @example
 * ```ts
 * import { gammaincinv } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(gammaincinv(1, 0.5)) - Math.LN2) < 1e-15 // => true
 * // Deep in the lower tail P(2, x) = x^2 / 2, so the root is sqrt(2 p).
 * Math.abs(item(gammaincinv(2, 1e-300)) / Math.sqrt(2e-300) - 1) < 1e-12 // => true
 * ```
 */
export function gammaincinv(a: TensorLike, p: TensorLike): Value {
  return gammaincinvP(a, p)
}

/**
 * The inverse of Q in its second argument: the x with Q(a, x) = q, accurate for tiny q.
 *
 * @param a - Shape.
 * @param q - Upper-tail probability.
 * @returns x, differentiable in a and q.
 * @example
 * ```ts
 * import { gammainccinv } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(gammainccinv(1, 1e-100)) - 100 * Math.LN10) < 1e-12 // => true
 * ```
 */
export function gammainccinv(a: TensorLike, q: TensorLike): Value {
  return gammainccinvP(a, q)
}

/**
 * The regularised incomplete beta function I_x(a, b), the CDF of a beta distribution. Differentiable in all three
 * arguments, with shape derivatives carried through the continued fraction.
 *
 * @param a - First shape (positive).
 * @param b - Second shape (positive).
 * @param x - Argument in [0, 1].
 * @returns I_x(a, b).
 * @index function Regularised incomplete beta function, the CDF of a beta distribution.
 * @example
 * ```ts
 * import { betainc } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(betainc(2, 2, 0.5)) - 0.5) < 1e-15 // => true
 * ```
 */
export function betainc(a: TensorLike, b: TensorLike, x: TensorLike): Value {
  return betaincP(a, b, x)
}

/**
 * The inverse of I in its last argument: the x with I_x(a, b) = p.
 *
 * @param a - First shape.
 * @param b - Second shape.
 * @param p - Probability.
 * @returns x, differentiable in a, b and p.
 * @example
 * ```ts
 * import { betaincinv } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(betaincinv(2, 2, 0.5)) - 0.5) < 1e-15 // => true
 * // Next to p = 1 the root is still accurate (mpmath: 0.031710390280707546).
 * Math.abs(item(betaincinv(0.5, 1000, 0.999999999999999)) / 0.031710390280707546 - 1) < 1e-12 // => true
 * ```
 */
export function betaincinv(a: TensorLike, b: TensorLike, p: TensorLike): Value {
  return betaincinvP(a, b, p)
}
