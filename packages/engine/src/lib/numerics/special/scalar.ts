/**
 * Scalar forms of the special functions, for code that works one number at a time (message-passing rules, quadrature
 * nodes, reference implementations): the same kernels the elementwise operations of this folder run, with no tensor
 * around them and no derivative rule. Each name ends in `Of`, as `logSumExpOf` of `base` does, to keep them apart from
 * the differentiable operations of the same function.
 */
import { digamma, erf, lgamma, logNdtr, ndtr, trigamma } from './_kernels.ts'

/**
 * The log of the absolute value of the gamma function of one number.
 *
 * @param x - The argument.
 * @returns ln |Gamma(x)|; Infinity at the poles 0, -1, -2, ...
 * @example
 * ```ts
 * import { lgammaOf } from 'omai-engine/numerics/special'
 * lgammaOf(5) // => 3.1780538303479458
 * ```
 */
export function lgammaOf(x: number): number {
  return lgamma(x)
}

/**
 * The digamma function (the derivative of ln Gamma) of one number.
 *
 * @param x - The argument.
 * @returns psi(x).
 * @example
 * ```ts
 * import { digammaOf } from 'omai-engine/numerics/special'
 * digammaOf(1) // => -0.5772156649015329
 * ```
 */
export function digammaOf(x: number): number {
  return digamma(x)
}

/**
 * The trigamma function (the derivative of digamma) of one number.
 *
 * @param x - The argument.
 * @returns psi'(x).
 * @example
 * ```ts
 * import { trigammaOf } from 'omai-engine/numerics/special'
 * Math.abs(trigammaOf(1) - Math.PI ** 2 / 6) < 1e-15 // => true
 * ```
 */
export function trigammaOf(x: number): number {
  return trigamma(x)
}

/**
 * The error function of one number.
 *
 * @param x - The argument.
 * @returns erf(x).
 * @example
 * ```ts
 * import { erfOf } from 'omai-engine/numerics/special'
 * erfOf(0) // => 0
 * ```
 */
export function erfOf(x: number): number {
  return erf(x)
}

/**
 * The standard normal distribution function of one number, accurate in the lower tail.
 *
 * @param x - The argument.
 * @returns P(Z <= x) for Z ~ N(0, 1).
 * @example
 * ```ts
 * import { ndtrOf } from 'omai-engine/numerics/special'
 * ndtrOf(0) // => 0.5
 * ```
 */
export function ndtrOf(x: number): number {
  return ndtr(x)
}

/**
 * The log of the standard normal distribution function of one number, accurate far into the lower tail.
 *
 * @param x - The argument.
 * @returns ln P(Z <= x).
 * @example
 * ```ts
 * import { logNdtrOf } from 'omai-engine/numerics/special'
 * logNdtrOf(0) // => -0.6931471805599453
 * ```
 */
export function logNdtrOf(x: number): number {
  return logNdtr(x)
}
