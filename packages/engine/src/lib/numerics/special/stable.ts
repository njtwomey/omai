/**
 * The density and distribution function of the standard stable laws, the limits of sums of heavy-tailed terms (Lévy and
 * Gnedenko): tail index `alpha`, skew `beta`, scipy.stats.levy_stable's S1 parameterisation at scale one.
 */

import type { TensorLike, Value } from '../../tensor/index.ts'
import { special } from './_elementwise.ts'
import { stableCdfKernel, stablePdfKernel } from './_stable.ts'

const density = special('stablePdf', stablePdfKernel, [null, null, null])
const distribution = special('stableCdf', stableCdfKernel, [
  (xs) => density(...(xs as [Value, Value, Value])),
  null,
  null,
])

/**
 * The density of the standard stable law, by Nolan's integrals; broadcasts, and differentiates by central differences.
 *
 * @param x - Where.
 * @param alpha - Tail index in (0, 2]; 2 is a normal with variance 2, 1 with no skew a Cauchy.
 * @param beta - Skew in [-1, 1].
 * @returns The density (NaN for parameters outside their ranges).
 * @example
 * ```ts
 * import { stablePdf } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(stablePdf(0, 1, 0)) // => 0.3183098861837907
 * ```
 */
export function stablePdf(x: TensorLike, alpha: TensorLike, beta: TensorLike): Value {
  return density(x, alpha, beta)
}

/**
 * The distribution function of the standard stable law, by Nolan's integrals; its derivative in x is
 * {@link stablePdf}.
 *
 * @param x - Where.
 * @param alpha - Tail index in (0, 2].
 * @param beta - Skew in [-1, 1].
 * @returns P(X <= x).
 * @example
 * ```ts
 * import { stableCdf } from 'omai-engine/numerics/special'
 * import { item } from 'omai-engine/tensor'
 * item(stableCdf(0, 1.5, 0)) // => 0.5
 * ```
 */
export function stableCdf(x: TensorLike, alpha: TensorLike, beta: TensorLike): Value {
  return distribution(x, alpha, beta)
}
