/**
 * The derivatives of the Student-t log-likelihood in its three predictors, written out: the location `mu` on the
 * identity link, `sigma` and the degrees of freedom `nu` on the log link. With `z = (y - mu) / sigma` the density is
 * `lgamma((nu + 1) / 2) - lgamma(nu / 2) - log(nu pi) / 2 - log sigma - (nu + 1) / 2 log(1 + z^2 / nu)`; the derivatives in
 * `nu` need the digamma and trigamma functions, taken once over the whole vector of `nu`. Tested against the tensor
 * route (automatic differentiation of the density), which takes several times as long.
 */

import { digamma, lgamma, trigamma } from '../../numerics/special/index.ts'
import { fromStorage, toFlat, type Value } from '../../tensor/index.ts'
import { type ExtendedDerivatives, type ExtendedFamily, hessIndex } from './extended.ts'

const LOG_PI = Math.log(Math.PI)

/**
 * The derivatives of `studentT` in `(mu, log sigma, log nu)` as an extended family's `derivatives`.
 *
 * @returns The function; a response that is not finite gives a log-likelihood of minus infinity.
 */
export function studentTDerivatives(): ExtendedFamily['derivatives'] {
  return (y, weights, eta): ExtendedDerivatives => {
    const n = y.length
    const K = 3
    const grad = Array.from({ length: K }, () => new Float64Array(n))
    const hess = Array.from({ length: (K * (K + 1)) / 2 }, () => new Float64Array(n))
    const empty = (): ExtendedDerivatives => ({ logLik: Number.NEGATIVE_INFINITY, grad, hess })
    const e0 = eta[0] as Float64Array
    const e1 = eta[1] as Float64Array
    const e2 = eta[2] as Float64Array
    const nuVector = Float64Array.from(e2, (v) => Math.exp(v))
    const half = fromStorage(
      Float64Array.from(nuVector, (v) => v / 2),
      [n],
      'float64',
    ) as Value
    const upper = fromStorage(
      Float64Array.from(nuVector, (v) => (v + 1) / 2),
      [n],
      'float64',
    ) as Value
    const lgUpper = toFlat(lgamma(upper))
    const lgHalf = toFlat(lgamma(half))
    const dgUpper = toFlat(digamma(upper))
    const dgHalf = toFlat(digamma(half))
    const tgUpper = toFlat(trigamma(upper))
    const tgHalf = toFlat(trigamma(half))
    let logLik = 0
    for (let i = 0; i < n; i++) {
      const w = weights[i] as number
      const mu = e0[i] as number
      const s = Math.exp(e1[i] as number)
      const nu = nuVector[i] as number
      const z = ((y[i] as number) - mu) / s
      if (!(Number.isFinite(z) && Number.isFinite(nu) && s > 0)) return empty()
      const z2 = z * z
      const d = nu + z2
      logLik +=
        w *
        ((lgUpper[i] as number) -
          (lgHalf[i] as number) -
          0.5 * (Math.log(nu) + LOG_PI) -
          Math.log(s) -
          ((nu + 1) / 2) * Math.log1p(z2 / nu))
      // In (mu, sigma, nu) on their natural scales.
      const lm = ((nu + 1) * z) / (s * d)
      const lmm = (-(nu + 1) * (nu - z2)) / (d * d * s * s)
      const ls = -1 / s + ((nu + 1) * z2) / (s * d)
      const lss = 1 / (s * s) - ((nu + 1) * z2) / (d * s * s) - (2 * (nu + 1) * nu * z2) / (s * s * d * d)
      const lms = -((nu + 1) * z) / (s * s * d) - ((nu + 1) * z * (nu - z2)) / (s * s * d * d)
      const ln =
        0.5 * ((dgUpper[i] as number) - (dgHalf[i] as number)) -
        1 / (2 * nu) -
        0.5 * Math.log1p(z2 / nu) +
        ((nu + 1) * z2) / (2 * nu * d)
      const mNu = ((z2 / 2) * (-nu * nu - 2 * nu - z2)) / (nu * nu * d * d)
      const lnn = 0.25 * ((tgUpper[i] as number) - (tgHalf[i] as number)) + 1 / (2 * nu * nu) + z2 / (2 * nu * d) + mNu
      const lmn = (z * (z2 - 1)) / (s * d * d)
      const lsn = (z2 * (z2 - 1)) / (s * d * d)
      // The links: identity for mu, log for sigma and nu.
      ;(grad[0] as Float64Array)[i] = w * lm
      ;(grad[1] as Float64Array)[i] = w * ls * s
      ;(grad[2] as Float64Array)[i] = w * ln * nu
      ;(hess[hessIndex(0, 0, K)] as Float64Array)[i] = w * lmm
      ;(hess[hessIndex(0, 1, K)] as Float64Array)[i] = w * lms * s
      ;(hess[hessIndex(0, 2, K)] as Float64Array)[i] = w * lmn * nu
      ;(hess[hessIndex(1, 1, K)] as Float64Array)[i] = w * (lss * s * s + ls * s)
      ;(hess[hessIndex(1, 2, K)] as Float64Array)[i] = w * lsn * s * nu
      ;(hess[hessIndex(2, 2, K)] as Float64Array)[i] = w * (lnn * nu * nu + ln * nu)
    }
    return Number.isFinite(logLik) ? { logLik, grad, hess } : empty()
  }
}
