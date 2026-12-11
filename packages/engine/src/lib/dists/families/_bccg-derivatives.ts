/**
 * The derivatives of the Box-Cox Cole-Green log-likelihood in its three predictors, written out. The family is
 * `l = nu r - log y - log sigma - z^2 / 2 - log sqrt(2 pi) - log Phi(1 / (sigma |nu|))` with `r = log(y / mu)` and
 * `z = expm1(nu r) / (nu sigma)`; the derivatives of `z` in `nu` go through `g(u) = expm1(u) / u` (`u = nu r`) and its
 * first two derivatives, by their series where `u` is small, so they are exact through `nu = 0`. A GAMLSS fit asks for
 * them a few hundred times on every observation, where the same numbers by automatic differentiation of the density took
 * four passes over some eighty tensor operations each (the two routes are tested against each other).
 */

import { LOG_SQRT_2PI } from '../../base/index.ts'
import { logNdtr } from '../../numerics/special/index.ts'
import { fromStorage, toFlat, type Value } from '../../tensor/index.ts'
import { type ExtendedDerivatives, type ExtendedFamily, hessIndex } from './extended.ts'

/** Beyond this `1 / (sigma |nu|)` the normal keeps all its mass to the last bit, and the truncation term is zero. */
const EDGE_ALL = 40

/** The coefficients 1 / (k + 1)! of the series of g(u) = expm1(u) / u. */
const INVERSE_FACTORIAL: readonly number[] = (() => {
  const out: number[] = []
  let f = 1
  for (let k = 0; k <= 24; k++) {
    f *= k + 1
    out.push(1 / f)
  }
  return out
})()

/** `g(u) = expm1(u) / u` and its first two derivatives, by series for `|u| < 1` and in closed form beyond. */
function expm1Ratio(u: number): [number, number, number] {
  if (Math.abs(u) < 1) {
    let g = 0
    let g1 = 0
    let g2 = 0
    for (let k = INVERSE_FACTORIAL.length - 1; k >= 0; k--) {
      const c = INVERSE_FACTORIAL[k] as number
      g = g * u + c
      if (k >= 1) g1 = g1 * u + k * c
      if (k >= 2) g2 = g2 * u + k * (k - 1) * c
    }
    return [g, g1, g2]
  }
  const e = Math.exp(u)
  return [Math.expm1(u) / u, (e * (u - 1) + 1) / (u * u), (e * (u * u - 2 * u + 2) - 2) / (u * u * u)]
}

/**
 * The derivatives of `bccg` in `(mu, log sigma, nu)` (or `(log mu, log sigma, nu)` with `logMu`) as an extended
 * family's `derivatives`.
 *
 * @param logMu - Whether the location is on the log link.
 * @returns The function; a non-positive response or location gives a log-likelihood of minus infinity.
 */
export function bccgDerivatives(logMu: boolean): ExtendedFamily['derivatives'] {
  return (y, weights, eta): ExtendedDerivatives => {
    const n = y.length
    const K = 3
    const grad = Array.from({ length: K }, () => new Float64Array(n))
    const hess = Array.from({ length: (K * (K + 1)) / 2 }, () => new Float64Array(n))
    const empty = (): ExtendedDerivatives => ({ logLik: Number.NEGATIVE_INFINITY, grad, hess })
    const e0 = eta[0] as Float64Array
    const e1 = eta[1] as Float64Array
    const e2 = eta[2] as Float64Array
    // The truncation point of each observation, and the log of the mass the normal keeps there (one pass over a tensor).
    const edge = new Float64Array(n)
    const far = new Uint8Array(n)
    for (let i = 0; i < n; i++) {
      const h = 1 / (Math.exp(e1[i] as number) * Math.abs(e2[i] as number))
      far[i] = h > EDGE_ALL || !Number.isFinite(h) ? 1 : 0
      edge[i] = far[i] === 1 ? 0 : h
    }
    const kept = toFlat(logNdtr(fromStorage(edge, [n], 'float64') as Value))
    let logLik = 0
    for (let i = 0; i < n; i++) {
      const yi = y[i] as number
      const w = weights[i] as number
      const mu = logMu ? Math.exp(e0[i] as number) : (e0[i] as number)
      const s = Math.exp(e1[i] as number)
      const nu = e2[i] as number
      if (!(yi > 0 && mu > 0 && Number.isFinite(mu) && Number.isFinite(s) && s > 0)) return empty()
      const r = Math.log(yi) - (logMu ? (e0[i] as number) : Math.log(mu))
      const u = nu * r
      const eu = Math.exp(u)
      const [g, g1, g2] = expm1Ratio(u)
      const z = (r * g) / s
      // z and its derivatives in r, nu and sigma.
      const zr = eu / s
      const zrr = (nu * eu) / s
      const zn = (r * r * g1) / s
      const znn = (r * r * r * g2) / s
      const zrn = (r * eu) / s
      const zs = -z / s
      const zss = (2 * z) / (s * s)
      const zsn = -zn / s
      const zsr = -zr / s
      // The truncation term T = log Phi(h), h = 1 / (sigma |nu|).
      let Ts = 0
      let Tss = 0
      let Tn = 0
      let Tnn = 0
      let Tsn = 0
      let T = 0
      if (far[i] === 0) {
        const h = edge[i] as number
        T = kept[i] as number
        const lambda = Math.exp(-0.5 * h * h - LOG_SQRT_2PI - T)
        const Thh = -lambda * (h + lambda)
        const hs = -h / s
        const hss = (2 * h) / (s * s)
        const hn = -h / nu
        const hnn = (2 * h) / (nu * nu)
        const hsn = h / (s * nu)
        Ts = lambda * hs
        Tss = Thh * hs * hs + lambda * hss
        Tn = lambda * hn
        Tnn = Thh * hn * hn + lambda * hnn
        Tsn = Thh * hs * hn + lambda * hsn
      }
      logLik += w * (nu * r - Math.log(yi) - Math.log(s) - 0.5 * z * z - LOG_SQRT_2PI - T)
      // Derivatives in (r, sigma, nu), then in mu through r = log y - log mu.
      const lr = nu - z * zr
      const lrr = -(zr * zr + z * zrr)
      const lrs = -(zs * zr + z * zsr)
      const lrn = 1 - (zn * zr + z * zrn)
      const ls = -1 / s - z * zs - Ts
      const lss = 1 / (s * s) - (zs * zs + z * zss) - Tss
      const ln = r - z * zn - Tn
      const lnn = -(zn * zn + z * znn) - Tnn
      const lsn = -(zn * zs + z * zsn) - Tsn
      const lm = -lr / mu
      const lmm = (lr + lrr) / (mu * mu)
      const lms = -lrs / mu
      const lmn = -lrn / mu
      // The links: identity or log for mu, log for sigma, identity for nu.
      const dm = logMu ? mu : 1
      const d2m = logMu ? mu : 0
      ;(grad[0] as Float64Array)[i] = w * lm * dm
      ;(grad[1] as Float64Array)[i] = w * ls * s
      ;(grad[2] as Float64Array)[i] = w * ln
      ;(hess[hessIndex(0, 0, K)] as Float64Array)[i] = w * (lmm * dm * dm + lm * d2m)
      ;(hess[hessIndex(0, 1, K)] as Float64Array)[i] = w * lms * dm * s
      ;(hess[hessIndex(0, 2, K)] as Float64Array)[i] = w * lmn * dm
      ;(hess[hessIndex(1, 1, K)] as Float64Array)[i] = w * (lss * s * s + ls * s)
      ;(hess[hessIndex(1, 2, K)] as Float64Array)[i] = w * lsn * s
      ;(hess[hessIndex(2, 2, K)] as Float64Array)[i] = w * lnn
    }
    return Number.isFinite(logLik) ? { logLik, grad, hess } : empty()
  }
}
