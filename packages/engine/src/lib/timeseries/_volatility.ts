/**
 * Pieces shared by the conditional-variance models: the `arch` backcast of the pre-sample variance, the constant of the
 * Student-t log-density, E|z| of a standardised innovation and the exact gradient of the EGARCH log-likelihood.
 */
import { digamma, lgamma } from '../numerics/special/index.ts'
import { item } from '../tensor/index.ts'

/** The pre-sample value of the squared residuals: an exponentially weighted mean of the first 75 (as `arch`). */
export function backcastOf(eps: ArrayLike<number>): number {
  const tau = Math.min(75, eps.length)
  let total = 0
  let s = 0
  for (let i = 0; i < tau; i++) {
    const w = 0.94 ** i
    total += w
    s += w * (eps[i] ?? 0) ** 2
  }
  return s / total
}

/** The derivative of {@link backcastOf} in the mean that the residuals are taken about: -2 times their weighted mean. */
export function backcastSlope(eps: ArrayLike<number>): number {
  const tau = Math.min(75, eps.length)
  let total = 0
  let s = 0
  for (let i = 0; i < tau; i++) {
    const w = 0.94 ** i
    total += w
    s += w * (eps[i] ?? 0)
  }
  return (-2 * s) / total
}

/** E|z| of a standardised innovation: sqrt(2 / pi) for the normal, the Student-t value with unit variance otherwise. */
export function expectedAbs(student: boolean, nu: number): number {
  if (!student) return Math.sqrt(2 / Math.PI)
  return (
    (2 * Math.sqrt(nu - 2) * Math.exp(item(lgamma((nu + 1) / 2)) - item(lgamma(nu / 2)))) /
    ((nu - 1) * Math.sqrt(Math.PI))
  )
}

/** The lags of an EGARCH model and which of its parameters are free. */
export interface EgarchStructure {
  readonly p: number
  readonly o: number
  readonly q: number
  readonly constantMean: boolean
  readonly student: boolean
}

/**
 * The exact gradient of the EGARCH log-likelihood in the parameters themselves, in the order mu (when the mean is
 * free), omega, alpha, gamma, beta, nu (for Student-t), by the forward sensitivity recursion: d ln s2_t follows the
 * recursion of ln s2_t, with dz = d e / s - z / 2 d ln s2, and the backcast moves with the mean. The derivative is zero
 * where the log variance is clamped at 700, and |z| takes the derivative 0 at zero.
 *
 * @param eps - The residuals.
 * @param s2 - Their conditional variances under the model.
 * @param model - The lags and which parameters are free.
 * @param params - The coefficients, and nu for Student-t innovations.
 * @returns One derivative per free parameter.
 */
export function egarchScore(
  eps: ArrayLike<number>,
  s2: ArrayLike<number>,
  model: EgarchStructure,
  params: {
    readonly alpha: readonly number[]
    readonly gamma: readonly number[]
    readonly beta: readonly number[]
    readonly nu?: number
  },
): Float64Array {
  const { p, o, q, constantMean, student } = model
  const n = eps.length
  const omega = constantMean ? 1 : 0
  const alpha = omega + 1
  const gamma = alpha + p
  const beta = gamma + o
  const tail = beta + q
  const size = tail + (student ? 1 : 0)
  const nu = params.nu ?? 8
  const kappa = expectedAbs(student, nu)
  // d digamma((nu + 1) / 2) - digamma(nu / 2), in both the constant of the density and ln E|z|.
  const psi = student ? item(digamma((nu + 1) / 2)) - item(digamma(nu / 2)) : 0
  const dKappa = student ? kappa * (0.5 / (nu - 2) + 0.5 * psi - 1 / (nu - 1)) : 0
  const dConstant = 0.5 * psi - 0.5 / (nu - 2)
  const lnBack = Math.log(backcastOf(eps))
  const dLnBack = constantMean ? backcastSlope(eps) / backcastOf(eps) : 0
  const lnv = Float64Array.from({ length: n }, (_, t) => Math.log(s2[t] ?? Number.NaN))
  const z = Float64Array.from({ length: n }, (_, t) => (eps[t] ?? 0) / Math.sqrt(s2[t] ?? Number.NaN))
  // Row t holds the derivatives of ln s2_t, and of z_t, in every parameter.
  const dv = new Float64Array(n * size)
  const dz = new Float64Array(n * size)
  const out = new Float64Array(size)
  for (let t = 0; t < n; t++) {
    const row = t * size
    const add = (m: number, v: number): void => {
      dv[row + m] = (dv[row + m] ?? 0) + v
    }
    if (Math.abs(lnv[t] ?? 0) < 699.999) {
      add(omega, 1)
      for (let i = 0; i < p; i++) {
        const s = t - 1 - i
        if (s < 0) continue
        const zs = z[s] ?? 0
        const a = params.alpha[i] ?? 0
        add(alpha + i, Math.abs(zs) - kappa)
        for (let m = 0; m < size; m++) add(m, a * Math.sign(zs) * (dz[s * size + m] ?? 0))
        if (student) add(tail, -a * dKappa)
      }
      for (let k = 0; k < o; k++) {
        const s = t - 1 - k
        if (s < 0) continue
        add(gamma + k, z[s] ?? 0)
        for (let m = 0; m < size; m++) add(m, (params.gamma[k] ?? 0) * (dz[s * size + m] ?? 0))
      }
      for (let j = 0; j < q; j++) {
        const s = t - 1 - j
        const b = params.beta[j] ?? 0
        add(beta + j, s < 0 ? lnBack : (lnv[s] ?? 0))
        if (s >= 0) for (let m = 0; m < size; m++) add(m, b * (dv[s * size + m] ?? 0))
        else if (constantMean) add(0, b * dLnBack)
      }
    }
    const zt = z[t] ?? 0
    for (let m = 0; m < size; m++) dz[row + m] = -0.5 * zt * (dv[row + m] ?? 0)
    if (constantMean) dz[row] = (dz[row] ?? 0) - 1 / Math.sqrt(s2[t] ?? Number.NaN)
    // The weight of z dz in d ln p(z): z for the normal, (nu + 1) z / (nu - 2 + z^2) for Student-t.
    const weight = student ? ((nu + 1) * zt) / (nu - 2 + zt * zt) : zt
    for (let m = 0; m < size; m++) out[m] = (out[m] ?? 0) - 0.5 * (dv[row + m] ?? 0) - weight * (dz[row + m] ?? 0)
    if (student)
      out[tail] =
        (out[tail] ?? 0) +
        dConstant -
        0.5 * Math.log1p((zt * zt) / (nu - 2)) +
        (0.5 * (nu + 1) * zt * zt) / ((nu - 2) * (nu - 2 + zt * zt))
  }
  return out
}

/** The constant part of the Student-t log-density: lgamma((nu + 1) / 2) - lgamma(nu / 2) - log(pi (nu - 2)) / 2. */
export function studentConstant(nu: number): number {
  return item(lgamma((nu + 1) / 2)) - item(lgamma(nu / 2)) - 0.5 * Math.log(Math.PI * (nu - 2))
}
