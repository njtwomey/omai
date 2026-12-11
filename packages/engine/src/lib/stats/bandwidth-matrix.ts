/**
 * Bandwidth matrices for a multivariate Gaussian kernel density estimate: the normal-reference rules of Scott and
 * Silverman in the scalar, diagonal and full classes, and the least-squares cross-validation selector, which minimises
 * the unbiased risk estimate over the matrices of the class in closed form for the Gaussian kernel (Sain, Baggerly and
 * Scott 1994; Duong and Hazelton 2005).
 */

import { OmaiError } from '../base/index.ts'
import { nelderMead } from '../optim/index.ts'
import { fromStorage, type Tensor, type TensorLike, tensor, toFlat, type Value } from '../tensor/index.ts'
import { rowsOf } from './_util.ts'
import { scottFactor, silvermanFactor } from './density.ts'

/** The shape of a bandwidth matrix: a multiple of the identity, a diagonal matrix, or any positive definite matrix. */
export type BandwidthClass = 'scalar' | 'diagonal' | 'full'

/** How the matrix is chosen: a normal-reference rule, or least-squares cross-validation. */
export type BandwidthMatrixRule = 'scott' | 'silverman' | 'lscv'

/** Options of {@link bandwidthMatrix}. */
export interface BandwidthMatrixOptions {
  /** The class of matrix (default `'full'`). */
  readonly class?: BandwidthClass
  /** The rule (default `'scott'`). */
  readonly rule?: BandwidthMatrixRule
}

/** The sample covariance (divisor n - 1) of the rows, row-major. */
function sampleCovariance(data: Float64Array, n: number, d: number): Float64Array {
  const mean = new Float64Array(d)
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] = (mean[j] ?? 0) + (data[i * d + j] ?? 0) / n
  const c = new Float64Array(d * d)
  for (let i = 0; i < n; i++)
    for (let a = 0; a < d; a++)
      for (let b = 0; b < d; b++)
        c[a * d + b] =
          (c[a * d + b] ?? 0) +
          (((data[i * d + a] ?? 0) - (mean[a] ?? 0)) * ((data[i * d + b] ?? 0) - (mean[b] ?? 0))) / (n - 1)
  return c
}

/** The class's projection of the reference covariance times f^2: the full matrix, its diagonal, or its mean variance times I. */
function referenceMatrix(s: Float64Array, d: number, f2: number, kind: BandwidthClass): Float64Array {
  const h = new Float64Array(d * d)
  if (kind === 'full') {
    for (let k = 0; k < d * d; k++) h[k] = f2 * (s[k] ?? 0)
  } else if (kind === 'diagonal') {
    for (let i = 0; i < d; i++) h[i * d + i] = f2 * (s[i * d + i] ?? 0)
  } else {
    let trace = 0
    for (let i = 0; i < d; i++) trace += s[i * d + i] ?? 0
    for (let i = 0; i < d; i++) h[i * d + i] = (f2 * trace) / d
  }
  return h
}

/** Lower Cholesky factor of a symmetric positive definite matrix, or undefined. */
function lowerCholesky(a: Float64Array, d: number): Float64Array | undefined {
  const l = new Float64Array(d * d)
  for (let i = 0; i < d; i++)
    for (let j = 0; j <= i; j++) {
      let v = a[i * d + j] ?? 0
      for (let k = 0; k < j; k++) v -= (l[i * d + k] ?? 0) * (l[j * d + k] ?? 0)
      if (i === j) {
        if (!(v > 0)) return undefined
        l[i * d + i] = Math.sqrt(v)
      } else l[i * d + j] = v / (l[j * d + j] ?? 1)
    }
  return l
}

/**
 * The least-squares cross-validation criterion of a Gaussian kernel with covariance L L^T, with L lower triangular: the
 * integral of the squared estimate minus 2 / n times the sum of the leave-one-out estimates,
 * phi_2H(0) / n + 2 / n^2 sum_(i<j) phi_2H(x_i - x_j) - 4 / (n (n - 1)) sum_(i<j) phi_H(x_i - x_j), phi_H the N(0, H) density.
 */
function lscv(data: Float64Array, n: number, d: number, l: Float64Array): number {
  let logDet = 0
  for (let i = 0; i < d; i++) logDet += Math.log(l[i * d + i] ?? 1)
  const norm = (2 * Math.PI) ** (-d / 2) / Math.exp(logDet)
  const z = new Float64Array(d)
  let pairsTwoH = 0
  let pairsH = 0
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      // The squared Mahalanobis distance of the difference by forward substitution with L.
      let r2 = 0
      for (let r = 0; r < d; r++) {
        let v = (data[i * d + r] ?? 0) - (data[j * d + r] ?? 0)
        for (let c = 0; c < r; c++) v -= (l[r * d + c] ?? 0) * (z[c] ?? 0)
        const zr = v / (l[r * d + r] ?? 1)
        z[r] = zr
        r2 += zr * zr
      }
      pairsTwoH += Math.exp(-r2 / 4)
      pairsH += Math.exp(-r2 / 2)
    }
  const twoH = norm / 2 ** (d / 2)
  return (twoH / n) * (1 + (2 * pairsTwoH) / n) - ((4 * norm) / (n * (n - 1))) * pairsH
}

/** The lower triangular factor of a class from its free parameters (log diagonal, then the strict lower triangle by rows). */
function factorOf(params: ArrayLike<number>, d: number, kind: BandwidthClass): Float64Array {
  const l = new Float64Array(d * d)
  if (kind === 'scalar') for (let i = 0; i < d; i++) l[i * d + i] = Math.exp(params[0] ?? 0)
  else {
    for (let i = 0; i < d; i++) l[i * d + i] = Math.exp(params[i] ?? 0)
    if (kind === 'full') {
      let at = d
      for (let i = 1; i < d; i++) for (let j = 0; j < i; j++) l[i * d + j] = params[at++] ?? 0
    }
  }
  return l
}

/**
 * A bandwidth matrix H for a multivariate Gaussian kernel density estimate (the covariance of the kernel, as in
 * `gaussianKde({ bandwidthMatrix })`). `'scott'` and `'silverman'` take the reference covariance times the squared
 * factor of the rule, projected on the class: the full sample covariance, its diagonal, or its mean variance times the
 * identity. `'lscv'` minimises the least-squares cross-validation criterion over the class, from the Scott matrix, by
 * the simplex method; its cost per evaluation is O(n^2 d^2), so it suits samples of a few hundred points.
 *
 * @param data - Observations `[N, D]` (a vector is one dimension).
 * @param options - `class` and `rule`.
 * @returns The matrix `[D, D]`.
 * @throws OmaiError with code `value` for fewer than three observations or a singular sample covariance.
 * @index function Bandwidth matrix of a Gaussian kernel density estimate: scalar, diagonal or full.
 * @example
 * ```ts
 * import { bandwidthMatrix } from 'omai-engine/stats'
 * bandwidthMatrix([[0, 0], [1, 1], [2, 0], [3, 1]], { class: 'diagonal' }) // => [[1.049934, 0], [0, 0.209987]]
 * ```
 */
export function bandwidthMatrix(data: TensorLike, options: BandwidthMatrixOptions = {}): Tensor {
  const m = rowsOf('bandwidthMatrix', data)
  const { rows: n, cols: d } = m
  if (n < 3) throw new OmaiError('value', 'bandwidthMatrix: needs at least three observations')
  const kind = options.class ?? 'full'
  const rule = options.rule ?? 'scott'
  const s = sampleCovariance(m.data, n, d)
  const factor = rule === 'silverman' ? silvermanFactor(n, d) : scottFactor(n, d)
  const start = referenceMatrix(s, d, factor * factor, kind)
  if (rule !== 'lscv') {
    if (!lowerCholesky(start, d)) throw new OmaiError('value', 'bandwidthMatrix: the sample covariance is singular')
    return fromStorage(start, [d, d], 'float64')
  }
  const l0 = lowerCholesky(start, d)
  if (l0 === undefined) throw new OmaiError('value', 'bandwidthMatrix: the sample covariance is singular')
  const x0: number[] = []
  if (kind === 'scalar') x0.push(Math.log(l0[0] ?? 1))
  else {
    for (let i = 0; i < d; i++) x0.push(Math.log(l0[i * d + i] ?? 1))
    if (kind === 'full') for (let i = 1; i < d; i++) for (let j = 0; j < i; j++) x0.push(l0[i * d + j] ?? 0)
  }
  const fit = nelderMead((x) => tensor(lscv(m.data, n, d, factorOf(toFlat(x as Value), d, kind))), x0, {
    xatol: 1e-6,
    fatol: 1e-14,
  })
  const l = factorOf(toFlat(fit.x as Value), d, kind)
  const h = new Float64Array(d * d)
  for (let i = 0; i < d; i++)
    for (let j = 0; j < d; j++) {
      let v = 0
      for (let k = 0; k <= Math.min(i, j); k++) v += (l[i * d + k] ?? 0) * (l[j * d + k] ?? 0)
      h[i * d + j] = v
    }
  return fromStorage(h, [d, d], 'float64')
}
