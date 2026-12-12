/**
 * Plug-in bandwidth selectors for a univariate Gaussian kernel density estimate: the Sheather-Jones solve-the-equation
 * and direct plug-in rules of R's `bw.SJ` (kernel estimates of the density functionals psi_4 and psi_6, by exact pair
 * sums or by pair counts on a grid of bins), and Botev, Grotowski and Kroese's improved Sheather-Jones rule (`kde` of
 * Botev's Matlab code), which finds the diffusion time by a fixed point on the cosine transform of the binned data.
 */

import { OmaiError, varianceOf } from '../base/index.ts'
import { dct } from '../numerics/fourier/index.ts'
import { brentq } from '../numerics/roots/index.ts'
import { type TensorLike, toFlat } from '../tensor/index.ts'
import { sample } from './_util.ts'
import { iqr } from './quantiles.ts'

const SQRT_2PI = Math.sqrt(2 * Math.PI)

/** The squared scaled difference beyond which the Gaussian derivative terms are below double precision. */
const DELMAX = 1000

/** The pair counts of a sample on a grid: `counts[l]` pairs of points `l` bins apart, `step` the bin width. */
interface PairCounts {
  readonly counts: Float64Array
  readonly step: number
}

// R's bw_pair_cnts: points assigned to the bin floor(x / step) (R truncates, which doubles the bin around zero), pairs counted by the difference of their bins.
function pairCounts(x: Float64Array, bins: number): PairCounts {
  let lo = Number.POSITIVE_INFINITY
  let hi = Number.NEGATIVE_INFINITY
  for (const v of x) {
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  const step = ((hi - lo) * 1.01) / bins
  const cell = new Float64Array(bins)
  for (const v of x) {
    const at = Math.min(bins - 1, Math.floor(v / step) - Math.floor(lo / step))
    cell[at] = (cell[at] ?? 0) + 1
  }
  const counts = new Float64Array(bins)
  for (let i = 0; i < bins; i++) {
    const ci = cell[i] ?? 0
    if (ci === 0) continue
    counts[0] = (counts[0] ?? 0) + ci * (ci - 1) * 0.5
    for (let j = 0; j < i; j++) counts[i - j] = (counts[i - j] ?? 0) + ci * (cell[j] ?? 0)
  }
  return { counts, step }
}

/**
 * The sum over ordered pairs of the r-th derivative of the standard normal density at the scaled differences (u =
 * difference / g), diagonal included: exactly from the sample, or from the pair counts of a grid.
 */
function pairSum(x: Float64Array, pairs: PairCounts | undefined, g: number, order: 4 | 6): number {
  const n = x.length
  const atZero = order === 4 ? 3 : -15
  const term = (u2: number): number =>
    (order === 4 ? u2 * u2 - 6 * u2 + 3 : u2 * u2 * u2 - 15 * u2 * u2 + 45 * u2 - 15) * Math.exp(-u2 / 2)
  let sum = 0
  if (pairs === undefined) {
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        const u = ((x[i] ?? 0) - (x[j] ?? 0)) / g
        if (u * u < DELMAX) sum += term(u * u)
      }
  } else {
    for (let l = 0; l < pairs.counts.length; l++) {
      const u = (l * pairs.step) / g
      if (u * u >= DELMAX) break
      sum += (pairs.counts[l] ?? 0) * term(u * u)
    }
  }
  return (2 * sum + n * atZero) / SQRT_2PI
}

/**
 * The kernel estimate of the density functional psi_r = integral of f^(r) f at even order 4 or 6 (psi_4 = R(f''),
 * psi_6 = -R(f''')), a double sum of the r-th Gaussian derivative at the pairwise differences scaled by the pilot
 * bandwidth: sum_i sum_j phi^(r)((x_i - x_j) / g) / (n (n - 1) g^(r + 1)).
 *
 * @param x - The sample.
 * @param order - 4 or 6.
 * @param pilot - The pilot bandwidth g > 0.
 * @param options - `binned`: count pairs on this many bins instead of summing every pair (as R's `bw.SJ`, which uses 1000).
 * @returns The estimate.
 * @throws OmaiError with code `value` for fewer than two observations or a pilot bandwidth that is not positive.
 * @index function Kernel estimate of a density functional for plug-in bandwidths.
 * @example
 * ```ts
 * import { densityFunctional } from 'omai-engine/stats'
 * densityFunctional([-1, 0, 1], 4, 1) // => 0.185801
 * ```
 */
export function densityFunctional(
  x: TensorLike,
  order: 4 | 6,
  pilot: number,
  options: { readonly binned?: number } = {},
): number {
  const a = sample('densityFunctional', x, 2)
  if (!(pilot > 0)) throw new OmaiError('value', 'densityFunctional: the pilot bandwidth must be positive')
  const pairs = options.binned === undefined ? undefined : pairCounts(a, options.binned)
  const n = a.length
  return pairSum(a, pairs, pilot, order) / (n * (n - 1) * pilot ** (order + 1))
}

/** Options of {@link bandwidthSheatherJones}. */
export interface SheatherJonesOptions {
  /** `'ste'` (default), the solve-the-equation rule, or `'dpi'`, the direct plug-in rule. */
  readonly method?: 'ste' | 'dpi'
  /** Count pairs on this many bins instead of summing every pair (R uses 1000; default exact sums). */
  readonly binned?: number
}

/**
 * The Sheather-Jones bandwidth of a univariate Gaussian kernel density estimate (R's `bw.SJ`; Sheather and Jones 1991):
 * the root h of h = [R(K) / (n psi_4(g(h)))]^(1/5) with the pilot bandwidth g(h) = 1.357 [psi_4(a) / -psi_6(b)]^(1/7)
 * h^(5/7) (`'ste'`), or the same with the pilot at its plug-in value (`'dpi'`); a and b come from a normal reference.
 *
 * @param x - The sample, at least two distinct values.
 * @param options - `method` and `binned`.
 * @returns The bandwidth.
 * @throws OmaiError with code `value` for fewer than two observations, a constant sample or no root in the search range.
 * @index function Sheather-Jones plug-in bandwidth of a Gaussian kernel density estimate.
 * @example
 * ```ts
 * import { bandwidthSheatherJones } from 'omai-engine/stats'
 * bandwidthSheatherJones([1, 2, 2, 3, 3, 3, 4, 4, 5, 9, 10, 10.5]) // => 1.085291
 * ```
 */
export function bandwidthSheatherJones(x: TensorLike, options: SheatherJonesOptions = {}): number {
  const a = sample('bandwidthSheatherJones', x, 2)
  const n = a.length
  const scale = Math.min(Math.sqrt(varianceOf(a, 1)), iqr(a) / 1.349)
  if (!(scale > 0)) throw new OmaiError('value', 'bandwidthSheatherJones: the sample needs a positive spread')
  const pairs = options.binned === undefined ? undefined : pairCounts(a, options.binned)
  const psi4 = (g: number): number => pairSum(a, pairs, g, 4) / (n * (n - 1) * g ** 5)
  const psi6 = (g: number): number => pairSum(a, pairs, g, 6) / (n * (n - 1) * g ** 7)
  const c1 = 1 / (2 * Math.sqrt(Math.PI) * n)
  const td = -psi6(1.23 * scale * n ** (-1 / 9))
  const alpha = 1.357 * (psi4(1.24 * scale * n ** (-1 / 7)) / td) ** (1 / 7)
  if (!Number.isFinite(alpha))
    throw new OmaiError('value', 'bandwidthSheatherJones: the pilot estimates are not usable')
  if (options.method === 'dpi') return (c1 / psi4((2.394 / (n * td)) ** (1 / 7))) ** (1 / 5)
  const gap = (h: number): number => (c1 / psi4(alpha * h ** (5 / 7))) ** (1 / 5) - h
  let upper = 1.144 * scale * n ** (-1 / 5)
  let lower = 0.1 * upper
  const tol = 0.1 * lower
  for (let tries = 1; gap(lower) * gap(upper) > 0; tries++) {
    if (tries > 99) throw new OmaiError('value', 'bandwidthSheatherJones: no solution in the range of bandwidths')
    if (tries % 2 === 1) upper *= 1.2
    else lower /= 1.2
  }
  return brentq(gap, lower, upper, { xtol: tol }).root
}

/**
 * The improved Sheather-Jones bandwidth of Botev, Grotowski and Kroese (2010): the sample is binned onto 2^14 points
 * over its range widened by a tenth on each side, the cosine transform a_k of the bins gives the functionals ||f^(s)||^2
 * as sums of k^(2s) a_k^2 exp(-k^2 pi^2 t), and the diffusion time t solves the fixed point t = xi(gamma(t)) by the
 * stage-wise recursion of their paper; the bandwidth is sqrt(t) times the width of the range. It needs no normal
 * reference and stays good for bimodal and heavy-tailed samples where the normal-reference rules oversmooth.
 *
 * @param x - The sample, at least two distinct values.
 * @returns The bandwidth.
 * @throws OmaiError with code `value` for fewer than two distinct values or a fixed point that is not bracketed.
 * @index function Improved Sheather-Jones (diffusion) bandwidth by the cosine transform.
 * @example
 * ```ts
 * import { bandwidthImprovedSheatherJones } from 'omai-engine/stats'
 * bandwidthImprovedSheatherJones([1, 2, 2, 3, 3, 3, 4, 4, 5, 9, 10, 10.5]) // => 3.979842
 * ```
 */
export function bandwidthImprovedSheatherJones(x: TensorLike): number {
  const a = sample('bandwidthImprovedSheatherJones', x, 2)
  const unique = new Set(a).size
  if (unique < 2) throw new OmaiError('value', 'bandwidthImprovedSheatherJones: needs at least two distinct values')
  const size = 2 ** 14
  let lo = Number.POSITIVE_INFINITY
  let hi = Number.NEGATIVE_INFINITY
  for (const v of a) {
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  const pad = (hi - lo) / 10
  const start = lo - pad
  const range = hi + pad - start
  // Count binning on the mesh start + range k / (size - 1) (Matlab's histc), the share of the sample in each bin.
  const binned = new Float64Array(size)
  for (const v of a) {
    const at = Math.min(size - 1, Math.floor(((v - start) / range) * (size - 1)))
    binned[at] = (binned[at] ?? 0) + 1 / a.length
  }
  const coefficients = toFlat(dct(binned, 2))
  const squares = new Float64Array(size - 1)
  for (let k = 1; k < size; k++) squares[k - 1] = ((coefficients[k] ?? 0) / 2) ** 2
  // The sum over k of k^(2s) a_k^2 exp(-k^2 pi^2 t), times 2 pi^(2s): the functional ||f^(s)||^2 of the diffused estimate.
  const functional = (s: number, t: number): number => {
    let sum = 0
    for (let k = 1; k < size; k++)
      sum += k ** (2 * s) * (squares[k - 1] ?? 0) * Math.exp(-k * k * Math.PI * Math.PI * t)
    return 2 * Math.PI ** (2 * s) * sum
  }
  const n = unique
  const fixedPoint = (t: number): number => {
    let f = functional(7, t)
    for (let s = 6; s >= 2; s--) {
      let odd = 1
      for (let j = 1; j <= 2 * s - 1; j += 2) odd *= j
      const k0 = odd / SQRT_2PI
      const constant = (1 + 0.5 ** (s + 0.5)) / 3
      const time = ((2 * constant * k0) / n / f) ** (2 / (3 + 2 * s))
      f = functional(s, time)
    }
    return t - (2 * n * Math.sqrt(Math.PI) * f) ** (-2 / 5)
  }
  // The first sign change of the fixed-point residual over a logarithmic grid of times, then Brent's method on it. A sample
  // too small or too clumped to have one gets the normal-reference time 0.28 n^(-2/5), as the authors' code does.
  const grid = 80
  let previous = 1e-7
  let before = fixedPoint(previous)
  let root = 0.28 * n ** (-2 / 5)
  for (let g = 1; g <= grid; g++) {
    const t = 1e-7 * (0.1 / 1e-7) ** (g / grid)
    const after = fixedPoint(t)
    if (before < 0 && after >= 0) {
      root = brentq(fixedPoint, previous, t, { xtol: 1e-14 * t }).root
      break
    }
    previous = t
    before = after
  }
  return Math.sqrt(root) * range
}
