/**
 * Similarity indices between two representations of the same examples, the CCA family beside `cka`: the canonical
 * correlations of Hotelling (all of them at once, in closed form from orthonormal bases of the two column spaces), their
 * mean, SVCCA (Raghu et al. 2017, which first keeps the directions that hold most of each representation's variance),
 * projection-weighted CCA (Morcos et al. 2018, which weights each canonical correlation by how much of the first
 * representation its variate accounts for) and the orthogonal Procrustes similarity (Ding et al. 2021). Each index is
 * invariant to rotations of either representation; the CCA ones to any invertible linear map. Ridge-regularised CCA
 * (Vinod 1976) and the directions of each side are here too.
 */

import { OmaiError } from '../base/index.ts'
import { matrixView } from '../estimator/validation.ts'
import { orthogonalProcrustes } from '../numerics/geometry/index.ts'
import { svd } from '../numerics/linalg/index.ts'
import {
  abs,
  add,
  argmax,
  asTensor,
  div,
  less,
  matmul,
  mean,
  minimum,
  mul,
  norm,
  reshape,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  takeAlongAxis,
  toFlat,
  transpose,
  type Value,
  where,
} from '../tensor/index.ts'

/** Options of {@link canonicalCorrelations} and {@link meanCca}. */
export interface CanonicalCorrelationOptions {
  /** A direction of the column space counts when its singular value exceeds this share of the largest (default 1e-8). */
  readonly tolerance?: number
}

/** Options of the ridge-regularised canonical correlations. */
export interface RegularisedCorrelationOptions extends CanonicalCorrelationOptions {
  /** A ridge added to each side's covariance (divisor n - 1), which shrinks the correlations (default 0: none). */
  readonly reg?: number
}

/** The matrix with its column means removed. */
function centred(x: TensorLike, who: string): Value {
  matrixView(x, who, { minSamples: 2 })
  const t = asTensor(x)
  return sub(t, mean(t, 0, true))
}

/**
 * The thin SVD of the centred matrix, cut to the directions that count: those whose singular values exceed `tolerance`
 * of the largest, or, given `energy`, the fewest that hold that share of the squared singular values (the SVD step of
 * SVCCA). `u` is then an orthonormal basis `[n, k]` of the column space.
 */
function basisOf(
  x: Value,
  tolerance: number,
  energy?: number,
): { readonly u: Value; readonly s: Value; readonly vh: Value } {
  const { u, s, vh } = svd(x)
  const values = toFlat(s)
  const top = values[0] ?? 0
  if (!(top > 0)) throw new OmaiError('value', 'the representation has no variance')
  let k = 0
  if (energy === undefined) {
    while (k < values.length && (values[k] ?? 0) > tolerance * top) k++
  } else {
    const total = values.reduce((a, v) => a + v * v, 0)
    let kept = 0
    while (k < values.length && kept < energy * total) kept += (values[k++] ?? 0) ** 2
  }
  const kept = Math.max(1, k)
  return { u: sliceAxis(u, 1, 0, kept), s: sliceAxis(s, 0, 0, kept), vh: sliceAxis(vh, 0, 0, kept) }
}

/** The canonical correlations of two bases, with the rotations of each side: Qx^T Qy = A diag(rho) B^T. */
function correlate(qx: Value, qy: Value): { readonly rho: Value; readonly a: Value; readonly b: Value } {
  const { u, s, vh } = svd(matmul(transpose(qx), qy))
  return { rho: minimum(s, 1), a: u, b: transpose(vh) }
}

/**
 * What a ridge of `reg` on the covariance leaves of each direction of a basis, `s / sqrt(s^2 + (n - 1) reg)` (1 without
 * one): with their columns scaled by it, the bases' correlations are those of the regularised problem.
 */
function damping(s: Value, n: number, reg: number): Value {
  if (!(reg >= 0 && Number.isFinite(reg))) throw new OmaiError('value', 'canonical correlations: reg must be 0 or more')
  return div(s, sqrt(add(square(s), (n - 1) * reg)))
}

/** Both are matrices over the same examples; returns how many. */
function checkPair(who: string, x: TensorLike, y: TensorLike): number {
  const a = matrixView(x, who, { minSamples: 2 })
  const b = matrixView(y, who, { minSamples: 2 })
  if (a.n !== b.n) throw new OmaiError('shape', `${who}: the representations must describe the same examples`)
  return a.n
}

/**
 * All the canonical correlations of two representations of the same n examples (Hotelling's CCA): centre both, take an
 * orthonormal basis of each column space by SVD, and return the singular values of Qx^T Qy, largest first. The closed form
 * costs three small SVDs where the iterative `cca` of `decomposition` runs one component at a time.
 *
 * @param x - The first representation `[n, d1]`.
 * @param y - The second representation of the same examples `[n, d2]`.
 * @param options - The rank tolerance and `reg`, a ridge on each covariance that shrinks the correlations.
 * @returns The correlations (at most min(rank x, rank y) of them), in [0, 1], descending; with `reg` above 0, those of the
 * regularised problem (the largest `a' Cxy b` with `a' (Cxx + reg I) a = b' (Cyy + reg I) b = 1`).
 * @throws OmaiError with code `shape` when the numbers of examples differ.
 * @concept representation-learning
 * @index function All canonical correlations of two representations, in closed form.
 * @example
 * ```ts
 * import { canonicalCorrelations } from 'omai-engine/learn'
 * // The second representation is the first one rotated by a quarter turn and doubled: every correlation is 1.
 * const x = [[1, 0], [0, 1], [2, 1], [1, 3], [-1, 2]]
 * const y = [[0, 2], [-2, 0], [-2, 4], [-6, 2], [-4, -2]]
 * canonicalCorrelations(x, y).map((r) => Math.round(r * 1e9) / 1e9) // => [1, 1]
 * ```
 */
export function canonicalCorrelations(
  x: TensorLike,
  y: TensorLike,
  options: RegularisedCorrelationOptions = {},
): number[] {
  const n = checkPair('canonicalCorrelations', x, y)
  const tolerance = options.tolerance ?? 1e-8
  const reg = options.reg ?? 0
  const first = basisOf(centred(x, 'canonicalCorrelations'), tolerance)
  const second = basisOf(centred(y, 'canonicalCorrelations'), tolerance)
  return toFlat(correlate(mul(first.u, damping(first.s, n, reg)), mul(second.u, damping(second.s, n, reg))).rho)
}

/** The canonical directions of two representations and how correlated their variates are. */
export interface CanonicalDirections {
  /** The directions of the first representation `[d1, k]`, one column per pair. */
  readonly a: Tensor
  /** The directions of the second `[d2, k]`. */
  readonly b: Tensor
  /** The canonical correlations, descending (of the regularised problem when `reg` is above 0). */
  readonly correlations: number[]
  /** The correlation of each pair of variates `x a` and `y b` over the examples; equal to `correlations` at `reg` 0. */
  readonly sampleCorrelations: number[]
}

/**
 * The canonical directions of two representations of the same examples (CCA, ridge-regularised with `reg` above 0): the
 * pairs of linear combinations of their columns that are most correlated, each pair uncorrelated with the ones before.
 * A direction is scaled so that `a' (Cxx + reg I) a = 1` (unit-variance variates at `reg` 0), and its sign makes the
 * largest entry of `a` positive. A ridge keeps the directions from fitting noise when columns are many or nearly
 * dependent.
 *
 * @param x - The first representation `[n, d1]`.
 * @param y - The second representation of the same examples `[n, d2]`.
 * @param options - `reg`, the rank tolerance and `nComponents` (default: all).
 * @returns The directions of each side and the correlations.
 * @index function Canonical directions of two representations, optionally ridge-regularised.
 * @example
 * ```ts
 * import { canonicalDirections } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * // The second column of x is y; the first is noise.
 * const x = [[3, 1], [1, 2], [4, 3], [1, 4], [5, 5]]
 * const d = canonicalDirections(x, [[1], [2], [3], [4], [5]])
 * toFlat(d.a).map((v) => Math.round(v * 1e4) / 1e4) // => [0, 0.6325]
 * d.correlations.map((r) => Math.round(r * 1e4) / 1e4) // => [1]
 * ```
 */
export function canonicalDirections(
  x: TensorLike,
  y: TensorLike,
  options: RegularisedCorrelationOptions & { readonly nComponents?: number } = {},
): CanonicalDirections {
  const n = checkPair('canonicalDirections', x, y)
  const tolerance = options.tolerance ?? 1e-8
  const reg = options.reg ?? 0
  const first = basisOf(centred(x, 'canonicalDirections'), tolerance)
  const second = basisOf(centred(y, 'canonicalDirections'), tolerance)
  const dampA = damping(first.s, n, reg)
  const dampB = damping(second.s, n, reg)
  const pairs = correlate(mul(first.u, dampA), mul(second.u, dampB))
  const limit = toFlat(pairs.rho).length
  const k = options.nComponents ?? limit
  if (!(Number.isInteger(k) && k >= 1 && k <= limit))
    throw new OmaiError('value', `canonicalDirections: nComponents must be in 1..${limit}`)
  const rotationA = sliceAxis(pairs.a, 1, 0, k)
  const rotationB = sliceAxis(pairs.b, 1, 0, k)
  // Back from the rotations of the bases to weights of the columns: V diag(sqrt(n - 1) / sqrt(s^2 + (n - 1) reg)).
  const weights = (side: typeof first, rotation: Value): Value => {
    const scale = div(Math.sqrt(n - 1), sqrt(add(square(side.s), (n - 1) * reg)))
    return matmul(transpose(side.vh), mul(reshape(scale, [-1, 1]), rotation))
  }
  const rawA = weights(first, rotationA)
  const largest = reshape(argmax(abs(rawA), 0), [1, k])
  const flip = where(less(takeAlongAxis(rawA, largest, 0), 0), -1, 1)
  // The variates' own lengths are what the ridge has left of each rotation.
  const length = (damp: Value, rotation: Value): Value => sqrt(sum(square(mul(reshape(damp, [-1, 1]), rotation)), 0))
  const rho = sliceAxis(pairs.rho, 0, 0, k)
  const achieved = div(rho, mul(length(dampA, rotationA), length(dampB, rotationB)))
  return {
    a: mul(rawA, flip) as Tensor,
    b: mul(weights(second, rotationB), flip) as Tensor,
    correlations: toFlat(rho),
    sampleCorrelations: toFlat(minimum(achieved, 1)),
  }
}

/**
 * The mean canonical correlation, invariant to any invertible linear map of either representation.
 *
 * @param x - The first representation `[n, d1]`.
 * @param y - The second representation of the same examples `[n, d2]`.
 * @param options - The rank tolerance and `reg`.
 * @returns The mean of {@link canonicalCorrelations}, in [0, 1].
 * @concept representation-learning
 * @example
 * ```ts
 * import { meanCca } from 'omai-engine/learn'
 * const x = [[1, 0], [0, 1], [2, 1], [1, 3], [-1, 2]]
 * // An invertible linear map of the first representation: the mean correlation is still 1.
 * const y = x.map(([a, b]) => [a + 2 * b, 3 * b])
 * Math.round(meanCca(x, y) * 1e9) / 1e9 // => 1
 * ```
 */
export function meanCca(x: TensorLike, y: TensorLike, options: RegularisedCorrelationOptions = {}): number {
  const rho = canonicalCorrelations(x, y, options)
  return rho.reduce((a, v) => a + v, 0) / rho.length
}

/** Options of {@link svcca}. */
export interface SvccaOptions {
  /** The share of each representation's variance (squared singular values) the kept directions hold (default 0.99). */
  readonly energy?: number
}

/**
 * SVCCA (Raghu, Gilmer, Yosinski and Sohl-Dickstein 2017): keep, in each representation, the fewest singular directions
 * that hold `energy` of its variance (which removes the low-variance directions, mostly noise, that CCA would otherwise
 * weight as heavily as the signal), then the mean canonical correlation of what is left.
 *
 * @param x - The first representation `[n, d1]`.
 * @param y - The second representation of the same examples `[n, d2]`.
 * @param options - The energy share.
 * @returns The mean canonical correlation of the reduced representations, in [0, 1].
 * @concept representation-learning
 * @index function SVCCA similarity: mean CCA after keeping the top singular directions.
 * @example
 * ```ts
 * import { svcca } from 'omai-engine/learn'
 * // One strong direction and one weak one in each: at 90% energy only the strong ones are compared.
 * const x = [[10, 0.1], [-10, 0.2], [5, -0.1], [-5, -0.2]]
 * const y = [[20, -0.3], [-20, 0.1], [10, 0.3], [-10, -0.1]]
 * Math.round(svcca(x, y, { energy: 0.9 }) * 1e3) / 1e3 // => 1
 * ```
 */
export function svcca(x: TensorLike, y: TensorLike, options: SvccaOptions = {}): number {
  checkPair('svcca', x, y)
  const energy = options.energy ?? 0.99
  if (!(energy > 0 && energy <= 1)) throw new OmaiError('value', 'svcca: energy must be in (0, 1]')
  const qx = basisOf(centred(x, 'svcca'), 1e-8, energy).u
  const qy = basisOf(centred(y, 'svcca'), 1e-8, energy).u
  const rho = toFlat(correlate(qx, qy).rho)
  return rho.reduce((a, v) => a + v, 0) / rho.length
}

/**
 * Projection-weighted CCA (Morcos, Raghu and Bengio 2018): the canonical correlations weighted by how much of the first
 * representation each canonical variate accounts for, alpha_i = sum_j |<h_i, x_j>| over the (centred) units x_j of x and the
 * unit-norm variates h_i of x's side, normalised to sum to 1, so a correlation carried by a direction that x barely uses
 * counts for little. The weights are those of the first argument, so the index is not symmetric.
 *
 * @param x - The first representation `[n, d1]`, whose units set the weights.
 * @param y - The second representation of the same examples `[n, d2]`.
 * @param options - The rank tolerance.
 * @returns The weighted mean of the canonical correlations, in [0, 1].
 * @concept representation-learning
 * @index function Projection-weighted CCA similarity.
 * @example
 * ```ts
 * import { pwcca } from 'omai-engine/learn'
 * const x = [[1, 0], [0, 1], [2, 1], [1, 3], [-1, 2]]
 * Math.round(pwcca(x, x) * 1e9) / 1e9 // => 1
 * ```
 */
export function pwcca(x: TensorLike, y: TensorLike, options: CanonicalCorrelationOptions = {}): number {
  checkPair('pwcca', x, y)
  const tolerance = options.tolerance ?? 1e-8
  const cx = centred(x, 'pwcca')
  const qx = basisOf(cx, tolerance).u
  const qy = basisOf(centred(y, 'pwcca'), tolerance).u
  const { rho, a } = correlate(qx, qy)
  const k = (rho.shape[0] as number) ?? 0
  // The variates of x's side, one per canonical correlation: the columns of Qx A.
  const variates = sliceAxis(matmul(qx, a), 1, 0, k)
  const alpha = sum(abs(matmul(transpose(variates), cx)), 1)
  const total = toFlat(sum(alpha))[0] ?? 0
  if (!(total > 0)) throw new OmaiError('value', 'pwcca: the first representation has no variance')
  return (toFlat(sum(matmul(alpha, rho)))[0] ?? 0) / total
}

/**
 * The orthogonal Procrustes similarity (Ding, Denain and Steinhardt 2021): centre both representations, scale each to unit
 * Frobenius norm and return the nuclear norm of X^T Y, which is 1 minus half the smallest squared distance between X and a
 * rotation of Y. It is 1 when one representation is a rotation, reflection or isotropic scaling (plus a shift) of the
 * other, and unlike CCA it is not invariant to stretching a direction. Ding et al.'s distance is 2 - 2 times it.
 *
 * A representation with no variance (every row equal, up to rounding) has nothing to rotate onto the other: the
 * normalisation divides by zero. The limit is taken instead, 0, the similarity of a representation that carries none of
 * the other's structure (the distance is then 2), so a comparison of a collapsed layer returns a number and not an error.
 *
 * @param x - The first representation `[n, d1]`.
 * @param y - The second representation of the same examples `[n, d2]`.
 * @returns The similarity, in [0, 1]; 0 when either representation has no variance.
 * @concept representation-learning
 * @index function Orthogonal Procrustes similarity between two representations.
 * @example
 * ```ts
 * import { procrustesSimilarity } from 'omai-engine/learn'
 * const x = [[1, 0], [0, 1], [2, 1], [1, 3], [-1, 2]]
 * // A quarter turn, a scaling by 3 and a shift leave the similarity at 1.
 * const y = x.map(([a, b]) => [3 * -b + 7, 3 * a - 2])
 * Math.round(procrustesSimilarity(x, y) * 1e9) / 1e9 // => 1
 * // A constant representation has no variance: 0.
 * procrustesSimilarity([[1], [1], [1]], [[0], [1], [2]]) // => 0
 * ```
 */
export function procrustesSimilarity(x: TensorLike, y: TensorLike): number {
  checkPair('procrustesSimilarity', x, y)
  const cx = centred(x, 'procrustesSimilarity')
  const cy = centred(y, 'procrustesSimilarity')
  const fx = toFlat(norm(cx))[0] ?? 0
  const fy = toFlat(norm(cy))[0] ?? 0
  // No variance: the centred norm is zero or rounding noise on the size of the values.
  const lacksVariance = (centredNorm: number, raw: TensorLike): boolean =>
    !(centredNorm > 1e-12 * (toFlat(norm(asTensor(raw)))[0] ?? 0))
  if (lacksVariance(fx, x) || lacksVariance(fy, y)) return 0
  // The scale of the orthogonal Procrustes fit is the nuclear norm of X^T Y.
  return toFlat(orthogonalProcrustes(div(cx, fx), div(cy, fy)).scale)[0] ?? Number.NaN
}
