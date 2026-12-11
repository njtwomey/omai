/**
 * How the landmarks of a Nystrom approximation are chosen: the ridge leverage scores of the points
 * (the diagonal of K (K + lambda I)^-1, how much each point matters to a kernel ridge fit), computed exactly from the
 * Gram matrix or estimated without forming it by the recursive sampling of Musco and Musco, which samples landmarks in
 * proportion to them and so keeps the points a uniform draw would miss, such as those in a sparse region of the inputs.
 */

import { OmaiError } from '../base/index.ts'
import { type ContextOptions, resolveKey } from '../context/index.ts'
import { inv, solve } from '../numerics/linalg/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import {
  add,
  clip,
  diagonal,
  div,
  expandDims,
  eye,
  less,
  minimum,
  mul,
  nonzero,
  ones,
  primalOf,
  sqrt,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  type Value,
} from '../tensor/index.ts'
import { asRows, type Kernel } from './kernel.ts'

const penaltyOf = (who: string, lambda: number): number => {
  if (!Number.isFinite(lambda) || !(lambda > 0))
    throw new OmaiError('value', `${who}: lambda must be positive and finite, got ${lambda}`)
  return lambda
}

const concrete = (v: Value): Tensor<'float64'> => primalOf(v) as Tensor<'float64'>

/**
 * The ridge leverage scores of the rows of x: the diagonal of K (K + lambda I)^-1 for the Gram matrix K of the kernel,
 * each between 0 and 1 and summing to the effective degrees of freedom of a kernel ridge fit at penalty lambda (the
 * diagonal of its smoother matrix). A point that no other point resembles has a score near 1; a point in a crowded region
 * shares its score with its neighbours.
 *
 * @param kernel - Any positive semi-definite kernel.
 * @param x - The points `[n, d]`.
 * @param lambda - The ridge penalty (default 1, as `kernelRidge`'s `alpha`).
 * @returns The scores `[n]`.
 * @throws OmaiError `value` for a penalty that is not positive and finite.
 * @concept random-features
 * @reference A. El Alaoui and M. W. Mahoney, Fast randomized kernel ridge regression with statistical guarantees
 *   (NeurIPS 2015).
 * @index function Ridge leverage scores of points under a kernel, the diagonal of K (K + lambda I)^-1.
 * @example
 * ```ts
 * import { rbfKernel, ridgeLeverageScores } from 'omai-engine/kernels'
 * import { toFlat } from 'omai-engine/tensor'
 * // Two points far apart share nothing, so each has the score 1 / (1 + lambda).
 * toFlat(ridgeLeverageScores(rbfKernel({ lengthScale: 0.1 }), [[0], [10]], 3)).map((v) => Math.round(1000 * v) / 1000) // => [0.25, 0.25]
 * ```
 */
export function ridgeLeverageScores(kernel: Kernel, x: TensorLike, lambda = 1): Tensor<'float64'> {
  const penalty = penaltyOf('ridgeLeverageScores', lambda)
  const { rows } = asRows(x, 'ridgeLeverageScores')
  const n = rows.shape[0] ?? 0
  const regularised = add(kernel.k(rows), mul(eye(n), penalty))
  return concrete(sub(1, mul(diagonal(inv(regularised, { assume: 'spd' })), penalty)))
}

/** A weighted subset of the points that stands in for all of them: rows `[s, d]` and the weights `[s]` of the columns. */
interface Sketch {
  readonly rows: Value
  readonly weights: Value
}

/**
 * The estimate (1 / lambda) (k_ii - k_i S (S^T K S + lambda I)^-1 S^T k_i) of the ridge leverage score of every row from
 * a weighted subset S. It equals the exact score when S is every point with weight 1, and for a subset of unit weights is
 * never below it (it is the regularised error of fitting a point from the span of S instead of from all points); the
 * weights of a sampled sketch change the regularisation and the estimate by a constant factor with high probability.
 */
function scoresFromSketch(kernel: Kernel, rows: Value, sketch: Sketch, lambda: number): Value {
  const s = sketch.rows.shape[0] ?? 0
  const w = sketch.weights
  const gram = mul(kernel.k(sketch.rows), mul(expandDims(w, 1), expandDims(w, 0)))
  const cross = swapaxes(mul(kernel.k(rows, sketch.rows), expandDims(w, 0)), 0, 1)
  const solved = solve(add(gram, mul(eye(s), lambda)), cross, { assume: 'spd' })
  return clip(div(sub(kernel.diag(rows), sum(mul(cross, solved), 0)), lambda), 0, 1)
}

/** The recursive sketch of Musco and Musco: sketch half of the points, score all of them against it, keep each in proportion to its score. */
function sketchOf(
  kernel: Kernel,
  rows: Value,
  options: { readonly lambda: number; readonly oversample: number; readonly leafSize: number },
  key: Key,
): Sketch {
  const n = rows.shape[0] ?? 0
  if (n <= options.leafSize) return { rows, weights: ones([n]) }
  const half = nonzero(less(uniform(foldIn(key, 0), [n]), 0.5))[0] as Tensor<'int32'>
  const inner = sketchOf(kernel, take(rows, (half.shape[0] ?? 0) > 0 ? half : [0], 0), options, foldIn(key, 1))
  const scores = scoresFromSketch(kernel, rows, inner, options.lambda)
  const p = minimum(mul(scores, options.oversample * Math.log(n)), 1)
  const kept = nonzero(less(uniform(foldIn(key, 2), [n]), p))[0] as Tensor<'int32'>
  if ((kept.shape[0] ?? 0) === 0) return inner
  return { rows: take(rows, kept, 0), weights: div(1, sqrt(take(p, kept, 0))) }
}

/** Options of {@link recursiveRidgeLeverageScores}. */
export interface RecursiveLeverageOptions extends ContextOptions {
  /** The ridge penalty (default 1). */
  readonly lambda?: number
  /**
   * How many points the recursive sketch keeps, as a multiple of their scores times the logarithm of the number of
   * points (default 4; the guarantee of the paper uses 16). A larger value keeps more points and estimates closer.
   */
  readonly oversample?: number
  /** A set of at most this many points is its own sketch, so its scores are exact (default 192). */
  readonly leafSize?: number
}

/**
 * Estimates of the ridge leverage scores without the full Gram matrix (recursive ridge leverage score sampling of
 * Musco and Musco): sketch a random half of the points recursively, estimate every point's score from that sketch, keep
 * each point in the next sketch with probability proportional to its estimate, and finally estimate all scores from the
 * last sketch. Only the kernel between the points and the sketch is evaluated, O(n s) entries for a sketch of s points
 * instead of n squared, which saves work when the effective degrees of freedom are small against the number of points.
 * An estimate is within a constant factor of the exact score ({@link ridgeLeverageScores}) with high probability, and a
 * set of at most `leafSize` points is scored exactly.
 *
 * @param kernel - Any positive semi-definite kernel.
 * @param x - The points `[n, d]`.
 * @param options - `lambda`, `oversample`, `leafSize` and the key.
 * @returns The estimated scores `[n]`.
 * @throws OmaiError `value` for a penalty that is not positive and finite, or an oversampling factor or leaf size that is not positive.
 * @concept random-features
 * @reference C. Musco and C. Musco, Recursive sampling for the Nystrom method (NeurIPS 2017).
 * @index function Estimate ridge leverage scores without the Gram matrix by recursive sampling.
 * @example
 * ```ts
 * import { rbfKernel, recursiveRidgeLeverageScores } from 'omai-engine/kernels'
 * import { key } from 'omai-engine/random'
 * import { arange, reshape } from 'omai-engine/tensor'
 * const x = reshape(arange(0, 40), [40, 1])
 * recursiveRidgeLeverageScores(rbfKernel({ lengthScale: 3 }), x, { key: key(0), leafSize: 10 }).shape // => [40]
 * ```
 */
export function recursiveRidgeLeverageScores(
  kernel: Kernel,
  x: TensorLike,
  options: RecursiveLeverageOptions = {},
): Tensor<'float64'> {
  const lambda = penaltyOf('recursiveRidgeLeverageScores', options.lambda ?? 1)
  const oversample = options.oversample ?? 4
  const leafSize = options.leafSize ?? 192
  if (!(oversample > 0) || !Number.isFinite(oversample))
    throw new OmaiError('value', `recursiveRidgeLeverageScores: oversample must be positive, got ${oversample}`)
  if (!Number.isInteger(leafSize) || leafSize < 1)
    throw new OmaiError('value', `recursiveRidgeLeverageScores: leafSize must be a positive integer, got ${leafSize}`)
  const { rows } = asRows(x, 'recursiveRidgeLeverageScores')
  const n = rows.shape[0] ?? 0
  if (n <= leafSize) return ridgeLeverageScores(kernel, rows, lambda)
  const sketch = sketchOf(
    kernel,
    rows,
    { lambda, oversample, leafSize },
    resolveKey(options, 'recursiveRidgeLeverageScores'),
  )
  return concrete(scoresFromSketch(kernel, rows, sketch, lambda))
}
