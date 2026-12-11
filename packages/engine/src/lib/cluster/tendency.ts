/**
 * Clustering tendency: the Hopkins statistic (Hopkins and Skellam 1954; Banerjee and Dave 2004), which asks whether a
 * sample is more clustered than uniform data by comparing the distances from uniform points to the nearest data point
 * with the distances from data points to their nearest other data point.
 */

import { OmaiError } from '../base/index.ts'
import { eigh } from '../numerics/linalg/index.ts'
import { kNearest } from '../numerics/spatial/index.ts'
import { foldIn, type Key, subsample, uniform } from '../random/index.ts'
import {
  add,
  asTensor,
  div,
  item,
  matmul,
  max,
  mean,
  min,
  mul,
  pow,
  sliceAxis,
  sub,
  sum,
  type TensorLike,
  take,
  transpose,
  type Value,
} from '../tensor/index.ts'

/** Options of {@link hopkinsStatistic}. */
export interface HopkinsOptions {
  /** Points sampled from the data and from the reference in each replicate (default max(5, round(n / 10)), at most n - 1). */
  readonly m?: number
  /** The number of replicates averaged (default 10). */
  readonly reps?: number
  /** The randomness of the samples and of the reference points. */
  readonly key: Key
  /**
   * Where the reference points are drawn: uniformly in the bounding box of the data (`'box'`, default), or in the smallest
   * box aligned with the principal axes of the data (`'pca-box'`), which does not leave a tilted, elongated sample looking
   * clustered only because the axis-aligned box has empty corners.
   */
  readonly reference?: 'box' | 'pca-box'
}

/** The result of {@link hopkinsStatistic}. */
export interface HopkinsStatistic {
  /** The mean of the replicates. */
  readonly statistic: number
  /** The statistic of each replicate. */
  readonly replicates: number[]
}

/**
 * The Hopkins statistic H = sum u_i^d / (sum u_i^d + sum w_i^d): u_i the distance from a point drawn uniformly over the
 * data's box to the nearest data point, w_i the distance from a sampled data point to its nearest other data point, m of
 * each, d the dimension, averaged over replicates. For uniform data H is about 0.5 (it follows a Beta(m, m) law); for
 * clustered data the data points are closer to one another than uniform points are to the data, and H tends to 1; for a
 * regular grid it falls towards 0.
 *
 * @param x - Points `[n, d]`.
 * @param options - `m`, `reps`, `key` and `reference`.
 * @returns The statistic and the replicates.
 * @throws OmaiError with code `value` for fewer than three points or an `m` outside 1 to n - 1, and `shape` unless `x` is a matrix.
 * @index function Hopkins statistic of clustering tendency against uniform reference points.
 * @example
 * ```ts
 * import { hopkinsStatistic } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * hopkinsStatistic([[0, 0], [0.1, 0], [0, 0.1], [10, 10], [10.1, 10], [10, 10.1], [5, 0]], { key: key(0), m: 3, reps: 5 }).replicates.length // => 5
 * ```
 */
export function hopkinsStatistic(x: TensorLike, options: HopkinsOptions): HopkinsStatistic {
  const data = asTensor(x)
  if (data.shape.length !== 2) throw new OmaiError('shape', 'hopkinsStatistic: x must be a matrix [n, d]')
  const [n = 0, d = 0] = data.shape
  if (n < 3) throw new OmaiError('value', 'hopkinsStatistic: needs at least three points')
  const m = options.m ?? Math.min(n - 1, Math.max(5, Math.round(n / 10)))
  if (!Number.isInteger(m) || m < 1 || m > n - 1)
    throw new OmaiError('value', `hopkinsStatistic: m must be an integer from 1 to ${n - 1} (got ${m})`)
  const reps = options.reps ?? 10
  // The reference box: in the data's own coordinates, or in its principal axes (distances do not change under the rotation).
  let points: Value = data
  if (options.reference === 'pca-box') {
    const centred = sub(data, mean(data, 0, true))
    const { eigenvectors } = eigh(div(matmul(transpose(centred), centred), n))
    points = matmul(centred, eigenvectors)
  }
  const low = min(points, 0)
  const high = max(points, 0)
  const replicates = Array.from({ length: reps }, (_, r) => {
    const kr = foldIn(options.key, r)
    const sampled = take(points, subsample(foldIn(kr, 0), n, m), 0)
    const reference = add(low, mul(uniform(foldIn(kr, 1), [m, d]), sub(high, low)))
    // The nearest neighbour of a sampled data point is itself at distance 0: its nearest other point is the second.
    const w = sliceAxis(kNearest(points, sampled, 2).distances, 1, 1, 2)
    const u = sliceAxis(kNearest(points, reference, 1).distances, 1, 0, 1)
    const su = item(sum(pow(u, d)))
    const sw = item(sum(pow(w, d)))
    return su / (su + sw)
  })
  return { statistic: replicates.reduce((a, b) => a + b, 0) / reps, replicates }
}
