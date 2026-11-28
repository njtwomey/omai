/**
 * Distances between points, scipy.spatial.distance style: `distanceBetween` evaluates any of scipy's metrics (plus
 * haversine) over the coordinate axis of broadcast operands, `cdist`, `pdist` and `squareform` are the pairwise forms
 * built on it, and scalar metric functions on flat number arrays serve the trees and indexes of `numerics/spatial`,
 * with the list of true metrics they may use.
 */

import { OmaiError } from '../../base/index.ts'
import {
  abs,
  add,
  arcsin,
  cast,
  concat,
  cos,
  div,
  fromStorage,
  isTensor,
  logicalOr,
  logicalXor,
  max,
  mean,
  minimum,
  mul,
  notEqual,
  pow,
  primalOf,
  promoteFloat,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensordot,
  toFlat,
  type Value,
  where,
} from '../../tensor/index.ts'
import { inv } from '../linalg/index.ts'

/** The metrics of scipy.spatial.distance (and haversine, as sklearn). */
export type DistanceMetric =
  | 'euclidean'
  | 'sqeuclidean'
  | 'cityblock'
  | 'chebyshev'
  | 'minkowski'
  | 'seuclidean'
  | 'cosine'
  | 'correlation'
  | 'hamming'
  | 'jaccard'
  | 'mahalanobis'
  | 'canberra'
  | 'braycurtis'
  | 'haversine'

/** Metric parameters. */
export interface MetricOptions {
  /** Minkowski order (default 2). */
  readonly p?: number
  /** Per-feature weights (minkowski, euclidean, sqeuclidean, cityblock, chebyshev). */
  readonly w?: TensorLike
  /** Per-feature variances for seuclidean (default the sample variances of the inputs, ddof 1, as scipy). */
  readonly v?: TensorLike
  /** The inverse covariance for mahalanobis (default the inverse sample covariance, as scipy). */
  readonly vi?: TensorLike
}

function zeroMask(x: Value, isZero: (v: number) => boolean): Tensor {
  return fromStorage(Uint8Array.from(toFlat(primalOf(x)).map((v) => (isZero(v) ? 1 : 0))), x.shape, 'bool')
}

function safeSqrt(x: Value): Value {
  // sqrt with a zero gradient at zero distance (where the true derivative does not exist).
  const zero = zeroMask(x, (v) => v <= 0)
  return where(zero, 0, sqrt(where(zero, 1, x)))
}

function safeDivide(n: Value, d: Value): Value {
  const zero = zeroMask(d, (v) => v === 0)
  return where(zero, 0, div(n, where(zero, 1, d)))
}

function sampleVariance(x: Value): Value {
  const n = x.shape[0] ?? 1
  const centred = sub(x, mean(x, 0, true))
  return div(sum(mul(centred, centred), 0), n - 1)
}

function inverseCovariance(x: Value): Tensor {
  const xs = toFlat(primalOf(x))
  const [n = 0, d = 0] = x.shape
  const mu = Array.from(
    { length: d },
    (_, j) => Array.from({ length: n }, (_, i) => xs[i * d + j] ?? 0).reduce((s, v) => s + v, 0) / n,
  )
  const cov = new Float64Array(d * d)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < d; j++)
      for (let k = 0; k < d; k++)
        cov[j * d + k] =
          (cov[j * d + k] ?? 0) +
          (((xs[i * d + j] ?? 0) - (mu[j] ?? 0)) * ((xs[i * d + k] ?? 0) - (mu[k] ?? 0))) / (n - 1)
  return inv(fromStorage(cov, [d, d], 'float64')) as Tensor
}

/** Coordinate k of every point: the last axis sliced and dropped. */
function coordinate(x: Value, k: number): Value {
  return reshape(sliceAxis(x, x.shape.length - 1, k, k + 1), x.shape.slice(0, -1))
}

/** Whether a metric still needs scipy's data-dependent defaults. */
function needsStatistics(metric: DistanceMetric, options: MetricOptions): boolean {
  return (metric === 'seuclidean' && options.v === undefined) || (metric === 'mahalanobis' && options.vi === undefined)
}

/**
 * scipy's data-dependent defaults, filled from the points when not given: seuclidean's `v` is their sample variance
 * per coordinate (ddof 1) and mahalanobis's `vi` the inverse of their sample covariance (`cdist` stacks both inputs,
 * `pdist` uses its one input). Other metrics, and given values, pass through unchanged.
 *
 * @param metric - The metric.
 * @param points - Points `[n, d]` the statistics are taken over.
 * @param options - The options as given.
 * @returns The options with `v` or `vi` filled in where the metric needs them.
 * @example
 * ```ts
 * import { resolveMetricOptions } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(resolveMetricOptions('seuclidean', [[0, 0], [2, 4]]).v) // => [2, 8]
 * resolveMetricOptions('euclidean', [[0, 0], [2, 4]], { p: 2 }) // => { p: 2 }
 * ```
 */
export function resolveMetricOptions(
  metric: DistanceMetric,
  points: TensorLike,
  options: MetricOptions = {},
): MetricOptions {
  if (!needsStatistics(metric, options)) return options
  const [x] = promoteFloat(points) as [Value]
  if (x.shape.length !== 2) throw new OmaiError('shape', 'resolveMetricOptions: points must be [n, d]')
  return metric === 'seuclidean' ? { ...options, v: sampleVariance(x) } : { ...options, vi: inverseCovariance(x) }
}

/**
 * A metric between corresponding points of `a` and `b`, which are `[..., d]` broadcast together with the last axis as
 * the coordinates: rows of equal shape give one distance per row `[n]`, two points `[d]` give a scalar, and `[m, 1, d]`
 * against `[1, n, d]` gives the matrix of {@link cdist}. Continuous metrics are built from operations, so they are
 * differentiable in the points (with zero gradient where a distance is exactly zero); hamming and jaccard compare
 * values and have no derivative. Haversine takes `[latitude, longitude]` in radians on the unit sphere. seuclidean
 * and mahalanobis need `v` and `vi` here ({@link resolveMetricOptions} fills scipy's defaults from the points).
 *
 * @param a - Points `[..., d]`.
 * @param b - Points `[..., d]`, broadcastable against `a`.
 * @param metric - The metric (default euclidean).
 * @param options - Minkowski order, weights, variances or inverse covariance.
 * @returns The distances, the broadcast shape without the last axis.
 * @throws OmaiError `shape` when the coordinate axes differ, `value` when seuclidean or mahalanobis lack their
 *   statistics.
 * @concept distances
 * @example
 * ```ts
 * import { distanceBetween } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(distanceBetween([[0, 0], [1, 1]], [[3, 4], [1, 1]])) // => [5, 0]
 * toArray(distanceBetween([0, 0], [3, 4], 'cityblock')) // => 7
 * ```
 */
export function distanceBetween(
  a: TensorLike,
  b: TensorLike,
  metric: DistanceMetric = 'euclidean',
  options: MetricOptions = {},
): Value {
  const [x, y] = promoteFloat(a, b) as [Value, Value]
  const d = x.shape[x.shape.length - 1]
  if (x.shape.length === 0 || y.shape.length === 0 || d !== y.shape[y.shape.length - 1])
    throw new OmaiError(
      'shape',
      `distanceBetween: the coordinate axes differ, [${x.shape.join(', ')}] against [${y.shape.join(', ')}]`,
    )
  const weights = options.w === undefined ? undefined : (promoteFloat(options.w)[0] as Value)
  const weigh = (v: Value): Value => (weights === undefined ? v : mul(v, weights))
  switch (metric) {
    case 'euclidean':
      return safeSqrt(sum(weigh(square(sub(x, y))), -1))
    case 'sqeuclidean':
      return sum(weigh(square(sub(x, y))), -1)
    case 'cityblock':
      return sum(weigh(abs(sub(x, y))), -1)
    case 'chebyshev':
      return max(weigh(abs(sub(x, y))), -1)
    case 'minkowski': {
      const p = options.p ?? 2
      const s = sum(weigh(pow(abs(sub(x, y)), p)), -1)
      const zero = zeroMask(s, (v) => v === 0)
      return where(zero, 0, pow(where(zero, 1, s), 1 / p))
    }
    case 'seuclidean': {
      if (options.v === undefined)
        throw new OmaiError('value', 'distanceBetween: seuclidean needs the variances v (resolveMetricOptions)')
      const v = promoteFloat(options.v)[0] as Value
      return safeSqrt(sum(div(square(sub(x, y)), v), -1))
    }
    case 'cosine': {
      const dotXy = sum(mul(x, y), -1)
      const nx = safeSqrt(sum(square(x), -1))
      const ny = safeSqrt(sum(square(y), -1))
      return sub(1, safeDivide(dotXy, mul(nx, ny)))
    }
    case 'correlation':
      return distanceBetween(sub(x, mean(x, -1, true)), sub(y, mean(y, -1, true)), 'cosine')
    case 'hamming':
      // Fraction of differing coordinates (on the values, not differentiable).
      return mean(cast(notEqual(x, y), 'float64'), -1)
    case 'jaccard': {
      // Among coordinates where either is non-zero, the fraction that differ (scipy's boolean Jaccard).
      const nx = notEqual(x, 0)
      const ny = notEqual(y, 0)
      const union = cast(sum(logicalOr(nx, ny), -1), 'float64')
      const differ = cast(sum(logicalXor(nx, ny), -1), 'float64')
      return safeDivide(differ, union)
    }
    case 'mahalanobis': {
      if (options.vi === undefined)
        throw new OmaiError(
          'value',
          'distanceBetween: mahalanobis needs the inverse covariance vi (resolveMetricOptions)',
        )
      const vi = promoteFloat(options.vi)[0] as Value
      const diff = sub(x, y)
      return safeSqrt(sum(mul(tensordot(diff, vi, [[-1], [0]]), diff), -1))
    }
    case 'canberra':
      return sum(safeDivide(abs(sub(x, y)), add(abs(x), abs(y))), -1)
    case 'braycurtis':
      return safeDivide(sum(abs(sub(x, y)), -1), sum(abs(add(x, y)), -1))
    case 'haversine': {
      if (d !== 2) throw new OmaiError('shape', 'distanceBetween: haversine needs [latitude, longitude] coordinates')
      const lat1 = coordinate(x, 0)
      const lat2 = coordinate(y, 0)
      const dlat = sub(lat2, lat1)
      const dlon = sub(coordinate(y, 1), coordinate(x, 1))
      const h = add(square(sin(mul(dlat, 0.5))), mul(mul(cos(lat1), cos(lat2)), square(sin(mul(dlon, 0.5)))))
      return mul(arcsin(safeSqrt(minimum(h, 1))), 2)
    }
  }
}

/**
 * A metric parameter as concrete float64 numbers of the given shape; `undefined` when it is traced or has another dtype
 * or shape, so that the broadcast path computes with it (and reports what it rejects).
 */
function concreteParameter(x: TensorLike, shape: readonly number[]): Float64Array | undefined {
  const [v] = promoteFloat(x) as [Value]
  if (!isTensor(v) || v.dtype !== 'float64' || v.shape.length !== shape.length) return undefined
  return v.shape.every((s, i) => s === shape[i]) ? (v.data as Float64Array) : undefined
}

/** Each row minus its mean (the sum from zero over the coordinates, divided by d): the centring of `correlation`. */
function centredRows(x: Float64Array, rows: number, d: number): Float64Array {
  const out = new Float64Array(rows * d)
  for (let i = 0; i < rows; i++) {
    let s = 0
    for (let k = 0; k < d; k++) s += x[i * d + k] as number
    const mu = s / d
    for (let k = 0; k < d; k++) out[i * d + k] = (x[i * d + k] as number) - mu
  }
  return out
}

/** The Euclidean norm of each row, zero where the sum of squares is not positive (as `safeSqrt`). */
function rowNorms(x: Float64Array, rows: number, d: number): Float64Array {
  const out = new Float64Array(rows)
  for (let i = 0; i < rows; i++) {
    let s = 0
    for (let k = 0; k < d; k++) {
      const v = x[i * d + k] as number
      s += v * v
    }
    out[i] = s <= 0 ? 0 : Math.sqrt(s)
  }
  return out
}

/**
 * The matrix of {@link distanceBetween} on `[m, 1, d]` against `[1, n, d]`, computed by a direct loop over the pairs of
 * rows: memory m n instead of the broadcast's temporaries of m n d, and the same arithmetic in the same order (every sum
 * from zero over the coordinates in turn, the same guards at zero), so each value is the broadcast one bit for bit.
 * `undefined` where the loop does not apply and the broadcast path is taken instead: traced points or parameters (their
 * derivatives go through the operations, unchanged), a dtype other than float64, an empty axis, parameters of another
 * shape, options the metric does not read, and the cases the broadcast path rejects.
 */
function pairwiseRows(a: Value, b: Value, metric: DistanceMetric, options: MetricOptions): Tensor | undefined {
  if (!isTensor(a) || !isTensor(b) || a.dtype !== 'float64' || b.dtype !== 'float64') return undefined
  const m = a.shape[0] ?? 0
  const n = b.shape[0] ?? 0
  const d = a.shape[1] ?? 0
  if (m === 0 || n === 0 || d === 0) return undefined
  const weighted =
    metric === 'euclidean' ||
    metric === 'sqeuclidean' ||
    metric === 'cityblock' ||
    metric === 'chebyshev' ||
    metric === 'minkowski'
  const w = options.w === undefined || !weighted ? undefined : concreteParameter(options.w, [d])
  if (options.w !== undefined && w === undefined) return undefined
  const x = a.data as Float64Array
  const y = b.data as Float64Array
  const out = new Float64Array(m * n)
  switch (metric) {
    case 'euclidean':
    case 'sqeuclidean':
    case 'seuclidean': {
      // sum((x - y)^2 w) or sum((x - y)^2 / v), then the root above zero.
      const v = metric === 'seuclidean' && options.v !== undefined ? concreteParameter(options.v, [d]) : undefined
      if (metric === 'seuclidean' && v === undefined) return undefined
      const root = metric !== 'sqeuclidean'
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let s = 0
          if (v !== undefined)
            for (let k = 0; k < d; k++) {
              const t = (x[ai + k] as number) - (y[bj + k] as number)
              s += (t * t) / (v[k] as number)
            }
          else if (w !== undefined)
            for (let k = 0; k < d; k++) {
              const t = (x[ai + k] as number) - (y[bj + k] as number)
              s += t * t * (w[k] as number)
            }
          else
            for (let k = 0; k < d; k++) {
              const t = (x[ai + k] as number) - (y[bj + k] as number)
              s += t * t
            }
          out[i * n + j] = root ? (s <= 0 ? 0 : Math.sqrt(s)) : s
        }
      }
      break
    }
    case 'cityblock':
      // sum(|x - y| w) from zero.
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let s = 0
          if (w === undefined) for (let k = 0; k < d; k++) s += Math.abs((x[ai + k] as number) - (y[bj + k] as number))
          else
            for (let k = 0; k < d; k++) s += Math.abs((x[ai + k] as number) - (y[bj + k] as number)) * (w[k] as number)
          out[i * n + j] = s
        }
      }
      break
    case 'chebyshev':
      // The largest |x - y| w from -Infinity (the maximum is order-free: NaN wins, +0 beats -0).
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let s = Number.NEGATIVE_INFINITY
          for (let k = 0; k < d; k++) {
            const t = Math.abs((x[ai + k] as number) - (y[bj + k] as number))
            s = Math.max(s, w === undefined ? t : t * (w[k] as number))
          }
          out[i * n + j] = s
        }
      }
      break
    case 'minkowski': {
      // sum(|x - y|^p w)^(1/p), zero for a zero sum. With p and 1/p finite and non-zero, `**` is the tensor power
      // exactly (its C99 cases, 1^NaN and (-1)^Infinity, need a NaN or infinite exponent); any other p takes the broadcast.
      const p = options.p ?? 2
      const inverse = 1 / p
      if (!Number.isFinite(p) || p === 0 || !Number.isFinite(inverse) || inverse === 0) return undefined
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let s = 0
          for (let k = 0; k < d; k++) {
            const q = Math.abs((x[ai + k] as number) - (y[bj + k] as number)) ** p
            s += w === undefined ? q : q * (w[k] as number)
          }
          out[i * n + j] = s === 0 ? 0 : s ** inverse
        }
      }
      break
    }
    case 'cosine':
    case 'correlation': {
      // 1 - x . y / (|x| |y|), zero quotient where the product of the norms is zero; correlation centres each row first.
      const xs = metric === 'correlation' ? centredRows(x, m, d) : x
      const ys = metric === 'correlation' ? centredRows(y, n, d) : y
      const nx = rowNorms(xs, m, d)
      const ny = rowNorms(ys, n, d)
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let dot = 0
          for (let k = 0; k < d; k++) dot += (xs[ai + k] as number) * (ys[bj + k] as number)
          const norms = (nx[i] as number) * (ny[j] as number)
          out[i * n + j] = 1 - (norms === 0 ? 0 : dot / norms)
        }
      }
      break
    }
    case 'hamming':
      // The count of differing coordinates over d.
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let differ = 0
          for (let k = 0; k < d; k++) differ += (x[ai + k] as number) !== (y[bj + k] as number) ? 1 : 0
          out[i * n + j] = differ / d
        }
      }
      break
    case 'jaccard':
      // The count of coordinates non-zero in one only over the count non-zero in either (zero when none is).
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let differ = 0
          let union = 0
          for (let k = 0; k < d; k++) {
            const u = (x[ai + k] as number) !== 0
            const v = (y[bj + k] as number) !== 0
            union += u || v ? 1 : 0
            differ += u !== v ? 1 : 0
          }
          out[i * n + j] = union === 0 ? 0 : differ / union
        }
      }
      break
    case 'mahalanobis': {
      // sqrt(sum_l (sum_k diff_k vi_kl) diff_l) above zero: the matrix product row by row from zero, as `tensordot`.
      const vi = options.vi === undefined ? undefined : concreteParameter(options.vi, [d, d])
      if (vi === undefined) return undefined
      const diff = new Float64Array(d)
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          for (let k = 0; k < d; k++) diff[k] = (x[ai + k] as number) - (y[bj + k] as number)
          let s = 0
          for (let l = 0; l < d; l++) {
            let u = 0
            for (let k = 0; k < d; k++) u += (diff[k] as number) * (vi[k * d + l] as number)
            s += u * (diff[l] as number)
          }
          out[i * n + j] = s <= 0 ? 0 : Math.sqrt(s)
        }
      }
      break
    }
    case 'canberra':
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let s = 0
          for (let k = 0; k < d; k++) {
            const u = x[ai + k] as number
            const v = y[bj + k] as number
            const den = Math.abs(u) + Math.abs(v)
            s += den === 0 ? 0 : Math.abs(u - v) / den
          }
          out[i * n + j] = s
        }
      }
      break
    case 'braycurtis':
      for (let i = 0; i < m; i++) {
        const ai = i * d
        for (let j = 0; j < n; j++) {
          const bj = j * d
          let num = 0
          let den = 0
          for (let k = 0; k < d; k++) {
            const u = x[ai + k] as number
            const v = y[bj + k] as number
            num += Math.abs(u - v)
            den += Math.abs(u + v)
          }
          out[i * n + j] = den === 0 ? 0 : num / den
        }
      }
      break
    case 'haversine': {
      if (d !== 2) return undefined
      // The cosines of the latitudes, once per row.
      const cx = new Float64Array(m)
      const cy = new Float64Array(n)
      for (let i = 0; i < m; i++) cx[i] = Math.cos(x[2 * i] as number)
      for (let j = 0; j < n; j++) cy[j] = Math.cos(y[2 * j] as number)
      for (let i = 0; i < m; i++) {
        const lat1 = x[2 * i] as number
        const lon1 = x[2 * i + 1] as number
        for (let j = 0; j < n; j++) {
          const sinLat = Math.sin(((y[2 * j] as number) - lat1) * 0.5)
          const sinLon = Math.sin(((y[2 * j + 1] as number) - lon1) * 0.5)
          const h = sinLat * sinLat + (cx[i] as number) * (cy[j] as number) * (sinLon * sinLon)
          const r = Math.min(h, 1)
          out[i * n + j] = Math.asin(r <= 0 ? 0 : Math.sqrt(r)) * 2
        }
      }
      break
    }
  }
  return fromStorage(out, [m, n], 'float64')
}

/**
 * Distances between each row of XA and each row of XB (scipy.spatial.distance.cdist), for the metrics of scipy plus
 * haversine (rows of [latitude, longitude] in radians, unit sphere): {@link distanceBetween} on `[m, 1, d]` against
 * `[1, n, d]`, with seuclidean's variances and mahalanobis's inverse covariance defaulting to the statistics of both
 * inputs stacked, as scipy. Concrete float64 points are compared row against row by a direct loop (memory m n, not the
 * broadcast's m n d), with the broadcast's values bit for bit; traced points take the broadcast, so continuous metrics
 * are differentiable in the points.
 *
 * @param xa - Points `[m, d]`.
 * @param xb - Points `[n, d]`.
 * @param metric - The metric (default euclidean).
 * @param options - Minkowski order, weights, variances or inverse covariance.
 * @returns Distances `[m, n]`.
 * @concept distances
 * @index function Pairwise distances between two sets of points, scipy metrics.
 * @example
 * ```ts
 * import { cdist } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(cdist([[0, 0]], [[3, 4], [1, 0]])) // => [[5, 1]]
 * ```
 */
export function cdist(
  xa: TensorLike,
  xb: TensorLike,
  metric: DistanceMetric = 'euclidean',
  options: MetricOptions = {},
): Value {
  const [a, b] = promoteFloat(xa, xb) as [Value, Value]
  if (a.shape.length !== 2 || b.shape.length !== 2 || a.shape[1] !== b.shape[1])
    throw new OmaiError('shape', 'cdist: inputs must be [m, d] and [n, d]')
  const d = a.shape[1] ?? 0
  const resolved = needsStatistics(metric, options) ? resolveMetricOptions(metric, concat([a, b], 0), options) : options
  return (
    pairwiseRows(a, b, metric, resolved) ??
    distanceBetween(reshape(a, [-1, 1, d]), reshape(b, [1, -1, d]), metric, resolved)
  )
}

/**
 * Distances between all pairs of rows, condensed (scipy.spatial.distance.pdist): the upper triangle row by row,
 * n (n - 1) / 2 entries.
 *
 * @param x - Points `[n, d]`.
 * @param metric - The metric (default euclidean).
 * @param options - Metric parameters (seuclidean and mahalanobis default to the statistics of x, as scipy).
 * @returns The condensed distances.
 * @example
 * ```ts
 * import { pdist } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(pdist([[0, 0], [3, 4], [6, 8]])) // => [5, 10, 5]
 * ```
 */
export function pdist(x: TensorLike, metric: DistanceMetric = 'euclidean', options: MetricOptions = {}): Value {
  const [v] = promoteFloat(x) as [Value]
  const n = v.shape[0] ?? 0
  const full = reshape(cdist(v, v, metric, resolveMetricOptions(metric, v, options)), [-1])
  const idx: number[] = []
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) idx.push(i * n + j)
  return take(full, fromStorage(Int32Array.from(idx), [idx.length], 'int32'), 0)
}

/**
 * Convert between condensed and square distance matrices (scipy.spatial.distance.squareform).
 *
 * @param d - A condensed vector or a symmetric square matrix with zero diagonal.
 * @returns The other form.
 * @example
 * ```ts
 * import { squareform } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(squareform([5, 10, 5])) // => [[0, 5, 10], [5, 0, 5], [10, 5, 0]]
 * ```
 */
export function squareform(d: TensorLike): Value {
  const [v] = promoteFloat(d) as [Value]
  if (v.shape.length === 1) {
    const len = v.shape[0] ?? 0
    const n = (1 + Math.sqrt(1 + 8 * len)) / 2
    if (!Number.isInteger(n)) throw new OmaiError('shape', 'squareform: the length is not n (n - 1) / 2')
    // Gather from [0, d_0, d_1, ...] with index 0 on the diagonal.
    const idx = new Int32Array(n * n)
    let k = 1
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        idx[i * n + j] = k
        idx[j * n + i] = k
        k++
      }
    }
    const padded = concat([mul(sliceAxis(v, 0, 0, Math.min(1, len)), 0), v], 0)
    const source = len === 0 ? fromStorage(new Float64Array(1), [1], 'float64') : padded
    return reshape(take(source, fromStorage(idx, [n * n], 'int32'), 0), [n, n])
  }
  const n = v.shape[0] ?? 0
  if (v.shape.length !== 2 || v.shape[1] !== n)
    throw new OmaiError('shape', 'squareform: expected a vector or a square matrix')
  const idx: number[] = []
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) idx.push(i * n + j)
  return take(reshape(v, [-1]), fromStorage(Int32Array.from(idx), [idx.length], 'int32'), 0)
}

/** A distance between two points stored at offsets of flat arrays (for trees and indexes iterating on numbers). */
export type PointDistance = (a: ArrayLike<number>, ia: number, b: ArrayLike<number>, ib: number) => number

/** Metrics satisfying the triangle inequality (usable by ball and vantage-point trees). */
export const TRUE_METRICS: ReadonlySet<DistanceMetric> = new Set<DistanceMetric>([
  'euclidean',
  'cityblock',
  'chebyshev',
  'minkowski',
  'seuclidean',
  'mahalanobis',
  'canberra',
  'hamming',
  'jaccard',
  'haversine',
])

/**
 * The scalar form of a metric on number arrays: d(a[ia .. ia + dim], b[ib .. ib + dim]), the same values as
 * {@link cdist} (seuclidean and mahalanobis need explicit v and vi here).
 *
 * @param metric - The metric.
 * @param dim - The dimension.
 * @param options - Minkowski order, weights, variances or inverse covariance.
 * @returns The distance function.
 * @example
 * ```ts
 * import { metricFunction } from 'omai-engine/numerics/geometry'
 * metricFunction('cityblock', 2)([0, 0, 1, 2], 0, [0, 0, 1, 2], 2) // => 3
 * ```
 */
export function metricFunction(metric: DistanceMetric, dim: number, options: MetricOptions = {}): PointDistance {
  const w = options.w === undefined ? undefined : toFlat(primalOf(promoteFloat(options.w)[0] as Value))
  const weight = (k: number): number => (w === undefined ? 1 : (w[k] ?? 1))
  switch (metric) {
    case 'euclidean':
    case 'sqeuclidean': {
      const squared = metric === 'sqeuclidean'
      return (a, ia, b, ib) => {
        let s = 0
        for (let k = 0; k < dim; k++) s += weight(k) * ((a[ia + k] ?? 0) - (b[ib + k] ?? 0)) ** 2
        return squared ? s : Math.sqrt(s)
      }
    }
    case 'cityblock':
      return (a, ia, b, ib) => {
        let s = 0
        for (let k = 0; k < dim; k++) s += weight(k) * Math.abs((a[ia + k] ?? 0) - (b[ib + k] ?? 0))
        return s
      }
    case 'chebyshev':
      return (a, ia, b, ib) => {
        let s = 0
        for (let k = 0; k < dim; k++) s = Math.max(s, weight(k) * Math.abs((a[ia + k] ?? 0) - (b[ib + k] ?? 0)))
        return s
      }
    case 'minkowski': {
      const p = options.p ?? 2
      return (a, ia, b, ib) => {
        let s = 0
        for (let k = 0; k < dim; k++) s += weight(k) * Math.abs((a[ia + k] ?? 0) - (b[ib + k] ?? 0)) ** p
        return s ** (1 / p)
      }
    }
    case 'seuclidean': {
      if (options.v === undefined) throw new OmaiError('value', 'metricFunction: seuclidean needs the variances v')
      const v = toFlat(primalOf(promoteFloat(options.v)[0] as Value))
      return (a, ia, b, ib) => {
        let s = 0
        for (let k = 0; k < dim; k++) s += ((a[ia + k] ?? 0) - (b[ib + k] ?? 0)) ** 2 / (v[k] ?? 1)
        return Math.sqrt(s)
      }
    }
    case 'mahalanobis': {
      if (options.vi === undefined)
        throw new OmaiError('value', 'metricFunction: mahalanobis needs the inverse covariance vi')
      const vi = toFlat(primalOf(promoteFloat(options.vi)[0] as Value))
      return (a, ia, b, ib) => {
        let s = 0
        for (let j = 0; j < dim; j++) {
          const dj = (a[ia + j] ?? 0) - (b[ib + j] ?? 0)
          for (let k = 0; k < dim; k++) s += dj * (vi[j * dim + k] ?? 0) * ((a[ia + k] ?? 0) - (b[ib + k] ?? 0))
        }
        return Math.sqrt(Math.max(0, s))
      }
    }
    case 'cosine':
    case 'correlation':
      return (a, ia, b, ib) => {
        let ma = 0
        let mb = 0
        if (metric === 'correlation') {
          for (let k = 0; k < dim; k++) {
            ma += (a[ia + k] ?? 0) / dim
            mb += (b[ib + k] ?? 0) / dim
          }
        }
        let dotAb = 0
        let na = 0
        let nb = 0
        for (let k = 0; k < dim; k++) {
          const x = (a[ia + k] ?? 0) - ma
          const y = (b[ib + k] ?? 0) - mb
          dotAb += x * y
          na += x * x
          nb += y * y
        }
        return na === 0 || nb === 0 ? 1 : 1 - dotAb / Math.sqrt(na * nb)
      }
    case 'hamming':
      return (a, ia, b, ib) => {
        let s = 0
        for (let k = 0; k < dim; k++) if ((a[ia + k] ?? 0) !== (b[ib + k] ?? 0)) s++
        return s / dim
      }
    case 'jaccard':
      return (a, ia, b, ib) => {
        let union = 0
        let differ = 0
        for (let k = 0; k < dim; k++) {
          const x = (a[ia + k] ?? 0) !== 0
          const y = (b[ib + k] ?? 0) !== 0
          if (x || y) union++
          if (x !== y) differ++
        }
        return union === 0 ? 0 : differ / union
      }
    case 'canberra':
      return (a, ia, b, ib) => {
        let s = 0
        for (let k = 0; k < dim; k++) {
          const x = a[ia + k] ?? 0
          const y = b[ib + k] ?? 0
          const den = Math.abs(x) + Math.abs(y)
          if (den > 0) s += Math.abs(x - y) / den
        }
        return s
      }
    case 'braycurtis':
      return (a, ia, b, ib) => {
        let num = 0
        let den = 0
        for (let k = 0; k < dim; k++) {
          num += Math.abs((a[ia + k] ?? 0) - (b[ib + k] ?? 0))
          den += Math.abs((a[ia + k] ?? 0) + (b[ib + k] ?? 0))
        }
        return den === 0 ? 0 : num / den
      }
    case 'haversine':
      return (a, ia, b, ib) => {
        const lat1 = a[ia] ?? 0
        const lat2 = b[ib] ?? 0
        const h =
          Math.sin((lat2 - lat1) / 2) ** 2 +
          Math.cos(lat1) * Math.cos(lat2) * Math.sin(((b[ib + 1] ?? 0) - (a[ia + 1] ?? 0)) / 2) ** 2
        return 2 * Math.asin(Math.sqrt(Math.min(1, h)))
      }
  }
}
