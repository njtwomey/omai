/**
 * The direct loops behind `cdist` for concrete float64 points: every pair of rows compared by one loop over the
 * coordinates, with memory m n instead of the broadcast's m n d and the broadcast's arithmetic in the same order, so each
 * value is the broadcast one bit for bit. Private to `numerics/geometry`; `_pairwise.ts` runs the same kernels as the
 * forward pass of the primitive that serves traced points.
 */

import { fromStorage, isTensor, promoteFloat, type Tensor, type TensorLike, type Value } from '../../tensor/index.ts'
import type { DistanceMetric, MetricOptions } from './distances.ts'

/**
 * A metric parameter as concrete float64 numbers of the given shape; `undefined` when it is traced or has another dtype
 * or shape, so that the broadcast path computes with it (and reports what it rejects).
 */
export function concreteParameter(x: TensorLike, shape: readonly number[]): Float64Array | undefined {
  const [v] = promoteFloat(x) as [Value]
  if (!isTensor(v) || v.dtype !== 'float64' || v.shape.length !== shape.length) return undefined
  return v.shape.every((s, i) => s === shape[i]) ? (v.data as Float64Array) : undefined
}

/** Each row minus its mean (the sum from zero over the coordinates, divided by d): the centring of `correlation`. */
export function centredRows(x: Float64Array, rows: number, d: number): Float64Array {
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
export function rowNorms(x: Float64Array, rows: number, d: number): Float64Array {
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
export function pairwiseRows(a: Value, b: Value, metric: DistanceMetric, options: MetricOptions): Tensor | undefined {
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
