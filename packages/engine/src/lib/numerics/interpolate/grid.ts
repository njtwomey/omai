/**
 * Interpolation on grids and of scattered data, numpy and scipy.interpolate style: `interp` (piecewise linear),
 * `interp1d` with nearest, previous, next and spline kinds, `regularGridInterpolator` for rectilinear grids in any
 * dimension, and `griddata` for scattered sites (nearest, Delaunay-linear and natural-neighbour), all linear in the
 * data values.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  bind1,
  concat,
  concreteOrThrow,
  definePrimitive,
  expandDims,
  fromStorage,
  isTraced,
  type MaybeZero,
  matmul,
  mul,
  neg,
  type Primitive,
  primalOf,
  promoteFloat,
  reshape,
  segmentSum,
  sizeOf,
  sliceAxis,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
} from '../../tensor/index.ts'
import { barycentricCoordinates, delaunay, type Point2 } from '../geometry/index.ts'
import { naturalNeighbourWeights } from './scattered.ts'
import { type BSpline, makeInterpSpline } from './splines.ts'

function axisPoints(x: TensorLike, name: string): number[] {
  const xs = toFlat(concreteOrThrow(promoteFloat(x)[0] as Tensor, name))
  for (let i = 1; i < xs.length; i++) {
    if (!((xs[i] ?? 0) > (xs[i - 1] ?? 0))) throw new OmaiError('value', `${name}: points must be strictly increasing`)
  }
  return xs
}

/** The interval index i with x_i <= v < x_{i+1}, clamped to [0, n - 2]. */
function interval(xs: readonly number[], v: number): number {
  let lo = 0
  let hi = xs.length - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (v >= (xs[mid] ?? 0)) lo = mid
    else hi = mid
  }
  return lo
}

/**
 * {@link interval} trying the interval `guess` and the one after it first (numpy's search with a guess): O(1) a query
 * when the queries are sorted. For knots in non-decreasing order the interval holding v is unique, so the answer is that of
 * the bisection; elsewhere the bisection is used.
 */
function intervalFrom(xs: readonly number[], v: number, guess: number): number {
  if ((xs[guess] ?? 0) <= v) {
    if (v < (xs[guess + 1] ?? 0)) return guess
    // v is at or past x_{guess+1}: the next interval.
    if (guess + 2 < xs.length && v < (xs[guess + 2] ?? 0)) return guess + 1
  }
  return interval(xs, v)
}

/** Whether every knot is at or above the one before it (false with a NaN). */
function nonDecreasing(xs: readonly number[]): boolean {
  for (let i = 1; i < xs.length; i++) if (!((xs[i] ?? 0) >= (xs[i - 1] ?? 0))) return false
  return true
}

/** The knots of {@link linearPrimitive}, and whether they are in non-decreasing order. */
interface LinearParams {
  readonly xs: readonly number[]
  readonly sorted: boolean
}

/**
 * Where each query sits: the interval i_r (x_i <= q_r < x_{i+1}, clamped to [0, n - 2]) by bisection, its ends i_r and
 * i_r + 1 (`lower`, `upper`, and `pairs` with both for each query in turn), its left knot and the reciprocal of its
 * width, as the dense weights computed them.
 */
function locate(
  xs: readonly number[],
  sorted: boolean,
  qp: ArrayLike<number>,
): {
  readonly lower: Tensor
  readonly upper: Tensor
  readonly pairs: Tensor
  readonly starts: Tensor
  readonly inverse: Tensor
} {
  const m = qp.length
  const lower = new Int32Array(m)
  const upper = new Int32Array(m)
  const pairs = new Int32Array(2 * m)
  const starts = new Float64Array(m)
  const inverse = new Float64Array(m)
  let i = 0
  for (let r = 0; r < m; r++) {
    i = sorted ? intervalFrom(xs, qp[r] as number, i) : interval(xs, qp[r] as number)
    lower[r] = i
    upper[r] = i + 1
    pairs[2 * r] = i
    pairs[2 * r + 1] = i + 1
    starts[r] = xs[i] ?? 0
    inverse[r] = 1 / ((xs[i + 1] ?? 0) - (xs[i] ?? 0))
  }
  return {
    lower: fromStorage(lower, [m], 'int32'),
    upper: fromStorage(upper, [m], 'int32'),
    pairs: fromStorage(pairs, [2 * m], 'int32'),
    starts: fromStorage(starts, [m], 'float64'),
    inverse: fromStorage(inverse, [m], 'float64'),
  }
}

/**
 * numpy.interp's value at v in [x_0, x_{n-1}] when a or b, the data at the ends of its interval i, is not finite: the
 * data value at a knot, otherwise the slope form from the left end and, if that is NaN, from the right end.
 */
function nonFiniteValue(xs: readonly number[], i: number, v: number, a: number, b: number): number {
  if (v === xs[xs.length - 1]) return b
  if (v === xs[i]) return a
  const slope = (b - a) / ((xs[i + 1] ?? 0) - (xs[i] ?? 0))
  let y = slope * (v - (xs[i] ?? 0)) + a
  if (Number.isNaN(y)) {
    y = slope * (v - (xs[i + 1] ?? 0)) + b
    if (Number.isNaN(y) && a === b) y = a
  }
  return y
}

/**
 * Piecewise-linear interpolation of data `[n]` or `[n, w]` (along axis 0) at queries `[m]` on the knots `xs`, extending
 * the end pieces outside them. Each value is (0 + (1 - t) a) + t b, with a and b the data at the ends of the query's
 * interval and t = (q - x_i) (1 / (x_{i+1} - x_i)): the arithmetic of the dense hat-function weights times the data
 * that this replaced (bit for bit, without the O(m n) weights or their 0 x Infinity), in O(m log n). Where a or b is not
 * finite inside the knots the value is numpy's ({@link nonFiniteValue}). The rules repeat the arithmetic of the dense
 * product's derivatives, so gradients are unchanged too.
 */
const linearPrimitive: Primitive<LinearParams> = definePrimitive<LinearParams>({
  name: 'interpLinear',
  abstractEval: ([q, f], _p) => [
    {
      shape: f?.shape.length === 1 ? [q?.shape[0] ?? 0] : [q?.shape[0] ?? 0, f?.shape[1] ?? 1],
      dtype: 'float64',
    },
  ],
  impl: ([q, f], { xs, sorted }) => {
    const qd = (q as Tensor).data
    const fd = (f as Tensor).data
    const n = xs.length
    const m = qd.length
    const w = (f as Tensor).shape.length === 1 ? 1 : ((f as Tensor).shape[1] ?? 1)
    const out = new Float64Array(m * w)
    const first = xs[0] ?? 0
    const last = xs[n - 1] ?? 0
    let i = 0
    for (let r = 0; r < m; r++) {
      const v = qd[r] as number
      if (n === 1) {
        for (let c = 0; c < w; c++) out[r * w + c] = 0 + (fd[c] as number)
        continue
      }
      i = sorted ? intervalFrom(xs, v, i) : interval(xs, v)
      const t = (v - (xs[i] ?? 0)) * (1 / ((xs[i + 1] ?? 0) - (xs[i] ?? 0)))
      const s = 1 - t
      const inside = v >= first && v <= last
      for (let c = 0; c < w; c++) {
        const a = fd[i * w + c] as number
        const b = fd[(i + 1) * w + c] as number
        let y = 0
        y += s * a
        y += t * b
        out[r * w + c] = inside && !(Number.isFinite(a) && Number.isFinite(b)) ? nonFiniteValue(xs, i, v, a, b) : y
      }
    }
    return [fromStorage(out, (f as Tensor).shape.length === 1 ? [m] : [m, w], 'float64')]
  },
  // The dense form's tangent: ((0 + (-t') a) + t' b) for the query tangent (t' = q' / (x_{i+1} - x_i)), plus the
  // interpolant of the data tangent.
  jvp: ([q, f], [tq, tf], params) => {
    const qv = q as Value
    const fv = f as Value
    const n = params.xs.length
    let dq: MaybeZero = null
    if (tq !== null && tq !== undefined && n > 1) {
      const { lower, upper, inverse } = locate(params.xs, params.sorted, primalOf(qv).data)
      const m = qv.shape[0] ?? 0
      const f2 = reshape(fv, [n, -1])
      const dt = reshape(mul(tq, inverse), [m, 1])
      const y = add(add(mul(neg(dt), take(f2, lower, 0)), 0), mul(dt, take(f2, upper, 0)))
      dq = fv.shape.length === 1 ? reshape(y, [m]) : y
    }
    const df = tf === null || tf === undefined ? null : bind1(linearPrimitive, [qv, tf], params)
    return [dq === null ? df : df === null ? dq : add(dq, df)]
  },
  // The dense form's cotangents: for the queries ((0 + sum_c g b) - (0 + sum_c g a)) / (x_{i+1} - x_i), and for the
  // data (1 - t) g and t g added into rows i and i + 1, query by query from zero.
  vjp: ([g], [q, f], { xs, sorted }, _outputs, needs) => {
    if (g === null || g === undefined) return [null, null]
    const qv = q as Value
    const fv = f as Value
    const n = xs.length
    const m = qv.shape[0] ?? 0
    const g2 = reshape(g, [m, -1])
    const { lower, upper, pairs, starts, inverse } = locate(xs, sorted, primalOf(qv).data)
    let dq: MaybeZero = null
    if (needs?.[0] !== false && n > 1) {
      const f2 = reshape(fv, [n, -1])
      const ga = sum(mul(g2, take(f2, lower, 0)), 1)
      const gb = sum(mul(g2, take(f2, upper, 0)), 1)
      dq = mul(sub(gb, ga), inverse)
    }
    let df: MaybeZero = null
    if (needs?.[1] !== false) {
      if (n === 1) df = reshape(segmentSum(g2, fromStorage(new Int32Array(m), [m], 'int32'), 1), fv.shape)
      else {
        const t = reshape(mul(sub(qv, starts), inverse), [m, 1])
        const halves = [expandDims(mul(sub(1, t), g2), 1), expandDims(mul(t, g2), 1)]
        df = reshape(segmentSum(reshape(concat(halves, 1), [2 * m, -1]), pairs, n), fv.shape)
      }
    }
    return [dq, df]
  },
})

/** Interpolation methods along one axis: weights `[q, n]` that are linear in the data. */
export type GridMethod =
  | 'linear'
  | 'nearest'
  | 'previous'
  | 'next'
  | 'zero'
  | 'slinear'
  | 'quadratic'
  | 'cubic'
  | 'quintic'

const SPLINE_DEGREE: Partial<Record<GridMethod, number>> = { zero: 0, slinear: 1, quadratic: 2, cubic: 3, quintic: 5 }

/**
 * The weights of one-dimensional interpolation at query points, `[q, n]`: row r holds the coefficients of the data in the
 * interpolant at q_r (hat functions for linear, indicators for nearest, cardinal splines otherwise). Linear and spline
 * weights are differentiable in the query points. Used where every weight is needed (the axes of
 * {@link regularGridInterpolator}); {@link interp} and {@link interp1d} gather the data (linear, nearest, previous and
 * next) or evaluate one fitted spline (the spline kinds), in O(m) memory, not O(m n).
 */
function axisWeights(xs: readonly number[], q: Value, method: Exclude<GridMethod, 'previous' | 'next'>): Value {
  const n = xs.length
  const qp = toFlat(primalOf(q))
  const m = qp.length
  const degree = SPLINE_DEGREE[method]
  if (degree !== undefined) {
    if (n <= degree) throw new OmaiError('value', `${method} interpolation needs more than ${degree} points per axis`)
    const identity = new Float64Array(n * n)
    for (let i = 0; i < n; i++) identity[i * n + i] = 1
    return reshape(makeInterpSpline(xs, fromStorage(identity, [n, n], 'float64'), degree).evaluate(q), [m, n])
  }
  if (method === 'linear') {
    const left = new Float64Array(m * n)
    const right = new Float64Array(m * n)
    const starts = new Float64Array(m)
    const inverse = new Float64Array(m)
    qp.forEach((v, r) => {
      const i = n === 1 ? 0 : interval(xs, v)
      left[r * n + i] = 1
      if (n > 1) {
        right[r * n + i + 1] = 1
        starts[r] = xs[i] ?? 0
        inverse[r] = 1 / ((xs[i + 1] ?? 0) - (xs[i] ?? 0))
      }
    })
    if (n === 1) return fromStorage(left, [m, n], 'float64')
    const t = reshape(
      mul(sub(reshape(q, [m]), fromStorage(starts, [m], 'float64')), fromStorage(inverse, [m], 'float64')),
      [m, 1],
    )
    return add(mul(fromStorage(left, [m, n], 'float64'), sub(1, t)), mul(fromStorage(right, [m, n], 'float64'), t))
  }
  const w = new Float64Array(m * n)
  qp.forEach((v, r) => {
    w[r * n + pick(xs, v, 'nearest')] = 1
  })
  return fromStorage(w, [m, n], 'float64')
}

/**
 * The knot whose value nearest, previous and next interpolation take at v: the nearer end of the interval holding v
 * (halfway points round down, as scipy's interp1d 'nearest'), the last knot at or below v (the first when there is none)
 * and the first knot at or above v (the last when there is none).
 */
function pick(xs: readonly number[], v: number, method: 'nearest' | 'previous' | 'next'): number {
  const n = xs.length
  if (n === 1) return 0
  if (method === 'nearest') {
    const i = interval(xs, v)
    return v - (xs[i] ?? 0) <= (xs[i + 1] ?? 0) - v ? i : i + 1
  }
  if (method === 'previous') return v >= (xs[n - 1] ?? 0) ? n - 1 : interval(xs, v)
  // The first knot at or above v by bisection (n - 1 when every knot is below v, or v is NaN).
  let lo = 0
  let hi = n - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if ((xs[mid] ?? 0) >= v) hi = mid
    else lo = mid + 1
  }
  return lo
}

/**
 * Piecewise-linear interpolation of 1-D data (numpy.interp): values outside the range are fp[0] and fp[-1] (or
 * `left` and `right`), and with a period the coordinates wrap. Differentiable in x and fp. Each query's interval is
 * found by bisection (O(m log n) time, O(m) memory), and a value of fp that is not finite reaches only the queries
 * whose interval uses it, as in numpy.
 *
 * @param x - Query points.
 * @param xp - Increasing data coordinates.
 * @param fp - Data values.
 * @param options - Values beyond the ends and an optional period.
 * @returns Interpolated values, the shape of x.
 * @example
 * ```ts
 * import { interp } from 'omai-engine/numerics/interpolate'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(interp([-1, 0.5, 1.5, 9], [0, 1, 2], [10, 20, 0])) // => [10, 15, 10, 0]
 * ```
 */
export function interp(
  x: TensorLike,
  xp: TensorLike,
  fp: TensorLike,
  options: { readonly left?: number; readonly right?: number; readonly period?: number } = {},
): Value {
  const [q] = promoteFloat(x) as [Value]
  const [f] = promoteFloat(fp) as [Value]
  let xs = toFlat(concreteOrThrow(promoteFloat(xp)[0] as Tensor, 'interp'))
  if (xs.length === 0 || f.shape.length !== 1 || f.shape[0] !== xs.length)
    throw new OmaiError('shape', 'interp: xp and fp must be non-empty vectors of the same length')
  let fv = f
  let qf = reshape(q, [-1])
  if (options.period !== undefined) {
    // Wrap the data into [0, period), sort it, and pad one period-shifted point at each end.
    const period = options.period
    const wrapped = xs.map((v) => ((v % period) + period) % period)
    const order = wrapped.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v)
    const idx = order.map((o) => o.i)
    // The data in that order with the last before and the first after (copies: concrete data are gathered directly).
    const picks = [idx[idx.length - 1] ?? 0, ...idx, idx[0] ?? 0]
    xs = [(order[order.length - 1]?.v ?? 0) - period, ...order.map((o) => o.v), (order[0]?.v ?? 0) + period]
    if (isTraced(f))
      fv = reshape(
        concat(
          picks.map((i) => sliceAxis(f, 0, i, i + 1)),
          0,
        ),
        [-1],
      )
    else {
      const fd = f.data
      fv = fromStorage(
        Float64Array.from(picks, (i) => fd[i] as number),
        [picks.length],
        'float64',
      )
    }
    const qp = primalOf(qf).data
    const shift = new Float64Array(qp.length)
    for (let r = 0; r < qp.length; r++) shift[r] = -Math.floor((qp[r] as number) / period) * period
    qf = add(qf, fromStorage(shift, [qp.length], 'float64'))
  }
  let out: Value = bind1(linearPrimitive, [qf, fv], { xs, sorted: nonDecreasing(xs) })
  if (options.period === undefined) {
    const qp = primalOf(qf).data
    const m = qp.length
    const lo = xs[0] ?? 0
    const hi = xs[xs.length - 1] ?? 0
    const below = new Uint8Array(m)
    const above = new Uint8Array(m)
    let anyBelow = false
    let anyAbove = false
    for (let r = 0; r < m; r++) {
      const v = qp[r] as number
      if (v < lo) {
        below[r] = 1
        anyBelow = true
      }
      if (v > hi) {
        above[r] = 1
        anyAbove = true
      }
    }
    const at = (i: number): Value => reshape(sliceAxis(fv, 0, i, i + 1), [])
    if (anyBelow) out = where(fromStorage(below, [m], 'bool'), options.left ?? at(0), out)
    if (anyAbove) out = where(fromStorage(above, [m], 'bool'), options.right ?? at(xs.length - 1), out)
  }
  return reshape(out, q.shape)
}

/** Options of {@link interp1d}. */
export interface Interp1dOptions {
  readonly kind?: GridMethod
  /** Raise outside the data range (default true unless a fill value is given). */
  readonly boundsError?: boolean
  /** The value outside the range (default NaN), or `extrapolate`. */
  readonly fillValue?: number | 'extrapolate'
}

/**
 * One-dimensional interpolation of several kinds (scipy.interpolate.interp1d): linear, nearest, previous, next, and
 * splines of degree 0 (`zero`), 1 (`slinear`), 2 (`quadratic`), 3 (`cubic`) and 5. Values are linear in y along axis 0.
 * Linear, nearest, previous and next read the data at each query's interval (O(m log n)); inside the data range a
 * value that is not finite reaches only the queries that use it (numpy's rule for linear interpolation). The spline
 * kinds fit one spline to the data once, at the first query (a banded system, O(n k^2) time, O(n k) memory), and
 * evaluate it at each query (O(m (log n + k^2))); a column of y with a value that is not finite is NaN everywhere. A NaN
 * query is never outside the data range: nearest, previous and next take the last value (as scipy), linear and the
 * splines of degree 1 and up give NaN.
 *
 * @param x - Increasing coordinates `[n]`.
 * @param y - Values `[n, ...]`.
 * @param options - Kind, bounds handling and fill value.
 * @returns The interpolating function.
 * @index function 1-D interpolation: linear, nearest, previous, next or spline.
 * @example
 * ```ts
 * import { interp1d } from 'omai-engine/numerics/interpolate'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(interp1d([0, 1, 2], [0, 10, 20], { kind: 'previous' })([0.5, 1.5])) // => [0, 10]
 * ```
 */
export function interp1d(x: TensorLike, y: TensorLike, options: Interp1dOptions = {}): (query: TensorLike) => Value {
  const xs = axisPoints(x, 'interp1d')
  const [yv] = promoteFloat(y) as [Value]
  const kind = options.kind ?? 'linear'
  const boundsError = options.boundsError ?? options.fillValue === undefined
  const lo = xs[0] ?? 0
  const hi = xs[xs.length - 1] ?? 0
  const trailing = yv.shape.slice(1)
  const flat = reshape(yv, [xs.length, -1])
  // The spline kinds fit one spline to the data (a banded collocation solve, once, at the first query) and evaluate it.
  let fitted: { readonly spline: BSpline; readonly unusable: Tensor | undefined } | undefined
  const splineOf = (degree: number): { readonly spline: BSpline; readonly unusable: Tensor | undefined } => {
    if (fitted !== undefined) return fitted
    if (xs.length <= degree) {
      throw new OmaiError('value', `${kind} interpolation needs more than ${degree} points per axis`)
    }
    // A column of the data with a value that is not finite cannot be fitted: its values are NaN, as scipy's quadratic and
    // cubic kinds give, and the other columns are fitted without it.
    const columns = flat.shape[1] ?? 1
    const data = primalOf(flat).data
    const bad = new Uint8Array(columns)
    let anyBad = false
    for (let j = 0; j < xs.length; j++)
      for (let c = 0; c < columns; c++)
        if (!Number.isFinite(data[j * columns + c] as number)) {
          bad[c] = 1
          anyBad = true
        }
    const unusable = anyBad ? fromStorage(bad, [1, columns], 'bool') : undefined
    fitted = {
      spline: makeInterpSpline(xs, unusable === undefined ? flat : where(unusable, 0, flat), degree),
      unusable,
    }
    return fitted
  }
  return (query) => {
    const [q] = promoteFloat(query) as [Value]
    const qf = reshape(q, [-1])
    const qp = primalOf(qf).data
    const m = qp.length
    const outside = new Uint8Array(m)
    let anyOutside = false
    for (let r = 0; r < m; r++) {
      const v = qp[r] as number
      if (v < lo || v > hi) {
        outside[r] = 1
        anyOutside = true
      }
    }
    if (boundsError && anyOutside) throw new OmaiError('value', 'interp1d: a query point is outside the data range')
    let out: Value
    if (kind === 'linear') out = bind1(linearPrimitive, [qf, flat], { xs, sorted: true })
    else if (kind === 'nearest' || kind === 'previous' || kind === 'next') {
      // The data at the chosen knot, plus 0 as the product with indicator weights gave (-0 becomes 0). A query that is NaN
      // takes the last value, as scipy's interp1d does for all three kinds.
      const chosen = new Int32Array(m)
      for (let r = 0; r < m; r++) {
        const v = qp[r] as number
        chosen[r] = Number.isNaN(v) ? xs.length - 1 : pick(xs, v, kind)
      }
      out = add(take(flat, fromStorage(chosen, [m], 'int32'), 0), 0)
    } else {
      const { spline, unusable } = splineOf(SPLINE_DEGREE[kind] as number)
      out = spline.evaluate(qf)
      if (unusable !== undefined) out = where(unusable, Number.NaN, out)
    }
    if (options.fillValue !== 'extrapolate' && anyOutside) {
      out = where(fromStorage(outside, [m, 1], 'bool'), options.fillValue ?? Number.NaN, out)
    }
    return reshape(out, [...q.shape, ...trailing])
  }
}

/**
 * Multilinear or nearest interpolation of concrete grid values `[n_0, ..., n_{d-1}, ...]` at queries `[m, d]` from the
 * corners of each query's cell: the 2^d values around it are combined axis by axis from axis 0 as (0 + (1 - t_k) a) +
 * t_k b (0 + v for an axis of one point, and for the one value nearest picks), which is the arithmetic of contracting
 * the dense `[m, n_k]` weights axis by axis, so the values are those bit for bit, in O(m 2^d) instead of O(m n_0 R).
 * As there, a query whose t_k is not finite on an axis of more than one point is NaN; a non-finite grid value reaches
 * only the cells that use it. Returns `[m, w]` values, w the size of the trailing axes.
 */
function gridCorners(
  axes: readonly (readonly number[])[],
  values: Tensor,
  qp: ArrayLike<number>,
  method: 'linear' | 'nearest',
): Float64Array {
  const d = axes.length
  const vd = values.data
  const m = d === 0 ? 0 : qp.length / d
  const strides = new Array<number>(d)
  let stride = sizeOf(values.shape.slice(d))
  const width = stride
  for (let k = d - 1; k >= 0; k--) {
    strides[k] = stride
    stride *= axes[k]?.length ?? 1
  }
  const out = new Float64Array(m * width)
  const lower = new Int32Array(d)
  const s = new Float64Array(d)
  const t = new Float64Array(d)
  const corners = new Float64Array(d === 0 ? 1 : 1 << (d - 1))
  for (let r = 0; r < m; r++) {
    if (method === 'nearest') {
      let offset = 0
      for (let k = 0; k < d; k++)
        offset += pick(axes[k] as number[], qp[r * d + k] as number, 'nearest') * (strides[k] ?? 0)
      for (let c = 0; c < width; c++) out[r * width + c] = 0 + (vd[offset + c] as number)
      continue
    }
    let finite = true
    for (let k = 0; k < d; k++) {
      const xs = axes[k] as number[]
      if (xs.length === 1) continue
      const x = qp[r * d + k] as number
      const i = interval(xs, x)
      const tk = (x - (xs[i] ?? 0)) * (1 / ((xs[i + 1] ?? 0) - (xs[i] ?? 0)))
      lower[k] = i
      t[k] = tk
      s[k] = 1 - tk
      if (!Number.isFinite(tk)) finite = false
    }
    if (!finite) {
      out.fill(Number.NaN, r * width, (r + 1) * width)
      continue
    }
    const single0 = (axes[0]?.length ?? 1) === 1
    const s0 = s[0] as number
    const t0 = t[0] as number
    const base0 = (lower[0] as number) * (strides[0] ?? 0)
    for (let c = 0; c < width; c++) {
      // Axis 0 at every corner of axes 1..d-1 (bit k - 1 of b picks the upper end on axis k).
      for (let b = 0; b < corners.length; b++) {
        let offset = base0 + c
        for (let k = 1; k < d; k++) {
          const up = (axes[k]?.length ?? 1) > 1 ? (b >> (k - 1)) & 1 : 0
          offset += ((lower[k] as number) + up) * (strides[k] ?? 0)
        }
        const a = vd[offset] as number
        corners[b] = single0 ? 0 + a : 0 + s0 * a + t0 * (vd[offset + (strides[0] ?? 0)] as number)
      }
      // Then each further axis, pairing the corners that differ on it.
      let count = corners.length
      for (let k = 1; k < d; k++) {
        count >>= 1
        const single = (axes[k]?.length ?? 1) === 1
        const sk = s[k] as number
        const tk = t[k] as number
        for (let j = 0; j < count; j++) {
          const lo = corners[2 * j] as number
          corners[j] = single ? 0 + lo : 0 + lo * sk + (corners[2 * j + 1] as number) * tk
        }
      }
      out[r * width + c] = corners[0] as number
    }
  }
  return out
}

/** Options of {@link regularGridInterpolator}. */
export interface RegularGridOptions {
  readonly method?: Exclude<GridMethod, 'previous' | 'next' | 'zero' | 'quadratic'>
  /** Raise outside the grid (default true). */
  readonly boundsError?: boolean
  /** The value outside the grid when not raising (default NaN); null extrapolates. */
  readonly fillValue?: number | null
}

/**
 * Interpolation on a rectilinear grid in any dimension (scipy.interpolate.RegularGridInterpolator): multilinear,
 * nearest-neighbour, or tensor-product splines (slinear, cubic, quintic), all linear in the grid values. Each axis
 * contributes weights `[q, n_k]`, and the values are contracted with them axis by axis, so the result is
 * differentiable in the values and (for linear and spline methods) the query points; concrete linear and nearest
 * queries read only the 2^d corners of their cell, with the same values.
 *
 * @param points - The grid coordinates of each axis.
 * @param values - Grid values `[n_1, ..., n_d, ...]`.
 * @param options - Method, bounds handling and fill value.
 * @returns The interpolating function on query points `[q, d]` (or `[d]`).
 * @concept grid-interpolation
 * @example
 * ```ts
 * import { regularGridInterpolator } from 'omai-engine/numerics/interpolate'
 * import { toArray } from 'omai-engine/tensor'
 * // f(x, y) = x + 10 y is reproduced exactly by multilinear interpolation.
 * const f = regularGridInterpolator([[0, 1, 2], [0, 1]], [[0, 10], [1, 11], [2, 12]])
 * toArray(f([[0.5, 0.5], [1.5, 0.25]])) // => [5.5, 4]
 * ```
 */
export function regularGridInterpolator(
  points: readonly TensorLike[],
  values: TensorLike,
  options: RegularGridOptions = {},
): (query: TensorLike) => Value {
  const axes = points.map((p, k) => axisPoints(p, `regularGridInterpolator axis ${k}`))
  const [v] = promoteFloat(values) as [Value]
  const d = axes.length
  axes.forEach((xs, k) => {
    if (v.shape[k] !== xs.length)
      throw new OmaiError(
        'shape',
        `regularGridInterpolator: axis ${k} has ${xs.length} points but the values have ${v.shape[k]}`,
      )
  })
  const method = options.method ?? 'linear'
  const boundsError = options.boundsError ?? true
  const trailing = v.shape.slice(d)
  return (query) => {
    const [q0] = promoteFloat(query) as [Value]
    const single = q0.shape.length === 1
    const q = single ? reshape(q0, [1, d]) : q0
    if (q.shape[q.shape.length - 1] !== d)
      throw new OmaiError('shape', `regularGridInterpolator: query points must have ${d} coordinates`)
    const m = q.shape[0] ?? 0
    const qp = primalOf(q).data
    const outside = new Uint8Array(m)
    let anyOutside = false
    for (let r = 0; r < m; r++) {
      for (let k = 0; k < d; k++) {
        const xs = axes[k] as number[]
        const x = qp[r * d + k] as number
        if (x < (xs[0] ?? 0) || x > (xs[xs.length - 1] ?? 0)) {
          outside[r] = 1
          anyOutside = true
          break
        }
      }
    }
    if (boundsError && anyOutside)
      throw new OmaiError('value', 'regularGridInterpolator: a query point is outside the grid')
    let out: Value
    if ((method === 'linear' || method === 'nearest') && !isTraced(q) && !isTraced(v)) {
      out = fromStorage(gridCorners(axes, v, qp, method), [m, sizeOf(trailing)], 'float64')
    } else {
      // Contract axis 0 by matrix product, then each further axis by a per-point weighted sum.
      let acc: Value = matmul(
        axisWeights(axes[0] as number[], reshape(sliceAxis(q, 1, 0, 1), [m]), method),
        reshape(v, [axes[0]?.length ?? 0, -1]),
      )
      for (let k = 1; k < d; k++) {
        const nk = axes[k]?.length ?? 0
        const w = axisWeights(axes[k] as number[], reshape(sliceAxis(q, 1, k, k + 1), [m]), method)
        acc = sum(mul(reshape(acc, [m, nk, -1]), reshape(w, [m, nk, 1])), 1)
      }
      out = acc
    }
    if (options.fillValue !== null && anyOutside) {
      out = where(fromStorage(outside, [m, 1], 'bool'), options.fillValue ?? Number.NaN, out)
    }
    const shaped = reshape(out, [m, ...trailing])
    return single ? reshape(shaped, trailing) : shaped
  }
}

/**
 * Interpolation of scattered data at query points (scipy.interpolate.griddata): `nearest` (the closest data site, any
 * dimension), `linear` (barycentric interpolation on the Delaunay triangulation, planar data, NaN outside the convex
 * hull) or `natural` (Sibson's natural-neighbour interpolation, planar). All are linear in the values.
 *
 * @param points - Data sites `[n, d]`.
 * @param values - Values `[n]`.
 * @param query - Query points `[q, d]`.
 * @param method - The method (default linear).
 * @param fillValue - The value outside the hull (default NaN).
 * @returns Interpolated values `[q]`.
 * @example
 * ```ts
 * import { griddata } from 'omai-engine/numerics/interpolate'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(griddata([[0, 0], [1, 0], [0, 1], [1, 1]], [0, 1, 2, 3], [[0.5, 0.5], [0.25, 0.5]])) // => [1.5, 1.25]
 * ```
 */
export function griddata(
  points: TensorLike,
  values: TensorLike,
  query: TensorLike,
  method: 'nearest' | 'linear' | 'natural' = 'linear',
  fillValue: number = Number.NaN,
): Value {
  const sites = concreteOrThrow(promoteFloat(points)[0] as Tensor, 'griddata')
  const [v] = promoteFloat(values) as [Value]
  const q = concreteOrThrow(promoteFloat(query)[0] as Tensor, 'griddata query')
  const n = sites.shape[0] ?? 0
  const d = sites.shape[1] ?? 1
  const m = q.shape[0] ?? 0
  const sf = toFlat(sites)
  const qf = toFlat(q)
  if (method === 'natural') {
    const w = naturalNeighbourWeights(sites, q)
    return where(
      fromStorage(
        Uint8Array.from({ length: m }, (_, r) => (Number.isNaN(w.data[r * n] ?? 0) ? 1 : 0)),
        [m],
        'bool',
      ),
      fillValue,
      matmul(
        where(
          fromStorage(
            Uint8Array.from(w.data, (x) => (Number.isNaN(x) ? 1 : 0)),
            [m, n],
            'bool',
          ),
          0,
          w,
        ),
        v,
      ),
    )
  }
  const weights = new Float64Array(m * n)
  const outside = new Uint8Array(m)
  if (method === 'nearest') {
    for (let r = 0; r < m; r++) {
      let best = 0
      let bestD = Number.POSITIVE_INFINITY
      for (let i = 0; i < n; i++) {
        let dist = 0
        for (let k = 0; k < d; k++) dist += ((qf[r * d + k] ?? 0) - (sf[i * d + k] ?? 0)) ** 2
        if (dist < bestD) {
          bestD = dist
          best = i
        }
      }
      weights[r * n + best] = 1
    }
  } else {
    if (d !== 2) throw new OmaiError('value', 'griddata: linear interpolation needs planar points')
    const tri = delaunay(sites)
    for (let r = 0; r < m; r++) {
      const p: Point2 = [qf[2 * r] ?? 0, qf[2 * r + 1] ?? 0]
      const s = tri.findSimplex(p)
      if (s === -1) {
        outside[r] = 1
        continue
      }
      const t = tri.simplices[s] as readonly [number, number, number]
      const corner = (i: number): Point2 => tri.points[i] as Point2
      const l = barycentricCoordinates([corner(t[0]), corner(t[1]), corner(t[2])], p)
      t.forEach((vertex, j) => {
        weights[r * n + vertex] = l[j] ?? 0
      })
    }
  }
  const out = matmul(fromStorage(weights, [m, n], 'float64'), v)
  return outside.some((o) => o === 1) ? where(fromStorage(outside, [m], 'bool'), fillValue, out) : out
}
