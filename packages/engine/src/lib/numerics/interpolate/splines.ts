/**
 * Interpolating and least-squares splines, scipy.interpolate style: cubic Hermite splines, `cubicSpline` with
 * not-a-knot, natural, clamped and periodic ends, B-splines (`BSpline`, basis elements and scipy's default knots),
 * `makeInterpSpline` of any degree, and `makeLsqSpline` for given knots.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  concat,
  concreteOrThrow,
  cumsum,
  div,
  fromStorage,
  isTraced,
  matmul,
  mul,
  primalOf,
  promoteFloat,
  reshape,
  sliceAxis,
  sub,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  toVector,
  type Value,
  where,
} from '../../tensor/index.ts'
import { vectorOf } from '../_vector.ts'
import { solve, solveBanded } from '../linalg/index.ts'
import { type Extrapolate, type PPoly, ppoly } from './piecewise.ts'

function knots(x: TensorLike, name: string): number[] {
  const xs = toFlat(concreteOrThrow(promoteFloat(x)[0] as Tensor, name))
  for (let i = 1; i < xs.length; i++) {
    if (!((xs[i] ?? 0) > (xs[i - 1] ?? 0))) throw new OmaiError('value', `${name}: x must be strictly increasing`)
  }
  return xs
}

/** Broadcast a per-interval vector `[m]` against values `[m, ...]`. */
function column(v: readonly number[], rank: number): Tensor {
  const t = fromStorage(Float64Array.from(v), [v.length], 'float64')
  return rank <= 1 ? t : (reshape(t, [v.length, ...new Array<number>(rank - 1).fill(1)]) as Tensor)
}

/**
 * The cubic Hermite interpolant with given values and first derivatives at the knots
 * (scipy.interpolate.CubicHermiteSpline), differentiable in both.
 *
 * @param x - Knots `[n]`, increasing.
 * @param y - Values `[n, ...]`.
 * @param dydx - Derivatives `[n, ...]`.
 * @param extrapolate - Extend the end pieces (default true).
 * @returns The piecewise cubic.
 * @example
 * ```ts
 * import { cubicHermiteSpline } from 'omai-engine/numerics/interpolate'
 * import { item } from 'omai-engine/tensor'
 * item(cubicHermiteSpline([0, 1], [0, 1], [0, 0]).evaluate(0.5)) // => 0.5
 * ```
 */
export function cubicHermiteSpline(
  x: TensorLike,
  y: TensorLike,
  dydx: TensorLike,
  extrapolate: Extrapolate = true,
): PPoly {
  const xs = knots(x, 'cubicHermiteSpline')
  const [yv, sv] = promoteFloat(y, dydx) as [Value, Value]
  const n = xs.length
  if (yv.shape[0] !== n || sv.shape[0] !== n)
    throw new OmaiError('shape', 'cubicHermiteSpline: x, y and dydx must have the same length')
  const h = column(
    xs.slice(1).map((v, i) => v - (xs[i] ?? 0)),
    yv.shape.length,
  )
  const y0 = sliceAxis(yv, 0, 0, n - 1)
  const y1 = sliceAxis(yv, 0, 1, n)
  const s0 = sliceAxis(sv, 0, 0, n - 1)
  const s1 = sliceAxis(sv, 0, 1, n)
  const slope = div(sub(y1, y0), h)
  const t = div(sub(add(s0, s1), mul(slope, 2)), h)
  const c3 = div(t, h)
  const c2 = sub(div(sub(slope, s0), h), t)
  const stack = (vs: Value[]): Value =>
    concat(
      vs.map((v) => reshape(v, [1, ...v.shape])),
      0,
    )
  return ppoly(stack([c3, c2, s0, y0]), xs, extrapolate)
}

/** A boundary condition: the order (1 or 2) of the derivative fixed and its value. */
export type SplineCondition = readonly [1 | 2, number]

/** Boundary conditions of {@link cubicSpline}. */
export type SplineBoundary =
  | 'not-a-knot'
  | 'natural'
  | 'clamped'
  | 'periodic'
  | readonly [SplineCondition, SplineCondition]

/**
 * The cubic interpolating spline (scipy.interpolate.CubicSpline): twice continuously differentiable, with not-a-knot
 * (default), natural (zero second derivatives), clamped (zero first derivatives), periodic, or explicit end
 * conditions. The knot derivatives solve a tridiagonal system that is linear in y, so the spline is differentiable in
 * the data and the query points.
 *
 * @param x - Knots `[n]`, increasing.
 * @param y - Values `[n, ...]`.
 * @param boundary - The end conditions.
 * @param extrapolate - Extend the end pieces (default true; 'periodic' for periodic splines, as scipy).
 * @returns The piecewise cubic.
 * @concept splines
 * @index function Cubic spline with not-a-knot, natural, clamped or periodic ends.
 * @example
 * ```ts
 * import { cubicSpline } from 'omai-engine/numerics/interpolate'
 * import { item } from 'omai-engine/tensor'
 * // Not-a-knot reproduces cubics exactly.
 * item(cubicSpline([0, 1, 2, 3, 4], [0, 1, 8, 27, 64]).evaluate(2.5)) // => 15.625
 * ```
 */
export function cubicSpline(
  x: TensorLike,
  y: TensorLike,
  boundary: SplineBoundary = 'not-a-knot',
  extrapolate: Extrapolate = boundary === 'periodic' ? 'periodic' : true,
): PPoly {
  const xs = knots(x, 'cubicSpline')
  const [yv] = promoteFloat(y) as [Value]
  const n = xs.length
  if (n < 2) throw new OmaiError('value', 'cubicSpline: at least two points are needed')
  if (yv.shape[0] !== n) throw new OmaiError('shape', 'cubicSpline: x and y must have the same length')
  const dx = xs.slice(1).map((v, i) => v - (xs[i] ?? 0))
  if (boundary === 'periodic') {
    const yp = toFlat(primalOf(yv))
    const width = yp.length / n
    for (let j = 0; j < width; j++) {
      if (Math.abs((yp[j] ?? 0) - (yp[(n - 1) * width + j] ?? 0)) > 1e-12 * Math.max(1, Math.abs(yp[j] ?? 0))) {
        throw new OmaiError('value', 'cubicSpline: periodic boundary needs y[0] = y[n - 1]')
      }
    }
  }
  // The knot slopes s solve A s = B y + e, where A and B depend only on x. A is tridiagonal (with corner entries for
  // periodic ends) and row r of B y combines at most two secant slopes (y_{i+1} - y_i) / dx_i, so the system is kept
  // as bands and solved by the banded LU in O(n), as scipy does (the dense A^-1 B took O(n^3) time and O(n^2) memory:
  // 3 s at n = 1,024).
  const entries: { readonly r: number; readonly c: number; readonly v: number }[] = []
  const terms: { readonly row: number; readonly interval: number; readonly coef: number }[] = []
  const e = new Float64Array(n)
  const A = (r: number, c: number, v: number): void => {
    entries.push({ r, c, v })
  }
  // Row r of B y gains coef times the secant slope of interval i.
  const S = (r: number, i: number, coef: number): void => {
    terms.push({ row: r, interval: i, coef })
  }
  const conditions: readonly [SplineCondition, SplineCondition] | 'not-a-knot' | 'periodic' =
    boundary === 'natural'
      ? [
          [2, 0],
          [2, 0],
        ]
      : boundary === 'clamped'
        ? [
            [1, 0],
            [1, 0],
          ]
        : boundary
  if (n === 2 || (n === 3 && conditions === 'not-a-knot')) {
    if (n === 2) {
      // A straight line (scipy's choice for two points with not-a-knot or periodic conditions).
      if (conditions === 'not-a-knot' || conditions === 'periodic') {
        S(0, 0, 1)
        S(1, 0, 1)
        A(0, 0, 1)
        A(1, 1, 1)
      } else fillEnds(conditions)
    } else {
      // The parabola through three points.
      A(0, 0, 1)
      A(0, 1, 1)
      S(0, 0, 2)
      A(1, 0, dx[1] ?? 0)
      A(1, 1, 2 * ((dx[0] ?? 0) + (dx[1] ?? 0)))
      A(1, 2, dx[0] ?? 0)
      S(1, 0, 3 * (dx[1] ?? 0))
      S(1, 1, 3 * (dx[0] ?? 0))
      A(2, 1, 1)
      A(2, 2, 1)
      S(2, 1, 2)
    }
  } else if (conditions === 'periodic') {
    // Unknowns s_0..s_{n-2}, with s_{n-1} = s_0; row n-1 states that equality.
    const p = n - 1
    for (let i = 0; i < p; i++) {
      const left = (i - 1 + p) % p
      const hl = dx[left] ?? 0
      const hr = dx[i] ?? 0
      A(i, left, hr)
      A(i, i, 2 * (hl + hr))
      A(i, (i + 1) % p, hl)
      S(i, left, 3 * hr)
      S(i, i, 3 * hl)
    }
    A(p, p, 1)
    A(p, 0, -1)
  } else {
    for (let i = 1; i < n - 1; i++) {
      A(i, i - 1, dx[i] ?? 0)
      A(i, i, 2 * ((dx[i - 1] ?? 0) + (dx[i] ?? 0)))
      A(i, i + 1, dx[i - 1] ?? 0)
      S(i, i - 1, 3 * (dx[i] ?? 0))
      S(i, i, 3 * (dx[i - 1] ?? 0))
    }
    if (conditions === 'not-a-knot') {
      const d0 = (xs[2] ?? 0) - (xs[0] ?? 0)
      const h0 = dx[0] ?? 0
      const h1 = dx[1] ?? 0
      A(0, 0, h1)
      A(0, 1, d0)
      S(0, 0, ((h0 + 2 * d0) * h1) / d0)
      S(0, 1, (h0 * h0) / d0)
      const d1 = (xs[n - 1] ?? 0) - (xs[n - 3] ?? 0)
      const g0 = dx[n - 3] ?? 0
      const g1 = dx[n - 2] ?? 0
      A(n - 1, n - 1, g0)
      A(n - 1, n - 2, d1)
      S(n - 1, n - 3, (g1 * g1) / d1)
      S(n - 1, n - 2, ((2 * d1 + g1) * g0) / d1)
    } else fillEnds(conditions)
  }
  function fillEnds([start, end]: readonly [SplineCondition, SplineCondition]): void {
    const h0 = dx[0] ?? 0
    const hn = dx[n - 2] ?? 0
    if (start[0] === 1) {
      A(0, 0, 1)
      e[0] = start[1]
    } else {
      A(0, 0, 2 * h0)
      A(0, 1, h0)
      S(0, 0, 3 * h0)
      e[0] = -0.5 * start[1] * h0 * h0
    }
    if (end[0] === 1) {
      A(n - 1, n - 1, 1)
      e[n - 1] = end[1]
    } else {
      A(n - 1, n - 1, 2 * hn)
      A(n - 1, n - 2, hn)
      S(n - 1, n - 2, 3 * hn)
      e[n - 1] = 0.5 * end[1] * hn * hn
    }
  }
  const rank = yv.shape.length
  const secants = div(sub(sliceAxis(yv, 0, 1, n), sliceAxis(yv, 0, 0, n - 1)), column(dx, rank))
  const byRow: { readonly interval: number; readonly coef: number }[][] = Array.from({ length: n }, () => [])
  for (const t of terms) byRow[t.row]?.push(t)
  let rhs: Value = mul(yv, 0)
  const width = byRow.reduce((m, ts) => Math.max(m, ts.length), 0)
  for (let k = 0; k < width; k++) {
    const index = byRow.map((ts) => ts[k]?.interval ?? 0)
    const weight = byRow.map((ts) => ts[k]?.coef ?? 0)
    rhs = add(rhs, mul(take(secants, index, 0), column(weight, rank)))
  }
  if (e.some((v) => v !== 0)) rhs = add(rhs, column(Array.from(e), rank))
  const flatRhs = rank <= 2 ? rhs : reshape(rhs, [n, -1])
  let slopes: Value
  if (entries.every(({ r, c }) => Math.abs(r - c) <= 1)) {
    // LAPACK band storage with one sub- and one super-diagonal: ab[1 + r - c, c] = A[r, c].
    const ab = new Float64Array(3 * n)
    for (const { r, c, v } of entries) ab[(1 + r - c) * n + c] = (ab[(1 + r - c) * n + c] ?? 0) + v
    slopes = solveBanded([1, 1], fromStorage(ab, [3, n], 'float64'), flatRhs)
  } else {
    const a = new Float64Array(n * n)
    for (const { r, c, v } of entries) a[r * n + c] = (a[r * n + c] ?? 0) + v
    slopes = solve(fromStorage(a, [n, n], 'float64'), flatRhs)
  }
  if (rank > 2) slopes = reshape(slopes, yv.shape)
  return cubicHermiteSpline(xs, yv, slopes, extrapolate)
}

/** The reciprocal knot spans of the Cox-de Boor recursion, per degree p = 1..k (index p - 1); 0 for a repeated knot. */
interface RecursionSpans {
  readonly left: readonly Float64Array[]
  readonly right: readonly Float64Array[]
}

function recursionSpansOf(ts: readonly number[], k: number): RecursionSpans {
  const left: Float64Array[] = []
  const right: Float64Array[] = []
  for (let p = 1; p <= k; p++) {
    const count = ts.length - 1 - p
    const l = new Float64Array(count)
    const r = new Float64Array(count)
    for (let i = 0; i < count; i++) {
      const d1 = (ts[i + p] ?? 0) - (ts[i] ?? 0)
      const d2 = (ts[i + p + 1] ?? 0) - (ts[i + 1] ?? 0)
      l[i] = d1 === 0 ? 0 : 1 / d1
      r[i] = d2 === 0 ? 0 : 1 / d2
    }
    left.push(l)
    right.push(r)
  }
  return { left, right }
}

/** The last span start at or below v among the knots k..n - 1 (k when there is none, or v is NaN), by bisection. */
function spanOf(ts: readonly number[], k: number, n: number, v: number): number {
  let mu = k
  let hi = n - 1
  while (mu < hi) {
    const mid = (mu + hi + 1) >> 1
    if (v >= (ts[mid] ?? 0)) mu = mid
    else hi = mid - 1
  }
  return mu
}

/**
 * The k + 1 basis functions that are not zero at v on the span starting at knot mu, B_{mu - k + j, k}(v) for j = 0..k, by
 * the Cox-de Boor recursion on two work arrays of length k + 1; returns the one that holds them.
 */
function localBasis(
  ts: readonly number[],
  k: number,
  spans: RecursionSpans,
  v: number,
  mu: number,
  work: Float64Array,
  spare: Float64Array,
): Float64Array {
  let basis = work
  let next = spare
  // basis[j] is B_{mu - p + j, p}(v) for j = 0..p, the functions of degree p that can be non-zero on the span.
  basis[0] = 1
  for (let p = 1; p <= k; p++) {
    const l = spans.left[p - 1] as Float64Array
    const rt = spans.right[p - 1] as Float64Array
    for (let j = 0; j <= p; j++) {
      const i = mu - p + j
      const below = j > 0 ? (basis[j - 1] as number) : 0
      const above = j < p ? (basis[j] as number) : 0
      const omegaLeft = (v - (ts[i] ?? 0)) * (l[i] as number)
      const omegaRight = ((ts[i + p + 1] ?? 0) - v) * (rt[i] as number)
      next[j] = omegaLeft * below + omegaRight * above
    }
    const swap = basis
    basis = next
    next = swap
  }
  return basis
}

/**
 * A B-spline (scipy.interpolate.BSpline): sum_i c_i B_{i,k}(x) on knots t. The basis is built by the Cox-de Boor
 * recursion with operations, so the spline is differentiable in its coefficients and the query points; concrete points
 * are evaluated from the k + 1 basis functions that are not zero there (O(log n + k^2) a point, the same values).
 */
export interface BSpline {
  readonly knots: Tensor
  /** Coefficients `[n, ...]`, n = len(t) - k - 1. */
  readonly coefficients: Value
  readonly degree: number
  readonly extrapolate: boolean
  readonly evaluate: (x: TensorLike, nu?: number) => Value
  /** The basis values `[q, n]` at the query points. */
  readonly designMatrix: (x: TensorLike) => Value
  readonly derivative: (nu?: number) => BSpline
  readonly antiderivative: (nu?: number) => BSpline
  readonly integrate: (a: number, b: number) => Value
}

/**
 * A B-spline from knots, coefficients and degree.
 *
 * The spline lives on its base interval [t_k, t_n], where the k + 1 basis functions overlapping each span sum to
 * one; as scipy, that needs n >= k + 1 coefficients (2 k + 2 knots), and a single basis function over its own
 * knots is {@link bsplineBasisElement}. Outside the base interval the end polynomial pieces extend.
 *
 * @param t - Knots, non-decreasing, length n + k + 1 with n >= k + 1.
 * @param c - Coefficients `[n, ...]`.
 * @param k - Degree.
 * @param extrapolate - Extend the end pieces (default true; otherwise NaN outside [t_k, t_n]).
 * @returns The spline.
 * @concept splines
 * @example
 * ```ts
 * import { bspline } from 'omai-engine/numerics/interpolate'
 * import { toArray } from 'omai-engine/tensor'
 * // Clamped quadratic knots: the base interval is [0, 2] and the end coefficients are the end values.
 * const s = bspline([0, 0, 0, 1, 2, 2, 2], [1, 2, -1, 3], 2)
 * toArray(s.evaluate([0, 1, 2])) // => [1, 0.5, 3]
 * ```
 */
export function bspline(t: TensorLike, c: TensorLike, k: number, extrapolate = true): BSpline {
  const ts = toFlat(concreteOrThrow(promoteFloat(t)[0] as Tensor, 'bspline knots'))
  const [cv] = promoteFloat(c) as [Value]
  if (!Number.isInteger(k) || k < 0) throw new OmaiError('value', 'bspline: the degree must be a whole number')
  const n = ts.length - k - 1
  if (n < k + 1)
    throw new OmaiError(
      'value',
      `bspline: degree ${k} needs at least ${2 * k + 2} knots, got ${ts.length} (for one basis function on its own knots, use bsplineBasisElement)`,
    )
  if (cv.shape[0] !== n)
    throw new OmaiError('shape', `bspline: ${ts.length} knots and degree ${k} need ${n} coefficients`)
  for (let i = 1; i < ts.length; i++) {
    if ((ts[i] ?? 0) < (ts[i - 1] ?? 0)) throw new OmaiError('value', 'bspline: knots must be non-decreasing')
  }
  const lo = ts[k] ?? 0
  const hi = ts[n] ?? 0
  if (!ts.every(Number.isFinite)) throw new OmaiError('value', 'bspline: knots must be finite')
  if (!(lo < hi)) throw new OmaiError('value', 'bspline: the base interval [t_k, t_n] must have positive length')

  const designMatrix = (query: TensorLike): Value => {
    const [q] = promoteFloat(query) as [Value]
    const qf = reshape(q, [-1])
    const qp = toFlat(primalOf(qf))
    const L = ts.length - 1
    // Degree 0: the indicator of the knot span holding x (the end spans for points outside, so the end pieces
    // extend).
    const zero = new Float64Array(qp.length * L)
    qp.forEach((v, r) => {
      let mu = k
      while (mu < n - 1 && v >= (ts[mu + 1] ?? 0)) mu++
      zero[r * L + mu] = 1
    })
    let basis: Value = fromStorage(zero, [qp.length, L], 'float64')
    const xcol = reshape(qf, [qp.length, 1])
    for (let p = 1; p <= k; p++) {
      const count = L - p
      const left = new Float64Array(count)
      const leftInv = new Float64Array(count)
      const right = new Float64Array(count)
      const rightInv = new Float64Array(count)
      for (let i = 0; i < count; i++) {
        const d1 = (ts[i + p] ?? 0) - (ts[i] ?? 0)
        const d2 = (ts[i + p + 1] ?? 0) - (ts[i + 1] ?? 0)
        left[i] = ts[i] ?? 0
        leftInv[i] = d1 === 0 ? 0 : 1 / d1
        right[i] = ts[i + p + 1] ?? 0
        rightInv[i] = d2 === 0 ? 0 : 1 / d2
      }
      const row = (v: Float64Array): Tensor => fromStorage(v, [1, count], 'float64')
      const omegaLeft = mul(sub(xcol, row(left)), row(leftInv))
      const omegaRight = mul(sub(row(right), xcol), row(rightInv))
      basis = add(mul(omegaLeft, sliceAxis(basis, 1, 0, count)), mul(omegaRight, sliceAxis(basis, 1, 1, count + 1)))
    }
    return sliceAxis(basis, 1, 0, n)
  }

  // The reciprocal knot spans of the recursion, as designMatrix computes them, made when first needed.
  let spans: RecursionSpans | undefined
  const recursionSpans = (): RecursionSpans => {
    spans ??= recursionSpansOf(ts, k)
    return spans
  }

  // The values of concrete queries without the design matrix: per query, the knot span mu (the one designMatrix
  // picks, by bisection), the k + 1 basis functions that are not zero there by the same recursion, and their sum
  // against the coefficients from zero in ascending order, as the matrix product added them (the other terms are
  // zeros, so the values are bit for bit those of designMatrix(q) times c). O(log n + k^2 + k w) per query, not
  // O(n k + n w), and an infinite coefficient no longer turns every value into NaN (0 x Infinity).
  const evaluateLocal = (qp: readonly number[], coefficients: Tensor): Tensor => {
    const recursion = recursionSpans()
    const cd = coefficients.data
    const w = coefficients.shape[1] ?? 1
    const m = qp.length
    const out = new Float64Array(m * w)
    const work = new Float64Array(k + 1)
    const spare = new Float64Array(k + 1)
    for (let r = 0; r < m; r++) {
      const v = qp[r] as number
      if (k > 0 && !Number.isFinite(v)) {
        // Every entry of the recursion is NaN at an infinite or NaN point (0 x Infinity), so the value is too.
        out.fill(Number.NaN, r * w, (r + 1) * w)
        continue
      }
      const mu = spanOf(ts, k, n, v)
      const basis = localBasis(ts, k, recursion, v, mu, work, spare)
      for (let c = 0; c < w; c++) {
        let s = 0
        for (let j = 0; j <= k; j++) s += (basis[j] as number) * (cd[(mu - k + j) * w + c] as number)
        out[r * w + c] = s
      }
    }
    return fromStorage(out, [m, w], 'float64')
  }

  const evaluate = (query: TensorLike, nu = 0): Value => {
    if (nu > 0) return derivative(nu).evaluate(query)
    if (nu < 0) return antiderivative(-nu).evaluate(query)
    const [q] = promoteFloat(query) as [Value]
    const flat = cv.shape.length === 1 ? reshape(cv, [n, 1]) : reshape(cv, [n, -1])
    // Traced queries or coefficients keep the design matrix, whose operations carry the derivatives.
    let out: Value =
      isTraced(q) || isTraced(flat)
        ? matmul(designMatrix(q), flat)
        : evaluateLocal(toFlat(primalOf(reshape(q, [-1]))), flat as Tensor)
    if (!extrapolate) {
      const qp = toFlat(primalOf(reshape(q, [-1])))
      const outside = qp.map((v) => v < lo || v > hi)
      if (outside.some(Boolean))
        out = where(fromStorage(Uint8Array.from(outside, Number), [qp.length, 1], 'bool'), Number.NaN, out)
    }
    return reshape(out, [...q.shape, ...cv.shape.slice(1)])
  }

  const derivative = (nu = 1): BSpline => {
    if (nu === 0) return self
    if (k === 0) throw new OmaiError('value', 'bspline derivative: degree 0 has no derivative')
    // c'_i = k (c_{i+1} - c_i) / (t_{i+k+1} - t_{i+1}) on knots t[1:-1], degree k - 1.
    const spans = Array.from({ length: n - 1 }, (_, i) => {
      const d = (ts[i + k + 1] ?? 0) - (ts[i + 1] ?? 0)
      return d === 0 ? 0 : k / d
    })
    const dc = mul(sub(sliceAxis(cv, 0, 1, n), sliceAxis(cv, 0, 0, n - 1)), column(spans, cv.shape.length))
    return bspline(ts.slice(1, -1), dc, k - 1, extrapolate).derivative(nu - 1)
  }

  const antiderivative = (nu = 1): BSpline => {
    if (nu === 0) return self
    // scipy: t -> [t_0, t, t_last], c -> cumsum(c_i (t_{i+k+1} - t_i)) / (k + 1).
    const widths = Array.from({ length: n }, (_, i) => ((ts[i + k + 1] ?? 0) - (ts[i] ?? 0)) / (k + 1))
    const ci = cumsum(mul(cv, column(widths, cv.shape.length)), 0)
    const padded = concat([mul(sliceAxis(ci, 0, 0, 1), 0), ci], 0)
    return bspline([ts[0] ?? 0, ...ts, ts[ts.length - 1] ?? 0], padded, k + 1, extrapolate).antiderivative(nu - 1)
  }

  const integrate = (a: number, b: number): Value => {
    const anti = antiderivative(1)
    const ends = anti.evaluate([a, b])
    return sub(
      reshape(sliceAxis(ends, 0, 1, 2), ends.shape.slice(1)),
      reshape(sliceAxis(ends, 0, 0, 1), ends.shape.slice(1)),
    )
  }

  const self: BSpline = {
    knots: fromStorage(Float64Array.from(ts), [ts.length], 'float64'),
    coefficients: cv,
    degree: k,
    extrapolate,
    evaluate,
    designMatrix,
    derivative,
    antiderivative,
    integrate,
  }
  return self
}

/**
 * The single B-spline basis function B(x; t) of degree len(t) - 2 on the knots t (scipy BSpline.basis_element): the
 * knots are padded with k copies of t_0 - 1 and t_last + 1 so that t_0 .. t_last is the base interval, and the
 * coefficient of the basis function is 1, the others 0.
 *
 * @param t - Knots, non-decreasing, at least two.
 * @param extrapolate - Extend the end pieces outside [t_0, t_last] (default true, as scipy; otherwise NaN there).
 * @returns The spline.
 * @example
 * ```ts
 * import { bsplineBasisElement } from 'omai-engine/numerics/interpolate'
 * import { toArray } from 'omai-engine/tensor'
 * // The quadratic basis function on knots 0..3 peaks at 0.75.
 * toArray(bsplineBasisElement([0, 1, 2, 3]).evaluate([0.5, 1.5, 2.5])) // => [0.125, 0.75, 0.125]
 * ```
 */
export function bsplineBasisElement(t: TensorLike, extrapolate = true): BSpline {
  const ts = toFlat(concreteOrThrow(promoteFloat(t)[0] as Tensor, 'bsplineBasisElement knots'))
  if (ts.length < 2) throw new OmaiError('value', 'bsplineBasisElement: at least two knots are needed')
  const k = ts.length - 2
  const first = ts[0] ?? 0
  const last = ts[ts.length - 1] ?? 0
  const padded = [...Array<number>(k).fill(first - 1), ...ts, ...Array<number>(k).fill(last + 1)]
  const c = new Float64Array(padded.length - k - 1)
  c[k] = 1
  return bspline(padded, fromStorage(c, [c.length], 'float64'), k, extrapolate)
}

/**
 * The default interpolation knots of make_interp_spline: for odd k, not-a-knot (the data points without the (k - 1) / 2
 * nearest each end, plus k + 1 repeated end knots); for even k (scipy since 1.13), the midpoints between data points
 * without the first and last k / 2 of them; for k = 0, the data points themselves plus the last repeated. Takes and
 * returns tensors (migration, D-009: was `readonly number[]` to `number[]`).
 *
 * @param x - Data points `[n]`, increasing.
 * @param k - Degree.
 * @returns The knot vector `[n + k + 1]`.
 * @throws OmaiError with code `value` for a degree that is not a whole number, `shape` unless `x` is a vector, and
 *   `not-differentiable` for a traced value.
 * @example
 * ```ts
 * import { notAKnot } from 'omai-engine/numerics/interpolate'
 * notAKnot([0, 1, 2, 3, 4, 5], 3) // => [0, 0, 0, 0, 2, 3, 5, 5, 5, 5]
 * ```
 */
export function notAKnot(points: TensorLike, k: number): Tensor<'float64', [number]> {
  return vectorOf(notAKnotKernel(toVector(points, 'notAKnot'), k))
}

function notAKnotKernel(x: readonly number[], k: number): number[] {
  const first = x[0] ?? 0
  const last = x[x.length - 1] ?? 0
  if (!Number.isInteger(k) || k < 0) throw new OmaiError('value', 'notAKnot: the degree must be a whole number')
  if (k === 0) return [...x, last]
  if (k % 2 === 0) {
    // Even degrees (scipy since 1.13): the Greville sites, without the first and last k / 2 of them.
    const mids = x.slice(1).map((v, i) => (v + (x[i] ?? 0)) / 2)
    const inner = mids.slice(k / 2, mids.length - k / 2)
    return [...new Array<number>(k + 1).fill(first), ...inner, ...new Array<number>(k + 1).fill(last)]
  }
  const m = (k - 1) / 2
  const inner = x.slice(m + 1, x.length - m - 1)
  return [...new Array<number>(k + 1).fill(x[0] ?? 0), ...inner, ...new Array<number>(k + 1).fill(x[x.length - 1] ?? 0)]
}

/**
 * The interpolating B-spline of degree k with scipy's default knots (scipy.interpolate.make_interp_spline; see
 * {@link notAKnot}; k = 3 is the not-a-knot cubic spline). The coefficients solve the collocation system, linear in y.
 * The system has k + 1 non-zero entries a row, so it is solved in band storage (O(n k^2) time, O(n k) memory) with the
 * values of the dense solve to the last bit. Takes the knots as a tensor-like (migration, D-009: was
 * `readonly number[]`).
 *
 * @param x - Points `[n]`, increasing.
 * @param y - Values `[n, ...]`.
 * @param k - Degree (default 3).
 * @param knots - Optional knots `[n + k + 1]` (default not-a-knot).
 * @returns The spline.
 * @throws OmaiError with code `value` for a value of y that is not finite (as scipy does by default).
 * @example
 * ```ts
 * import { makeInterpSpline } from 'omai-engine/numerics/interpolate'
 * import { item } from 'omai-engine/tensor'
 * Math.abs(item(makeInterpSpline([0, 1, 2, 3, 4], [0, 1, 8, 27, 64]).evaluate(2.5)) - 15.625) < 1e-12 // => true
 * ```
 */
export function makeInterpSpline(x: TensorLike, y: TensorLike, k = 3, knotVector?: TensorLike): BSpline {
  const xs = knots(x, 'makeInterpSpline')
  const [yv] = promoteFloat(y) as [Value]
  if (xs.length < k + 1) throw new OmaiError('value', `makeInterpSpline: degree ${k} needs at least ${k + 1} points`)
  const t = knotVector === undefined ? notAKnotKernel(xs, k) : toVector(knotVector, 'makeInterpSpline')
  const n = t.length - k - 1
  const probe = bspline(t, fromStorage(new Float64Array(n), [n], 'float64'), k)
  if (n === xs.length && yv.shape.length <= 2) {
    const { bandwidths, band } = bandedCollocation(t, k, n, xs)
    return bspline(t, solveBanded(bandwidths, band, yv), k)
  }
  const collocation = probe.designMatrix(xs)
  return bspline(t, solve(collocation, yv), k)
}

/**
 * The collocation matrix of a B-spline at its n data points, in LAPACK band storage: row i holds the k + 1 basis
 * functions that are not zero at x_i, in columns mu_i - k to mu_i (the same values as the design matrix, without its
 * n x n zeros), so the bandwidths are the largest distances of those columns from the diagonal.
 */
function bandedCollocation(
  t: readonly number[],
  k: number,
  n: number,
  xs: readonly number[],
): { readonly bandwidths: readonly [number, number]; readonly band: Tensor } {
  const spans = recursionSpansOf(t, k)
  const work = new Float64Array(k + 1)
  const spare = new Float64Array(k + 1)
  const starts = new Int32Array(n)
  const values = new Float64Array(n * (k + 1))
  let lower = 0
  let upper = 0
  for (let i = 0; i < n; i++) {
    const v = xs[i] ?? 0
    const mu = spanOf(t, k, n, v)
    values.set(localBasis(t, k, spans, v, mu, work, spare), i * (k + 1))
    starts[i] = mu - k
    lower = Math.max(lower, i - (mu - k))
    upper = Math.max(upper, mu - i)
  }
  // ab[upper + i - j, j] = A[i, j].
  const band = new Float64Array((lower + upper + 1) * n)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const column = (starts[i] as number) + j
      band[(upper + i - column) * n + column] = values[i * (k + 1) + j] as number
    }
  }
  return { bandwidths: [lower, upper], band: fromStorage(band, [lower + upper + 1, n], 'float64') }
}

/**
 * The least-squares spline with given knots (scipy.interpolate.make_lsq_spline): coefficients minimising
 * sum (w_i (y_i - s(x_i)))^2 (weights enter squared, as scipy and FITPACK), by the normal equations; linear (so
 * differentiable) in y. Takes the knots as a tensor-like (migration, D-009: was `readonly number[]`).
 *
 * @param x - Points `[m]`.
 * @param y - Values `[m, ...]`.
 * @param t - Knots `[q]` (with k + 1 repeated end knots, satisfying the Schoenberg-Whitney conditions).
 * @param k - Degree (default 3).
 * @param w - Optional weights `[m]`.
 * @returns The spline.
 * @example
 * ```ts
 * import { makeLsqSpline } from 'omai-engine/numerics/interpolate'
 * import { item } from 'omai-engine/tensor'
 * const xs = [0, 0.5, 1, 1.5, 2, 2.5, 3]
 * Math.abs(item(makeLsqSpline(xs, xs.map((v) => v * v), [0, 0, 0, 0, 1.5, 3, 3, 3, 3]).evaluate(1.2)) - 1.44) < 1e-12 // => true
 * ```
 */
export function makeLsqSpline(x: TensorLike, y: TensorLike, knotVector: TensorLike, k = 3, w?: TensorLike): BSpline {
  const t = toVector(knotVector, 'makeLsqSpline')
  const [xv] = promoteFloat(x) as [Value]
  const [yv] = promoteFloat(y) as [Value]
  const n = t.length - k - 1
  const probe = bspline(t, fromStorage(new Float64Array(n), [n], 'float64'), k)
  const basis = probe.designMatrix(primalOf(xv))
  const weights = w === undefined ? undefined : (promoteFloat(w)[0] as Value)
  const weighted = weights === undefined ? basis : mul(basis, reshape(mul(weights, weights), [-1, 1]))
  const bt = swapaxes(weighted, 0, 1)
  const normal = matmul(bt, basis)
  return bspline(t, solve(normal, matmul(bt, yv)), k)
}
