/**
 * Hyperbolic geometry in the Poincare ball and the hyperboloid (Lorentz) model, as used for embeddings of trees and
 * hierarchies (Nickel and Kiela 2017, Ganea, Becigneul and Hofmann 2018): Mobius addition and scalar multiplication, the
 * distance, the exponential and logarithmic maps, geodesics, the projection back into the ball and the maps between the two
 * models. The curvature is -c (default c = 1) and the points are the last axis of a tensor, with any leading axes as a
 * batch; every operation is built from tensor operations, so it takes numbers, tensors and traced values alike and
 * `grad` gives the gradients a Riemannian optimiser rescales. As c goes to 0 the ball becomes Euclidean space: Mobius
 * addition is vector addition, the exponential map is x + v and the distance is twice the Euclidean one.
 */

import { customVjp } from '../../autodiff/index.ts'
import { OmaiError } from '../../base/index.ts'
import {
  add,
  arccosh,
  arcsinh,
  arctan2,
  arctanh,
  broadcastShapes,
  broadcastTo,
  concat,
  div,
  equal,
  exp,
  expandDims,
  expm1,
  greater,
  linspace,
  maximum,
  mul,
  primalOf,
  promoteFloat,
  reshape,
  sin,
  sliceAxis,
  sqrt,
  square,
  stack,
  sub,
  sum,
  sumToShape,
  type TensorLike,
  tanh,
  type Value,
  where,
} from '../../tensor/index.ts'

/** The curvature option of the ball operations. */
export interface BallOptions {
  /** The ball has curvature -c (default 1): the points are the vectors of norm below 1 / sqrt(c). */
  readonly curvature?: number
}

const TINY = 1e-15

function curvatureOf(who: string, options: BallOptions): number {
  const c = options.curvature ?? 1
  if (!(c > 0 && Number.isFinite(c))) throw new OmaiError('value', `${who}: the curvature must be positive and finite`)
  return c
}

const fl = (x: TensorLike): Value => promoteFloat(x)[0] as Value
const inner = (u: Value, v: Value): Value => sum(mul(u, v), -1, true)
const sq = (u: Value): Value => inner(u, u)
/** The norm along the last axis, kept, bounded below so its gradient is finite at 0. */
const length = (u: Value): Value => sqrt(maximum(sq(u), TINY * TINY))
const dropLast = (x: Value): Value => reshape(x, (x.shape as readonly number[]).slice(0, -1))
/** The argument of an artanh kept away from 1, so points at the boundary stay finite. */
/** 1 - c|x|^2 as (1 - r)(1 + r) with r = sqrt(c)|x|, kept above 1e-150 so a product of two stays above 1e-300. */
const ballFactor = (x: Value, root: number): Value => {
  const r = mul(sqrt(maximum(sq(x), TINY * TINY)), root)
  return maximum(mul(sub(1, r), add(1, r)), 1e-150)
}
const belowOne = (x: Value): Value => where(greater(x, 1 - 1e-12), 1 - 1e-12, x)

/**
 * Mobius addition u (+) v in the Poincare ball (Ganea et al. 2018): the hyperbolic analogue of vector addition,
 * ((1 + 2c<u,v> + c|v|^2) u + (1 - c|u|^2) v) / (1 + 2c<u,v> + c^2 |u|^2 |v|^2). Neither commutative nor associative, but a
 * (+) x is the isometry of the ball that carries 0 to a, and (-u) (+) u = 0.
 *
 * @param u - Points `[..., d]` of the ball.
 * @param v - Points `[..., d]`.
 * @param options - The curvature.
 * @returns The sums `[..., d]`.
 * @concept hyperbolic-geometry
 * @index function Mobius addition in the Poincare ball.
 * @example
 * ```ts
 * import { mobiusAdd } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(mobiusAdd([0.5, 0], [0.5, 0])) // => [0.8, 0]
 * ```
 */
export function mobiusAdd(u: TensorLike, v: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('mobiusAdd', options)
  const a = fl(u)
  const b = fl(v)
  const uv = inner(a, b)
  const uu = sq(a)
  const vv = sq(b)
  const cross = add(1, mul(uv, 2 * c))
  const numerator = add(mul(add(cross, mul(vv, c)), a), mul(sub(1, mul(uu, c)), b))
  const denominator = add(cross, mul(mul(uu, vv), c * c))
  return div(numerator, denominator)
}

/**
 * Mobius scalar multiplication r (x) x = tanh(r artanh(sqrt(c) |x|)) x / (sqrt(c) |x|): the point a fraction r of the way
 * along the geodesic from 0 to x (and beyond it for r above 1).
 *
 * @param r - The scalar (or a tensor that broadcasts against the points' leading axes).
 * @param x - Points `[..., d]`.
 * @param options - The curvature.
 * @returns The scaled points `[..., d]`.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { mobiusScale, poincareDistance } from 'omai-engine/numerics/geometry'
 * import { item } from 'omai-engine/tensor'
 * // Halving a point halves its distance from the origin.
 * const d = (r: number) => item(poincareDistance([0, 0], mobiusScale(r, [0.6, 0.3])))
 * Math.round(d(0.5) * 2 * 1e9) / 1e9 === Math.round(d(1) * 1e9) / 1e9 // => true
 * ```
 */
export function mobiusScale(r: TensorLike, x: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('mobiusScale', options)
  const p = fl(x)
  const root = Math.sqrt(c)
  const n = length(p)
  return mul(div(tanh(mul(arctanh(belowOne(mul(n, root))), fl(r))), mul(n, root)), p)
}

/**
 * The Poincare distance d(u, v) = arcosh(1 + 2c|u - v|^2 / ((1 - c|u|^2)(1 - c|v|^2))) / sqrt(c) (Nickel and Kiela 2017,
 * eq. 1 for c = 1), the length of the geodesic between the points. It is also (2 / sqrt(c)) artanh(sqrt(c) |(-u) (+) v|).
 * It is evaluated as (2 / sqrt(c)) asinh(sqrt(c) |u - v| / sqrt((1 - c|u|^2)(1 - c|v|^2))), the same number without the
 * cancellation of arcosh near 1 and with each factor 1 - c|u|^2 written as (1 - sqrt(c)|u|)(1 + sqrt(c)|u|), so points a
 * distance 1e-12 or 1e-14 from the boundary (a deep tree of Sarkar's construction) keep their distance, which grows like
 * the logarithm of 1 / (1 - |u|). The accuracy is then that of the points: a coordinate is a double, so 1 - |u| is known to
 * about 1e-16 in absolute terms, and the distance to about 1e-16 / (1 - |u|) relative to the factor. A point outside the
 * ball, or on its boundary, has its factor bounded below by 1e-150, so the distance stays finite and its gradient is zero
 * there. The reverse rule is written by hand (the gradient of Nickel and Kiela 2017, eq. 4, for both points and any
 * curvature, with the same factored denominators), so a training step that differentiates thousands of distances does not
 * replay the forward operations; the second derivative and forward mode go through the transpose of that rule.
 *
 * @param u - Points `[..., d]` of the ball.
 * @param v - Points `[..., d]`.
 * @param options - The curvature.
 * @returns The distances `[...]` (a 0-d value for single vectors).
 * @concept hyperbolic-geometry
 * @index function Poincare-ball distance, differentiable.
 * @example
 * ```ts
 * import { poincareDistance } from 'omai-engine/numerics/geometry'
 * import { item } from 'omai-engine/tensor'
 * // From the origin the distance is 2 artanh of the norm: 2 artanh(0.5) = ln 3.
 * Math.round(item(poincareDistance([0, 0], [0.5, 0])) * 1e9) / 1e9 // => 1.098612289
 * ```
 */
export function poincareDistance(u: TensorLike, v: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('poincareDistance', options)
  return distanceOf(c)(fl(u), fl(v))
}

const distanceCache = new Map<number, (a: Value, b: Value) => Value>()

/** The distance of curvature c as a function with the hand-written reverse rule below, built once per curvature. */
function distanceOf(c: number): (a: Value, b: Value) => Value {
  const known = distanceCache.get(c)
  if (known !== undefined) return known
  const root = Math.sqrt(c)
  const made = customVjp({
    name: 'poincareDistance',
    forward: (a, b) => {
      const denominator = mul(ballFactor(a, root), ballFactor(b, root))
      const squared = div(mul(sq(sub(a, b)), c), denominator)
      return dropLast(mul(arcsinh(sqrt(maximum(squared, 1e-300))), 2 / root))
    },
    vjp: (g, [a, b]) => {
      const p = a as Value
      const q = b as Value
      const diff = sub(p, q)
      const gap = mul(sq(diff), c)
      const alpha = ballFactor(p, root)
      const beta = ballFactor(q, root)
      const product = mul(alpha, beta)
      const s = div(gap, product)
      const common = div(mul(expandDims(g, -1), 2 * root), mul(product, sqrt(maximum(mul(s, add(s, 1)), 1e-300))))
      return [
        sumToShape(mul(common, add(diff, mul(div(gap, alpha), p))), p.shape),
        sumToShape(mul(common, sub(mul(div(gap, beta), q), diff)), q.shape),
      ]
    },
  })
  distanceCache.set(c, made)
  return made
}

/**
 * The Euclidean gradient of the Poincare distance (c = 1) with respect to its first point (Nickel and Kiela 2017, eq. 4):
 * with a = 1 - |u|^2, b = 1 - |v|^2 and g = 1 + 2|u - v|^2 / (a b), it is
 * 4 / (b sqrt(g^2 - 1)) ((|v|^2 - 2<u, v> + 1) u / a^2 - v / a). It is what `grad` of {@link poincareDistance} gives, in closed
 * form; the Riemannian gradient is this times (1 - |u|^2)^2 / 4.
 *
 * @param u - The point differentiated, `[..., d]`.
 * @param v - The other point `[..., d]`; the points must differ.
 * @returns The gradient `[..., d]`.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { poincareDistanceGradient } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * // From the origin the distance grows at rate 2 along the line to v: the gradient at 0 is -2 along v.
 * toArray(poincareDistanceGradient([0, 0], [0.5, 0])) // => [-2, 0]
 * ```
 */
export function poincareDistanceGradient(u: TensorLike, v: TensorLike): Value {
  const a = fl(u)
  const b = fl(v)
  const alpha = sub(1, sq(a))
  const beta = sub(1, sq(b))
  // gamma - 1 = delta, and gamma^2 - 1 = delta (delta + 2) without the cancellation of gamma^2 - 1 for gamma near 1.
  const delta = div(mul(sq(sub(a, b)), 2), mul(alpha, beta))
  const scale = div(4, mul(beta, sqrt(maximum(mul(delta, add(delta, 2)), TINY))))
  const first = mul(div(add(sub(sq(b), mul(inner(a, b), 2)), 1), square(alpha)), a)
  return mul(scale, sub(first, div(b, alpha)))
}

/**
 * The exponential map exp_x(v) = x (+) (tanh(sqrt(c) lambda_x |v| / 2) v / (sqrt(c) |v|)) with lambda_x = 2 / (1 - c|x|^2):
 * the point reached by following the geodesic from x with initial velocity v for unit time. For c going to 0 it is x + v.
 *
 * @param x - Base points `[..., d]`.
 * @param v - Tangent vectors `[..., d]`.
 * @param options - The curvature.
 * @returns The points `[..., d]`.
 * @concept hyperbolic-geometry
 * @index function Exponential map of the Poincare ball.
 * @example
 * ```ts
 * import { expMap, poincareDistance } from 'omai-engine/numerics/geometry'
 * import { item } from 'omai-engine/tensor'
 * // The distance travelled is the tangent vector's length in the metric at x: lambda_x |v| = 2 * 0.5 at the origin.
 * Math.round(item(poincareDistance([0, 0], expMap([0, 0], [0.5, 0]))) * 1e9) / 1e9 // => 1
 * ```
 */
export function expMap(x: TensorLike, v: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('expMap', options)
  const base = fl(x)
  const w = fl(v)
  const root = Math.sqrt(c)
  const lambda = div(2, sub(1, mul(sq(base), c)))
  const n = length(w)
  const step = mul(div(tanh(mul(mul(lambda, n), root / 2)), mul(n, root)), w)
  return mobiusAdd(base, step, options)
}

/**
 * The logarithmic map log_x(y) = (2 / (sqrt(c) lambda_x)) artanh(sqrt(c) |(-x) (+) y|) ((-x) (+) y) / |(-x) (+) y|, the inverse
 * of {@link expMap}: the tangent vector at x that points to y, of length the distance in the metric at x.
 *
 * @param x - Base points `[..., d]`.
 * @param y - Target points `[..., d]`.
 * @param options - The curvature.
 * @returns The tangent vectors `[..., d]`.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { expMap, logMap } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * const back = toArray(logMap([0.1, 0.2], expMap([0.1, 0.2], [0.3, -0.1]))) as number[]
 * back.map((v) => Math.round(v * 1e9) / 1e9) // => [0.3, -0.1]
 * ```
 */
export function logMap(x: TensorLike, y: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('logMap', options)
  const base = fl(x)
  const root = Math.sqrt(c)
  const lambda = div(2, sub(1, mul(sq(base), c)))
  const w = mobiusAdd(mul(base, -1), fl(y), options)
  const n = length(w)
  return mul(div(mul(arctanh(belowOne(mul(n, root))), 2), mul(mul(lambda, n), root)), w)
}

/**
 * The exponential map at the origin, tanh(sqrt(c) |v|) v / (sqrt(c) |v|): tangent vectors of the origin to points of the
 * ball (the map a hyperbolic layer applies to Euclidean features).
 *
 * @param v - Tangent vectors `[..., d]`.
 * @param options - The curvature.
 * @returns The points `[..., d]`.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { expMap0, logMap0 } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * const back = toArray(logMap0(expMap0([0.3, -0.7]))) as number[]
 * back.map((v) => Math.round(v * 1e9) / 1e9) // => [0.3, -0.7]
 * ```
 */
export function expMap0(v: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('expMap0', options)
  const w = fl(v)
  const root = Math.sqrt(c)
  const n = length(w)
  return mul(div(tanh(mul(n, root)), mul(n, root)), w)
}

/**
 * The logarithmic map at the origin, artanh(sqrt(c) |y|) y / (sqrt(c) |y|), the inverse of {@link expMap0}.
 *
 * @param y - Points `[..., d]` of the ball.
 * @param options - The curvature.
 * @returns The tangent vectors `[..., d]`.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { logMap0 } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * Math.round((toArray(logMap0([0.5, 0])) as number[])[0] * 1e9) / 1e9 // => 0.549306144
 * ```
 */
export function logMap0(y: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('logMap0', options)
  const p = fl(y)
  const root = Math.sqrt(c)
  const n = length(p)
  return mul(div(arctanh(belowOne(mul(n, root))), mul(n, root)), p)
}

/** How the points of a {@link geodesic} are spaced along its arc. */
export type GeodesicSpacing = 'hyperbolic' | 'euclidean'

/** Options of {@link geodesic}. */
export interface GeodesicOptions extends BallOptions {
  /**
   * `'hyperbolic'` (default) spaces the points evenly in the ball's distance, so they crowd towards the boundary on the
   * page; `'euclidean'` spaces them evenly in the arc length one sees, which draws a smooth curve with few points.
   */
  readonly spacing?: GeodesicSpacing
}

// sin(z) / z, one at zero.
const sinc = (z: Value): Value => {
  const zero = equal(primalOf(z), 0)
  return where(zero, 1, div(sin(z), where(zero, 1, z)))
}

/**
 * The points of the geodesic arc from a to b at even Euclidean arc length. The arc lies on the circle through the two
 * points that meets the boundary at right angles; with w the part of the chord's midpoint perpendicular to the chord,
 * its half-angle is atan2(|b - a| |w|, 1/c - a.b), and every term below stays finite as the circle straightens (w = 0)
 * or the points meet.
 */
function evenArc(a: Value, b: Value, t: Value, c: number): Value {
  const norm = (v: Value): Value => {
    const squared = sq(v)
    const zero = equal(primalOf(squared), 0)
    return where(zero, 0, sqrt(where(zero, 1, squared)))
  }
  const middle = mul(add(a, b), 0.5)
  const chord = sub(b, a)
  const length = norm(chord)
  const along = div(chord, where(equal(primalOf(length), 0), 1, length))
  const w = sub(middle, mul(inner(middle, along), along))
  const wn = norm(w)
  const x = sub(1 / c, inner(a, b))
  const half = arctan2(mul(length, wn), x)
  const flat = equal(primalOf(wn), 0)
  const perW = where(flat, div(length, x), div(half, where(flat, 1, wn)))
  const bulge = sqrt(add(square(x), square(mul(length, wn))))
  const s = sub(1, t)
  const centred = sub(mul(t, 2), 1)
  const along2 = div(mul(centred, sinc(mul(centred, half))), mul(sinc(half), 2))
  const across = mul(mul(bulge, square(perW)), mul(mul(t, sinc(mul(t, half))), mul(s, sinc(mul(s, half)))))
  return sub(add(middle, mul(along2, chord)), mul(across, w))
}

/**
 * Points along the geodesic from u to v, u (+) (t (x) ((-u) (+) v)) for `steps` values of t from 0 to 1: the arc of the circle
 * through the points that meets the boundary at right angles, or the straight segment when they lie on a diameter. The points
 * are evenly spaced in hyperbolic distance, or in Euclidean arc length with `spacing: 'euclidean'`, and the first and last
 * are u and v themselves.
 *
 * The arc is computed on the hyperboloid, where the point at t is (sinh((1 - t) theta) x_u + sinh(t theta) x_v) / sinh(theta)
 * for the angle theta = sqrt(c) d(u, v), with the sines written as decaying exponentials; the Mobius form above divides a
 * difference of two numbers within 1e-16 of each other once the points are within 1e-13 of the boundary (it gave NaN and
 * points outside the ball there). Near the boundary the points are as exact as their doubles allow: 1 - |u| is known to about
 * 1e-16, so the arc is that of the points to a relative error of about 1e-16 / (1 - |u|).
 *
 * @param u - The start `[..., d]`.
 * @param v - The end `[..., d]`.
 * @param steps - The number of points, at least 2.
 * @param options - The curvature and the `spacing`.
 * @returns The points `[steps, ..., d]`.
 * @throws OmaiError with code `value` unless steps is an integer of at least 2.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { geodesic } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * // Along a diameter the midpoint of [-0.5, 0] and [0.5, 0] is the origin.
 * const mid = (toArray(geodesic([-0.5, 0], [0.5, 0], 3)) as number[][])[1] as number[]
 * mid.every((v) => Math.abs(v) < 1e-12) // => true
 * ```
 */
export function geodesic(u: TensorLike, v: TensorLike, steps: number, options: GeodesicOptions = {}): Value {
  if (!(Number.isInteger(steps) && steps >= 2))
    throw new OmaiError('value', 'geodesic: steps must be an integer of at least 2')
  const c = curvatureOf('geodesic', options)
  const shape = broadcastShapes(fl(u).shape, fl(v).shape)
  const a = broadcastTo(u, shape)
  const b = broadcastTo(v, shape)
  if (steps === 2) return stack([a, b], 0)
  const t = reshape(linspace(0, 1, steps), [steps, ...shape.map(() => 1)])
  if (options.spacing === 'euclidean') {
    const points = sliceAxis(evenArc(a, b, t, c), 0, 1, steps - 1)
    return concat([expandDims(a, 0), points, expandDims(b, 0)], 0)
  }
  // theta, floored so two equal points give weights 1 - t and t instead of 0 / 0.
  const theta = maximum(mul(expandDims(poincareDistance(a, b, options), -1), Math.sqrt(c)), 1e-12)
  // sinh(s theta) / sinh(theta) = exp(-(1 - s) theta) expm1(-2 s theta) / expm1(-2 theta), finite for any theta.
  const weight = (s: Value): Value =>
    mul(exp(mul(mul(sub(1, s), theta), -1)), div(expm1(mul(mul(s, theta), -2)), expm1(mul(theta, -2))))
  const x = add(mul(weight(sub(1, t)), poincareToLorentz(a, options)), mul(weight(t), poincareToLorentz(b, options)))
  const inside = sliceAxis(lorentzToPoincare(x, options), 0, 1, steps - 1)
  return concat([expandDims(a, 0), inside, expandDims(b, 0)], 0)
}

/** Options of {@link projectToBall}. */
export interface ProjectOptions extends BallOptions {
  /** How far inside the boundary a projected point is put, as a share of the radius (default 1e-5). */
  readonly eps?: number
}

/**
 * Put points that have left the ball back inside it: a point of norm at least (1 - eps) / sqrt(c) is scaled to that norm,
 * the rest are unchanged. After a Euclidean step the iterates of a Poincare embedding need it.
 *
 * @param x - Points `[..., d]`.
 * @param options - The curvature and eps.
 * @returns The points `[..., d]`.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { projectToBall } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * const p = toArray(projectToBall([[3, 4], [0.3, 0.4]], { eps: 0.1 })) as number[][]
 * p.map((row) => row.map((v) => Math.round(v * 1e9) / 1e9)) // => [[0.54, 0.72], [0.3, 0.4]]
 * ```
 */
export function projectToBall(x: TensorLike, options: ProjectOptions = {}): Value {
  const c = curvatureOf('projectToBall', options)
  const p = fl(x)
  const radius = (1 - (options.eps ?? 1e-5)) / Math.sqrt(c)
  const n = length(p)
  return where(greater(n, radius), mul(div(p, n), radius), p)
}

/**
 * The Lorentz (Minkowski) inner product -u_0 v_0 + sum_i u_i v_i of points of the hyperboloid model, whose first
 * coordinate is the time axis.
 *
 * @param u - Points `[..., d + 1]`.
 * @param v - Points `[..., d + 1]`.
 * @returns The products `[...]`.
 * @concept hyperbolic-geometry
 * @index function Lorentz inner product of the hyperboloid model.
 * @example
 * ```ts
 * import { lorentzInner } from 'omai-engine/numerics/geometry'
 * import { item } from 'omai-engine/tensor'
 * item(lorentzInner([2, 1, 0], [3, 0, 1])) // => -6
 * ```
 */
export function lorentzInner(u: TensorLike, v: TensorLike): Value {
  const a = fl(u)
  const b = fl(v)
  const last = (a.shape[a.shape.length - 1] as number) ?? 0
  const time = mul(sliceAxis(a, -1, 0, 1), sliceAxis(b, -1, 0, 1))
  const space = inner(sliceAxis(a, -1, 1, last), sliceAxis(b, -1, 1, last))
  return dropLast(sub(space, time))
}

/**
 * The distance on the hyperboloid with curvature -c, arcosh(-c <x, y>_L) / sqrt(c), equal to the Poincare distance of the
 * corresponding points.
 *
 * @param x - Points `[..., d + 1]` with <x, x>_L = -1 / c.
 * @param y - Points `[..., d + 1]`.
 * @param options - The curvature.
 * @returns The distances `[...]`.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { lorentzDistance, poincareToLorentz } from 'omai-engine/numerics/geometry'
 * import { item } from 'omai-engine/tensor'
 * // The origin of the ball is (1, 0, 0) on the hyperboloid.
 * Math.round(item(lorentzDistance(poincareToLorentz([0, 0]), poincareToLorentz([0.5, 0]))) * 1e9) / 1e9 // => 1.098612289
 * ```
 */
export function lorentzDistance(x: TensorLike, y: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('lorentzDistance', options)
  return div(arccosh(maximum(mul(lorentzInner(x, y), -c), 1 + TINY)), Math.sqrt(c))
}

/**
 * The hyperboloid point above a point of the Poincare ball (stereographic projection from the point (-1/sqrt(c), 0)):
 * ((1 + c|p|^2) / sqrt(c), 2 p) / (1 - c|p|^2).
 *
 * @param p - Points `[..., d]` of the ball.
 * @param options - The curvature.
 * @returns The points `[..., d + 1]` of the hyperboloid.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { poincareToLorentz } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * const x = toArray(poincareToLorentz([0.6, 0])) as number[]
 * x.map((v) => Math.round(v * 1e9) / 1e9) // => [2.125, 1.875, 0]
 * ```
 */
export function poincareToLorentz(p: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('poincareToLorentz', options)
  const point = fl(p)
  const shell = ballFactor(point, Math.sqrt(c))
  return concat([div(add(1, mul(sq(point), c)), mul(shell, Math.sqrt(c))), div(mul(point, 2), shell)], -1)
}

/**
 * The point of the Poincare ball under a point of the hyperboloid, x_{1:} / (1 + sqrt(c) x_0), the inverse of
 * {@link poincareToLorentz}.
 *
 * @param x - Points `[..., d + 1]` of the hyperboloid.
 * @param options - The curvature.
 * @returns The points `[..., d]` of the ball.
 * @concept hyperbolic-geometry
 * @example
 * ```ts
 * import { lorentzToPoincare } from 'omai-engine/numerics/geometry'
 * import { toArray } from 'omai-engine/tensor'
 * const p = toArray(lorentzToPoincare([2.125, 1.875, 0])) as number[]
 * p.map((v) => Math.round(v * 1e9) / 1e9) // => [0.6, 0]
 * ```
 */
export function lorentzToPoincare(x: TensorLike, options: BallOptions = {}): Value {
  const c = curvatureOf('lorentzToPoincare', options)
  const point = fl(x)
  const last = (point.shape[point.shape.length - 1] as number) ?? 0
  return div(sliceAxis(point, -1, 1, last), add(1, mul(sliceAxis(point, -1, 0, 1), Math.sqrt(c))))
}
