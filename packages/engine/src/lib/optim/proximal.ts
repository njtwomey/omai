/**
 * Proximal operators and projections, the building blocks of nonsmooth optimisation (the proximal operator of g maps x
 * to the point that balances a small g against staying near x): soft thresholding and the L2, elastic-net, SCAD, MCP,
 * hard-thresholding, group-lasso, nuclear-norm, Huber and L-infinity proxes, the conjugate prox by Moreau decomposition, and projections onto boxes,
 * simplices, norm balls, affine sets, half-spaces and the PSD cone.
 */

import { OmaiError } from '../base/index.ts'
import { eigh, solve, svd } from '../numerics/linalg/index.ts'
import {
  abs,
  add,
  asTensor,
  clip,
  div,
  expandDims,
  fromStorage,
  lessEqual,
  matmul,
  maximum,
  minimum,
  mul,
  neg,
  norm,
  relu,
  reshape,
  segmentSum,
  sign,
  sqrt,
  square,
  sub,
  sum,
  swapaxes,
  type TensorLike,
  take,
  toVector,
  type Value,
  where,
} from '../tensor/index.ts'
import { flatOf } from './_vector.ts'

/**
 * A proximal operator: prox_{t g}(x) = argmin_u g(u) + |u - x|^2 / (2 t). Operators act on values, so they are
 * differentiable wherever the proximal map is. `ProximalStep` of the variance-reduced methods is the same operator on a
 * flat vector of plain numbers; `flatProx` converts.
 */
export type Prox = (x: Value, t: number) => Value

/**
 * The proximal operator of t |x|_1, soft thresholding: sign(x) max(|x| - t, 0), computed as x - clip(x, -t, t).
 *
 * @param x - The point.
 * @param t - The threshold (a number, or one per entry for a weighted L1 norm).
 * @returns The thresholded value.
 * @concept proximal-operators
 * @example
 * ```ts
 * import { proxL1 } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxL1([3, -0.5, -2], 1)) // => [2, 0, -1]
 * ```
 */
export function proxL1(x: TensorLike, t: TensorLike): Value {
  const v = asTensor(x)
  return sub(v, clip(v, neg(t), t))
}

/**
 * The proximal operator of t |x|_2 (block soft thresholding): x max(1 - t / |x|_2, 0).
 *
 * @param x - The point (the whole value is one block).
 * @param t - The threshold.
 * @returns The shrunk value (zero when |x|_2 <= t).
 * @example
 * ```ts
 * import { proxL2 } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxL2([3, 4], 2.5)) // => [1.5, 2]
 * ```
 */
export function proxL2(x: TensorLike, t: number): Value {
  const v = asTensor(x)
  if (t === 0) return v
  return mul(v, relu(sub(1, div(t, maximum(norm(v), t)))))
}

/**
 * The proximal operator of (t / 2) |x|_2^2: x / (1 + t).
 *
 * @param x - The point.
 * @param t - The step.
 * @returns The scaled value.
 * @example
 * ```ts
 * import { proxSquaredL2 } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxSquaredL2([2, -4], 1)) // => [1, -2]
 * ```
 */
export function proxSquaredL2(x: TensorLike, t: number): Value {
  return div(asTensor(x), 1 + t)
}

/**
 * The proximal operator of the elastic net t (l1 |x|_1 + (l2 / 2) |x|_2^2): soft thresholding at t l1, then
 * shrinkage by 1 / (1 + t l2).
 *
 * @param x - The point.
 * @param t - The step.
 * @param weights - The L1 and L2 weights.
 * @returns The proximal point.
 * @example
 * ```ts
 * import { proxElasticNet } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxElasticNet([3, -1], 1, { l1: 1, l2: 1 })) // => [1, 0]
 * ```
 */
export function proxElasticNet(x: TensorLike, t: number, weights: { readonly l1: number; readonly l2: number }): Value {
  return div(proxL1(x, t * weights.l1), 1 + t * weights.l2)
}

/**
 * The proximal operator of t times the SCAD penalty (Fan and Li 2001), the thresholding rule that is soft near zero,
 * the identity for large entries and linear between: soft thresholding at t lambda for |x| <= (1 + t) lambda,
 * ((a - 1) x - sign(x) a t lambda) / (a - 1 - t) up to a lambda, and x beyond. With t = 1 it is Fan and Li's rule.
 *
 * @param x - The point.
 * @param t - The step (needs a > 1 + t, where the scaled problem is convex).
 * @param lambda - The penalty level.
 * @param a - The concavity parameter (default 3.7, Fan and Li's choice).
 * @returns The thresholded value.
 * @throws OmaiError with code `value` unless a > 1 + t.
 * @concept proximal-operators
 * @reference J. Fan and R. Li, Variable selection via nonconcave penalized likelihood and its oracle properties, JASA 96 (2001).
 * @example
 * ```ts
 * import { proxScad } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxScad([0.5, 1.5, -3, 5], 1, 1)).map((v) => Math.round(v * 1e6) / 1e6) // => [0, 0.5, -2.588235, 5]
 * ```
 */
export function proxScad(x: TensorLike, t: number, lambda: number, a = 3.7): Value {
  if (!(a > 1 + t)) throw new OmaiError('value', `proxScad: needs a > 1 + t, got a = ${a}, t = ${t}`)
  const v = asTensor(x)
  const size = abs(v)
  const linear = div(sub(mul(v, a - 1), mul(sign(v), a * t * lambda)), a - 1 - t)
  return where(lessEqual(size, (1 + t) * lambda), proxL1(v, t * lambda), where(lessEqual(size, a * lambda), linear, v))
}

/**
 * The proximal operator of t times the minimax concave penalty (MCP, Zhang 2010): firm thresholding, soft thresholding
 * at t lambda scaled by 1 / (1 - t / gamma) for |x| <= gamma lambda, and x beyond. With t = 1 it is Zhang's rule.
 *
 * @param x - The point.
 * @param t - The step (needs gamma > t).
 * @param lambda - The penalty level.
 * @param gamma - The concavity parameter (default 3).
 * @returns The thresholded value.
 * @throws OmaiError with code `value` unless gamma > t.
 * @concept proximal-operators
 * @reference C.-H. Zhang, Nearly unbiased variable selection under minimax concave penalty, Annals of Statistics 38 (2010).
 * @example
 * ```ts
 * import { proxMcp } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxMcp([0.5, 1.5, -4], 1, 1, 2)) // => [0, 1, -4]
 * ```
 */
export function proxMcp(x: TensorLike, t: number, lambda: number, gamma = 3): Value {
  if (!(gamma > t)) throw new OmaiError('value', `proxMcp: needs gamma > t, got gamma = ${gamma}, t = ${t}`)
  const v = asTensor(x)
  return where(lessEqual(abs(v), gamma * lambda), div(proxL1(v, t * lambda), 1 - t / gamma), v)
}

/**
 * Hard thresholding, the proximal operator of t (lambda^2 / 2) |x|_0: entries with |x| > lambda sqrt(t) are kept, the
 * others set to zero (at |x| = lambda sqrt(t) both are minimisers; zero is taken). With t = 1 the threshold is lambda.
 *
 * @param x - The point.
 * @param t - The step.
 * @param lambda - The threshold at unit step.
 * @returns The thresholded value.
 * @concept proximal-operators
 * @example
 * ```ts
 * import { proxHardThreshold } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxHardThreshold([0.5, -1.5, 1], 1, 1)) // => [0, -1.5, 0]
 * ```
 */
export function proxHardThreshold(x: TensorLike, t: number, lambda: number): Value {
  const v = asTensor(x)
  return where(lessEqual(abs(v), lambda * Math.sqrt(t)), 0, v)
}

/**
 * The proximal operator of the group lasso t sum_g w_g |x_g|_2: block soft thresholding of each group.
 *
 * @param x - The point, a vector.
 * @param t - The step.
 * @param groups - The group index (0, 1, ...) of each entry.
 * @param weights - One weight per group (default 1; `sqrt` of the group sizes is a common choice).
 * @returns The proximal point.
 * @example
 * ```ts
 * import { proxGroupLasso } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxGroupLasso([3, 4, 0.1, 0.1], 2.5, [0, 0, 1, 1])) // => [1.5, 2, 0, 0]
 * ```
 */
export function proxGroupLasso(x: TensorLike, t: number, groups: TensorLike, weights?: TensorLike): Value {
  const weightsFlat = weights === undefined ? undefined : toVector(weights, 'proxGroupLasso')
  const groupsFlat = toVector(groups, 'proxGroupLasso')
  const v = reshape(asTensor(x), [-1])
  if (groupsFlat.length !== v.shape[0]) throw new OmaiError('shape', 'proxGroupLasso: one group index per entry')
  const g = groupsFlat.reduce((m, i) => Math.max(m, i + 1), 0)
  const w = Float64Array.from({ length: g }, (_, i) => t * (weightsFlat?.[i] ?? 1))
  const ids = fromStorage(Int32Array.from(groupsFlat), [groupsFlat.length], 'int32')
  const norms = sqrt(segmentSum(square(v), ids, g))
  const thresholds = fromStorage(w, [g], 'float64')
  const factor = relu(sub(1, div(thresholds, maximum(norms, thresholds))))
  return reshape(mul(v, take(factor, ids)), asTensor(x).shape)
}

/**
 * The proximal operator of the nuclear norm t |X|_* (singular value thresholding): U max(s - t, 0) V^T.
 *
 * @param x - A matrix.
 * @param t - The threshold.
 * @returns The proximal point (differentiable where singular values are distinct).
 * @example
 * ```ts
 * import { proxNuclear } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxNuclear([[3, 0], [0, 1]], 2)) // => [[1, 0], [0, 0]]
 * ```
 */
export function proxNuclear(x: TensorLike, t: number): Value {
  const { u, s, vh } = svd(x)
  return matmul(mul(u, expandDims(relu(sub(s, t)), -2)), vh)
}

/**
 * The proximal operator of the Huber function t h_delta (quadratic within delta, linear outside), elementwise.
 *
 * @param x - The point.
 * @param t - The step.
 * @param delta - The Huber threshold.
 * @returns The proximal point.
 * @example
 * ```ts
 * import { proxHuber } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxHuber([1, 10], 1, 1)) // => [0.5, 9]
 * ```
 */
export function proxHuber(x: TensorLike, t: number, delta = 1): Value {
  const v = asTensor(x)
  return where(lessEqual(abs(v), delta * (1 + t)), div(v, 1 + t), sub(v, mul(sign(v), t * delta)))
}

/**
 * The proximal operator of t |x|_inf, by the Moreau decomposition: x - P_{t B_1}(x).
 *
 * @param x - The point.
 * @param t - The step.
 * @returns The proximal point.
 * @example
 * ```ts
 * import { proxLinf } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(proxLinf([3, 1], 1)) // => [2, 1]
 * ```
 */
export function proxLinf(x: TensorLike, t: number): Value {
  const v = asTensor(x)
  return sub(v, projectL1Ball(v, t))
}

/**
 * The proximal operator of the convex conjugate g*, from that of g by the Moreau decomposition:
 * prox_{t g*}(x) = x - t prox_{g / t}(x / t).
 *
 * @param prox - The proximal operator of g.
 * @returns The proximal operator of g*.
 * @example
 * ```ts
 * import { proxConjugate, proxL1 } from 'omai-engine/optim'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // The conjugate of |x|_1 is the indicator of the unit infinity ball: its prox clips to [-1, 1].
 * toArray(proxConjugate((x, t) => proxL1(x, t))(tensor([3, -0.5]), 2)) // => [1, -0.5]
 * ```
 */
export function proxConjugate(prox: Prox): Prox {
  return (x, t) => sub(x, mul(prox(div(x, t), 1 / t), t))
}

/**
 * Euclidean projection onto the box lo <= x <= hi (the proximal operator of its indicator).
 *
 * @param x - The point.
 * @param lo - Lower bounds (a number or one per entry; -Infinity for none).
 * @param hi - Upper bounds.
 * @returns The projection.
 * @concept projections
 * @example
 * ```ts
 * import { projectBox } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectBox([-2, 0.5, 3], 0, 1)) // => [0, 0.5, 1]
 * ```
 */
export function projectBox(x: TensorLike, lo: TensorLike, hi: TensorLike): Value {
  return clip(asTensor(x), lo, hi)
}

/**
 * Euclidean projection onto the nonnegative orthant: max(x, 0).
 *
 * @param x - The point.
 * @returns The projection.
 * @example
 * ```ts
 * import { projectNonnegative } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectNonnegative([-1, 2])) // => [0, 2]
 * ```
 */
export function projectNonnegative(x: TensorLike): Value {
  return maximum(asTensor(x), 0)
}

/** The simplex threshold tau and the support mask for projecting `a` onto {x >= 0, sum x = z}. */
function simplexThreshold(a: Float64Array, z: number): { readonly mask: Float64Array; readonly k: number } {
  const sorted = Float64Array.from(a).sort().reverse()
  let cumulative = 0
  let k = 0
  for (let i = 0; i < sorted.length; i++) {
    cumulative += sorted[i] ?? 0
    if ((sorted[i] ?? 0) - (cumulative - z) / (i + 1) > 0) k = i + 1
  }
  // The support is exactly the k largest entries. Testing v > tau instead disagrees with k when an entry ties with the
  // threshold up to rounding, and the result then does not sum to z.
  const size = Math.max(k, 1)
  const floor = sorted[size - 1] ?? 0
  let ties = size
  for (const v of a) if (v > floor) ties--
  return { mask: Float64Array.from(a, (v) => (v > floor || (v === floor && ties-- > 0) ? 1 : 0)), k: size }
}

/**
 * Euclidean projection onto the simplex {x >= 0, sum x = z} of the whole value (the sort-based algorithm of Held,
 * Wolfe and Crowder, as in Duchi et al. 2008), differentiable: on the support the derivative is the centring map.
 *
 * @param x - The point (flattened for the sum).
 * @param z - The simplex's total (default 1).
 * @returns The projection.
 * @concept projections
 * @example
 * ```ts
 * import { projectSimplex } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectSimplex([0.5, 1, -1])) // => [0.25, 0.75, 0]
 * ```
 */
export function projectSimplex(x: TensorLike, z = 1): Value {
  if (!(z > 0)) throw new OmaiError('value', `projectSimplex: the total must be positive, got ${z}`)
  const v = asTensor(x)
  const { mask, k } = simplexThreshold(flatOf(v), z)
  const m = fromStorage(mask, v.shape, 'float64')
  const tau = div(sub(sum(mul(v, m)), z), k)
  return mul(relu(sub(v, tau)), m)
}

/**
 * Euclidean projection onto the L1 ball {|x|_1 <= r} (Duchi et al. 2008): x itself inside the ball, otherwise
 * sign(x) times the projection of |x| onto the simplex of total r.
 *
 * @param x - The point.
 * @param r - The radius.
 * @returns The projection.
 * @concept projections
 * @example
 * ```ts
 * import { projectL1Ball } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectL1Ball([2, -1], 1)) // => [1, 0]
 * ```
 */
export function projectL1Ball(x: TensorLike, r = 1): Value {
  const v = asTensor(x)
  const a = flatOf(v)
  let l1 = 0
  for (const e of a) l1 += Math.abs(e)
  if (l1 <= r) return v
  return mul(sign(v), projectSimplex(abs(v), r))
}

/**
 * Euclidean projection onto the L2 ball {|x - c|_2 <= r}.
 *
 * @param x - The point.
 * @param r - The radius.
 * @param center - The centre (default 0).
 * @returns The projection.
 * @concept projections
 * @example
 * ```ts
 * import { projectL2Ball } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectL2Ball([6, 8], 5)) // => [3, 4]
 * ```
 */
export function projectL2Ball(x: TensorLike, r = 1, center: TensorLike = 0): Value {
  const d = sub(asTensor(x), center)
  return add(center, mul(d, minimum(1, div(r, maximum(norm(d), r)))))
}

/**
 * Euclidean projection onto the affine set {x : A x = b}: x - A^T (A A^T)^{-1} (A x - b), A of full row rank.
 *
 * @param x - The point, a vector `[n]`.
 * @param a - The matrix `[m, n]`.
 * @param b - The right-hand side `[m]`.
 * @returns The projection.
 * @concept projections
 * @example
 * ```ts
 * import { projectAffine } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectAffine([1, 1], [[1, 1]], [0])) // => [0, 0]
 * ```
 */
export function projectAffine(x: TensorLike, a: TensorLike, b: TensorLike): Value {
  const av = asTensor(a)
  const xv = reshape(asTensor(x), [-1, 1])
  const residual = sub(matmul(av, xv), reshape(asTensor(b), [-1, 1]))
  const at = swapaxes(av, 0, 1)
  return reshape(sub(xv, matmul(at, solve(matmul(av, at), residual))), [-1])
}

/**
 * Euclidean projection onto the half-space {x : a . x <= b}.
 *
 * @param x - The point, a vector.
 * @param a - The normal.
 * @param b - The offset.
 * @returns The projection.
 * @concept projections
 * @example
 * ```ts
 * import { projectHalfspace } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectHalfspace([2, 2], [1, 1], 2)) // => [1, 1]
 * ```
 */
export function projectHalfspace(x: TensorLike, a: TensorLike, b: number): Value {
  const xv = asTensor(x)
  const av = asTensor(a)
  const excess = relu(sub(sum(mul(av, xv)), b))
  return sub(xv, mul(av, div(excess, sum(square(av)))))
}

/**
 * Euclidean (Frobenius) projection onto the nuclear-norm ball {|X|_* <= r}: the singular values are projected onto
 * the L1 ball.
 *
 * @param x - A matrix.
 * @param r - The radius.
 * @returns The projection.
 * @concept projections
 * @example
 * ```ts
 * import { projectNuclearBall } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectNuclearBall([[3, 0], [0, 1]], 2)) // => [[2, 0], [0, 0]]
 * ```
 */
export function projectNuclearBall(x: TensorLike, r = 1): Value {
  const { u, s, vh } = svd(x)
  return matmul(mul(u, expandDims(projectL1Ball(s, r), -2)), vh)
}

/**
 * Projection of a symmetric matrix onto the positive semidefinite cone: eigenvalues clipped at zero.
 *
 * @param x - A symmetric matrix (its symmetric part is used).
 * @returns The nearest positive semidefinite matrix in the Frobenius norm.
 * @concept projections
 * @example
 * ```ts
 * import { projectPsd } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(projectPsd([[1, 0], [0, -1]])) // => [[1, 0], [0, 0]]
 * ```
 */
export function projectPsd(x: TensorLike): Value {
  const v = asTensor(x)
  const symmetric = mul(add(v, swapaxes(v, -1, -2)), 0.5)
  const { eigenvalues, eigenvectors } = eigh(symmetric)
  return matmul(mul(eigenvectors, expandDims(relu(eigenvalues), -2)), swapaxes(eigenvectors, -1, -2))
}
