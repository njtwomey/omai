/**
 * Polynomial interpolation through points: the stable barycentric form (scipy's `BarycentricInterpolator`) and its
 * weights, the Lagrange power-basis form kept for teaching, Chebyshev and equispaced nodes, Chebyshev interpolants that
 * avoid the Runge phenomenon, Lebesgue constants, and Runge's function itself.
 */

import { maxOf, minOf, OmaiError } from '../../base/index.ts'
import {
  abs,
  add,
  any,
  cast,
  concreteOrThrow,
  div,
  equal,
  eye,
  fromStorage,
  linspace,
  matmul,
  mul,
  primalOf,
  promoteFloat,
  reshape,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  toVector,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { vectorOf } from '../_vector.ts'

/** A barycentric polynomial interpolant. */
export interface Barycentric {
  readonly nodes: Tensor
  /** The barycentric weights w_j = 1 / prod_{k != j} (x_j - x_k), rescaled. */
  readonly weights: Tensor
  /** Values at query points `[q]` (or a scalar). */
  readonly evaluate: (x: TensorLike) => Value
  /**
   * The derivative of the given order (default 1) at query points `[q]` (or a scalar), exact for the polynomial: from the
   * differentiation matrix at the nodes, then the same barycentric form. Zero from order n on.
   */
  readonly derivative: (x: TensorLike, order?: number) => Value
}

/**
 * Polynomial interpolation in the second (true) barycentric form (scipy.interpolate.BarycentricInterpolator):
 * p(x) = sum_j (w_j y_j / (x - x_j)) / sum_j (w_j / (x - x_j)), stable and O(n) per point. Differentiable in the values
 * and the query points away from the nodes; exact at the nodes (where the slope in the query is not carried: use the exact
 * `derivative`, which is also available to any order). Takes the weights as a tensor-like (migration, D-009: were
 * `readonly number[]`).
 *
 * @param x - Distinct nodes `[n]`.
 * @param y - Values `[n]`.
 * @param weights - Optional precomputed weights `[n]` (for example Chebyshev weights).
 * @returns The interpolant.
 * @concept polynomial-interpolation
 * @example
 * ```ts
 * import { barycentric } from 'omai-engine/numerics/interpolate'
 * import { item } from 'omai-engine/tensor'
 * item(barycentric([0, 1, 2], [1, 3, 7]).evaluate(1.5)) // => 4.75
 * ```
 */
export function barycentric(x: TensorLike, y: TensorLike, weights?: TensorLike): Barycentric {
  const xs = toFlat(concreteOrThrow(promoteFloat(x)[0] as Tensor, 'barycentric'))
  const [yv] = promoteFloat(y) as [Value]
  const n = xs.length
  if (yv.shape[0] !== n) throw new OmaiError('shape', 'barycentric: x and y must have the same length')
  let w = weights === undefined ? weightsKernel(xs) : [...toVector(weights, 'barycentric')]
  const scale = maxOf(w.map(Math.abs))
  w = w.map((v) => v / scale)
  const nodes = fromStorage(Float64Array.from(xs), [n], 'float64')
  const wt = fromStorage(Float64Array.from(w), [n], 'float64')
  const evaluate = (query: TensorLike): Value => {
    const [q] = promoteFloat(query) as [Value]
    const basis = basisMatrix(nodes, wt, q)
    return reshape(sum(mul(basis, reshape(yv, [1, n])), 1), q.shape)
  }
  const derivative = (query: TensorLike, order = 1): Value => {
    if (order === 0) return evaluate(query)
    // The derivative of a polynomial of degree n - 1 is a polynomial of degree n - 1 - order: its values at the nodes
    // determine it, and the same barycentric form evaluates it.
    const values = reshape(matmul(differentiationMatrix(nodes, order, wt), reshape(yv, [n, 1])), [n])
    return barycentric(nodes, values, wt).evaluate(query)
  }
  return { nodes, weights: wt, evaluate, derivative }
}

/**
 * The Lagrange basis at the query points: entry [r, j] is l_j(x_r) = (w_j / (x_r - x_j)) / sum_k (w_k / (x_r - x_k)). A query
 * that is a node gives the unit row of that node (the fraction would be 0 / 0 there). Differentiable in the query.
 */
function basisMatrix(nodes: Tensor, weights: Tensor, q: Value): Value {
  const n = nodes.shape[0] as number
  const qf = reshape(q, [-1, 1])
  const row = reshape(nodes, [1, n])
  const hit = equal(primalOf(qf), row)
  // At a node use a difference of 1 to keep the arithmetic finite; the row is replaced below.
  const terms = div(reshape(weights, [1, n]), where(hit, 1, sub(qf, row)))
  const smooth = div(terms, reshape(sum(terms, 1), [-1, 1]))
  return where(reshape(any(hit, 1), [-1, 1]), cast(hit, 'float64'), smooth)
}

/**
 * Barycentric weights 1 / prod_{k != j} (x_j - x_k), computed with a scaling that avoids overflow (a common factor, so
 * the ratios of the weights are exact). Takes and returns tensors (migration, D-009: was `readonly number[]` to
 * `number[]`).
 *
 * @param x - Distinct nodes `[n]`.
 * @returns The weights `[n]`, up to one common positive factor.
 * @throws OmaiError with code `value` for repeated nodes, `shape` unless `x` is a vector, and `not-differentiable` for
 *   a traced value.
 * @example
 * ```ts
 * import { barycentricWeights } from 'omai-engine/numerics/interpolate'
 * import { toFlat } from 'omai-engine/tensor'
 * const w = toFlat(barycentricWeights([0, 1, 2]))
 * w.map((v) => v / (w[0] ?? 1)) // => [1, -2, 1]
 * ```
 */
export function barycentricWeights(nodes: TensorLike): Tensor<'float64', [number]> {
  return vectorOf(weightsKernel(toVector(nodes, 'barycentricWeights')))
}

/** The weights divided by the largest in size, so that sums of their ratios stay in range. */
function scaledWeights(x: readonly number[]): number[] {
  const w = weightsKernel(x)
  const scale = maxOf(w.map(Math.abs))
  return w.map((v) => v / scale)
}

function weightsKernel(x: readonly number[]): number[] {
  const n = x.length
  const span = maxOf(x) - minOf(x) || 1
  // Dividing each difference by span / 4 keeps the products in range (the capacity of the interval).
  const c = span / 4
  return x.map((xj, j) => {
    let p = 1
    for (let k = 0; k < n; k++) if (k !== j) p *= (xj - (x[k] ?? 0)) / c
    if (p === 0) throw new OmaiError('value', 'barycentricWeights: nodes must be distinct')
    return 1 / p
  })
}

/**
 * The differentiation matrix of the polynomial through the nodes: row i applied to the values gives the derivative of the
 * given order at node i, `D y = p^(order)(x)`. Built from the barycentric weights by Welfert's recursion, entry
 * (k / (x_i - x_j)) (D_ii w_j / w_i - D_ij) for i != j from the matrix of order k - 1, and each diagonal entry so that a row
 * sums to 0 (the derivative of a constant). Order 0 is the identity; from order n on the matrix is 0.
 *
 * @param nodes - Distinct nodes `[n]`.
 * @param order - The order of the derivative (default 1).
 * @param weights - Optional precomputed barycentric weights `[n]`.
 * @returns The matrix `[n, n]`.
 * @throws OmaiError with code `value` for an order that is not a whole number of zero or more or for repeated nodes, and
 *   `shape` unless the nodes and weights are vectors of the same length.
 * @concept polynomial-interpolation
 * @index function Differentiation matrix of the polynomial through nodes, any order
 * @example
 * ```ts
 * import { differentiationMatrix } from 'omai-engine/numerics/interpolate'
 * import { matmul, toFlat } from 'omai-engine/tensor'
 * // Three nodes carry a parabola exactly: the derivative of x^2 at 0, 1, 2 is 0, 2, 4.
 * const slopes = toFlat(matmul(differentiationMatrix([0, 1, 2]), [[0], [1], [4]]))
 * Math.max(...slopes.map((v, i) => Math.abs(v - 2 * i))) < 1e-12 // => true
 * ```
 */
export function differentiationMatrix(nodes: TensorLike, order = 1, weights?: TensorLike): Tensor {
  const xs = toVector(nodes, 'differentiationMatrix')
  const n = xs.length
  if (!Number.isInteger(order) || order < 0)
    throw new OmaiError('value', 'differentiationMatrix: the order must be a whole number of zero or more')
  const w = weights === undefined ? scaledWeights(xs) : toVector(weights, 'differentiationMatrix')
  if (w.length !== n) throw new OmaiError('shape', 'differentiationMatrix: the weights must have one entry per node')
  if (order >= n) return concreteOrThrow(zeros([n, n]), 'differentiationMatrix')
  const x = vectorOf(xs)
  const id = eye(n)
  const off = sub(1, id)
  // x_i - x_j, with 1 on the diagonal where it is not used.
  const gap = add(sub(reshape(x, [n, 1]), reshape(x, [1, n])), id)
  const ratio = div(reshape(vectorOf(w), [1, n]), reshape(vectorOf(w), [n, 1]))
  let d: Value = id
  for (let k = 1; k <= order; k++) {
    const own = reshape(sum(mul(d, id), 1), [n, 1])
    const outside = mul(div(mul(sub(mul(own, ratio), d), k), gap), off)
    d = sub(outside, mul(id, reshape(sum(outside, 1), [n, 1])))
  }
  return concreteOrThrow(d, 'differentiationMatrix')
}

/**
 * The Lebesgue function of a node set at points: the sum over the nodes of |l_j(x)|, with l_j the Lagrange basis. It is 1 at
 * every node and rises between them; its maximum is the Lebesgue constant, and interpolation error is at most that factor
 * times the best polynomial approximation error.
 *
 * @param nodes - Distinct nodes `[n]`.
 * @param at - Points `[q]` (or a scalar).
 * @returns The values, shaped like `at`.
 * @throws OmaiError with code `value` for repeated nodes and `shape` unless `nodes` is a vector.
 * @concept polynomial-interpolation
 * @index function Lebesgue function: sum of |Lagrange basis| at points
 * @example
 * ```ts
 * import { lebesgueFunction } from 'omai-engine/numerics/interpolate'
 * import { toFlat } from 'omai-engine/tensor'
 * // On two nodes the basis is (1 - t, t) inside [0, 1], so the sum is 1 there and 2t - 1 beyond the end.
 * toFlat(lebesgueFunction([0, 1], [0, 0.5, 1, 1.5])).map((v) => Math.round(v * 1e9) / 1e9) // => [1, 1, 1, 2]
 * ```
 */
export function lebesgueFunction(nodes: TensorLike, at: TensorLike): Value {
  const xs = toVector(nodes, 'lebesgueFunction')
  const [q] = promoteFloat(at) as [Value]
  const basis = basisMatrix(vectorOf(xs), vectorOf(scaledWeights(xs)), q)
  return reshape(sum(abs(basis), 1), q.shape)
}

/**
 * The Lagrange interpolating polynomial's power-basis coefficients, highest first (scipy.interpolate.lagrange):
 * numerically unstable beyond about 20 points, kept for teaching. Takes and returns tensors (migration, D-009: was
 * `readonly number[]` to `number[]`).
 *
 * @param x - Distinct nodes `[n]`.
 * @param y - Values `[n]`.
 * @returns Coefficients `[n]`, highest power first.
 * @throws OmaiError with code `shape` unless `x` and `y` are vectors, and `not-differentiable` for a traced value.
 * @example
 * ```ts
 * import { lagrange } from 'omai-engine/numerics/interpolate'
 * lagrange([0, 1, 2], [1, 3, 7]) // => [1, 1, 1]
 * ```
 */
export function lagrange(nodes: TensorLike, values: TensorLike): Tensor<'float64', [number]> {
  const x = toVector(nodes, 'lagrange')
  const y = toVector(values, 'lagrange')
  const n = x.length
  let total = new Array<number>(n).fill(0)
  for (let j = 0; j < n; j++) {
    // y_j prod_{k != j} (t - x_k) / (x_j - x_k), built by repeated multiplication by (t - x_k).
    let basis = [1]
    let denom = 1
    for (let k = 0; k < n; k++) {
      if (k === j) continue
      const next = new Array<number>(basis.length + 1).fill(0)
      basis.forEach((c, i) => {
        next[i] = (next[i] ?? 0) + c
        next[i + 1] = (next[i + 1] ?? 0) - c * (x[k] ?? 0)
      })
      basis = next
      denom *= (x[j] ?? 0) - (x[k] ?? 0)
    }
    const scale = (y[j] ?? 0) / denom
    total = total.map((t, i) => t + scale * (basis[i] ?? 0))
  }
  return vectorOf(total.map((v) => (Math.abs(v) < 1e-13 * Math.max(1, maxOf(total.map(Math.abs))) ? 0 : v)))
}

/**
 * Chebyshev nodes on [a, b]: of the first kind cos((2j + 1) pi / 2n) (roots of T_n), or of the second kind
 * cos(j pi / (n - 1)) (extrema, including the ends), in increasing order. Returns a tensor (migration, D-009: was
 * `number[]`).
 *
 * @param n - Number of nodes.
 * @param interval - The interval (default [-1, 1]).
 * @param kind - 1 or 2 (default 2).
 * @returns The nodes `[n]`.
 * @example
 * ```ts
 * import { chebyshevNodes } from 'omai-engine/numerics/interpolate'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(chebyshevNodes(3)).map((v) => Math.round(v * 1e12) / 1e12) // => [-1, 0, 1]
 * ```
 */
export function chebyshevNodes(
  n: number,
  interval: readonly [number, number] = [-1, 1],
  kind: 1 | 2 = 2,
): Tensor<'float64', [number]> {
  return vectorOf(chebyshevNodesKernel(n, interval, kind))
}

function chebyshevNodesKernel(n: number, interval: readonly [number, number], kind: 1 | 2): number[] {
  const [a, b] = interval
  const nodes = Array.from({ length: n }, (_, j) =>
    kind === 1 ? Math.cos(((2 * j + 1) * Math.PI) / (2 * n)) : n === 1 ? 0 : Math.cos((j * Math.PI) / (n - 1)),
  )
  return nodes.map((t) => (a + b) / 2 + ((b - a) / 2) * t).reverse()
}

/**
 * Equally spaced nodes on [a, b], including the ends. Returns a tensor (migration, D-009: was `number[]`).
 *
 * @param n - Number of nodes.
 * @param interval - The interval (default [-1, 1]).
 * @returns The nodes `[n]`, increasing (the midpoint for n = 1).
 * @example
 * ```ts
 * import { equispacedNodes } from 'omai-engine/numerics/interpolate'
 * equispacedNodes(5) // => [-1, -0.5, 0, 0.5, 1]
 * ```
 */
export function equispacedNodes(n: number, interval: readonly [number, number] = [-1, 1]): Tensor<'float64', [number]> {
  const [a, b] = interval
  return vectorOf(Array.from({ length: n }, (_, j) => (n === 1 ? (a + b) / 2 : a + ((b - a) * j) / (n - 1))))
}

/**
 * Interpolate a function at Chebyshev points of the second kind, with their closed-form barycentric weights
 * (-1)^j, halved at the ends: near-best polynomial approximation, free of the Runge phenomenon.
 *
 * @param f - The function on a 1-D value of points.
 * @param n - Number of points.
 * @param interval - The interval (default [-1, 1]).
 * @returns The interpolant.
 * @example
 * ```ts
 * import { chebyshevInterpolant } from 'omai-engine/numerics/interpolate'
 * import { exp, item } from 'omai-engine/tensor'
 * Math.abs(item(chebyshevInterpolant((x) => exp(x), 16).evaluate(0.3)) - Math.exp(0.3)) < 1e-14 // => true
 * ```
 */
export function chebyshevInterpolant(
  f: (x: Value) => Value,
  n: number,
  interval: readonly [number, number] = [-1, 1],
): Barycentric {
  const nodes = chebyshevNodesKernel(n, interval, 2)
  const weights = nodes.map((_, j) => (j % 2 === 0 ? 1 : -1) * (j === 0 || j === n - 1 ? 0.5 : 1))
  return barycentric(nodes, f(fromStorage(Float64Array.from(nodes), [n], 'float64')), weights)
}

/**
 * The Lebesgue constant of a node set, max over x of sum_j |l_j(x)|, estimated on a fine grid: interpolation error is
 * at most (1 + Lambda) times the best approximation error. It grows like 2^n / (e n log n) for equispaced nodes and like
 * (2 / pi) log n for Chebyshev nodes. Takes the nodes as a tensor-like (migration, D-009: was `readonly number[]`).
 *
 * @param nodes - The nodes `[n]`.
 * @param samples - Grid size for the maximum (default 2000).
 * @returns The estimate.
 * @throws OmaiError with code `shape` unless `nodes` is a vector, and `not-differentiable` for a traced value.
 * @example
 * ```ts
 * import { chebyshevNodes, lebesgueConstant } from 'omai-engine/numerics/interpolate'
 * lebesgueConstant(chebyshevNodes(10)) < 2.5 // => true
 * ```
 */
export function lebesgueConstant(points: TensorLike, samples = 2000): number {
  const nodes = toVector(points, 'lebesgueConstant')
  const grid = linspace(minOf(nodes), maxOf(nodes), samples + 1)
  return maxOf(toFlat(lebesgueFunction(nodes, grid)))
}

/**
 * Runge's function 1 / (1 + 25 x^2): equispaced polynomial interpolation of it diverges near the ends as n grows.
 *
 * @param x - Points.
 * @returns Values.
 * @example
 * ```ts
 * import { runge } from 'omai-engine/numerics/interpolate'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(runge([0, 0.2])) // => [1, 0.5]
 * ```
 */
export function runge(x: TensorLike): Value {
  const [v] = promoteFloat(x) as [Value]
  return div(1, add(mul(mul(v, v), 25), 1))
}
