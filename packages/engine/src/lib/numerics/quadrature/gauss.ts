/**
 * Gaussian quadrature rules, nodes and weights exact for polynomials up to degree 2n - 1 against a weight:
 * Gauss-Legendre, Hermite, Laguerre and Jacobi (as numpy and scipy.special), fixed double-exponential rules for
 * integrating many integrands at once, fixed-order quadrature over an interval, and normal expectations by
 * Gauss-Hermite. Each Gauss rule is made once per order and parameters and kept in a small shared cache (`_rules.ts`);
 * every call hands out a copy.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  fromStorage,
  mul,
  promoteFloat,
  sum,
  type Tensor,
  type TensorLike,
  type Value,
} from '../../tensor/index.ts'
import { hermiteRule, jacobiRule, laguerreRule, legendreRule, type RuleArrays } from './rule-arrays.ts'

/** Nodes and weights of a quadrature rule. */
export interface QuadratureRule {
  readonly nodes: Tensor
  readonly weights: Tensor
}

/** A copy of a shared rule as tensors, so a caller that writes into them cannot change the rule others are handed. */
function copyOf(rule: RuleArrays): QuadratureRule {
  const n = rule.nodes.length
  return {
    nodes: fromStorage(rule.nodes.slice(), [n], 'float64'),
    weights: fromStorage(rule.weights.slice(), [n], 'float64'),
  }
}

/**
 * Gauss-Legendre nodes and weights on [-1, 1] (numpy.polynomial.legendre.leggauss): exact for polynomials of degree
 * 2n - 1. Up to 64 points the nodes come from Golub-Welsch, polished by Newton steps on the recurrence, with weights
 * 2 / ((1 - x^2) P'(x)^2); beyond that, from Newton's method on the recurrence started at Tricomi's asymptotic zeros, O(n^2)
 * where the eigenproblem is O(n^3) (n = 1000 took 10 s) and with exactly symmetric nodes and weights.
 *
 * @param n - Number of points.
 * @returns The rule.
 * @concept gaussian-quadrature
 * @example
 * ```ts
 * import { gaussLegendre } from 'omai-engine/numerics/quadrature'
 * Array.from(gaussLegendre(2).nodes.data).map((x) => Math.round(x * 1e12) / 1e12) // => [-0.57735026919, 0.57735026919]
 * Math.round(Array.from(gaussLegendre(200).weights.data).reduce((a, b) => a + b) * 1e12) / 1e12 // => 2
 * ```
 */
export function gaussLegendre(n: number): QuadratureRule {
  return copyOf(legendreRule(n))
}

/**
 * Gauss-Hermite nodes and weights for the weight exp(-x^2) on the real line (numpy.polynomial.hermite.hermgauss).
 *
 * @param n - Number of points.
 * @returns The rule.
 * @example
 * ```ts
 * import { gaussHermite } from 'omai-engine/numerics/quadrature'
 * Math.abs(Array.from(gaussHermite(5).weights.data).reduce((a, b) => a + b) - Math.sqrt(Math.PI)) < 1e-13 // => true
 * ```
 */
export function gaussHermite(n: number): QuadratureRule {
  return copyOf(hermiteRule(n))
}

/**
 * Gauss-Laguerre nodes and weights for the weight x^alpha exp(-x) on [0, inf) (numpy.polynomial.laguerre.laggauss at alpha = 0,
 * scipy.special.roots_genlaguerre otherwise): the rule that integrates a smooth function against a gamma density exactly up to
 * degree 2n - 1.
 *
 * @param n - Number of points.
 * @param alpha - Exponent of x in the weight (default 0, above -1).
 * @returns The rule.
 * @example
 * ```ts
 * import { gaussLaguerre } from 'omai-engine/numerics/quadrature'
 * Math.abs(Array.from(gaussLaguerre(4).weights.data).reduce((a, b) => a + b) - 1) < 1e-13 // => true
 * // the weights of the generalised rule sum to Gamma(alpha + 1)
 * Math.abs(Array.from(gaussLaguerre(4, 1.5).weights.data).reduce((a, b) => a + b) - 1.329340388179137) < 1e-12 // => true
 * ```
 */
export function gaussLaguerre(n: number, alpha = 0): QuadratureRule {
  return copyOf(laguerreRule(n, alpha))
}

/**
 * Gauss-Jacobi nodes and weights for the weight (1 - x)^alpha (1 + x)^beta on [-1, 1] (scipy.special.roots_jacobi).
 *
 * @param n - Number of points.
 * @param alpha - Exponent at 1 (> -1).
 * @param beta - Exponent at -1 (> -1).
 * @returns The rule.
 * @example
 * ```ts
 * import { gaussJacobi } from 'omai-engine/numerics/quadrature'
 * gaussJacobi(3, 0.5, 0.5).nodes.shape // => [3]
 * ```
 */
export function gaussJacobi(n: number, alpha: number, beta: number): QuadratureRule {
  return copyOf(jacobiRule(n, alpha, beta))
}

/** The range a double-exponential rule integrates over: [-1, 1], [0, inf) or the real line. */
export type DoubleExponentialRange = 'finite' | 'halfLine' | 'real'

/**
 * A fixed double-exponential (Takahasi-Mori) rule as nodes and weights, for integrating many integrands at once (a
 * batch of densities, say): tanh-sinh x = tanh((pi/2) sinh t) on [-1, 1], exp-sinh x = exp((pi/2) sinh t) on
 * [0, inf) and sinh-sinh x = sinh((pi/2) sinh t) on the real line, with the trapezoidal rule in t on [-4, 4]. Nodes
 * that round to an endpoint and weights that underflow are dropped. Convergence is double-exponential for integrands
 * analytic inside the range, endpoint singularities included; shift and scale the nodes to the integrand's bulk.
 *
 * @param range - `finite`, `halfLine` or `real`.
 * @param h - Step in t (default 1/32: 257 points before dropping).
 * @returns The rule.
 * @example
 * ```ts
 * import { doubleExponentialRule } from 'omai-engine/numerics/quadrature'
 * import { exp, item, mul, neg, square, sum } from 'omai-engine/tensor'
 * const { nodes, weights } = doubleExponentialRule('real')
 * Math.abs(item(sum(mul(weights, exp(neg(square(nodes)))))) - Math.sqrt(Math.PI)) < 1e-14 // => true
 * ```
 */
export function doubleExponentialRule(range: DoubleExponentialRange, h: number = 1 / 32): QuadratureRule {
  if (!(h > 0)) throw new OmaiError('value', 'doubleExponentialRule: the step must be positive')
  const xs: number[] = []
  const ws: number[] = []
  const steps = Math.round(4 / h)
  for (let i = -steps; i <= steps; i++) {
    const t = i * h
    const u = (Math.PI / 2) * Math.sinh(t)
    const du = (Math.PI / 2) * Math.cosh(t)
    let x: number
    let w: number
    if (range === 'finite') {
      x = Math.tanh(u)
      w = (h * du) / Math.cosh(u) ** 2
      if (Math.abs(x) >= 1) continue
    } else if (range === 'halfLine') {
      x = Math.exp(u)
      w = h * du * x
      if (x === 0 || !Number.isFinite(x)) continue
    } else {
      x = Math.sinh(u)
      w = h * du * Math.cosh(u)
      if (!Number.isFinite(x)) continue
    }
    if (!(w > 0 && Number.isFinite(w))) continue
    xs.push(x)
    ws.push(w)
  }
  return {
    nodes: fromStorage(Float64Array.from(xs), [xs.length], 'float64'),
    weights: fromStorage(Float64Array.from(ws), [ws.length], 'float64'),
  }
}

/**
 * Fixed-order Gauss-Legendre quadrature of f over [a, b] (scipy.integrate.fixed_quad). The integrand is applied to the
 * vector of nodes at once; the result is differentiable in a, b and anything f closes over.
 *
 * @param f - The integrand, vectorised over a 1-D value of nodes.
 * @param a - Lower limit.
 * @param b - Upper limit.
 * @param n - Number of points (default 5).
 * @returns The estimate.
 * @concept gaussian-quadrature
 * @example
 * ```ts
 * import { fixedQuad } from 'omai-engine/numerics/quadrature'
 * import { item, square } from 'omai-engine/tensor'
 * Math.abs(item(fixedQuad((x) => square(x), 0, 3)) - 9) < 1e-13 // => true
 * ```
 */
export function fixedQuad(f: (x: Value) => Value, a: TensorLike, b: TensorLike, n = 5): Value {
  const [lo, hi] = promoteFloat(a, b) as [Value, Value]
  const { nodes, weights } = gaussLegendre(n)
  const half = mul(add(hi, mul(lo, -1)), 0.5)
  const mid = mul(add(hi, lo), 0.5)
  const x = add(mid, mul(half, nodes))
  return mul(half, sum(mul(weights, f(x))))
}

/**
 * E[f(X)] for X ~ N(mean, std^2) by Gauss-Hermite quadrature: (1 / sqrt(pi)) sum w_i f(mean + sqrt(2) std x_i).
 * Differentiable in the mean, the standard deviation and anything f closes over.
 *
 * @param f - The function, vectorised over a 1-D value.
 * @param mean - Mean.
 * @param std - Standard deviation.
 * @param n - Number of points (default 20).
 * @returns The expectation.
 * @example
 * ```ts
 * import { normalExpectation } from 'omai-engine/numerics/quadrature'
 * import { item, square } from 'omai-engine/tensor'
 * Math.abs(item(normalExpectation((x) => square(x), 1, 2)) - 5) < 1e-12 // => true
 * ```
 */
export function normalExpectation(f: (x: Value) => Value, mean: TensorLike, std: TensorLike, n = 20): Value {
  const [mu, sigma] = promoteFloat(mean, std) as [Value, Value]
  const { nodes, weights } = gaussHermite(n)
  const x = add(mu, mul(mul(sigma, Math.SQRT2), nodes))
  return mul(sum(mul(weights, f(x))), 1 / Math.sqrt(Math.PI))
}
