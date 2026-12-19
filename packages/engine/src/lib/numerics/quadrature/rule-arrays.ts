/**
 * The Gauss rules as plain arrays, made once per family, order and parameters and kept in a small bounded cache shared by
 * every caller: Golub-Welsch through the symmetric eigenproblem of the Jacobi matrix for Hermite, Laguerre, Jacobi and
 * Legendre up to 64 points, and Newton's method on the recurrence for Legendre beyond. The public rules of `gauss.ts`
 * hand out copies; library code that reads the arrays in a hot loop (the message-passing numerics) takes them directly
 * and must never write into them.
 */

import { OmaiError } from '../../base/index.ts'
import { div, fromStorage, item, type Tensor } from '../../tensor/index.ts'
import { eigh } from '../linalg/index.ts'
import { lbeta, lgamma } from '../special/gamma.ts'

/** The nodes and weights of a rule, shared by every caller: read them, never write into them. */
export interface RuleArrays {
  readonly nodes: Float64Array
  readonly weights: Float64Array
}

// At most 64 rules and 2^16 points (1 MB of nodes and weights) are kept, the least recently used going first; a rule
// larger than the whole budget is made and handed out without being kept.
const MAX_RULES = 64
const MAX_POINTS = 65536
const cache = new Map<string, RuleArrays>()
let cachedPoints = 0

function cached(key: string, make: () => RuleArrays): RuleArrays {
  const hit = cache.get(key)
  if (hit !== undefined) {
    cache.delete(key)
    cache.set(key, hit)
    return hit
  }
  const rule = make()
  const n = rule.nodes.length
  if (n > MAX_POINTS) return rule
  for (const [oldest, r] of cache) {
    if (cache.size < MAX_RULES && cachedPoints + n <= MAX_POINTS) break
    cache.delete(oldest)
    cachedPoints -= r.nodes.length
  }
  cache.set(key, rule)
  cachedPoints += n
  return rule
}

/**
 * The Golub-Welsch algorithm: the nodes are the eigenvalues of the symmetric tridiagonal Jacobi matrix of the
 * orthogonal polynomials' recurrence, and the weights mu0 times the squared first components of its eigenvectors.
 */
function golubWelsch(n: number, a: (k: number) => number, b: (k: number) => number, mu0: number): RuleArrays {
  if (!(Number.isInteger(n) && n >= 1)) throw new OmaiError('value', 'quadrature rules need n >= 1')
  const j = new Float64Array(n * n)
  for (let k = 0; k < n; k++) {
    j[k * n + k] = a(k)
    if (k + 1 < n) {
      j[k * n + k + 1] = b(k + 1)
      j[(k + 1) * n + k] = b(k + 1)
    }
  }
  const { eigenvalues, eigenvectors } = eigh(fromStorage(j, [n, n], 'float64'))
  const v = (eigenvectors as Tensor).data
  const weights = Float64Array.from({ length: n }, (_, k) => mu0 * (v[k] ?? 0) ** 2)
  return { nodes: Float64Array.from((eigenvalues as Tensor).data), weights }
}

/** Legendre polynomial P_n and its derivative at x, by the three-term recurrence. */
function legendre(n: number, x: number): [number, number] {
  let p0 = 1
  let p1 = x
  if (n === 0) return [1, 0]
  for (let k = 2; k <= n; k++) [p0, p1] = [p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k]
  return [p1, (n * (x * p1 - p0)) / (x * x - 1)]
}

/** P_n(x) and P_n'(x) into `out[0]` and `out[1]` by the three-term recurrence, without allocating (the inner loop of the Newton iteration). */
function legendreInto(n: number, x: number, out: Float64Array): void {
  let p0 = 1
  let p1 = x
  for (let k = 2; k <= n; k++) {
    const p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    p0 = p1
    p1 = p2
  }
  out[0] = p1
  out[1] = (n * (x * p1 - p0)) / (x * x - 1)
}

/** The largest order solved through the eigenproblem (Golub-Welsch); beyond it the Newton iteration on the recurrence takes over. */
const LEGENDRE_EIGEN_MAX = 64

/**
 * The Gauss-Legendre rule of order n by Newton's method on the three-term recurrence, O(n^2): each positive node starts from
 * Tricomi's asymptotic formula for the zeros, `cos(theta) (1 - (n - 1) / (8 n^3) - (39 - 28 / sin^2 theta) / (384 n^4))` with
 * `theta = pi (4 k - 1) / (4 n + 2)`, which is within about 1e-3 / n^2 of the zero, so three or four steps converge. The positive
 * half is computed and mirrored, so the nodes are exactly symmetric and the weights equal in pairs (the eigenproblem route differs
 * by 5e-13 at n = 1000), and the middle node of an odd order is exactly 0.
 */
function legendreByNewton(n: number): RuleArrays {
  const nodes = new Float64Array(n)
  const weights = new Float64Array(n)
  const half = Math.floor(n / 2)
  const pd = new Float64Array(2)
  for (let k = 1; k <= half; k++) {
    const theta = (Math.PI * (4 * k - 1)) / (4 * n + 2)
    let x = (1 - (n - 1) / (8 * n ** 3) - (39 - 28 / Math.sin(theta) ** 2) / (384 * n ** 4)) * Math.cos(theta)
    for (let it = 0; it < 12; it++) {
      legendreInto(n, x, pd)
      const step = (pd[0] ?? 0) / (pd[1] ?? 1)
      x -= step
      if (Math.abs(step) <= 2 * Number.EPSILON * Math.abs(x)) break
    }
    legendreInto(n, x, pd)
    const dp = pd[1] ?? 1
    const w = 2 / ((1 - x * x) * dp * dp)
    nodes[n - k] = x
    nodes[k - 1] = -x
    weights[n - k] = w
    weights[k - 1] = w
  }
  if (n % 2 === 1) {
    legendreInto(n, 0, pd)
    nodes[half] = 0
    weights[half] = 2 / ((pd[1] ?? 1) * (pd[1] ?? 1))
  }
  return { nodes, weights }
}

/** Up to 64 points: Golub-Welsch, with the nodes polished by Newton steps on the recurrence and the weights 2 / ((1 - x^2) P'(x)^2). */
function legendreByEigen(n: number): RuleArrays {
  const rule = golubWelsch(
    n,
    () => 0,
    (k) => k / Math.sqrt(4 * k * k - 1),
    2,
  )
  const nodes = rule.nodes
  const weights = new Float64Array(n)
  nodes.forEach((x0, i) => {
    let x = x0
    for (let it = 0; it < 3; it++) {
      const [p, dp] = legendre(n, x)
      if (dp !== 0) x -= p / dp
    }
    const [, dp] = legendre(n, x)
    nodes[i] = x
    weights[i] = 2 / ((1 - x * x) * dp * dp)
  })
  return { nodes, weights }
}

/**
 * The Gauss-Legendre rule of n points on [-1, 1] (shared arrays).
 *
 * @param n - Number of points.
 * @returns The shared nodes and weights.
 * @example
 * ```ts
 * import { legendreRule } from 'omai-engine/numerics/quadrature'
 * Math.abs(legendreRule(3).weights.reduce((a, w) => a + w, 0) - 2) < 1e-14 // => true
 * ```
 */
export function legendreRule(n: number): RuleArrays {
  return cached(`legendre/${n}`, () =>
    n > LEGENDRE_EIGEN_MAX && Number.isInteger(n) ? legendreByNewton(n) : legendreByEigen(n),
  )
}

/**
 * The Gauss-Hermite rule of n points for the weight exp(-x^2) (shared arrays).
 *
 * @param n - Number of points.
 * @returns The shared nodes and weights.
 * @example
 * ```ts
 * import { hermiteRule } from 'omai-engine/numerics/quadrature'
 * Math.abs(hermiteRule(4).weights.reduce((a, w) => a + w, 0) - Math.sqrt(Math.PI)) < 1e-14 // => true
 * ```
 */
export function hermiteRule(n: number): RuleArrays {
  return cached(`hermite/${n}`, () =>
    golubWelsch(
      n,
      () => 0,
      (k) => Math.sqrt(k / 2),
      Math.sqrt(Math.PI),
    ),
  )
}

/**
 * The Gauss-Hermite rule of n points with its weights divided by sqrt(pi), so that they sum to one: sum_i w_i g(m + s
 * sqrt(2) x_i) approximates E[g(X)] for X ~ N(m, s^2) (shared arrays).
 *
 * @param n - Number of points.
 * @returns The shared nodes and weights.
 * @example
 * ```ts
 * import { hermiteUnitRule } from 'omai-engine/numerics/quadrature'
 * Math.abs(hermiteUnitRule(5).weights.reduce((a, w) => a + w, 0) - 1) < 1e-14 // => true
 * ```
 */
export function hermiteUnitRule(n: number): RuleArrays {
  return cached(`hermite-unit/${n}`, () => {
    const r = hermiteRule(n)
    const w = div(fromStorage(r.weights, [n], 'float64'), Math.sqrt(Math.PI)) as Tensor
    return { nodes: r.nodes, weights: Float64Array.from(w.data) }
  })
}

/**
 * The generalised Gauss-Laguerre rule of n points for the weight x^alpha exp(-x) (shared arrays).
 *
 * @param n - Number of points.
 * @param alpha - Exponent of x in the weight (above -1).
 * @returns The shared nodes and weights.
 * @example
 * ```ts
 * import { laguerreRule } from 'omai-engine/numerics/quadrature'
 * Math.abs(laguerreRule(4, 0).weights.reduce((a, w) => a + w, 0) - 1) < 1e-14 // => true
 * ```
 */
export function laguerreRule(n: number, alpha: number): RuleArrays {
  if (!(alpha > -1)) throw new OmaiError('value', 'gaussLaguerre: alpha must exceed -1')
  return cached(`laguerre/${n}/${alpha}`, () =>
    golubWelsch(
      n,
      (k) => 2 * k + alpha + 1,
      (k) => Math.sqrt(k * (k + alpha)),
      Math.exp(item(lgamma(alpha + 1))),
    ),
  )
}

/**
 * The Gauss-Jacobi rule of n points for the weight (1 - x)^alpha (1 + x)^beta (shared arrays).
 *
 * @param n - Number of points.
 * @param alpha - Exponent at 1 (above -1).
 * @param beta - Exponent at -1 (above -1).
 * @returns The shared nodes and weights.
 * @example
 * ```ts
 * import { jacobiRule } from 'omai-engine/numerics/quadrature'
 * Math.abs(jacobiRule(4, 0, 0).weights.reduce((a, w) => a + w, 0) - 2) < 1e-14 // => true
 * ```
 */
export function jacobiRule(n: number, alpha: number, beta: number): RuleArrays {
  if (!(alpha > -1 && beta > -1)) throw new OmaiError('value', 'gaussJacobi: alpha and beta must exceed -1')
  return cached(`jacobi/${n}/${alpha}/${beta}`, () => {
    const ab = alpha + beta
    const a = (k: number): number => {
      const d = (2 * k + ab) * (2 * k + ab + 2)
      return d === 0 ? (beta - alpha) / (ab + 2) : (beta * beta - alpha * alpha) / d
    }
    const b = (k: number): number => {
      const s = 2 * k + ab
      const num = 4 * k * (k + alpha) * (k + beta) * (k + ab)
      const den = s * s * (s + 1) * (s - 1)
      return k === 1 && ab === -1
        ? Math.sqrt((4 * (1 + alpha) * (1 + beta)) / ((2 + ab) ** 2 * (3 + ab)))
        : Math.sqrt(num / den)
    }
    const mu0 = Math.exp((ab + 1) * Math.LN2 + item(lbeta(alpha + 1, beta + 1)))
    return golubWelsch(n, a, b, mu0)
  })
}
