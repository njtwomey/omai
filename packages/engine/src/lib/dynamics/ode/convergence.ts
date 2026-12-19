/**
 * Analysis of ODE methods: Runge-Kutta order conditions checked over rooted trees (Butcher's theory), observed
 * convergence orders from error studies, stability functions and regions of absolute stability, A- and L-stability
 * checks, boundary loci of linear multistep methods, and work-precision diagrams comparing methods by error against
 * cost.
 */

import { OmaiError } from '../../base/index.ts'
import { complexOps as C, type ComplexNumber } from '../../numerics/differentiate/index.ts'
import { full, type TensorLike, toFlat, toVector, type Value } from '../../tensor/index.ts'
import { floatState, numbersOf, rms } from './_vec.ts'
import type { OdeVectorField, Stepper } from './problem.ts'
import { type OdeMethodName, solveIvp } from './solve-ivp.ts'

/** The coefficients a, b, c of any Runge-Kutta method (explicit, diagonally implicit or fully implicit). */
export interface RungeKuttaCoefficients {
  readonly a: readonly (readonly number[])[]
  readonly b: readonly number[]
  readonly c: readonly number[]
}

/** A rooted tree as the list of its subtrees (the empty list is the single node). */
export type RootedTree = readonly RootedTree[]

function treeOrder(t: RootedTree): number {
  return 1 + t.reduce((s, u) => s + treeOrder(u), 0)
}

function treeKey(t: RootedTree): string {
  return `[${t.map(treeKey).sort().join(',')}]`
}

/**
 * All rooted trees with at most `maxOrder` nodes (1, 1, 2, 4, 9, 20, 48, 115 of orders 1 to 8): the index set of the
 * Runge-Kutta order conditions (Butcher).
 *
 * @param maxOrder - The largest order (1 to 10).
 * @returns The trees, grouped by order.
 * @throws OmaiError with code `value` outside 1..10.
 * @concept butcher-trees
 * @example
 * ```ts
 * import { rootedTrees } from 'omai-engine/dynamics/ode'
 * rootedTrees(5).map((ts) => ts.length) // => [1, 1, 2, 4, 9]
 * ```
 */
export function rootedTrees(maxOrder: number): RootedTree[][] {
  if (!Number.isInteger(maxOrder) || maxOrder < 1 || maxOrder > 10) {
    throw new OmaiError('value', 'rootedTrees: the order is 1 to 10')
  }
  const byOrder: RootedTree[][] = [[], [[]]]
  for (let n = 2; n <= maxOrder; n++) {
    // A tree of order n is a root with a multiset of subtrees whose orders sum to n - 1.
    const seen = new Set<string>()
    const out: RootedTree[] = []
    const build = (remaining: number, maxChild: number, children: RootedTree[]): void => {
      if (remaining === 0) {
        const key = treeKey(children)
        if (!seen.has(key)) {
          seen.add(key)
          out.push(children)
        }
        return
      }
      for (let k = Math.min(remaining, maxChild); k >= 1; k--) {
        for (const sub of byOrder[k] ?? []) build(remaining - k, k, [...children, sub])
      }
    }
    build(n - 1, n - 1, [])
    byOrder.push(out)
  }
  return byOrder.slice(1)
}

function stageWeights(m: RungeKuttaCoefficients, t: RootedTree): number[] {
  // Phi_i(t) = prod over subtrees u of sum_j a_ij Phi_j(u).
  const s = m.b.length
  const out = toFlat(full([s], 1))
  for (const u of t) {
    const inner = stageWeights(m, u)
    for (let i = 0; i < s; i++) {
      let acc = 0
      for (let j = 0; j < s; j++) acc += (m.a[i]?.[j] ?? 0) * (inner[j] ?? 0)
      out[i] = (out[i] ?? 0) * acc
    }
  }
  return out
}

function density(t: RootedTree): number {
  return treeOrder(t) * t.reduce((p, u) => p * density(u), 1)
}

/** The outcome of {@link orderConditions}. */
export interface OrderReport {
  /** The highest order p with every condition of order <= p satisfied. */
  readonly order: number
  /** The largest residual |b^T Phi(t) - 1/gamma(t)| at each order. */
  readonly residuals: readonly number[]
}

/**
 * Check the Runge-Kutta order conditions b^T Phi(t) = 1/gamma(t) over every rooted tree up to `maxOrder`.
 *
 * @param method - The coefficients.
 * @param maxOrder - The highest order checked (default 8).
 * @param tol - The tolerance on each residual (default 1e-10).
 * @returns The order reached and the largest residual per order.
 * @concept butcher-trees
 * @example
 * ```ts
 * import { orderConditions, RK4 } from 'omai-engine/dynamics/ode'
 * orderConditions(RK4, 6).order // => 4
 * ```
 */
export function orderConditions(method: RungeKuttaCoefficients, maxOrder = 8, tol = 1e-10): OrderReport {
  const trees = rootedTrees(maxOrder)
  const residuals = trees.map((ts) =>
    ts.reduce((worst, t) => {
      const phi = stageWeights(method, t)
      let v = 0
      for (let i = 0; i < method.b.length; i++) v += (method.b[i] ?? 0) * (phi[i] ?? 0)
      return Math.max(worst, Math.abs(v - 1 / density(t)))
    }, 0),
  )
  let order = 0
  while (order < residuals.length && (residuals[order] ?? 1) <= tol) order++
  return { order, residuals }
}

/** The result of a convergence study. */
export interface ConvergenceStudy {
  readonly steps: readonly number[]
  readonly errors: readonly number[]
  /** The least-squares slope of log error against log step. */
  readonly order: number
  /** The order between consecutive steps. */
  readonly localOrders: readonly number[]
}

/**
 * The observed order of a discretisation: errors at several step sizes, fitted as error ~ C h^p.
 *
 * @param error - The error for a step h.
 * @param steps - The step sizes (at least two, positive).
 * @returns The errors, fitted order and consecutive local orders.
 * @throws OmaiError with code `value` with fewer than two steps.
 * @concept order-of-convergence
 * @example
 * ```ts
 * import { convergenceOrder } from 'omai-engine/dynamics/ode'
 * Math.round(convergenceOrder((h) => 3 * h ** 2, [0.1, 0.05, 0.025]).order) // => 2
 * ```
 */
export function convergenceOrder(error: (h: number) => number, steps: readonly number[]): ConvergenceStudy {
  if (steps.length < 2 || steps.some((h) => !(h > 0))) {
    throw new OmaiError('value', 'convergenceOrder: give at least two positive steps')
  }
  const errors = steps.map((h) => error(h))
  const xs = steps.map(Math.log)
  const ys = errors.map((e) => Math.log(e))
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length
  const my = ys.reduce((a, b) => a + b, 0) / ys.length
  let sxy = 0
  let sxx = 0
  for (let i = 0; i < xs.length; i++) {
    sxy += ((xs[i] ?? 0) - mx) * ((ys[i] ?? 0) - my)
    sxx += ((xs[i] ?? 0) - mx) ** 2
  }
  const localOrders = steps
    .slice(1)
    .map((h, i) => Math.log((errors[i] ?? 1) / (errors[i + 1] ?? 1)) / Math.log((steps[i] ?? 1) / h))
  return { steps: [...steps], errors, order: sxy / sxx, localOrders }
}

/**
 * The observed order of a fixed-step stepper on a problem with a known solution: the RMS error at the end of
 * [t0, t1] for each step size.
 *
 * @param stepper - Builds the stepper for a step size.
 * @param f - The vector field.
 * @param tspan - The interval.
 * @param y0 - The initial state.
 * @param exact - The exact final state.
 * @param steps - The step sizes.
 * @returns The convergence study.
 * @concept order-of-convergence
 * @example
 * ```ts
 * import { rk4, stepperOrder } from 'omai-engine/dynamics/ode'
 * import { neg } from 'omai-engine/tensor'
 * Math.round(stepperOrder((dt) => rk4({ dt }), (_t, y) => neg(y), [0, 1], [1], [Math.exp(-1)], [0.2, 0.1, 0.05]).order) // => 4
 * ```
 */
export function stepperOrder(
  stepper: (dt: number) => Stepper,
  f: OdeVectorField,
  tspan: readonly [number, number],
  y0: TensorLike,
  exact: TensorLike,
  steps: readonly number[],
): ConvergenceStudy {
  const want = numbersOf(floatState(exact))
  return convergenceOrder((dt) => {
    const sol = solveIvp(f, tspan, y0, { method: stepper(dt), maxSteps: 10_000_000 })
    const got = numbersOf(sol.ys[sol.ys.length - 1] as Value)
    return rms(Float64Array.from(got, (v, i) => v - (want[i] ?? 0)))
  }, steps)
}

function complexSolve(m: ComplexNumber[][], rhs: ComplexNumber[]): ComplexNumber[] {
  const n = rhs.length
  const a = m.map((row) => [...row])
  const b = [...rhs]
  for (let k = 0; k < n; k++) {
    let p = k
    for (let i = k + 1; i < n; i++) {
      const ai = a[i]?.[k] ?? C.of(0)
      const ap = a[p]?.[k] ?? C.of(0)
      if (Math.hypot(ai.re, ai.im) > Math.hypot(ap.re, ap.im)) p = i
    }
    ;[a[k], a[p]] = [a[p] as ComplexNumber[], a[k] as ComplexNumber[]]
    ;[b[k], b[p]] = [b[p] as ComplexNumber, b[k] as ComplexNumber]
    const pivot = a[k]?.[k] ?? C.of(0)
    for (let i = k + 1; i < n; i++) {
      const factor = C.div(a[i]?.[k] ?? C.of(0), pivot)
      for (let j = k; j < n; j++)
        (a[i] as ComplexNumber[])[j] = C.sub(a[i]?.[j] ?? C.of(0), C.mul(factor, a[k]?.[j] ?? C.of(0)))
      b[i] = C.sub(b[i] ?? C.of(0), C.mul(factor, b[k] ?? C.of(0)))
    }
  }
  const x = new Array<ComplexNumber>(n).fill(C.of(0))
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i] ?? C.of(0)
    for (let j = i + 1; j < n; j++) s = C.sub(s, C.mul(a[i]?.[j] ?? C.of(0), x[j] ?? C.of(0)))
    x[i] = C.div(s, a[i]?.[i] ?? C.of(1))
  }
  return x
}

/**
 * The stability function of a Runge-Kutta method, R(z) = 1 + z b^T (I - z A)^-1 1: one step of y' = lambda y
 * multiplies y by R(h lambda).
 *
 * @param method - The coefficients.
 * @param z - h lambda.
 * @returns R(z).
 * @concept a-stability
 * @example
 * ```ts
 * import { stabilityFunction, EULER } from 'omai-engine/dynamics/ode'
 * stabilityFunction(EULER, { re: -1, im: 0 }) // => { re: 0, im: 0 }
 * ```
 */
export function stabilityFunction(method: RungeKuttaCoefficients, z: ComplexNumber): ComplexNumber {
  const s = method.b.length
  const m = Array.from({ length: s }, (_, i) =>
    Array.from({ length: s }, (_, j) => C.sub(C.of(i === j ? 1 : 0), C.mul(z, method.a[i]?.[j] ?? 0))),
  )
  const x = complexSolve(
    m,
    Array.from({ length: s }, () => C.of(1)),
  )
  let acc = C.of(0)
  for (let i = 0; i < s; i++) acc = C.add(acc, C.mul(x[i] ?? C.of(0), method.b[i] ?? 0))
  return C.add(C.of(1), C.mul(z, acc))
}

/** A stability region sampled on a grid of h lambda. */
export interface SampledStabilityRegion {
  readonly re: readonly number[]
  readonly im: readonly number[]
  /** |R(z)| at [i][j] = (im[i], re[j]). */
  readonly modulus: readonly (readonly number[])[]
  /** Whether |R(z)| <= 1. */
  readonly stable: readonly (readonly boolean[])[]
}

/**
 * The region of absolute stability {z : |R(z)| <= 1} of a Runge-Kutta method on a grid (for figures).
 *
 * @param method - The coefficients.
 * @param options - Real and imaginary ranges and the grid size (default [-5, 2] x [-4, 4], 81 x 81).
 * @returns The grid, |R| and the stable mask.
 * @concept a-stability
 * @index function Stability region of a Runge-Kutta method.
 * @example
 * ```ts
 * import { stabilityRegion, RK4 } from 'omai-engine/dynamics/ode'
 * stabilityRegion(RK4, { n: 5 }).stable.length // => 5
 * ```
 */
export function stabilityRegion(
  method: RungeKuttaCoefficients,
  options: {
    readonly re?: readonly [number, number]
    readonly im?: readonly [number, number]
    readonly n?: number
  } = {},
): SampledStabilityRegion {
  const n = options.n ?? 81
  const [r0, r1] = options.re ?? [-5, 2]
  const [i0, i1] = options.im ?? [-4, 4]
  const re = Array.from({ length: n }, (_, k) => r0 + ((r1 - r0) * k) / Math.max(1, n - 1))
  const im = Array.from({ length: n }, (_, k) => i0 + ((i1 - i0) * k) / Math.max(1, n - 1))
  const modulus = im.map((y) =>
    re.map((x) => {
      const r = stabilityFunction(method, C.of(x, y))
      return Math.hypot(r.re, r.im)
    }),
  )
  return { re, im, modulus, stable: modulus.map((row) => row.map((v) => v <= 1 + 1e-12)) }
}

/** The outcome of {@link aStability}. */
export interface AStabilityReport {
  /** |R| <= 1 on the whole left half-plane (checked on the imaginary axis, with no poles on the left). */
  readonly aStable: boolean
  /** A-stable with R(z) -> 0 as z -> -infinity. */
  readonly lStable: boolean
  /** The largest |R(iy)| found on the imaginary axis. */
  readonly maxOnAxis: number
  /** |R(-10^8)|, the damping of very stiff components. */
  readonly atInfinity: number
}

/**
 * Check A-stability and L-stability of a Runge-Kutta method numerically: |R(iy)| <= 1 on a log-spaced sample of the
 * imaginary axis, R analytic in the left half-plane (I - zA singular only for Re z > 0, that is the eigenvalues of A
 * in the right half-plane, checked by sampling the left half-plane), and |R(-infinity)| for L-stability.
 *
 * @param method - The coefficients.
 * @returns The report.
 * @concept a-stability
 * @example
 * ```ts
 * import { aStability, BACKWARD_EULER, RK4 } from 'omai-engine/dynamics/ode'
 * [aStability(BACKWARD_EULER).lStable, aStability(RK4).aStable] // => [true, false]
 * ```
 */
export function aStability(method: RungeKuttaCoefficients): AStabilityReport {
  let maxOnAxis = 0
  for (let k = -40; k <= 40; k++) {
    const y = 10 ** (k / 10)
    for (const sgn of [1, -1]) {
      const r = stabilityFunction(method, C.of(0, sgn * y))
      maxOnAxis = Math.max(maxOnAxis, Math.hypot(r.re, r.im))
    }
  }
  let leftOk = true
  for (let k = 0; k <= 16 && leftOk; k++) {
    const radius = 10 ** (k / 4 - 1)
    for (let j = 1; j < 12; j++) {
      const theta = Math.PI / 2 + (Math.PI * j) / 12
      const r = stabilityFunction(method, C.of(radius * Math.cos(theta), radius * Math.sin(theta)))
      if (!(Math.hypot(r.re, r.im) <= 1 + 1e-9)) {
        leftOk = false
        break
      }
    }
  }
  const inf = stabilityFunction(method, C.of(-1e8))
  const atInfinity = Math.hypot(inf.re, inf.im)
  const aStable = maxOnAxis <= 1 + 1e-9 && leftOk
  return { aStable, lStable: aStable && atInfinity < 1e-6, maxOnAxis, atInfinity }
}

/**
 * The boundary locus of a linear multistep method sum alpha_j y_{n+j} = h sum beta_j f_{n+j}: the curve
 * z(theta) = rho(e^{i theta}) / sigma(e^{i theta}) that bounds its stability region.
 *
 * @param alpha - Coefficients of rho, lowest power first.
 * @param beta - Coefficients of sigma, lowest power first.
 * @param n - Points on the curve (default 200).
 * @returns The curve as real and imaginary parts.
 * @concept linear-multistep
 * @example
 * ```ts
 * import { boundaryLocus } from 'omai-engine/dynamics/ode'
 * // Forward Euler: y_{n+1} - y_n = h f_n traces the circle |z + 1| = 1.
 * Math.round(boundaryLocus([-1, 1], [1, 0], 4).re[2] ?? 0) // => -2
 * ```
 */
export function boundaryLocus(
  alpha: TensorLike,
  beta: TensorLike,
  n = 200,
): { readonly re: number[]; readonly im: number[] } {
  const betaFlat = toVector(beta, 'boundaryLocus')
  const alphaFlat = toVector(alpha, 'boundaryLocus')
  const re: number[] = []
  const im: number[] = []
  const poly = (c: readonly number[], z: ComplexNumber): ComplexNumber => {
    let acc = C.of(0)
    for (let j = c.length - 1; j >= 0; j--) acc = C.add(C.mul(acc, z), c[j] ?? 0)
    return acc
  }
  for (let k = 0; k < n; k++) {
    const theta = (2 * Math.PI * k) / n
    const zeta = C.of(Math.cos(theta), Math.sin(theta))
    const z = C.div(poly(alphaFlat, zeta), poly(betaFlat, zeta))
    re.push(z.re)
    im.push(z.im)
  }
  return { re, im }
}

/** A linear multistep method `sum alpha_j y_{n+j} = h sum beta_j f_{n+j}`, coefficients lowest power first. */
export interface MultistepCoefficients {
  readonly alpha: readonly number[]
  readonly beta: readonly number[]
}

// The weights of f at the newest point first: of Adams-Bashforth over f_n, f_{n-1}, ...; of Adams-Moulton over
// f_{n+1}, f_n, ...; each over a common denominator.
const ADAMS_BASHFORTH: readonly (readonly [readonly number[], number])[] = [
  [[1], 1],
  [[3, -1], 2],
  [[23, -16, 5], 12],
  [[55, -59, 37, -9], 24],
  [[1901, -2774, 2616, -1274, 251], 720],
  [[4277, -7923, 9982, -7298, 2877, -475], 1440],
]
const ADAMS_MOULTON: readonly (readonly [readonly number[], number])[] = [
  [[1], 1],
  [[1, 1], 2],
  [[5, 8, -1], 12],
  [[9, 19, -5, 1], 24],
  [[251, 646, -264, 106, -19], 720],
  [[475, 1427, -798, 482, -173, 27], 1440],
]
// BDF: alpha lowest first over a common denominator, and the single weight of the newest f.
const BDF: readonly (readonly [readonly number[], number, number])[] = [
  [[-1, 1], 1, 1],
  [[1, -4, 3], 3, 2],
  [[-2, 9, -18, 11], 11, 6],
  [[3, -16, 36, -48, 25], 25, 12],
  [[-12, 75, -200, 300, -300, 137], 137, 60],
  [[10, -72, 225, -400, 450, -360, 147], 147, 60],
]

/**
 * The coefficients of the classical linear multistep families, for {@link boundaryLocus} and
 * {@link multistepStabilityRegion}. The order of accuracy is `order`; Adams-Bashforth takes `order` past points, the
 * backward differentiation formulas too, and Adams-Moulton one fewer (orders 1 and 2 are backward Euler and the
 * trapezoidal rule).
 *
 * @param family - `'adams-bashforth'` (explicit), `'adams-moulton'` or `'bdf'` (implicit).
 * @param order - 1 to 6.
 * @returns `alpha` and `beta`, lowest power first, with the newest `alpha` equal to one.
 * @throws OmaiError with code `value` for an order outside 1 to 6.
 * @concept linear-multistep
 * @index function Coefficients of the Adams-Bashforth, Adams-Moulton and BDF methods.
 * @example
 * ```ts
 * import { multistepCoefficients } from 'omai-engine/dynamics/ode'
 * multistepCoefficients('adams-bashforth', 2) // => { alpha: [0, -1, 1], beta: [-0.5, 1.5, 0] }
 * ```
 */
export function multistepCoefficients(
  family: 'adams-bashforth' | 'adams-moulton' | 'bdf',
  order: number,
): MultistepCoefficients {
  if (!Number.isInteger(order) || order < 1 || order > 6)
    throw new OmaiError('value', `multistepCoefficients: order is 1 to 6, got ${order}`)
  if (family === 'bdf') {
    const [a, denominator, weight] = BDF[order - 1] as (typeof BDF)[number]
    return { alpha: a.map((v) => v / denominator), beta: a.map((_, j) => (j === order ? weight / denominator : 0)) }
  }
  const table = family === 'adams-bashforth' ? ADAMS_BASHFORTH : ADAMS_MOULTON
  const [weights, denominator] = table[order - 1] as (typeof table)[number]
  const steps = family === 'adams-bashforth' ? order : Math.max(1, order - 1)
  // Newest first in the table; the newest point of an explicit method carries no weight.
  const newestFirst = [...(family === 'adams-bashforth' ? [0] : []), ...weights.map((v) => v / denominator)]
  while (newestFirst.length < steps + 1) newestFirst.push(0)
  const alpha = newestFirst.map((_, j) => (j === steps ? 1 : j === steps - 1 ? -1 : 0))
  return { alpha, beta: newestFirst.reverse() }
}

// The largest modulus among the roots of a polynomial with complex coefficients (lowest first), by the simultaneous
// iteration of Durand and Kerner; infinite when the leading coefficient vanishes.
function largestRootModulus(re: readonly number[], im: readonly number[]): number {
  let degree = re.length - 1
  const size = Math.max(...re.map((v, j) => Math.hypot(v, im[j] ?? 0)))
  if (Math.hypot(re[degree] ?? 0, im[degree] ?? 0) <= 1e-14 * size) return Number.POSITIVE_INFINITY
  // Roots at the origin are exact zero low coefficients.
  let low = 0
  while (low < degree && re[low] === 0 && im[low] === 0) low++
  const c = re.slice(low).map((v, j) => C.of(v, im[low + j] ?? 0))
  degree -= low
  if (degree === 0) return 0
  const lead = c[degree] as ComplexNumber
  const monic = c.map((v) => C.div(v, lead))
  const radius = 1 + Math.max(...monic.slice(0, degree).map((v) => Math.hypot(v.re, v.im)))
  const roots = monic.slice(0, degree).map((_, k) => {
    const angle = (2 * Math.PI * k) / degree + 0.4
    return C.of((radius / 2) * Math.cos(angle), (radius / 2) * Math.sin(angle))
  })
  for (let it = 0; it < 500; it++) {
    let moved = 0
    for (let i = 0; i < degree; i++) {
      const z = roots[i] as ComplexNumber
      let value = C.of(1)
      for (let j = degree - 1; j >= 0; j--) value = C.add(C.mul(value, z), monic[j] as ComplexNumber)
      let others = C.of(1)
      for (let j = 0; j < degree; j++) {
        if (j === i) continue
        const other = roots[j] as ComplexNumber
        others = C.mul(others, C.of(z.re - other.re, z.im - other.im))
      }
      if (others.re === 0 && others.im === 0) continue
      const step = C.div(value, others)
      roots[i] = C.of(z.re - step.re, z.im - step.im)
      moved = Math.max(moved, Math.hypot(step.re, step.im))
    }
    if (moved < 1e-14 * radius) break
  }
  return Math.max(...roots.map((z) => Math.hypot(z.re, z.im)))
}

/**
 * The region of absolute stability of a linear multistep method on a grid: at each `z = h lambda` the largest modulus of
 * the roots of `rho(zeta) - z sigma(zeta)`, stable where it is at most one. {@link boundaryLocus} traces the curve
 * where a root has modulus one; this says which side of it is stable.
 *
 * @param method - `alpha` and `beta`, lowest power first ({@link multistepCoefficients} builds the classical ones).
 * @param options - Real and imaginary ranges and the grid size (default [-5, 2] x [-4, 4], 81 x 81).
 * @returns The grid, the largest root modulus (`modulus`) and the stable mask.
 * @throws OmaiError with code `shape` when `alpha` and `beta` differ in length or hold one entry.
 * @concept linear-multistep
 * @index function Stability region of a linear multistep method by its root condition.
 * @example
 * ```ts
 * import { multistepCoefficients, multistepStabilityRegion } from 'omai-engine/dynamics/ode'
 * const ab2 = multistepCoefficients('adams-bashforth', 2)
 * // Adams-Bashforth 2 is stable on the real interval (-1, 0).
 * multistepStabilityRegion(ab2, { re: [-1.1, -0.9], im: [0, 0], n: 2 }).stable[0] // => [false, true]
 * ```
 */
export function multistepStabilityRegion(
  method: MultistepCoefficients,
  options: {
    readonly re?: readonly [number, number]
    readonly im?: readonly [number, number]
    readonly n?: number
  } = {},
): SampledStabilityRegion {
  const { alpha, beta } = method
  if (alpha.length !== beta.length || alpha.length < 2)
    throw new OmaiError('shape', 'multistepStabilityRegion: alpha and beta need the same length of at least 2')
  const n = options.n ?? 81
  const [r0, r1] = options.re ?? [-5, 2]
  const [i0, i1] = options.im ?? [-4, 4]
  const re = Array.from({ length: n }, (_, k) => r0 + ((r1 - r0) * k) / Math.max(1, n - 1))
  const im = Array.from({ length: n }, (_, k) => i0 + ((i1 - i0) * k) / Math.max(1, n - 1))
  const modulus = im.map((y) =>
    re.map((x) =>
      largestRootModulus(
        alpha.map((a, j) => a - x * (beta[j] ?? 0)),
        beta.map((b) => -y * b),
      ),
    ),
  )
  return { re, im, modulus, stable: modulus.map((row) => row.map((v) => v <= 1 + 1e-9)) }
}

/** One point of a work-precision diagram. */
export interface WorkPrecisionPoint {
  readonly method: string
  readonly tol: number
  /** RMS error of the final state against the reference. */
  readonly error: number
  readonly nfev: number
  readonly steps: number
}

/**
 * A work-precision diagram: for each method and tolerance, the error of the final state against a reference and the
 * work (vector field evaluations and steps).
 *
 * @param f - The vector field.
 * @param tspan - The interval.
 * @param y0 - The initial state.
 * @param reference - The (accurate) final state.
 * @param methods - Methods by name or stepper factories of a tolerance.
 * @param tolerances - Relative tolerances (atol is rtol / 100).
 * @returns One point per method and tolerance.
 * @concept work-precision
 * @index function A work-precision diagram.
 * @example
 * ```ts
 * import { workPrecision } from 'omai-engine/dynamics/ode'
 * import { neg } from 'omai-engine/tensor'
 * workPrecision((_t, y) => neg(y), [0, 1], [1], [Math.exp(-1)], ['RK45', 'DOP853'], [1e-4, 1e-8]).length // => 4
 * ```
 */
export function workPrecision(
  f: OdeVectorField,
  tspan: readonly [number, number],
  y0: TensorLike,
  reference: TensorLike,
  methods: readonly (OdeMethodName | ((tol: number) => Stepper))[],
  tolerances: readonly number[],
): WorkPrecisionPoint[] {
  const want = numbersOf(floatState(reference))
  const out: WorkPrecisionPoint[] = []
  for (const m of methods) {
    for (const tol of tolerances) {
      const sol =
        typeof m === 'string'
          ? solveIvp(f, tspan, y0, { method: m, rtol: tol, atol: tol / 100 })
          : solveIvp(f, tspan, y0, { method: m(tol) })
      const got = numbersOf(sol.ys[sol.ys.length - 1] as Value)
      out.push({
        method: typeof m === 'string' ? m : 'custom',
        tol,
        error: rms(Float64Array.from(got, (v, i) => v - (want[i] ?? 0))),
        nfev: sol.nfev,
        steps: sol.nSteps,
      })
    }
  }
  return out
}
