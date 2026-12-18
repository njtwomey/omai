// The six duals of the support vector machines as one interface over the library's SMO states: the algorithm to step,
// the kernel expansion a state stands for, the dual objective being raised and the primal-dual gap being closed. The
// problem of each dual (its Gram matrix, linear term, bounds and start) is the one `optim` solves to the end, from
// `optim/_smo-problems.ts`; what is here is the reading of a state. Each dual is built without shrinking, so the
// gradient (and with it the objective and the gap) is exact at every step. Not exported from the barrel.

import { selectInPlace } from '../base/index.ts'
import { nuSmoCore, smoCore } from '../optim/_smo-core.ts'
import { nuSvcSource, nuSvrSource, oneClassSource, svcSource, svddSource, svrSource } from '../optim/_smo-problems.ts'
import { nuRho, nuSvcStart, nuSvrStart, type SmoState, smoRho } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import { asTensor, fromStorage, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  channels,
  divergedIfNotFinite,
  type MetricChannel,
  type RunStatus,
  type StopReason,
  stateFromJson,
  stateToJson,
  toleranceStop,
} from '../trace/index.ts'

/** What a state of a dual stands for: a kernel expansion `sum_i coef_i K(x_i, x) - rho` over the dual's samples. */
export interface Expansion {
  readonly coef: Float64Array
  readonly rho: number
}

/** The values of a float64 tensor, row by row, without a copy. */
const flatValues = (x: TensorLike): Float64Array =>
  x instanceof Float64Array ? x : ((asTensor(x, 'float64') as Tensor).data as Float64Array)

/** The entries of a float64 array as the plain numbers a state stores (one loop: `Array.from` walks the iterator). */
export function plainNumbers(v: Float64Array): number[] {
  return toFlat(fromStorage(v, [v.length], 'float64'))
}

/** A kernel expansion as the plain numbers a state stores (`live` in the classifier's and regressor's states). */
export function toLive(e: Expansion): { readonly coef: number[]; readonly rho: number } {
  return { coef: plainNumbers(e.coef), rho: e.rho }
}

/** A dual problem on the Gram matrix of its samples. */
export interface Dual {
  /** The number of samples (the dual of a regression has twice as many variables). */
  readonly n: number
  readonly algorithm: Algorithm<SmoState>
  expansion(s: SmoState): Expansion
  /** The dual objective, to be maximised. */
  dual(s: SmoState): number
  /** The primal-dual gap: the primal objective at the state's expansion minus the dual (at least zero). */
  gap(s: SmoState): number
  /** The functional margin of each sample, `y_i f(x_i)` (classification) or the residual `t_i - f(x_i)` (regression). */
  margins(s: SmoState): Float64Array
  /** For a regression: the half-width of the tube (given, or found by the nu form). */
  tube?(s: SmoState): number
}

/** Solver settings shared by the duals. */
export interface DualOptions {
  readonly tol: number
  readonly selection: 'second-order' | 'first-order'
}

/**
 * The minimum over e of k e + sum_i max(0, a_i - e): the optimal slack threshold of the nu-forms' primal (the margin
 * rho, the tube width, the squared radius), found at the (floor(k) + 1)-th largest a_i.
 */
export function hingeMinimum(a: Float64Array, k: number, lower: number = -Infinity): number {
  const e = hingeArgmin(a, k, lower)
  let total = k * e
  for (let i = 0; i < a.length; i++) total += Math.max(0, (a[i] ?? 0) - e)
  return total
}

/** The minimiser e of k e + sum_i max(0, a_i - e): the (floor(k) + 1)-th largest a_i, selected without sorting the rest. */
export function hingeArgmin(a: Float64Array, k: number, lower: number = -Infinity): number {
  const m = a.length
  const index = Math.min(Math.floor(k + 1e-12), m - 1)
  const largest = index >= 0 ? (selectInPlace(a.slice(), [m - 1 - index])[m - 1 - index] ?? 0) : 0
  return Math.max(largest, lower)
}

/**
 * A function of a state that remembers its value for the state it was last asked about: the readings of one state (the
 * expansion, the margins, the gap) share an offset, and a state is never changed once a step has made it.
 */
function lastOf<T>(f: (s: SmoState) => T): (s: SmoState) => T {
  let state: SmoState | undefined
  let value: T | undefined
  return (s) => {
    if (s !== state) {
      value = f(s)
      state = s
    }
    return value as T
  }
}

const sumOf = (v: ArrayLike<number>): number => {
  let s = 0
  for (let i = 0; i < v.length; i++) s += v[i] ?? 0
  return s
}

/** The rows and columns `rows` of a flat n x n matrix, as a flat matrix. */
export function submatrix(K: Float64Array, n: number, rows: readonly number[]): Float64Array {
  const m = rows.length
  const out = new Float64Array(m * m)
  for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) out[i * m + j] = K[(rows[i] ?? 0) * n + (rows[j] ?? 0)] ?? 0
  return out
}

/**
 * The C-SVC dual on a Gram matrix with labels +1 or -1 and a penalty per sample. With `rows` the matrix is the Gram
 * matrix of more samples and the dual is that of the samples `rows` pick from it, read in place (never copied).
 */
export function cSvcDual(
  K: Float64Array,
  y: Float64Array,
  C: Float64Array,
  options: DualOptions,
  rows?: readonly number[],
): Dual {
  const n = y.length
  const algorithm = smoCore(svcSource(K, y, C, rows), {
    tol: options.tol,
    selection: options.selection,
    shrinking: false,
  })
  const rho = lastOf((s: SmoState): number => smoRho(s.alpha, s.grad, y, C))
  return {
    n,
    algorithm,
    expansion: (s) => {
      const coef = new Float64Array(s.alpha.length)
      for (let i = 0; i < coef.length; i++) coef[i] = (s.alpha[i] ?? 0) * (y[i] ?? 1)
      return { coef, rho: rho(s) }
    },
    dual: (s) => {
      let quad = 0
      let total = 0
      for (let i = 0; i < n; i++) {
        quad += (s.alpha[i] ?? 0) * ((s.grad[i] ?? 0) + 1)
        total += s.alpha[i] ?? 0
      }
      return total - 0.5 * quad
    },
    gap: (s) => {
      const r = rho(s)
      let quad = 0
      let hinge = 0
      let total = 0
      for (let i = 0; i < n; i++) {
        quad += (s.alpha[i] ?? 0) * ((s.grad[i] ?? 0) + 1)
        hinge += (C[i] ?? 0) * Math.max(0, -(s.grad[i] ?? 0) + (y[i] ?? 1) * r)
        total += s.alpha[i] ?? 0
      }
      return quad + hinge - total
    },
    margins: (s) => {
      const r = rho(s)
      const out = new Float64Array(n)
      for (let i = 0; i < n; i++) out[i] = (s.grad[i] ?? 0) + 1 - (y[i] ?? 1) * r
      return out
    },
  }
}

/** The nu-SVC dual: libsvm's Solver_NU, rescaled by the margin so the expansion is a C-SVC with C = 1 / r (`rows` as for {@link cSvcDual}). */
export function nuSvcDual(
  K: Float64Array,
  y: Float64Array,
  nu: number,
  options: DualOptions,
  rows?: readonly number[],
): Dual {
  const n = y.length
  const algorithm = nuSmoCore(nuSvcSource(K, y, nuSvcStart(y, nu), rows), { tol: options.tol })
  // Early on the margin can be zero or negative; the scaling is then left alone, so every state has a model.
  const scaled = lastOf((s: SmoState): { rho: number; margin: number; r: number } => {
    const { rho, margin } = nuRho(s.alpha, s.grad, y, 1)
    return { rho, margin, r: margin > 1e-12 ? margin : 1 }
  })
  // The margins before the division by r, negated or not.
  const unscaled = (s: SmoState, rho: number, sign: 1 | -1): Float64Array => {
    const out = new Float64Array(n)
    for (let i = 0; i < n; i++) {
      const m = (s.grad[i] ?? 0) - (y[i] ?? 1) * rho
      out[i] = sign === 1 ? m : -m
    }
    return out
  }
  return {
    n,
    algorithm,
    expansion: (s) => {
      const { rho, r } = scaled(s)
      const coef = new Float64Array(s.alpha.length)
      for (let i = 0; i < coef.length; i++) coef[i] = ((s.alpha[i] ?? 0) * (y[i] ?? 1)) / r
      return { coef, rho: rho / r }
    },
    dual: (s) => {
      const { r } = scaled(s)
      let quad = 0
      for (let i = 0; i < n; i++) quad += (s.alpha[i] ?? 0) * (s.grad[i] ?? 0)
      return (nu * n) / r - quad / (r * r)
    },
    gap: (s) => {
      let quad = 0
      for (let i = 0; i < n; i++) quad += (s.alpha[i] ?? 0) * (s.grad[i] ?? 0)
      return quad + hingeMinimum(unscaled(s, scaled(s).rho, -1), nu * n)
    },
    margins: (s) => {
      const { rho, r } = scaled(s)
      const out = unscaled(s, rho, 1)
      for (let i = 0; i < n; i++) out[i] = (out[i] ?? 0) / r
      return out
    },
  }
}

/** The epsilon-SVR dual over 2n variables (alpha, alpha*), with a penalty and, if wanted, a tube width per sample. */
export function svrDual(
  gram: TensorLike,
  targets: TensorLike,
  penalties: TensorLike,
  tubes: number | TensorLike,
  options: DualOptions,
): Dual {
  // The solver's loops read flat storage, which a float64 tensor already is.
  const K = flatValues(gram)
  const t = flatValues(targets)
  const C = flatValues(penalties)
  const epsilon = typeof tubes === 'number' ? tubes : flatValues(tubes)
  const n = t.length
  const m = 2 * n
  const half = (i: number): number => (typeof epsilon === 'number' ? epsilon : (epsilon[i] ?? 0))
  const meanHalf = typeof epsilon === 'number' ? epsilon : sumOf(epsilon) / n
  const y = Float64Array.from({ length: m }, (_, i) => (i < n ? 1 : -1))
  const bounds = Float64Array.from({ length: m }, (_, i) => C[i % n] ?? 0)
  const algorithm = smoCore(svrSource(K, t, C, epsilon), {
    tol: options.tol,
    selection: options.selection,
    shrinking: false,
  })
  const rho = lastOf((s: SmoState): number => smoRho(s.alpha, s.grad, y, bounds))
  // (K beta)_i from the gradient of the first block: G_i = (K beta)_i + epsilon_i - t_i.
  const residual = (s: SmoState, r: number, i: number): number =>
    (t[i] ?? 0) - ((s.grad[i] ?? 0) - half(i) + (t[i] ?? 0) - r)
  const residuals = (s: SmoState): Float64Array => {
    const r = rho(s)
    const out = new Float64Array(n)
    for (let i = 0; i < n; i++) out[i] = residual(s, r, i)
    return out
  }
  /** beta' K beta, beta' t and what the tube costs the dual, sum_i epsilon_i (alpha_i + alpha*_i). */
  const quadOf = (s: SmoState): { quad: number; ty: number; tube: number } => {
    let quad = 0
    let ty = 0
    let tube = 0
    for (let i = 0; i < n; i++) {
      const beta = (s.alpha[i] ?? 0) - (s.alpha[i + n] ?? 0)
      quad += beta * ((s.grad[i] ?? 0) - half(i) + (t[i] ?? 0))
      ty += beta * (t[i] ?? 0)
      tube += half(i) * ((s.alpha[i] ?? 0) + (s.alpha[i + n] ?? 0))
    }
    return { quad, ty, tube }
  }
  return {
    n,
    algorithm,
    expansion: (s) => {
      const coef = new Float64Array(n)
      for (let i = 0; i < n; i++) coef[i] = (s.alpha[i] ?? 0) - (s.alpha[i + n] ?? 0)
      return { coef, rho: rho(s) }
    },
    dual: (s) => {
      const { quad, ty, tube } = quadOf(s)
      return -0.5 * quad - tube + ty
    },
    gap: (s) => {
      const { quad, ty, tube } = quadOf(s)
      const r = rho(s)
      let loss = 0
      for (let i = 0; i < n; i++) loss += (C[i] ?? 0) * Math.max(0, Math.abs(residual(s, r, i)) - half(i))
      return quad + loss + tube - ty
    },
    margins: residuals,
    tube: () => meanHalf,
  }
}

/** A regression dual at one step of its run: the solver's state and what it says of the samples. */
export interface RegressionRun {
  readonly smo: SmoState
  /** alpha - alpha* over the training rows, and rho, at `smo`. */
  readonly live: { readonly coef: number[]; readonly rho: number }
  /** The residuals `t_i - f(x_i)` at `smo`. */
  readonly residuals: number[]
  readonly tube: number
}

const snapshot = (dual: Dual, smo: SmoState): RegressionRun => ({
  smo,
  live: toLive(dual.expansion(smo)),
  residuals: plainNumbers(dual.margins(smo)),
  tube: dual.tube?.(smo) ?? 0,
})

/**
 * The run of a regression dual as an algorithm: one working pair (or one step of a smooth solver) per step, recording the
 * dual, the gap, the violation, the support, the tube and the dual variables. `dualOf` makes the dual when first asked.
 */
export function regressionAlgorithm<K extends string>(
  name: string,
  config: Algorithm<RegressionRun>['config'],
  dualOf: (key?: Key) => Dual,
  smooth: boolean,
  tol: number,
): Algorithm<RegressionRun, K | 'smo/alphaChanged'> {
  return {
    name,
    config,
    schema: channels({
      metrics: {
        ...dualMetrics(smooth),
        support: { description: 'the support vectors (variables of the 2n with alpha > 0)' },
        tube: { description: 'the half-width of the tube (given, found by the nu form, or the mean of those per row)' },
      },
      tensors: { alphas: { role: 'param', description: 'the dual variables (alpha, alpha*)', shape: ['variables'] } },
      ...(smooth
        ? {}
        : { messages: { pair: { description: 'the working pair (i, j) of the step, as variables of the 2n' } } }),
    }),
    init: (key) => snapshot(dualOf(key), dualOf(key).algorithm.init(key)),
    step: (s, ctx) => {
      const dual = dualOf(ctx.key)
      const smo = dual.algorithm.step(s.smo, ctx)
      if (smo.pair !== undefined) {
        const [i, j] = smo.pair
        ctx.log(
          'smo/alphaChanged',
          Math.abs((smo.alpha[i] ?? 0) - (s.smo.alpha[i] ?? 0)) + Math.abs((smo.alpha[j] ?? 0) - (s.smo.alpha[j] ?? 0)),
        )
      }
      return snapshot(dual, smo)
    },
    done: (s) => dualStatus(s.smo),
    reason: (s, _t, status) => dualReason(s.smo, status, tol),
    observe: (s) => ({
      metrics: {
        ...(smooth ? { objective: (s.smo as EndedState).objective ?? 0 } : {}),
        dual: dualOf().dual(s.smo),
        gap: dualOf().gap(s.smo),
        ...(Number.isFinite(s.smo.violation) ? { violation: s.smo.violation } : {}),
        support: s.live.coef.reduce((c, v) => c + (v !== 0 ? 1 : 0), 0),
        tube: s.tube,
      },
      tensors: { alphas: { role: 'param', value: s.smo.alpha } },
      ...(s.smo.pair === undefined ? {} : { messages: [{ kind: 'pair', payload: [s.smo.pair[0], s.smo.pair[1]] }] }),
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as RegressionRun,
  }
}

/** The nu-SVR dual over 2n variables: the tube width is found by the solver. */
export function nuSvrDual(K: Float64Array, t: Float64Array, C: number, nu: number, options: DualOptions): Dual {
  const n = t.length
  const m = 2 * n
  const y = Float64Array.from({ length: m }, (_, i) => (i < n ? 1 : -1))
  const algorithm = nuSmoCore(nuSvrSource(K, t, C, nuSvrStart(n, C, nu)), { tol: options.tol })
  const offset = lastOf((s: SmoState): number => nuRho(s.alpha, s.grad, y, C).rho)
  const residuals = (s: SmoState, absolute: boolean): Float64Array => {
    const r = offset(s)
    const out = new Float64Array(n)
    for (let i = 0; i < n; i++) {
      const v = (t[i] ?? 0) - ((s.grad[i] ?? 0) + (t[i] ?? 0) - r)
      out[i] = absolute ? Math.abs(v) : v
    }
    return out
  }
  const quadOf = (s: SmoState): { quad: number; ty: number } => {
    let quad = 0
    let ty = 0
    for (let i = 0; i < n; i++) {
      const beta = (s.alpha[i] ?? 0) - (s.alpha[i + n] ?? 0)
      quad += beta * ((s.grad[i] ?? 0) + (t[i] ?? 0))
      ty += beta * (t[i] ?? 0)
    }
    return { quad, ty }
  }
  return {
    n,
    algorithm,
    expansion: (s) => {
      const coef = new Float64Array(n)
      for (let i = 0; i < n; i++) coef[i] = (s.alpha[i] ?? 0) - (s.alpha[i + n] ?? 0)
      return { coef, rho: offset(s) }
    },
    dual: (s) => {
      const { quad, ty } = quadOf(s)
      return ty - 0.5 * quad
    },
    gap: (s) => {
      const { quad, ty } = quadOf(s)
      return quad - ty + C * hingeMinimum(residuals(s, true), nu * n, 0)
    },
    margins: (s) => residuals(s, false),
    tube: (s) => hingeArgmin(residuals(s, true), nu * n, 0),
  }
}

/** The one-class dual: min 1/2 a^T K a with sum a = nu n and 0 <= a <= 1. */
export function oneClassDual(K: Float64Array, nu: number, options: DualOptions): Dual {
  const n = Math.round(Math.sqrt(K.length))
  const ones = new Float64Array(n).fill(1)
  const algorithm = smoCore(oneClassSource(K, nu), {
    tol: options.tol,
    selection: options.selection,
    shrinking: false,
  })
  const rho = lastOf((s: SmoState): number => smoRho(s.alpha, s.grad, ones, ones))
  const quadOf = (s: SmoState): number => {
    let quad = 0
    for (let i = 0; i < n; i++) quad += (s.alpha[i] ?? 0) * (s.grad[i] ?? 0)
    return quad
  }
  return {
    n,
    algorithm,
    expansion: (s) => ({ coef: s.alpha.slice(), rho: rho(s) }),
    dual: (s) => -0.5 * quadOf(s),
    gap: (s) => {
      const negated = new Float64Array(s.grad.length)
      for (let i = 0; i < negated.length; i++) negated[i] = -(s.grad[i] ?? 0)
      return quadOf(s) + hingeMinimum(negated, nu * n)
    },
    margins: (s) => {
      const r = rho(s)
      const out = new Float64Array(s.grad.length)
      for (let i = 0; i < out.length; i++) out[i] = (s.grad[i] ?? 0) - r
      return out
    },
  }
}

/** The SVDD dual: min a^T K a - sum a_i K_ii with sum a = 1 and 0 <= a <= C. */
export function svddDual(K: Float64Array, C: number, options: DualOptions): Dual {
  const n = Math.round(Math.sqrt(K.length))
  const diag = Float64Array.from({ length: n }, (_, i) => K[i * n + i] ?? 0)
  const ones = new Float64Array(n).fill(1)
  const bounds = new Float64Array(n).fill(C)
  const algorithm = smoCore(svddSource(K, C), {
    tol: options.tol,
    selection: options.selection,
    shrinking: false,
  })
  const rho = lastOf((s: SmoState): number => smoRho(s.alpha, s.grad, ones, bounds))
  // alpha^T K alpha = 1/2 sum a_i (G_i + K_ii); the squared distance of x_i to the centre is alpha^T K alpha - G_i.
  const centre = (s: SmoState): number => {
    let q = 0
    for (let i = 0; i < n; i++) q += 0.5 * (s.alpha[i] ?? 0) * ((s.grad[i] ?? 0) + (diag[i] ?? 0))
    return q
  }
  return {
    n,
    algorithm,
    expansion: (s) => ({ coef: s.alpha.slice(), rho: rho(s) }),
    dual: (s) => {
      let linear = 0
      for (let i = 0; i < n; i++) linear += (s.alpha[i] ?? 0) * (diag[i] ?? 0)
      return linear - centre(s)
    },
    gap: (s) => {
      const q = centre(s)
      let linear = 0
      for (let i = 0; i < n; i++) linear += (s.alpha[i] ?? 0) * (diag[i] ?? 0)
      const distances = new Float64Array(s.grad.length)
      for (let i = 0; i < distances.length; i++) distances[i] = q - (s.grad[i] ?? 0)
      return C * hingeMinimum(distances, 1 / C) - (linear - q)
    },
    margins: (s) => {
      const q = centre(s)
      const radius = q - rho(s)
      const out = new Float64Array(s.grad.length)
      for (let i = 0; i < out.length; i++) out[i] = radius - (q - (s.grad[i] ?? 0))
      return out
    },
  }
}

/** An SMO state with what a smooth solver in SMO's place adds: its own verdict and reason, and its primal objective. */
export type EndedState = SmoState & {
  readonly ended?: RunStatus
  readonly why?: string | StopReason
  readonly objective?: number
}

/** How a dual's run stands: the smooth solver's own verdict, else `converged` once SMO finds no violating pair. */
export function dualStatus(s: SmoState): RunStatus | undefined {
  const { ended } = s as EndedState
  if (ended === 'diverged' || ended === 'failed' || ended === 'stopped') return ended
  return s.finished ? (divergedIfNotFinite(s.alpha) ?? ended ?? 'converged') : undefined
}

/** Why a dual's run ended: the smooth solver's own words, else SMO's stop test against its tolerance. */
export function dualReason(s: SmoState, status: RunStatus, tol: number): string | StopReason | undefined {
  const { why } = s as EndedState
  if (why !== undefined) return why
  if (status === 'diverged') return 'the dual variables left the finite numbers'
  return status === 'converged'
    ? toleranceStop('largest violation of the optimality conditions below tolerance', s.violation, tol)
    : undefined
}

/**
 * The metrics of a fit of a dual, `of` naming the problem in the descriptions. What is optimised depends on the solver:
 * SMO raises the dual, so the dual is the objective; a smooth solver lowers the primal, and the dual is only implied by
 * its iterate.
 */
export function dualMetrics(smooth: boolean, of = ''): Record<'dual' | 'gap' | 'violation', MetricChannel> {
  return {
    ...(smooth
      ? {
          objective: {
            description: `the primal objective${of} at the iterate, which the smooth solver lowers`,
            direction: 'lower',
            quantity: 'objective',
          } satisfies MetricChannel,
        }
      : {}),
    dual: {
      description: `the dual objective${of} (to be maximised)`,
      direction: 'higher',
      ...(smooth ? {} : { quantity: 'objective' }),
    },
    gap: { description: `the primal-dual gap${of} (zero at the optimum)`, direction: 'lower', quantity: 'gap' },
    violation: {
      description: smooth
        ? 'the largest entry of the gradient of the primal'
        : 'the largest KKT violation m(alpha) - M(alpha) of the working-set selection',
      direction: 'lower',
      quantity: 'stationarity',
    },
  }
}
