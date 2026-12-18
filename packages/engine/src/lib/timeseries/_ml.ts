/**
 * Maximum-likelihood fitting shared by the time-series models: a number-level log-likelihood becomes an `Objective`
 * whose derivative is the central difference (a custom vjp), so the library's traced BFGS minimises it, and the BFGS
 * algorithm gains the likelihood as a metric and a serialisable state.
 */
import { customVjp } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { inv, lstsq } from '../numerics/linalg/index.ts'
import {
  analyticObjective,
  type BfgsState,
  bfgsAlgorithm,
  type Objective,
  type SlotState,
  type SmoothProblem,
  slotAlgorithm,
} from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  all,
  asTensor,
  diagonal,
  fromStorage,
  full,
  isfinite,
  item,
  mul,
  primalOf,
  reshape,
  sqrt,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type Algorithm, channels, stateFromJson, stateToJson } from '../trace/index.ts'
import type { StdErrorsUnavailable } from './arima.ts'

/** A scalar function of a flat parameter vector as an `Objective` differentiated by central differences. */
export function finiteDifferenceObjective(f: (x: Float64Array) => number, name: string, eps = 1e-6): Objective {
  const fn = customVjp({
    name,
    forward: (x) => fromStorage(Float64Array.of(f(Float64Array.from(toFlat(primalOf(x))))), [], 'float64'),
    vjp: (g, [x]) => {
      const x0 = Float64Array.from(toFlat(primalOf(x as Value)))
      const grad = new Float64Array(x0.length)
      for (let i = 0; i < x0.length; i++) {
        const h = eps * Math.max(1, Math.abs(x0[i] ?? 0))
        const up = Float64Array.from(x0)
        const down = Float64Array.from(x0)
        up[i] = (x0[i] ?? 0) + h
        down[i] = (x0[i] ?? 0) - h
        grad[i] = (f(up) - f(down)) / (2 * h)
      }
      return [mul(g, fromStorage(grad, [grad.length], 'float64'))]
    },
  })
  return (x) => fn(x as Value)
}

/** The value a fit's objective returns where the likelihood is not finite, so that a line search backs away from it. */
export const NO_LIKELIHOOD = 1e10

/**
 * No likelihood at the point and none around it: the central differences are all zero, or not numbers where the
 * parameters are not, so no solver can move.
 */
const stranded = (value: number, grad: ArrayLike<number>): boolean =>
  !(value < NO_LIKELIHOOD) && Array.from(grad).every((g) => !(Math.abs(g) > 0))

const STRANDED = 'the likelihood is not finite at the parameters or around them'

/** Options of {@link likelihoodAlgorithm}. */
export interface LikelihoodOptions {
  /** The gradient tolerance of the per-observation negative log-likelihood (default 1e-6). */
  readonly gradTol?: number
}

/**
 * BFGS on a negative log-likelihood divided by the number of observations, as a traced algorithm that also reports the
 * log-likelihood and serialises its state.
 *
 * @param name - The algorithm's name.
 * @param config - Its JSON configuration.
 * @param negLogLikPerObs - The objective: minus the log-likelihood over `nobs`, at a flat parameter vector.
 * @param x0 - The start.
 * @param nobs - The number of observations.
 * @param options - The gradient tolerance.
 * @returns The algorithm.
 */
export function likelihoodAlgorithm(
  name: string,
  config: object,
  negLogLikPerObs: (x: Float64Array) => number,
  x0: ArrayLike<number>,
  nobs: number,
  options: LikelihoodOptions = {},
): Algorithm<BfgsState> {
  // A model with no coefficient to search (white noise, a random walk) still has a likelihood: one coordinate that the
  // objective does not read stands in, and its gradient of zero ends the run at the start.
  const searched = x0.length > 0 ? negLogLikPerObs : () => negLogLikPerObs((zeros([0]) as Tensor<'float64'>).data)
  const start = x0.length > 0 ? Array.from(x0) : [0]
  const base = bfgsAlgorithm(finiteDifferenceObjective(searched, `${name}-nll`), start, {
    gradTol: options.gradTol ?? 1e-6,
  })
  const baseSchema = base.schema
  return {
    ...base,
    name,
    config: { ...config, nobs },
    schema: channels({
      metrics: {
        ...(baseSchema?.metrics ?? {}),
        logLikelihood: { description: 'the log-likelihood at the iterate', direction: 'higher' },
      },
      tensors: baseSchema?.tensors ?? {},
      messages: baseSchema?.messages ?? {},
    }),
    done: (s, t) => (stranded(s.value, s.grad) ? 'diverged' : base.done?.(s, t)),
    reason: (s, t, status) => (stranded(s.value, s.grad) ? STRANDED : base.reason?.(s, t, status)),
    observe: (s, t) => {
      const o = base.observe?.(s, t) ?? {}
      const logLikelihood = s.value < NO_LIKELIHOOD ? { logLikelihood: -s.value * nobs } : {}
      return { ...o, metrics: { ...(o.metrics ?? {}), ...logLikelihood } }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as BfgsState,
  }
}

/** The least-squares coefficients of `y` on the given columns (empty for no columns). */
export function leastSquares(columns: readonly ArrayLike<number>[], y: ArrayLike<number>): number[] {
  if (columns.length === 0) return []
  const n = y.length
  const k = columns.length
  const a = new Float64Array(n * k)
  columns.forEach((c, j) => {
    for (let i = 0; i < n; i++) a[i * k + j] = c[i] ?? 0
  })
  return toFlat(lstsq(fromStorage(a, [n, k], 'float64'), fromStorage(Float64Array.from(y), [n], 'float64')))
}

/** The Hessian of a scalar function by central differences, `n x n` row-major. */
export function numericalHessian(f: (x: Float64Array) => number, x: ArrayLike<number>, rel = 1e-4): Float64Array {
  const n = x.length
  const x0 = Float64Array.from(x)
  const h = Float64Array.from(x0, (v) => rel * Math.max(1, Math.abs(v)))
  const at = (di: number, hi: number, dj: number, hj: number): number => {
    const p = Float64Array.from(x0)
    p[di] = (p[di] ?? 0) + hi
    p[dj] = (p[dj] ?? 0) + hj
    return f(p)
  }
  const out = new Float64Array(n * n)
  const f0 = f(x0)
  for (let i = 0; i < n; i++) {
    const hi = h[i] ?? 1e-4
    out[i * n + i] = (at(i, hi, i, 0) - 2 * f0 + at(i, -hi, i, 0)) / (hi * hi)
    for (let j = i + 1; j < n; j++) {
      const hj = h[j] ?? 1e-4
      const v = (at(i, hi, j, hj) - at(i, hi, j, -hj) - at(i, -hi, j, hj) + at(i, -hi, j, -hj)) / (4 * hi * hj)
      out[i * n + j] = v
      out[j * n + i] = v
    }
  }
  return out
}

/** Standard errors from a Hessian, and why some are missing when some are. */
export interface StdErrorsOfHessian {
  readonly stdErrors: number[]
  /** Present when an entry of `stdErrors` is NaN. */
  readonly stdErrorsUnavailable?: StdErrorsUnavailable
}

/**
 * The square roots of the diagonal of the inverse of a symmetric matrix, the standard errors of a maximum whose negative
 * log likelihood has that Hessian: NaN where there is none, with the reason.
 */
export function inverseDiagonalRoots(h: TensorLike, n: number): StdErrorsOfHessian {
  const none = (reason: StdErrorsUnavailable['reason'], message: string): StdErrorsOfHessian => ({
    stdErrors: toFlat(full([n], Number.NaN)),
    stdErrorsUnavailable: { reason, message },
  })
  const hessian = reshape(asTensor(h), [n, n])
  // `inv` rejects a non-finite entry (the NaN rule of numerics): the likelihood was not finite beside the estimate.
  if (!item(all(isfinite(hessian))))
    return none(
      'non-finite-hessian',
      'the log likelihood is not finite beside the estimate, so it has no curvature there',
    )
  let covariance: Value
  try {
    covariance = inv(hessian)
  } catch (error) {
    // A parameter the data say nothing about, as in a series shorter than the model's lags: the fit stands.
    if (error instanceof OmaiError)
      return none('singular-hessian', 'the Hessian is singular: the data do not determine every parameter')
    throw error
  }
  const stdErrors = toFlat(sqrt(diagonal(covariance)))
  if (!stdErrors.some((v) => Number.isNaN(v))) return { stdErrors }
  const message = 'the inverse Hessian has a negative variance: the estimate is not a maximum, or sits on a bound'
  return { stdErrors, stdErrorsUnavailable: { reason: 'negative-variance', message } }
}

/** A scalar function of a flat parameter vector as a smooth problem, its gradient by central differences. */
export function finiteDifferenceProblem(
  f: (x: Float64Array) => number,
  x0: ArrayLike<number>,
  eps = 1e-6,
): SmoothProblem {
  return {
    objective: analyticObjective({
      value: f,
      gradient: (x) => {
        const grad = new Float64Array(x.length)
        for (let i = 0; i < x.length; i++) {
          const h = eps * Math.max(1, Math.abs(x[i] ?? 0))
          const up = Float64Array.from(x)
          const down = Float64Array.from(x)
          up[i] = (x[i] ?? 0) + h
          down[i] = (x[i] ?? 0) - h
          grad[i] = (f(up) - f(down)) / (2 * h)
        }
        return grad
      },
    }),
    x0: Array.from(x0),
  }
}

/** The state of {@link likelihoodSlot}. */
export type LikelihoodState = SlotState & {
  /** The unconstrained parameter vector. */
  readonly u: number[]
  /** The negative log-likelihood per observation. */
  readonly objective: number
  readonly gradient: number
}

/**
 * A negative log-likelihood per observation as a model of the solver slot: any solver of `smoothSolvers` minimises it,
 * logged as `objective`, `gradient` (the largest entry), `logLikelihood`, `gradNorm`, `step` and the tensor `parameters`.
 *
 * @param name - The algorithm's name.
 * @param config - Its JSON configuration.
 * @param negLogLikPerObs - The objective at the unconstrained parameter vector.
 * @param x0 - The start.
 * @param nobs - The number of observations.
 * @param options - The solver (default BFGS), the gradient tolerance and the key.
 * @returns The algorithm.
 */
export function likelihoodSlot(
  name: string,
  config: object,
  negLogLikPerObs: (x: Float64Array) => number,
  x0: ArrayLike<number>,
  nobs: number,
  options: {
    readonly solver?: SpaceValue
    readonly tol?: number
    readonly key?: Key
    /** The exact gradient of the objective; central differences without it. */
    readonly gradient?: (x: Float64Array) => Float64Array
  } = {},
): Algorithm<LikelihoodState> {
  const tol = options.tol ?? 1e-6
  const solver = options.solver ?? { kind: 'bfgs', gradTol: tol }
  const algorithm = slotAlgorithm<LikelihoodState>({
    name,
    config: { ...config, nobs, solver } as never,
    schema: {
      metrics: {
        objective: {
          description: 'the negative log-likelihood per observation',
          direction: 'lower',
          quantity: 'objective',
        },
        gradient: { description: 'the largest gradient entry', direction: 'lower' },
        logLikelihood: { description: 'the log-likelihood at the iterate', direction: 'higher' },
      },
      tensors: { parameters: { role: 'param', description: 'the unconstrained parameters', shape: [x0.length] } },
    },
    problem:
      options.gradient === undefined
        ? finiteDifferenceProblem(negLogLikPerObs, x0)
        : {
            objective: analyticObjective({ value: negLogLikPerObs, gradient: options.gradient }),
            x0: Array.from(x0),
          },
    solver,
    ...(options.key === undefined ? {} : { key: options.key }),
    tol,
    view: (r) => ({
      u: Array.from(r.x),
      objective: r.value,
      gradient: r.grad.reduce((a, b) => Math.max(a, Math.abs(b)), 0),
    }),
    observe: (s) => ({
      metrics: {
        objective: s.objective,
        gradient: s.gradient,
        ...(s.objective < NO_LIKELIHOOD ? { logLikelihood: -s.objective * nobs } : {}),
      },
      tensors: { parameters: { role: 'param', value: s.u, shape: [s.u.length] } },
    }),
  })
  // The largest gradient entry is zero exactly when every entry is.
  const lost = (s: LikelihoodState): boolean => stranded(s.objective, [s.gradient])
  return {
    ...algorithm,
    done: (s, t) => (lost(s) ? 'diverged' : algorithm.done?.(s, t)),
    reason: (s, t, status) => (lost(s) ? STRANDED : algorithm.reason?.(s, t, status)),
  }
}
