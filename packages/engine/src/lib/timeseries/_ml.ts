/**
 * Maximum-likelihood fitting shared by the time-series models: a number-level negative log-likelihood per observation
 * becomes a model of the solver slot (`likelihoodSlot`), so any solver of `smoothSolvers` minimises it, with central
 * differences for the gradient where the model has none; and the least squares, numerical Hessian and standard errors
 * that the fits share.
 */
import { OmaiError } from '../base/index.ts'
import { inv, lstsq } from '../numerics/linalg/index.ts'
import { analyticObjective, type SlotState, type SmoothProblem, slotAlgorithm } from '../optim/index.ts'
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
  reshape,
  sqrt,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import type { Algorithm } from '../trace/index.ts'
import type { StdErrorsUnavailable } from './arima.ts'

/** The value a fit's objective returns where the likelihood is not finite, so that a line search backs away from it. */
export const NO_LIKELIHOOD = 1e10

/**
 * No likelihood at the point and none around it: the central differences are all zero, or not numbers where the
 * parameters are not, so no solver can move.
 */
const stranded = (value: number, grad: ArrayLike<number>): boolean =>
  !(value < NO_LIKELIHOOD) && Array.from(grad).every((g) => !(Math.abs(g) > 0))

const STRANDED = 'the likelihood is not finite at the parameters or around them'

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
 * logged as `objective`, `gradient` (the largest entry), `logLikelihood`, `gradNorm`, `step` and the tensors `parameters` and
 * `grad`. A stall of the line search short of the gradient test ends the run `completed` with the solver's message.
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
  // A model with no coefficient to search (white noise, a random walk) still has a likelihood: one coordinate that the
  // objective does not read stands in, and its gradient of zero ends the run at the start.
  const empty = x0.length === 0
  const objective = empty ? () => negLogLikPerObs(new Float64Array(0)) : negLogLikPerObs
  const start = empty ? [0] : Array.from(x0)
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
      tensors: {
        parameters: { role: 'param', description: 'the unconstrained parameters', shape: [x0.length] },
        grad: { role: 'grad', description: 'the gradient of the objective at the parameters', shape: [x0.length] },
      },
    },
    problem:
      options.gradient === undefined || empty
        ? finiteDifferenceProblem(objective, start)
        : {
            objective: analyticObjective({ value: objective, gradient: options.gradient }),
            x0: start,
          },
    solver,
    ...(options.key === undefined ? {} : { key: options.key }),
    tol,
    view: (r) => ({
      u: empty ? [] : Array.from(r.x),
      objective: r.value,
      gradient: r.grad.reduce((a, b) => Math.max(a, Math.abs(b)), 0),
    }),
    observe: (s) => ({
      metrics: {
        objective: s.objective,
        gradient: s.gradient,
        ...(s.objective < NO_LIKELIHOOD ? { logLikelihood: -s.objective * nobs } : {}),
      },
      tensors: {
        parameters: { role: 'param', value: s.u, shape: [s.u.length] },
        grad: {
          role: 'grad',
          value: empty ? [] : Array.from((s.solver as { readonly grad: ArrayLike<number> }).grad),
          shape: [s.u.length],
        },
      },
    }),
  })
  // The largest gradient entry is zero exactly when every entry is.
  const lost = (s: LikelihoodState): boolean => stranded(s.objective, [s.gradient])
  return {
    ...algorithm,
    // A line search that can make no further step, short of the gradient test, has not been stopped from outside: the
    // fit is complete at the point it reached, and the reason says why (the end-status rule).
    done: (s, t) => {
      if (lost(s)) return 'diverged'
      const status = algorithm.done?.(s, t)
      return status === 'stopped' ? 'completed' : status
    },
    reason: (s, t, status) => {
      if (lost(s)) return STRANDED
      const stalled = status === 'completed' && algorithm.done?.(s, t) === 'stopped'
      return algorithm.reason?.(s, t, stalled ? 'stopped' : status)
    },
  }
}
