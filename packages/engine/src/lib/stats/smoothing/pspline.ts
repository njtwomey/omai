/**
 * The one-call P-spline smoother of Eilers and Marx (1996): cubic B-splines on equally spaced knots with a difference
 * penalty on adjacent coefficients, fitted by penalised least squares at a given smoothing parameter or at the one that
 * minimises the generalised cross-validation score, with what a learner reads off the fit: the leverage of each
 * observation, the effective degrees of freedom, the GCV score and the path of both over the smoothing parameter.
 */

import { OmaiError } from '../../base/index.ts'
import { solve } from '../../numerics/linalg/index.ts'
import { fminbound } from '../../optim/index.ts'
import {
  add,
  argmin,
  asFloat,
  asTensor,
  item,
  linspace,
  matmul,
  mul,
  reshape,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  transpose,
  type Value,
} from '../../tensor/index.ts'
import { ps, type SmoothBasis } from './bases.ts'

/** Options of {@link pspline} and {@link psplineGcvPath}. */
export interface PsplineOptions {
  /**
   * The smoothing parameter: the weight lambda of the penalty beta^T D^T D beta in the criterion, or `'gcv'` (default) for the
   * value that minimises the generalised cross-validation score (searched over `exp(-12)` to `exp(12)`).
   */
  readonly lambda?: number | 'gcv'
  /** The intervals the range is divided into (default 15); the basis has `segments + degree` functions. */
  readonly segments?: number
  /** The degree of the B-splines (default 3). */
  readonly degree?: number
  /** The order of the difference penalty (default 2). */
  readonly order?: number
  /** The interval the knots divide (default the range of x), so that fits on different samples share their basis. */
  readonly range?: readonly [number, number]
}

/** A fitted P-spline. */
export interface PsplineFit {
  /** The smoothing parameter used (the minimiser of GCV when it was searched for). */
  readonly lambda: number
  /** The B-spline coefficients `[k]`. */
  readonly coef: Tensor
  /** The fitted values at the observations `[n]`. */
  readonly fitted: Tensor
  /** The diagonal of the smoother matrix `[n]`: how much each observation determines its own fitted value. */
  readonly leverage: Tensor
  /** The effective degrees of freedom, the trace of the smoother matrix (the sum of the leverages). */
  readonly edf: number
  /** The generalised cross-validation score n RSS / (n - edf)^2. */
  readonly gcv: number
  /** The residual sum of squares. */
  readonly rss: number
  /** The basis, with its model matrix, penalty and knots. */
  readonly basis: SmoothBasis
  /** The fitted curve at new points `[m]`. */
  readonly evaluate: (x: TensorLike) => Tensor
  /** The first or second derivative of the fitted curve at new points `[m]`. */
  readonly derivative: (x: TensorLike, order: 1 | 2) => Tensor
  /** With lambda = 'gcv': the log lambdas scanned and the GCV score at each, before the search was refined. */
  readonly search?: { readonly logLambdas: Tensor; readonly gcv: Tensor }
}

interface Solved {
  readonly coef: Value
  readonly fitted: Value
  readonly leverage: Value
  readonly rss: number
  readonly edf: number
  readonly gcv: number
}

/** Penalised least squares at one lambda: coefficients, fitted values, leverages and the scores. */
function solveAt(X: Value, y: Value, penalty: Value, lambda: number): Solved {
  const n = y.shape[0] ?? 0
  const Xt = transpose(X)
  const A = add(matmul(Xt, X), mul(penalty, lambda))
  const coef = reshape(solve(A, matmul(Xt, reshape(y, [-1, 1]))), [-1])
  const fitted = reshape(matmul(X, reshape(coef, [-1, 1])), [-1])
  // The diagonal of X A^-1 X^T: row i of X times column i of A^-1 X^T.
  const leverage = sum(mul(X, transpose(solve(A, Xt))), 1)
  const rss = item(sum(square(sub(y, fitted)))) as number
  const edf = item(sum(leverage)) as number
  const gcv = n - edf > 1e-8 ? (n * rss) / (n - edf) ** 2 : Number.POSITIVE_INFINITY
  return { coef, fitted, leverage, rss, edf, gcv }
}

function designOf(
  x: TensorLike,
  y: TensorLike,
  options: PsplineOptions,
): { basis: SmoothBasis; X: Value; yv: Value; penalty: Value } {
  const xv = reshape(asFloat(asTensor(x)), [-1])
  const yv = reshape(asFloat(asTensor(y)), [-1])
  if (xv.shape[0] !== yv.shape[0] || (xv.shape[0] ?? 0) < 2)
    throw new OmaiError('shape', 'pspline: x and y need the same length, at least two')
  const degree = options.degree ?? 3
  const segments = options.segments ?? 15
  if (!Number.isInteger(segments) || segments < 1)
    throw new OmaiError('value', 'pspline: segments must be a positive integer')
  const basis = ps(xv, {
    k: segments + degree,
    degree,
    order: options.order ?? 2,
    ...(options.range === undefined ? {} : { range: options.range }),
  })
  return { basis, X: basis.X, yv, penalty: basis.penalties[0] as Value }
}

/**
 * The GCV score and the effective degrees of freedom of a P-spline over a grid of smoothing parameters: the curves that
 * show how the fit's flexibility falls as the penalty grows and where the score is lowest.
 *
 * @param x - The covariate `[n]`.
 * @param y - The response `[n]`.
 * @param logLambdas - Natural logarithms of the smoothing parameters `[m]`.
 * @param options - Segments, degree, penalty order and range, as {@link pspline}; `lambda` is ignored.
 * @returns The GCV score and the effective degrees of freedom at each log lambda, each `[m]`.
 * @throws OmaiError with code `shape` for x and y of different lengths or fewer than two points.
 * @concept p-splines
 * @reference Eilers and Marx (1996), Flexible smoothing with B-splines and penalties, Statistical Science 11.
 * @index function GCV score and effective degrees of freedom of a P-spline over smoothing parameters.
 * @example
 * ```ts
 * import { psplineGcvPath } from 'omai-engine/stats/smoothing'
 * import { linspace, toFlat } from 'omai-engine/tensor'
 * const x = linspace(-1, 1, 30)
 * const path = psplineGcvPath(x, x.data.map((v) => v * v), [-4, 4], { segments: 10 })
 * // The heavier the penalty, the fewer the effective degrees of freedom.
 * const [light = 0, heavy = 0] = toFlat(path.edf)
 * light > heavy // => true
 * ```
 */
export function psplineGcvPath(
  x: TensorLike,
  y: TensorLike,
  logLambdas: TensorLike,
  options: PsplineOptions = {},
): { readonly gcv: Tensor; readonly edf: Tensor } {
  const { X, yv, penalty } = designOf(x, y, options)
  const solved = toFlat(asFloat(asTensor(logLambdas))).map((l) => solveAt(X, yv, penalty, Math.exp(l)))
  return { gcv: tensor(solved.map((s) => s.gcv)) as Tensor, edf: tensor(solved.map((s) => s.edf)) as Tensor }
}

/**
 * A P-spline fit in one call (Eilers and Marx, 1996): the cubic B-spline basis on equally spaced intervals of the range
 * with a second-difference penalty, fitted by penalised least squares, at the given smoothing parameter or at the one
 * that minimises generalised cross-validation. The fit carries the leverage of each observation (the diagonal of the
 * smoother matrix, so that leave-one-out residuals are the residuals divided by one minus the leverage), the effective
 * degrees of freedom and the GCV score, and evaluates the curve and its derivatives anywhere.
 *
 * @param x - The covariate `[n]`.
 * @param y - The response `[n]`.
 * @param options - The smoothing parameter (a number or `'gcv'`, the default), segments (15), degree (3), order (2), range.
 * @returns The fit.
 * @throws OmaiError with code `shape` for x and y of different lengths or fewer than two points, and `value` for a negative
 *   smoothing parameter or a segment count that is not a positive integer.
 * @concept p-splines
 * @reference Eilers and Marx (1996), Flexible smoothing with B-splines and penalties, Statistical Science 11.
 * @index function P-spline fit in one call: GCV or fixed smoothing, with leverages and effective degrees of freedom.
 * @example
 * ```ts
 * import { pspline } from 'omai-engine/stats/smoothing'
 * import { linspace, toFlat } from 'omai-engine/tensor'
 * const x = linspace(-1, 1, 40)
 * // A straight line is in the null space of the second-difference penalty: a heavy penalty leaves it unchanged.
 * const fit = pspline(x, x.data.map((v) => 1 + 2 * v), { lambda: 1e6, segments: 10 })
 * Math.abs(fit.edf - 2) < 1e-3 // => true
 * Math.abs(toFlat(fit.evaluate([0.5]))[0] - 2) < 1e-3 // => true
 * ```
 */
export function pspline(x: TensorLike, y: TensorLike, options: PsplineOptions = {}): PsplineFit {
  const { basis, X, yv, penalty } = designOf(x, y, options)
  const choice = options.lambda ?? 'gcv'
  let lambda: number
  let search: PsplineFit['search']
  if (choice === 'gcv') {
    // A scan to find the neighbourhood of the best score, then Brent's bounded method inside it.
    const logLambdas = linspace(-12, 12, 49)
    const scores = tensor(toFlat(logLambdas).map((l) => solveAt(X, yv, penalty, Math.exp(l)).gcv)) as Tensor
    const best = item(argmin(scores)) as number
    const [lo, hi] = [Math.max(0, best - 1), Math.min(48, best + 1)]
    const grid = toFlat(logLambdas)
    const found = fminbound((l) => solveAt(X, yv, penalty, Math.exp(l)).gcv, {
      bounds: [grid[lo] as number, grid[hi] as number],
      tol: 1e-8,
    })
    lambda = Math.exp(found.x)
    search = { logLambdas: logLambdas as Tensor, gcv: scores }
  } else {
    if (!(choice >= 0) || !Number.isFinite(choice))
      throw new OmaiError('value', 'pspline: lambda must be a non-negative number or "gcv"')
    lambda = choice
  }
  const s = solveAt(X, yv, penalty, lambda)
  const at = (q: TensorLike): Value => basis.evaluate(q)
  return {
    lambda,
    coef: s.coef as Tensor,
    fitted: s.fitted as Tensor,
    leverage: s.leverage as Tensor,
    edf: s.edf,
    gcv: s.gcv,
    rss: s.rss,
    basis,
    evaluate: (q) => reshape(matmul(at(q), reshape(s.coef, [-1, 1])), [-1]) as Tensor,
    derivative: (q, order) => {
      if (basis.derivative === undefined) throw new OmaiError('value', 'pspline: the basis has no derivative')
      return reshape(matmul(basis.derivative(q, order), reshape(s.coef, [-1, 1])), [-1]) as Tensor
    },
    ...(search === undefined ? {} : { search }),
  }
}
