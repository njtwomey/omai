/**
 * The design shared by the linear models: features, targets and weights read once, weighted centring, the intercept
 * that goes with centred coefficients, linear prediction, and the log grid of penalties.
 */

import { OmaiError } from '../base/index.ts'
import { type LearnData, type MatrixView, matrixView, sampleWeightsOf, targetVector } from '../estimator/index.ts'
import { ddot } from '../numerics/linalg/index.ts'
import { fromStorage, type Tensor, type TensorLike, toVector } from '../tensor/index.ts'

/** Features, targets, sample weights and, for a generalised linear model, the offset of a fit. */
export interface Design {
  readonly x: MatrixView
  readonly y: Float64Array
  readonly w: Float64Array
  /** A known offset added to the linear predictor (absent: none). */
  readonly offset?: Float64Array
}

/** Options of {@link designOf}. */
export interface DesignOptions {
  /** Read `data.offset` (default false: an estimator that has no linear predictor to add it to refuses one). */
  readonly offset?: boolean
}

/**
 * Read the design of a supervised linear fit.
 *
 * @param data - Features, targets, weights and an optional offset.
 * @param who - The caller, for errors.
 * @param options - `offset: true` for an estimator that adds an offset to its linear predictor.
 * @returns The design.
 * @throws OmaiError `value` when the data has an offset the caller does not take, `shape` when its length is not the
 * number of rows, `value` when an entry is not finite.
 */
export function designOf(data: LearnData, who: string, options: DesignOptions = {}): Design {
  const x = matrixView(data.x, who)
  const y = targetVector(data.y ?? [], who, x.n)
  const w = sampleWeightsOf(data.weights, x.n, who)
  if (data.offset === undefined) return { x, y, w }
  if (options.offset !== true) throw new OmaiError('value', `${who}: takes no offset (only the GLM estimators do)`)
  const offset = Float64Array.from(toVector(data.offset, `${who}: offset`))
  if (offset.length !== x.n) throw new OmaiError('shape', `${who}: ${offset.length} offsets for ${x.n} rows`)
  if (offset.some((v) => !Number.isFinite(v))) throw new OmaiError('value', `${who}: the offset must be finite`)
  return { x, y, w, offset }
}

/** Weighted means of the columns and of the targets (zeros when there is no intercept). */
export interface Centred {
  /** sqrt(w) (x - xMean), row-major. */
  readonly x: Float64Array
  /** sqrt(w) (y - yMean). */
  readonly y: Float64Array
  readonly xMean: Float64Array
  readonly yMean: number
}

/**
 * Centre (when fitting an intercept) and scale rows by sqrt(w), so weighted least squares becomes ordinary. The target
 * is the design's own less its offset (an offset on an identity link just moves the target), or the given one.
 */
export function centre(design: Design, fitIntercept: boolean, target?: ArrayLike<number>): Centred {
  const { x, w } = design
  const y: ArrayLike<number> =
    target ??
    (design.offset === undefined ? design.y : Float64Array.from(design.y, (v, i) => v - (design.offset?.[i] ?? 0)))
  const sw = w.reduce((a, b) => a + b, 0)
  const xMean = new Float64Array(x.d)
  let yMean = 0
  if (fitIntercept && sw > 0) {
    for (let i = 0; i < x.n; i++) {
      const wi = w[i] ?? 0
      for (let j = 0; j < x.d; j++) xMean[j] = (xMean[j] ?? 0) + (wi * (x.data[i * x.d + j] ?? 0)) / sw
      yMean += (wi * (y[i] ?? 0)) / sw
    }
  }
  const xc = new Float64Array(x.n * x.d)
  const yc = new Float64Array(x.n)
  for (let i = 0; i < x.n; i++) {
    const r = Math.sqrt(w[i] ?? 0)
    for (let j = 0; j < x.d; j++) xc[i * x.d + j] = r * ((x.data[i * x.d + j] ?? 0) - (xMean[j] ?? 0))
    yc[i] = r * ((y[i] ?? 0) - yMean)
  }
  return { x: xc, y: yc, xMean, yMean }
}

/** The intercept that goes with coefficients fitted on centred data. */
export function interceptFor(c: Centred, coef: ArrayLike<number>): number {
  return c.yMean - ddot(c.xMean, coef)
}

/** Linear predictor x . coef + intercept for each row of new data. */
export function linearPredictor(x: TensorLike, coef: TensorLike, intercept: number, who: string): Float64Array {
  const coefFlat = toVector(coef, 'linearPredictor')
  return rowScores(matrixView(x, who, { nFeatures: coefFlat.length }), coefFlat, intercept)
}

/**
 * The linear predictor of the rows of a matrix already read.
 *
 * @param m - The rows.
 * @param coef - Coefficients.
 * @param intercept - Intercept.
 * @returns `X coef + intercept`.
 * @example
 * ```ts
 * import { rowScores } from 'omai-engine/linear'
 * import { matrixView } from 'omai-engine/estimator'
 * Array.from(rowScores(matrixView([[1, 2]], 'demo'), [2, 1], 1)) // => [5]
 * ```
 */
export function rowScores(m: MatrixView, coef: readonly number[], intercept: number): Float64Array {
  const out = new Float64Array(m.n)
  for (let i = 0; i < m.n; i++) out[i] = intercept + ddot(m.data.subarray(i * m.d, (i + 1) * m.d), coef)
  return out
}

/** Linear predictor of the design's own rows, with the offset when it has one. */
export function designPredictor(design: Design, coef: ArrayLike<number>, intercept: number): Float64Array {
  const { n, d, data } = design.x
  const out = new Float64Array(n)
  for (let i = 0; i < n; i++)
    out[i] = intercept + (design.offset?.[i] ?? 0) + ddot(data.subarray(i * d, (i + 1) * d), coef)
  return out
}

/** A float64 vector tensor. */
export function vectorTensor(v: ArrayLike<number>): Tensor {
  return fromStorage(Float64Array.from(v), [v.length], 'float64')
}

/** A float64 matrix tensor from row-major data. */
export function matrixTensor(data: ArrayLike<number>, rows: number, cols: number): Tensor {
  return fromStorage(Float64Array.from(data), [rows, cols], 'float64')
}

/** Log-spaced penalties from `max` down to `max * ratio` (sklearn's alpha grid). */
export function logGrid(max: number, ratio: number, n: number): number[] {
  if (n === 1) return [max]
  return Array.from({ length: n }, (_, i) => max * ratio ** (i / (n - 1)))
}

/** The design with an intercept column appended (last), row-major. */
export function withIntercept(design: Design, fitIntercept: boolean): { readonly a: Float64Array; readonly p: number } {
  const { n, d } = design.x
  const p = d + (fitIntercept ? 1 : 0)
  const a = new Float64Array(n * p)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) a[i * p + j] = design.x.data[i * d + j] ?? 0
    if (fitIntercept) a[i * p + d] = 1
  }
  return { a, p }
}
