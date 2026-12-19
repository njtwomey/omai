/**
 * Per-feature penalty factors for the penalised linear models (glmnet's `penalty.factor`): a weight on each coefficient's
 * share of the penalty, so that a coefficient with factor 0 is not penalised and one with a large factor is shrunk
 * hard. The coordinate descents take positive factors directly; a coefficient that is not penalised is projected out
 * here (Frisch and Waugh: regress the rest on it, fit the penalised problem on what is left, then recover it by least
 * squares), which keeps the solvers' duality-gap tests valid.
 */

import { OmaiError } from '../base/index.ts'
import { takeColumns } from '../estimator/index.ts'
import { pinv } from '../numerics/linalg/index.ts'
import { matmul, primalOf, sub, toFlat } from '../tensor/index.ts'
import { centre, type Design, interceptFor, matrixTensor } from './design.ts'

/**
 * Check a vector of penalty factors: one per feature, non-negative numbers (`Infinity` is allowed where the caller
 * says so, to drop a feature).
 *
 * @param given - The factors, or undefined.
 * @param d - The number of features.
 * @param who - The caller, for errors.
 * @param allowInfinite - Whether `Infinity` (the feature is left out of the model) is accepted.
 * @returns The factors, or undefined when none were given or all are 1.
 * @throws OmaiError `shape` for the wrong number of factors, `value` for a negative or NaN factor.
 * @example
 * ```ts
 * import { penaltyFactorsOf } from 'omai-engine/linear'
 * Array.from(penaltyFactorsOf([1, 2, 0], 3, 'demo') ?? []) // => [1, 2, 0]
 * penaltyFactorsOf([1, 1], 2, 'demo') // => undefined
 * ```
 */
export function penaltyFactorsOf(
  given: ArrayLike<number> | undefined,
  d: number,
  who: string,
  allowInfinite = false,
): Float64Array | undefined {
  if (given === undefined) return undefined
  if (given.length !== d) throw new OmaiError('shape', `${who}: ${given.length} penalty factors for ${d} features`)
  const f = Float64Array.from(given)
  for (const v of f) {
    if (Number.isNaN(v) || v < 0 || (!allowInfinite && !Number.isFinite(v)))
      throw new OmaiError(
        'value',
        `${who}: penalty factors must be non-negative${allowInfinite ? '' : ' and finite'}, got ${v}`,
      )
  }
  return f.every((v) => v === 1) ? undefined : f
}

/** A design with its unpenalised coefficients projected out, and the way back. */
export interface UnpenalisedReduction {
  /**
   * The penalised features only, with the unpenalised ones (and the intercept) projected out of them and of the targets,
   * in the unscaled form `sqrt(w) x` of a centred design (so it is fitted without an intercept).
   */
  readonly design: Design
  /** The indices of the penalised features in the original design. */
  readonly penalised: readonly number[]
  /** The factors of the penalised features. */
  readonly factor: Float64Array
  /** From the coefficients of the penalised features to all of them and the intercept. */
  readonly recover: (coefPenalised: ArrayLike<number>) => { readonly coef: Float64Array; readonly intercept: number }
}

/**
 * Project the unpenalised features (factor 0) and the intercept out of a design, so that the problem left is a
 * penalised one with positive factors only. The penalised solution on the reduced design, recovered by
 * {@link UnpenalisedReduction.recover}, is the solution of the original problem.
 *
 * @param design - Features, targets and weights.
 * @param factor - The factors (some may be 0).
 * @param fitIntercept - Whether an intercept is fitted.
 * @returns The reduction.
 * @example
 * ```ts
 * import { designOf, projectOutUnpenalised } from 'omai-engine/linear'
 * const design = designOf({ x: [[1, 0], [2, 1], [3, 0], [4, 1]], y: [1, 2, 3, 4] }, 'demo')
 * projectOutUnpenalised(design, Float64Array.of(0, 1), true).penalised // => [1]
 * ```
 */
export function projectOutUnpenalised(
  design: Design,
  factor: Float64Array,
  fitIntercept: boolean,
): UnpenalisedReduction {
  const { n, d } = design.x
  const c = centre(design, fitIntercept)
  const all = { n, d, data: c.x }
  const free = Array.from(factor.keys()).filter((j) => factor[j] === 0)
  const penalised = Array.from(factor.keys()).filter((j) => (factor[j] ?? 0) > 0)
  const xp = takeColumns(all, penalised)
  const xpT = matrixTensor(xp.data, n, penalised.length)
  const yT = matrixTensor(c.y, n, 1)
  const xu = free.length > 0 ? matrixTensor(takeColumns(all, free).data, n, free.length) : undefined
  const pinvU = xu === undefined ? undefined : pinv(xu)
  // What is left of a block of columns after regressing on the unpenalised columns.
  const residual = (block: ReturnType<typeof matrixTensor>): Float64Array =>
    Float64Array.from(
      toFlat(primalOf(xu === undefined || pinvU === undefined ? block : sub(block, matmul(xu, matmul(pinvU, block))))),
    )
  const xr = residual(xpT)
  const yr = residual(yT)
  // Back to unscaled rows (divide by sqrt(w)), leaving the rows of zero weight at zero.
  const root = Float64Array.from(design.w, (w) => Math.sqrt(w))
  const kp = penalised.length
  const unscale = (v: number, i: number): number => ((root[i] ?? 0) > 0 ? v / (root[i] ?? 1) : 0)
  const reduced: Design = {
    x: { n, d: kp, data: Float64Array.from(xr, (v, k) => unscale(v, Math.floor(k / Math.max(kp, 1)))) },
    y: Float64Array.from(yr, unscale),
    w: design.w,
  }
  return {
    design: reduced,
    penalised,
    factor: Float64Array.from(penalised, (j) => factor[j] ?? 1),
    recover: (coefPenalised) => {
      const coef = new Float64Array(d)
      penalised.forEach((j, k) => {
        coef[j] = coefPenalised[k] ?? 0
      })
      if (pinvU !== undefined) {
        // The unpenalised coefficients fit what the penalised ones leave of the centred targets.
        const left = Float64Array.from(c.y, (v, i) => {
          let s = v
          for (const [k, j] of penalised.entries()) s -= (c.x[i * d + j] ?? 0) * (coefPenalised[k] ?? 0)
          return s
        })
        const bu = toFlat(primalOf(matmul(pinvU, matrixTensor(left, n, 1))))
        free.forEach((j, k) => {
          coef[j] = bu[k] ?? 0
        })
      }
      return { coef, intercept: fitIntercept ? interceptFor(c, coef) : 0 }
    },
  }
}
