// The pieces the high-breakdown regressions (least trimmed squares, least median of squares, S and MM) share: the
// elemental subsets they start from, least squares on a chosen set of rows, the residuals of a fit, and the
// reweighting step that refits least squares on the rows that lie within a cut-off of a robust scale.
import { foldIn, type Key, subsample } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import { type Design, designPredictor } from './design.ts'
import { leastSquaresSolve } from './solvers.ts'

/** The rows of the elemental subset number `index`: `size` distinct rows drawn from `n` with a key folded with the index. */
export function elementalRows(key: Key, index: number, n: number, size: number): number[] {
  return Array.from(toFlat(subsample(foldIn(key, index), n, size)))
}

/** Least squares on the given rows alone (every row gets weight 1, the others 0). */
export function fitOnRows(
  design: Design,
  rows: readonly number[],
  fitIntercept: boolean,
  solver: 'cholesky' | 'qr' | 'svd' = 'cholesky',
): { readonly coef: number[]; readonly intercept: number } {
  const w = new Float64Array(design.x.n)
  for (const i of rows) w[i] = 1
  const fit = leastSquaresSolve({ ...design, w }, 0, fitIntercept, solver)
  return { coef: Array.from(fit.coef), intercept: fit.intercept }
}

/** The residuals y - fitted of every row. */
export function residualsOf(design: Design, coef: readonly number[], intercept: number): Float64Array {
  const fitted = designPredictor(design, coef, intercept)
  return Float64Array.from(design.y, (v, i) => v - (fitted[i] ?? 0))
}

/** What {@link reweightedFit} returns: the refit, its scale and the rows it kept. */
export interface ReweightedFit {
  readonly coef: number[]
  readonly intercept: number
  /** The root of the residual sum of squares over the kept rows, divided by their number less the coefficients. */
  readonly scale: number
  /** True for the rows within the cut-off of the first fit. */
  readonly inliers: boolean[]
}

/**
 * The reweighting step that follows a high-breakdown fit: keep the rows whose residual is within `cutoff` scales of
 * the fit and refit least squares on them, which recovers the efficiency the robust fit gave up.
 *
 * @param design - Features and targets.
 * @param fit - The robust fit.
 * @param scale - Its scale of the errors.
 * @param cutoff - The number of scales a row may lie away (2.5 is usual).
 * @param fitIntercept - Whether the fit has an intercept.
 * @returns The refit.
 */
export function reweightedFit(
  design: Design,
  fit: { readonly coef: readonly number[]; readonly intercept: number },
  scale: number,
  cutoff: number,
  fitIntercept: boolean,
): ReweightedFit {
  const r = residualsOf(design, fit.coef, fit.intercept)
  const inliers = Array.from(r, (v) => Math.abs(v) <= cutoff * Math.max(scale, 1e-300))
  const rows = inliers.flatMap((ok, i) => (ok ? [i] : []))
  const refit = fitOnRows(design, rows, fitIntercept)
  const after = residualsOf(design, refit.coef, refit.intercept)
  let sum = 0
  for (const i of rows) sum += (after[i] ?? 0) ** 2
  const p = design.x.d + (fitIntercept ? 1 : 0)
  return { ...refit, scale: Math.sqrt(sum / Math.max(1, rows.length - p)), inliers }
}
