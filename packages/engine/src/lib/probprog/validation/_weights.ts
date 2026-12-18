/**
 * Importance weights for the checks of a fitted model: Pareto-smoothed (`sampling`), with the one case smoothing has no
 * tail to fit for, ratios that are the same for every draw, answered by equal weights.
 */

import { paretoSmoothedWeights } from '../../sampling/index.ts'
import { full, type Tensor, toFlat } from '../../tensor/index.ts'

/** Whether every draw has the same finite value. */
export function isConstant(x: Tensor): boolean {
  const values = toFlat(x)
  return Number.isFinite(values[0]) && values.every((v) => v === values[0])
}

/** The normalised log weights `[S]` of log ratios `[S]` and their Pareto k (0 for equal ratios). */
export function importanceWeights(
  logRatios: Tensor,
  rEff: number | undefined,
): { readonly logWeights: Tensor; readonly paretoK: number } {
  const S = logRatios.shape[0] ?? 0
  if (isConstant(logRatios)) return { logWeights: full([S], -Math.log(S)), paretoK: 0 }
  const r = paretoSmoothedWeights(logRatios, rEff === undefined ? {} : { rEff })
  return { logWeights: r.logWeights, paretoK: r.paretoK }
}
