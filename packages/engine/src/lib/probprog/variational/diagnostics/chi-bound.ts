/**
 * The chi upper bound CUBO of a fitted guide, the upper counterpart of the importance-weighted evidence of
 * `importanceBound`: S draws of the guide give (1/n) log mean (p(x, z) / q(z))^n by log-sum-exp, an estimate of a quantity that
 * lies above the log evidence for every guide and every order n > 1 (Dieng et al. 2017). With the importance-weighted estimate
 * below and the CUBO above, the log evidence is sandwiched, and the width of the sandwich says how far the guide is from the
 * posterior in a way that grows with the tail of the weights.
 */

import type { Estimate } from '../../../base/index.ts'
import { OmaiError } from '../../../base/index.ts'
import { importanceEss, weightDiagnostics } from '../../../sampling/index.ts'
import { div, exp, logsumexp, mean, mul, std, sub } from '../../../tensor/index.ts'
import type { Model } from '../../primitives.ts'
import { type GuideDrawOptions, guideRatios, scalarOf } from './guide-ratios.ts'

/** Options of {@link chiUpperBound}. */
export interface ChiUpperBoundOptions<D = void> extends GuideDrawOptions<D> {
  /** The order n of the bound (default 2; above 1). */
  readonly order?: number
}

/** The result of {@link chiUpperBound}. */
export interface ChiUpperBound {
  readonly order: number
  /** The number of draws of the guide. */
  readonly draws: number
  /** The estimate of CUBO_n(q) with its delta-method standard error. It estimates the bound from below on average (Jensen), so a few draws can fall under the log evidence. */
  readonly cubo: Estimate
  /** The ELBO of the same draws: a lower bound on the log evidence in expectation. */
  readonly elbo: number
  /** The width of the sandwich `cubo - elbo` in nats: zero for the exact posterior. */
  readonly width: number
  /** Kish's effective sample size of the weights w^n and the Pareto k-hat of the weights w (the bound is only as reliable as the weights' tail). */
  readonly ess: number
  readonly khat: number
}

/**
 * The CUBO of a fitted guide from S draws of it: (1/n) (logsumexp(n w) - log S) with w the log importance ratios, with the
 * delta-method standard error, the ELBO of the same draws and the width between them.
 *
 * @param guide - An automatic guide or a guide written by hand.
 * @param model - The model.
 * @param options - The guide's parameters, the key, the number of draws (default 1000) and the order (default 2).
 * @returns The bound.
 * @throws OmaiError with code `value` for an order of 1 or less or fewer than 2 draws.
 * @concept variational-inference
 * @reference A. B. Dieng, D. Tran, R. Ranganath, J. Paisley and D. M. Blei, Variational inference via chi upper bound minimization (NeurIPS 2017, arXiv:1611.00328).
 * @index function The chi upper bound CUBO of a fitted guide from its draws, above the log evidence.
 * @example
 * ```ts
 * import { autoNormal, chiUpperBound, observe, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * // y = 2 under m ~ N(0, 1), y | m ~ N(m, 1): log p(y) = -2.2655, and the exact guide has no width.
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const params = { m_auto_loc: 1, m_auto_scale: Math.SQRT1_2 }
 * const b = chiUpperBound(autoNormal(model), model, { params, key: key(0), draws: 50 })
 * [Math.abs(b.cubo.value + 2.2655) < 1e-3, b.width < 1e-9] // => [true, true]
 * ```
 */
export function chiUpperBound<D = void>(
  guide: Model<D>,
  model: Model<D>,
  options: ChiUpperBoundOptions<D>,
): ChiUpperBound {
  const n = options.order ?? 2
  if (!(n > 1)) throw new OmaiError('value', 'chiUpperBound: the order must exceed 1')
  const r = guideRatios(guide, model, options)
  const nw = mul(r.logRatios, n)
  const lse = logsumexp(nw)
  const value = scalarOf(div(sub(lse, Math.log(r.draws)), n))
  // sd of exp(n w - c) over its mean: the relative error of the mean, divided by n for the log and the 1/n.
  const scaled = exp(sub(nw, lse))
  const relative = scalarOf(std(scaled)) / (scalarOf(mean(scaled)) * Math.sqrt(r.draws))
  const elbo = scalarOf(mean(r.logRatios))
  return {
    order: n,
    draws: r.draws,
    cubo: {
      value,
      standardError: relative / n,
      method: `chi upper bound CUBO_${n}: (1/n) log of the mean of (p(x, z) / q(z))^n over draws of the guide`,
    },
    elbo,
    width: value - elbo,
    ess: importanceEss(nw),
    khat: weightDiagnostics(r.logRatios).paretoK,
  }
}
