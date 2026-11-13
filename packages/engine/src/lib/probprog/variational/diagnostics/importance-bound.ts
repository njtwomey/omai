/**
 * Importance-weighted evaluation of a fitted guide: the log evidence estimated as the log of the mean importance ratio
 * (the guide is the proposal), next to the ELBO estimated from the same draws as the mean log ratio. The gap between the two
 * is how far the fit is from the evidence in nats: it is zero for a guide that equals the posterior and grows with the
 * variance of the log ratios. The estimate carries a standard error and the k-hat of the ratios, which says whether to trust it.
 */

import type { Estimate } from '../../../base/index.ts'
import { logEvidence, weightDiagnostics } from '../../../sampling/index.ts'
import {
  abs,
  asTensor,
  isfinite,
  max,
  mean,
  min,
  primalOf,
  std,
  type Tensor,
  type TensorLike,
  toFlat,
  where,
} from '../../../tensor/index.ts'
import type { Model } from '../../primitives.ts'
import { type GuideDrawOptions, guideRatios, scalarOf } from './guide-ratios.ts'

/** The result of {@link importanceBound}. */
export interface ImportanceBound {
  /** The number of draws of the guide. */
  readonly draws: number
  /** The importance-weighted estimate of log p(x): log of the mean of p(x, z) / q(z), with its delta-method standard error. */
  readonly logEvidence: Estimate
  /** The ELBO estimated from the same draws: the mean of log p(x, z) - log q(z), with its standard error. */
  readonly elbo: Estimate
  /** `logEvidence - elbo`: the nats by which the ELBO falls short of the evidence (about zero for an exact guide). */
  readonly gap: number
  /** Kish's effective sample size of the importance weights and its fraction of the draws. */
  readonly ess: number
  readonly essFraction: number
  /** The Pareto k-hat of the weights: above 0.7 the importance-weighted estimate is itself not reliable. */
  readonly khat: number
  /** Whether k-hat is below min(1 - 1 / log10 draws, 0.7). */
  readonly reliable: boolean
  /** One sentence: how far the fit is from the evidence, and whether to trust the estimate. */
  readonly interpretation: string
}

/**
 * The importance-weighted evidence and the ELBO from log importance ratios already drawn.
 *
 * @param logRatios - log p(x, z_s) - log q(z_s) at S draws of the guide, `[S]`.
 * @param degenerate - Whether the guide is a point mass (see `GuideRatios`): the ratios are then not a bound on anything.
 * @returns The evidence estimate, the ELBO estimate, the gap, the ESS and k-hat.
 * @throws OmaiError with code `value` for no ratios.
 * @concept variational-inference
 * @example
 * ```ts
 * import { boundOfRatios } from 'omai-engine/probprog/variational'
 * // Ratios that do not vary: the ELBO equals the evidence.
 * const b = boundOfRatios([-3, -3, -3, -3])
 * [b.logEvidence.value, b.elbo.value, b.gap] // => [-3, -3, 0]
 * ```
 */
export function boundOfRatios(logRatios: TensorLike, degenerate = false): ImportanceBound {
  const lr = primalOf(asTensor(logRatios)) as Tensor
  const n = toFlat(lr).length
  if (degenerate)
    return {
      draws: n,
      logEvidence: { value: Number.NaN, method: 'none: the guide is a point mass' },
      elbo: { value: Number.NaN, method: 'none: the guide is a point mass' },
      gap: Number.NaN,
      ess: 0,
      essFraction: 0,
      khat: Number.POSITIVE_INFINITY,
      reliable: false,
      interpretation: 'the guide is a point mass: it has no density, so its log ratios are not a bound on the evidence',
    }
  const evidence = logEvidence(lr)
  const elboValue = scalarOf(mean(lr))
  const elboSe = n > 1 ? scalarOf(std(lr)) / Math.sqrt(n) : Number.NaN
  // Equal ratios (up to rounding): the weights are equal, the Pareto fit has no tail to read, and the guide is exact.
  const equal = scalarOf(max(lr)) - scalarOf(min(lr)) < 1e-9
  // Ratios of astronomical size mean a fit that blew up: no estimate made from them is to be trusted.
  const absurd = scalarOf(max(where(isfinite(lr), abs(lr), 0))) > 1e8
  const w = equal ? { ess: n, essFraction: 1, paretoK: 0, reliable: true } : weightDiagnostics(lr)
  const gap = evidence.value - elboValue
  const trusted = (w.reliable || Number.isNaN(w.paretoK)) && !absurd
  const reading = `the ELBO is ${gap.toFixed(2)} nats below the importance-weighted log evidence`
  return {
    draws: n,
    logEvidence: {
      ...evidence,
      method: 'importance-weighted estimate from the guide: log of the mean of p(x, z) / q(z)',
    },
    elbo: {
      value: elboValue,
      standardError: elboSe,
      method: 'Monte Carlo estimate of the ELBO at the fitted guide: mean of log p(x, z) - log q(z)',
    },
    gap,
    ess: w.ess,
    essFraction: w.essFraction,
    khat: absurd ? Number.POSITIVE_INFINITY : w.paretoK,
    reliable: w.reliable && !absurd,
    interpretation: trusted
      ? `${reading}`
      : `${reading}, but k-hat is above its threshold, so the evidence estimate is itself unreliable and the true gap is probably larger`,
  }
}

/**
 * The importance-weighted evaluation of a fitted guide: S draws of the guide give the evidence as the log of the mean of
 * p(x, z) / q(z), the ELBO as the mean of log p(x, z) - log q(z), the gap between them, the importance ESS and the k-hat that
 * says whether the estimate can be trusted. The importance-weighted estimate is the better one when the weights are tame, so
 * it is what a posterior's `logEvidence` is set to when it is diagnosed; it is biased low by the variance of the weights.
 *
 * @param guide - An automatic guide or a guide written by hand, with parameters in `options.params`.
 * @param model - The model.
 * @param options - The guide's parameters, the key and the number of draws (default 1000).
 * @returns The evidence estimate, the ELBO, the gap, the ESS and the k-hat.
 * @throws OmaiError with code `value` for fewer than 2 draws.
 * @concept variational-inference
 * @index function Importance-weighted evidence of a fitted guide, its ELBO, the gap between them and the ESS.
 * @example
 * ```ts
 * import { autoNormal, importanceBound, observe, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * // y = 2 under m ~ N(0, 1), y | m ~ N(m, 1): log p(y) = log N(2; 0, 2) = -2.2655. The exact guide has no gap.
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const params = { m_auto_loc: 1, m_auto_scale: Math.SQRT1_2 }
 * const b = importanceBound(autoNormal(model), model, { params, key: key(0), draws: 100 })
 * [Math.abs(b.logEvidence.value + 2.2655) < 1e-3, b.gap < 1e-9] // => [true, true]
 * ```
 */
export function importanceBound<D = void>(
  guide: Model<D>,
  model: Model<D>,
  options: GuideDrawOptions<D>,
): ImportanceBound {
  const r = guideRatios(guide, model, options)
  return boundOfRatios(r.logRatios, r.degenerate)
}
