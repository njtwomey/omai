/**
 * The named tolerance rungs of the variational suite. How close a fitted guide must be to the reference of a target is a short
 * ladder, from `family` (the guide's family contains the posterior, so the fit is the posterior up to the noise of a short
 * stochastic optimisation) down to `coarse` (a summary of a posterior that no one Gaussian describes), and a target says its
 * rung and, in a sentence, why. A rung is two numbers on the quantities of the target: the largest error of a posterior mean
 * in reference standard deviations, and the band the ratio of the fitted standard deviation to the reference one must lie in.
 * They are what a correct implementation can meet at the suite's budgets, calibrated on the measured grid of the audit
 * (`docs/probprog/svi-audit.md` section 5): a setting that is outside them on a target it is not declared to differ on is a
 * failure that a gap explains, not a tolerance to widen. The ladder is parallel to the one of the EP atoms
 * (`probprog/ep/_tolerance.ts`, whose statistic is a Kolmogorov distance as well); it has its own rungs because a guide is
 * judged by its first two moments and by the noise of a stochastic fit, not by a projection of a tilted distribution.
 */

import { OmaiError } from '../../../base/index.ts'

/** The name of a rung, or `measured` (the target gives its own numbers). */
export type ViToleranceTier = 'family' | 'gaussian-like' | 'skewed' | 'loose' | 'coarse' | 'measured'

/** What a rung says: the largest mean error in reference sds and the band of the sd ratio, with the target's reason. */
export interface ViTolerance {
  /** The rung it was made from. */
  readonly tier: ViToleranceTier
  /** The most `|mean - reference mean| / reference sd` any quantity may have. */
  readonly meanError: number
  /** The band `[low, high]` the ratio of the fitted sd to the reference sd of every quantity must be in. */
  readonly sdRatio: readonly [number, number]
  /** Why a correct fit is that far from the reference on this target. */
  readonly reason: string
}

type MeasuredFree = Exclude<ViToleranceTier, 'measured'>

const RUNGS: Readonly<Record<MeasuredFree, Pick<ViTolerance, 'meanError' | 'sdRatio'>>> = {
  /** The guide family contains the posterior: the fit is the posterior up to the noise of the optimiser (an sd ratio of 0.94 is what Adam at a fixed step gives on a normal posterior). */
  family: { meanError: 0.3, sdRatio: [0.7, 1.3] },
  /** A unimodal posterior close to a Gaussian on the unconstrained scale: the projection loses a little skew. */
  'gaussian-like': { meanError: 0.35, sdRatio: [0.65, 1.35] },
  /** A skewed or curved unimodal posterior of which a Gaussian keeps the location and loses part of the spread. */
  skewed: { meanError: 0.5, sdRatio: [0.55, 1.45] },
  /** A hierarchical or high-dimensional posterior with a scale parameter: the audit's pass criterion (a mean error of 0.5, an sd ratio in 0.5 to 1.5). */
  loose: { meanError: 0.6, sdRatio: [0.5, 1.5] },
  /** A summary of a posterior with no single mode or no identified coordinates (the function values of a network). */
  coarse: { meanError: 1, sdRatio: [0.3, 2] },
}

/**
 * The tolerance of a target: a named rung of the ladder with the target's own reason, or `measured` with its own numbers
 * where no rung fits.
 *
 * @param tier - The rung, or `measured`.
 * @param reason - Why a correct fit is that far from the reference on this target.
 * @param own - The numbers, for `measured` (required) and as an override of the rung's (optional).
 * @returns The tolerance.
 * @throws OmaiError with code `value` when `measured` gives no numbers.
 * @example
 * ```ts
 * import { viTolerance } from 'omai-engine/probprog/variational'
 * viTolerance('family', 'a Gaussian target and a Gaussian guide').meanError // => 0.3
 * ```
 */
export function viTolerance(
  tier: ViToleranceTier,
  reason: string,
  own?: Partial<Pick<ViTolerance, 'meanError' | 'sdRatio'>>,
): ViTolerance {
  if (reason.trim() === '') throw new OmaiError('value', 'viTolerance: a tolerance says why in a sentence')
  if (tier === 'measured') {
    if (own?.meanError === undefined || own.sdRatio === undefined)
      throw new OmaiError('value', 'viTolerance: a measured tolerance gives meanError and sdRatio')
    return { tier, meanError: own.meanError, sdRatio: own.sdRatio, reason }
  }
  return { tier, ...RUNGS[tier], ...own, reason }
}

/**
 * Whether the numbers a fit measured are within a tolerance.
 *
 * @param tolerance - The tolerance.
 * @param measured - The largest mean error and the smallest and largest sd ratio over the quantities.
 * @returns `true` when the mean error is at most the tolerance's and every sd ratio is in its band.
 * @example
 * ```ts
 * import { viTolerance, withinTolerance } from 'omai-engine/probprog/variational'
 * withinTolerance(viTolerance('family', 'x'), { meanError: 0.1, sdRatioMin: 0.94, sdRatioMax: 0.97 }) // => true
 * ```
 */
export function withinTolerance(
  tolerance: Pick<ViTolerance, 'meanError' | 'sdRatio'>,
  measured: { readonly meanError: number; readonly sdRatioMin: number; readonly sdRatioMax: number },
): boolean {
  return (
    measured.meanError <= tolerance.meanError &&
    measured.sdRatioMin >= tolerance.sdRatio[0] &&
    measured.sdRatioMax <= tolerance.sdRatio[1]
  )
}
