/**
 * R squared for Bayesian regressions (Gelman, Goodrich, Gabry and Vehtari 2019): the share of the variance the model
 * explains, one value per posterior draw, so that it has a distribution. The Bayesian R squared takes the unexplained
 * variance from the model (its noise scale, or the Bernoulli variance of its probabilities); the residual R squared
 * takes it from the residuals.
 */

import { OmaiError } from '../../base/index.ts'
import { median } from '../../stats/index.ts'
import {
  add,
  asTensor,
  div,
  item,
  mean,
  mul,
  primalOf,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
} from '../../tensor/index.ts'

/** R squared as a distribution over the posterior. */
export interface RSquared {
  /** One value per draw, `[S]`. */
  readonly draws: Tensor
  /** The variance of the predicted means over the observations, per draw, `[S]`. */
  readonly explained: Tensor
  /** The unexplained variance it is set against, per draw, `[S]`. */
  readonly unexplained: Tensor
  readonly mean: number
  readonly median: number
}

function means(mu: TensorLike, who: string): Tensor {
  const t = primalOf(asTensor(mu)) as Tensor
  if (t.shape.length !== 2 || (t.shape[1] ?? 0) < 2)
    throw new OmaiError(
      'shape',
      `${who}: the predicted means must be [draws, observations] with two observations or more`,
    )
  return t
}

/** The variance of each row with the n - 1 denominator. */
function rowVariance(m: Value): Tensor {
  const n = m.shape[1] ?? 0
  return primalOf(div(sum(square(sub(m, mean(m, 1, true))), 1), n - 1)) as Tensor
}

function summarise(explained: Tensor, unexplained: Tensor): RSquared {
  const draws = primalOf(div(explained, add(explained, unexplained))) as Tensor
  return { draws, explained, unexplained, mean: item(mean(draws)), median: median(draws) }
}

/** The options of {@link bayesianR2}. */
export interface BayesianR2Options {
  /** The noise standard deviation of each posterior draw `[S]`. */
  readonly sigma?: TensorLike
  /** The unexplained variance of each draw `[S]`, for models that give a variance instead. */
  readonly variance?: TensorLike
}

/**
 * The Bayesian R squared of a regression (ArviZ's `bayesian_r2`): per posterior draw, the variance of the predicted
 * means over the data divided by itself plus the model's unexplained variance. Without `sigma` or `variance` the means
 * are Bernoulli probabilities, whose unexplained variance is the mean of `p (1 - p)`.
 *
 * @param mu - The predicted means per draw and observation, `[S, n]`.
 * @param options - The noise scale or variance of each draw; neither for a binary regression.
 * @returns R squared per draw, its parts, mean and median.
 * @throws OmaiError with code `shape` for a bad shape, or `value` for means outside [0, 1] without a scale, a negative
 *   variance or both `sigma` and `variance`.
 * @concept model-comparison
 * @index function Bayesian R squared of a regression, per posterior draw.
 * @example
 * ```ts
 * import { bayesianR2 } from 'omai-engine/probprog/validation'
 * // Means with variance 1 across the data and a noise sd of 1: half of the variance is explained.
 * bayesianR2([[-1, 0, 1], [-1, 0, 1]], { sigma: [1, 1] }).mean // => 0.5
 * ```
 */
export function bayesianR2(mu: TensorLike, options: BayesianR2Options = {}): RSquared {
  const m = means(mu, 'bayesianR2')
  const S = m.shape[0] ?? 0
  if (options.sigma !== undefined && options.variance !== undefined)
    throw new OmaiError('value', 'bayesianR2: give sigma or variance, not both')
  const given = options.sigma ?? options.variance
  let unexplained: Tensor
  if (given === undefined) {
    if (toFlat(m).some((p) => p < 0 || p > 1))
      throw new OmaiError('value', 'bayesianR2: without a scale the means must be probabilities; give sigma')
    unexplained = primalOf(mean(mul(m, sub(1, m)), 1)) as Tensor
  } else {
    const v = primalOf(asTensor(given)) as Tensor
    if (v.shape.length !== 1 || v.shape[0] !== S) throw new OmaiError('shape', `bayesianR2: one scale per draw, [${S}]`)
    if (toFlat(v).some((x) => !(x >= 0))) throw new OmaiError('value', 'bayesianR2: the scale must not be negative')
    unexplained = options.sigma === undefined ? v : (primalOf(square(v)) as Tensor)
  }
  return summarise(rowVariance(m), unexplained)
}

/**
 * The residual R squared (ArviZ's `residual_r2`): per posterior draw, the variance of the predicted means divided by
 * itself plus the variance of the residuals.
 *
 * @param observed - The observations `[n]`.
 * @param mu - The predicted means per draw and observation, `[S, n]`.
 * @returns R squared per draw, its parts, mean and median.
 * @throws OmaiError with code `shape` when the observations and means do not agree.
 * @concept model-comparison
 * @index function Residual R squared of a regression, per posterior draw.
 * @example
 * ```ts
 * import { residualR2 } from 'omai-engine/probprog/validation'
 * // Predictions that are the observations: no residual, so everything is explained.
 * residualR2([1, 2, 4], [[1, 2, 4], [1, 2, 4]]).mean // => 1
 * ```
 */
export function residualR2(observed: TensorLike, mu: TensorLike): RSquared {
  const m = means(mu, 'residualR2')
  const y = primalOf(asTensor(observed)) as Tensor
  if (y.shape.length !== 1 || y.shape[0] !== m.shape[1])
    throw new OmaiError('shape', 'residualR2: need observed [n] and means [draws, n]')
  return summarise(rowVariance(m), rowVariance(sub(y, m)))
}
