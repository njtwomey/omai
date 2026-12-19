/**
 * Residuals and influence of a fitted generalised linear model: the response, Pearson, deviance and randomised
 * quantile (Dunn-Smyth) residuals, and the leverage, standardised residual and Cook's distance of each row (the
 * one-step approximation of Pregibon, as statsmodels' `GLMInfluence`). They read the family, the link and the
 * coefficients of any GLM fit of this folder (`linearModel`, `negativeBinomialRegression`).
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import type { DispersionFamily, Link } from '../dists/families/index.ts'
import type { Distribution } from '../dists/index.ts'
import type { LearnData } from '../estimator/index.ts'
import { matrixView, sampleWeightsOf, targetVector } from '../estimator/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { type Key, uniform } from '../random/index.ts'
import { add, clip, div, mul, primalOf, sqrt, square, sub, sum, type Tensor, type TensorLike } from '../tensor/index.ts'
import { vectorTensor } from './design.ts'
import { leverage } from './diagnostics.ts'
import type { PredictOptions } from './model.ts'

/** What the residuals of a GLM read of a fit: its coefficients, dispersion, family, link and predictions. */
export interface GlmFitLike {
  readonly params: { readonly scale: number }
  readonly family: DispersionFamily
  readonly link: Link
  readonly predict: (x: TensorLike, options?: PredictOptions) => Tensor
  readonly predictDistribution: (x: TensorLike, options?: PredictOptions) => Distribution
}

/** The kinds of residual of {@link glmResiduals}. */
export type GlmResidualKind = 'response' | 'pearson' | 'deviance' | 'quantile'

/** Options of {@link glmResiduals}. */
export interface GlmResidualOptions {
  /** The residual (default `'deviance'`). */
  readonly kind?: GlmResidualKind
  /** The key for the uniform draws of the quantile residual of a discrete response (default `key(0)`). */
  readonly key?: Key
  /** Divide Pearson and deviance residuals by the square root of the dispersion (default true; 1 for Poisson). */
  readonly scaled?: boolean
}

const isDiscrete = (law: Distribution): boolean =>
  law.support.kind === 'integerInterval' || law.support.kind === 'boolean'

/**
 * The means of the fit at the rows of the data, with its offset.
 */
function fittedMeans(fit: GlmFitLike, data: LearnData): Tensor {
  return fit.predict(data.x, data.offset === undefined ? {} : { offset: data.offset })
}

/**
 * The residuals of a fitted GLM: `response` y - mu; `pearson` sqrt(w) (y - mu) / sqrt(V(mu)); `deviance` the signed
 * square root of the weighted unit deviance; `quantile` the normal score of the response's place in its fitted law
 * (the Dunn-Smyth residual: for a count or a binary response a uniform draw between the cdf at y - 1 and at y, so
 * it is exactly standard normal when the model is right). Pearson and deviance residuals are divided by the square
 * root of the fitted dispersion unless `scaled: false`.
 *
 * @param fit - A fitted GLM (`linearModel` or `negativeBinomialRegression`).
 * @param data - The data to take residuals on (features, targets, weights, offset).
 * @param options - `kind`, `key` for the quantile draws, `scaled`.
 * @returns The residuals, a vector with one entry per row.
 * @throws OmaiError `value` for an unknown kind.
 * @index function Residuals of a fitted generalised linear model.
 * @example
 * ```ts
 * import { glmResiduals, linearModel } from 'omai-engine/linear'
 * import { toFlat } from 'omai-engine/tensor'
 * const data = { x: [[0], [1], [2], [3], [4], [5]], y: [1, 0, 3, 2, 6, 9] }
 * const fit = linearModel({ family: 'poisson' }).fit(data)
 * toFlat(glmResiduals(fit, data, { kind: 'pearson' })).length // => 6
 * // With an intercept, a canonical-link fit has response residuals that sum to zero.
 * const r = toFlat(glmResiduals(fit, data, { kind: 'response' }))
 * Math.abs(r.reduce((a, b) => a + b, 0)) < 1e-6 // => true
 * ```
 */
export function glmResiduals(fit: GlmFitLike, data: LearnData, options: GlmResidualOptions = {}): Tensor {
  const kind = options.kind ?? 'deviance'
  const scaled = options.scaled ?? true
  const mu = fittedMeans(fit, data)
  const n = mu.shape[0] ?? 0
  const y = vectorTensor(targetVector(data.y ?? [], 'glmResiduals', n))
  const w = vectorTensor(sampleWeightsOf(data.weights, n, 'glmResiduals'))
  const root = scaled ? Math.sqrt(fit.params.scale) : 1
  switch (kind) {
    case 'response':
      return primalOf(sub(y, mu)) as Tensor
    case 'pearson':
      return primalOf(div(mul(sqrt(w), sub(y, mu)), mul(sqrt(fit.family.variance(mu)), root))) as Tensor
    case 'deviance':
      return primalOf(div(fit.family.devianceResiduals(y, mu, w), root)) as Tensor
    case 'quantile': {
      const law = fit.predictDistribution(data.x, data.offset === undefined ? {} : { offset: data.offset })
      const upper = law.cdf(y)
      let u: TensorLike = upper
      if (isDiscrete(law)) {
        const lower = law.cdf(sub(y, 1))
        const draws = uniform(resolveKey(options, 'glmResiduals'), [n])
        u = add(lower, mul(draws, sub(upper, lower)))
      }
      // Keep the normal score finite when a probability rounds to 0 or 1.
      return primalOf(ndtri(clip(u, 1e-12, 1 - 1e-12))) as Tensor
    }
    default:
      throw new OmaiError('value', `glmResiduals: unknown kind ${String(kind)}`)
  }
}

/** The influence of each row on a GLM fit. */
export interface GlmInfluence {
  /** The diagonal of the hat matrix of the weighted design W^(1/2) X, W the IRLS weights at the fit. */
  readonly leverage: Tensor
  /** Pearson residual / sqrt(1 - h), scaled by the dispersion. */
  readonly standardised: Tensor
  /** Cook's distance, r^2 h / (p (1 - h)^2) with r the scaled Pearson residual and p the rank of the design. */
  readonly cooks: Tensor
}

/**
 * The leverage, standardised Pearson residual and Cook's distance of each row of a GLM fit (the one-step
 * approximation of Pregibon 1981, which refits nothing): the leverage is the diagonal of the hat matrix of the
 * design weighted by the IRLS (expected-information) weights at the fit, as R's §hatvalues§ and statsmodels'
 * §get_hat_matrix_diag(observed=False)§; the two agree for a canonical link (Poisson with log, binomial with logit).
 *
 * @param fit - A fitted GLM.
 * @param data - The data the model was fitted on (features, targets, weights, offset).
 * @param options - `fitIntercept`: whether the model has an intercept (default true).
 * @returns The leverages, standardised residuals and Cook's distances.
 * @index function Leverage, standardised residuals and Cook's distance of a GLM.
 * @example
 * ```ts
 * import { glmInfluence, linearModel } from 'omai-engine/linear'
 * import { toFlat } from 'omai-engine/tensor'
 * const data = { x: [[0], [1], [2], [3], [4], [5]], y: [1, 0, 3, 2, 6, 30] }
 * const fit = linearModel({ family: 'poisson' }).fit(data)
 * const { cooks, leverage } = glmInfluence(fit, data)
 * const d = toFlat(cooks)
 * d.indexOf(Math.max(...d)) // => 5
 * Math.round(toFlat(leverage).reduce((a, b) => a + b, 0)) // => 2
 * ```
 */
export function glmInfluence(
  fit: GlmFitLike,
  data: LearnData,
  options: { readonly fitIntercept?: boolean } = {},
): GlmInfluence {
  const mu = fittedMeans(fit, data)
  const n = mu.shape[0] ?? 0
  const w = vectorTensor(sampleWeightsOf(data.weights, n, 'glmInfluence'))
  const working = fit.family.irlsWeights(mu, fit.link, w)
  matrixView(data.x, 'glmInfluence')
  const h = vectorTensor(leverage(data.x, { weights: working, fitIntercept: options.fitIntercept ?? true }))
  const pearson = glmResiduals(fit, data, { kind: 'pearson' })
  const oneMinus = sub(1, h)
  const rank = sum(h)
  const standardised = div(pearson, sqrt(oneMinus))
  const cooks = div(mul(square(pearson), h), mul(rank, square(oneMinus)))
  return {
    leverage: primalOf(h) as Tensor,
    standardised: primalOf(standardised) as Tensor,
    cooks: primalOf(cooks) as Tensor,
  }
}
