/**
 * Gradient boosting (Friedman 2001; scikit-learn's `GradientBoostingRegressor` and `GradientBoostingClassifier`) on the
 * iterative base: an additive model built stage by stage, each stage a regression tree fitted to the negative gradient
 * of the loss and added with shrinkage, one stage per step. Squared, absolute, Huber, quantile and Poisson losses for
 * regression; the logistic (multinomial for more than two classes) and exponential losses for classification. Leaf
 * values are re-estimated for the loss as Friedman does (a median for the absolute error, a Newton step for the
 * logistic loss) or, as a mode, by Newton's method on the gradient and hessian (XGBoost's second-order boosting, with
 * an L2 penalty). Stochastic boosting, early stopping on a held-out loss and staged predictions are included. Right-censored
 * survival times are boosted by the Cox partial likelihood or an accelerated-failure-time likelihood
 * (`gradientBoostingSurvival`).
 */

import { type FittedTree, leafCount } from '../trees/tree.ts'
import {
  boostingEstimator,
  type ClassificationLoss,
  type GradientBoostingClassifierEstimator,
  type GradientBoostingEstimator,
  type GradientBoostingHyper,
  type GradientBoostingParams,
  type RegressionLoss,
} from './_boosting.ts'
import type { SurvivalLoss } from './_survival-loss.ts'

export type {
  BoostingState,
  ClassificationLoss,
  GradientBoostingClassifierEstimator,
  GradientBoostingEstimator,
  GradientBoostingHyper,
  GradientBoostingParams,
  GradientBoostingVerbs,
  RegressionLoss,
} from './_boosting.ts'
export type { SurvivalLoss } from './_survival-loss.ts'

const boostingDefaults = (
  hyper: Partial<GradientBoostingHyper>,
  loss: RegressionLoss | ClassificationLoss | SurvivalLoss,
): GradientBoostingHyper => ({
  nEstimators: hyper.nEstimators ?? 100,
  learningRate: hyper.learningRate ?? 0.1,
  maxDepth: hyper.maxDepth ?? 3,
  minSamplesLeaf: hyper.minSamplesLeaf ?? 1,
  minSamplesSplit: hyper.minSamplesSplit ?? 2,
  minImpurityDecrease: hyper.minImpurityDecrease ?? 0,
  subsample: hyper.subsample ?? 1,
  maxFeatures: hyper.maxFeatures ?? 'all',
  ...(hyper.maxLeafNodes === undefined ? {} : { maxLeafNodes: hyper.maxLeafNodes }),
  ...(hyper.sigma === undefined ? {} : { sigma: hyper.sigma }),
  loss: hyper.loss ?? loss,
  alpha: hyper.alpha ?? 0.9,
  leaves: hyper.leaves ?? 'friedman',
  l2: hyper.l2 ?? 0,
  validationFraction: hyper.validationFraction ?? 0,
  ...(hyper.nIterNoChange === undefined ? {} : { nIterNoChange: hyper.nIterNoChange }),
  tol: hyper.tol ?? 1e-4,
})

/**
 * Gradient boosting for regression (sklearn.ensemble.GradientBoostingRegressor), one stage per step: each stage fits a
 * Friedman-MSE tree to the negative gradient of the loss, re-estimates its leaf values for the loss (or by Newton's
 * method, `leaves: 'newton'`) and adds them scaled by the learning rate; subsampling gives stochastic gradient boosting
 * with out-of-bag losses, and `validationFraction` with `nIterNoChange` stops early on a held-out loss. A session
 * answers the probe `model/stagedPrediction`. `withObservables` switches on the fit channels (`boost/trainLoss`,
 * `boost/validLoss`, `eval/loss`, `boost/residuals`, the gradient each tree fits, `boost/leafValues`,
 * `boost/stopped`) and the predict channels `query/score` and `query/stages`, the raw prediction of a query and its
 * value after each stage.
 *
 * @param hyper - Stages (default 100), learning rate (0.1), tree depth (3), leaf limits, subsample, loss (squared
 *   error), alpha, leaf mode, L2 penalty and early stopping.
 * @returns The estimator.
 * @concept boosting
 * @index estimator Gradient boosted trees for regression.
 * @example
 * ```ts
 * import { gradientBoostingRegressor } from 'omai-engine/ensembles'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 1 : 3))
 * const fitted = gradientBoostingRegressor({ nEstimators: 30, maxDepth: 1 }).fit({ x, y })
 * toFlat(fitted.predict([[0.2], [0.8]])).map(Math.round) // => [1, 3]
 * ```
 */
export function gradientBoostingRegressor(
  hyper: Partial<GradientBoostingHyper & { readonly loss: RegressionLoss }> = {},
): GradientBoostingEstimator {
  return boostingEstimator('gradient-boosting-regressor', false, boostingDefaults(hyper, 'squared_error'))
}

/**
 * Gradient boosting for classification (sklearn.ensemble.GradientBoostingClassifier): the logistic loss (one tree per
 * stage for two classes, Newton leaf values on the log odds; one per class otherwise, a softmax) or the exponential loss
 * of AdaBoost. Logging and probes as {@link gradientBoostingRegressor}.
 *
 * @param hyper - As {@link gradientBoostingRegressor} (loss `log_loss` or `exponential`).
 * @returns The estimator.
 * @concept boosting
 * @index estimator Gradient boosting over trees; regressor twin beside it.
 * @example
 * ```ts
 * import { gradientBoostingClassifier } from 'omai-engine/ensembles'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40])
 * const y = x.map(([a = 0]) => (a < 0.5 ? 0 : 1))
 * toFlat(gradientBoostingClassifier({ nEstimators: 20, maxDepth: 1 }).fit({ x, y }).predict([[0.1], [0.9]])) // => [0, 1]
 * ```
 */
export function gradientBoostingClassifier(
  hyper: Partial<GradientBoostingHyper & { readonly loss: ClassificationLoss }> = {},
): GradientBoostingClassifierEstimator {
  return boostingEstimator(
    'gradient-boosting-classifier',
    true,
    boostingDefaults(hyper, 'log_loss'),
  ) as GradientBoostingClassifierEstimator
}

/**
 * Gradient boosting for right-censored survival times, one stage per step: the loss is Cox's partial likelihood
 * (`'cox'`, the scores are log relative hazards and the stages fit its martingale residuals, Ridgeway 1999; scikit-survival's
 * `GradientBoostingSurvivalAnalysis`) or the accelerated-failure-time likelihood of a normal, logistic or extreme-value
 * error with scale `sigma` (`'aft_normal'`, `'aft_logistic'`, `'aft_extreme'`, the scores are locations of the log time,
 * as XGBoost's `survival:aft`). The target is `[n, 2]`, the observed time and the event indicator (as the library's
 * `survivalData` makes them), leaf values are Newton steps on the gradient and the curvature of the likelihood, and the
 * fit keeps Breslow's baseline hazard of the final scores (Cox) or the scale (AFT). The fitted model's `predict` is the
 * risk score (Cox) or the median time (AFT), `predictSurvival(x, times)` the survival curves and `score` Harrell's C.
 * The channels are those of {@link gradientBoostingRegressor}; the held-out loss is the mean negative log-likelihood.
 *
 * @param hyper - As {@link gradientBoostingRegressor}, with `loss` one of the survival losses (default `'cox'`) and
 *   `sigma` the AFT scale (default 1).
 * @returns The estimator.
 * @concept boosting
 * @index estimator Gradient boosting of Cox or accelerated-failure-time survival losses.
 * @example
 * ```ts
 * import { gradientBoostingSurvival } from 'omai-engine/ensembles'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7]]
 * const y = [[8, 1], [7, 1], [6, 0], [5, 1], [4, 1], [3, 1], [2, 1], [1, 1]]
 * const fitted = gradientBoostingSurvival({ nEstimators: 10, maxDepth: 1 }).fit({ x, y })
 * fitted.predictSurvival?.([[0]], [100]).shape // => [1, 1]
 * ```
 */
export function gradientBoostingSurvival(
  hyper: Partial<GradientBoostingHyper & { readonly loss: SurvivalLoss }> = {},
): GradientBoostingEstimator {
  return boostingEstimator('gradient-boosting-survival', false, boostingDefaults(hyper, 'cox'), undefined, true)
}

/**
 * The number of leaves of each stage's first tree, a quick view of how deep the stages grew.
 *
 * @param params - Fitted parameters.
 * @returns Leaves per stage.
 * @example
 * ```ts
 * import { stageLeaves } from 'omai-engine/ensembles'
 * stageLeaves({ init: [0], stages: [], learningRate: 0.1, loss: 'squared_error', classes: [], nFeatures: 1 }) // => []
 * ```
 */
export function stageLeaves(params: GradientBoostingParams): number[] {
  return params.stages.map((s) => leafCount(s[0] as FittedTree))
}
