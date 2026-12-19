/**
 * The adaptive lasso (Zou 2006) and the relaxed lasso (Meinshausen 2007), the two ways of removing the lasso's bias
 * and its over-selection that come from changing what the penalty costs a coefficient. The adaptive lasso penalises
 * coefficient j by `1 / |initial_j|^nu`, a first estimate's way of saying which ones are probably large; the relaxed
 * lasso keeps the lasso's choice of variables and refits them with a smaller penalty. Both are built on the per-feature
 * penalty factors of {@link penaltyFactorsOf}, and the adaptive lasso's whole path comes from the least angle algorithm.
 */

import { maxOf, OmaiError } from '../base/index.ts'
import { type LearnData, observableEstimator, type RegressorAnswers, takeColumns } from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { ddot } from '../numerics/linalg/index.ts'
import { toFlat, zeros } from '../tensor/index.ts'
import { affineChain } from './_chains.ts'
import { type AffineVerbs, affineVerbs } from './_verbs.ts'
import {
  type DirectLinearEstimator,
  LINEAR_PREDICT,
  type LinearPredictChannels,
  NO_FIT,
  type NoFitChannels,
} from './channels.ts'
import { centre, type Design, designOf, logGrid, matrixTensor, vectorTensor } from './design.ts'
import { coefficientsAt, larsPath } from './lars.ts'
import { linearModel } from './model.ts'
import { leastSquaresSolve } from './solvers.ts'

/** The first estimate an adaptive lasso builds its weights from: least squares, ridge, or coefficients given. */
export type AdaptiveInitial = 'ols' | 'ridge' | readonly number[]

/** Options of {@link adaptiveWeights}. */
export interface AdaptiveWeightOptions {
  /** The power of the weights `1 / |initial|^nu` (default 1). */
  readonly nu?: number
  /** The first estimate (default `'ols'`; ridge for `n < d` or collinear features, or the coefficients themselves). */
  readonly initial?: AdaptiveInitial
  /** The ridge penalty of `'ridge'` (default 1, scikit-learn's scaling). */
  readonly ridgeAlpha?: number
  readonly fitIntercept?: boolean
}

/** The weights of an adaptive lasso and the first estimate they come from. */
export interface AdaptiveWeights {
  /** The penalty factor of each feature: `1 / |initial_j|^nu`, `Infinity` for an initial coefficient of exactly 0. */
  readonly weights: Float64Array
  readonly initial: Float64Array
}

/**
 * The penalty factors of the adaptive lasso: the reciprocals of the first estimate's coefficients, to the power `nu`.
 *
 * @param data - Features, targets and weights.
 * @param options - `nu`, the first estimate and its ridge penalty.
 * @returns The weights and the initial coefficients.
 * @throws OmaiError `value` for a negative `nu` or an initial vector of the wrong length.
 * @reference H. Zou, The adaptive lasso and its oracle properties, JASA 101 (2006).
 * @index function Penalty factors of the adaptive lasso.
 * @example
 * ```ts
 * import { adaptiveWeights } from 'omai-engine/linear'
 * const x = [[0, 1], [1, 0], [2, 1], [3, 0], [4, 1]]
 * const w = adaptiveWeights({ x, y: [0, 1, 2, 3, 4] })
 * w.weights[1] > 1e6 // => true
 * ```
 */
export function adaptiveWeights(data: LearnData, options: AdaptiveWeightOptions = {}): AdaptiveWeights {
  const nu = options.nu ?? 1
  if (!(nu >= 0)) throw new OmaiError('value', `adaptiveWeights: nu must be non-negative, got ${'¤'}{nu}`)
  const design = designOf(data, 'adaptiveWeights')
  return adaptiveWeightsOf(design, options)
}

function adaptiveWeightsOf(design: Design, options: AdaptiveWeightOptions): AdaptiveWeights {
  const nu = options.nu ?? 1
  const initial = options.initial ?? 'ols'
  const fitIntercept = options.fitIntercept ?? true
  const { d } = design.x
  let first: Float64Array
  if (typeof initial !== 'string') {
    if (initial.length !== d)
      throw new OmaiError(
        'value',
        `adaptiveWeights: ${'¤'}{initial.length} initial coefficients for ${'¤'}{d} features`,
      )
    first = Float64Array.from(initial)
  } else if (initial === 'ols') first = leastSquaresSolve(design, 0, fitIntercept, 'svd').coef
  else first = leastSquaresSolve(design, options.ridgeAlpha ?? 1, fitIntercept, 'svd').coef
  const weights = Float64Array.from(first, (b) => (b === 0 ? Number.POSITIVE_INFINITY : 1 / Math.abs(b) ** nu))
  return { weights, initial: first }
}

/** The hyperparameters of {@link adaptiveLasso}. */
export interface AdaptiveLassoHyper {
  /** The power of the weights (default 1). */
  readonly nu: number
  readonly initial: AdaptiveInitial
  readonly ridgeAlpha: number
  /** The penalty strength (scikit-learn's per-sample scaling, as {@link linearModel}'s). */
  readonly alpha: number
  readonly fitIntercept: boolean
}

/** The fitted parameters of {@link adaptiveLasso}. */
export type AdaptiveLassoParams = {
  readonly coef: number[]
  readonly intercept: number
  /** The penalty factors used; a feature left out (initial coefficient exactly 0) has the largest finite number. */
  readonly weights: number[]
  /** The first estimate. */
  readonly initial: number[]
  /** The features left out by an initial coefficient of exactly 0. */
  readonly excluded: number[]
}

const ADAPTIVE_DEFAULTS: AdaptiveLassoHyper = { nu: 1, initial: 'ols', ridgeAlpha: 1, alpha: 0.1, fitIntercept: true }

/**
 * The adaptive lasso (Zou 2006): a lasso whose penalty on coefficient j is `alpha / |initial_j|^nu`, with the initial
 * estimate from least squares or ridge. Large coefficients are shrunk little and small ones are removed, which gives the
 * oracle property that the plain lasso lacks (consistent selection and no bias on the large coefficients). It is the
 * penalty-factor lasso of {@link linearModel} with the factors chosen from a first fit.
 *
 * @param hyper - `alpha`, `nu`, `initial` (`'ols'`, `'ridge'` or coefficients), `ridgeAlpha`, `fitIntercept`.
 * @returns The estimator, with the usual affine verbs.
 * @index estimator Adaptive lasso: lasso penalised by reciprocals of a first estimate.
 * @example
 * ```ts
 * import { adaptiveLasso } from 'omai-engine/linear'
 * const x = [[0, 1], [1, 0], [2, 3], [3, 1], [4, 2], [5, 5]]
 * const f = adaptiveLasso({ alpha: 0.5 }).fit({ x, y: [0, 1, 2, 3, 4, 5] })
 * f.params.weights.length // => 2
 * ```
 */
export function adaptiveLasso(
  hyper: Partial<AdaptiveLassoHyper> = {},
): DirectLinearEstimator<AdaptiveLassoHyper, AdaptiveLassoParams, AffineVerbs> {
  checkOptions('adaptive-lasso', hyper, {
    nu: 'number',
    initial: 'any',
    ridgeAlpha: 'number',
    alpha: 'number',
    fitIntercept: 'boolean',
  })
  return observableEstimator<
    AdaptiveLassoHyper,
    AdaptiveLassoParams,
    AffineVerbs,
    RegressorAnswers,
    NoFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'adaptive-lasso',
      kind: 'regressor',
      defaults: ADAPTIVE_DEFAULTS,
      channels: { fit: NO_FIT, predict: LINEAR_PREDICT },
      fit: (data, h) => {
        const design = designOf(data, 'adaptiveLasso')
        const { weights, initial } = adaptiveWeightsOf(design, h)
        const fit = linearModel({
          alpha: h.alpha,
          l1Ratio: 1,
          fitIntercept: h.fitIntercept,
          penaltyFactor: Array.from(weights),
        }).fit(data)
        const finite = Array.from(weights).filter(Number.isFinite)
        const cap = finite.length > 0 ? maxOf(finite) : 1
        return {
          coef: fit.params.coef,
          intercept: fit.params.intercept,
          weights: Array.from(weights, (w) => (Number.isFinite(w) ? w : cap)),
          initial: Array.from(initial),
          excluded: Array.from(weights.keys()).filter((j) => !Number.isFinite(weights[j])),
        }
      },
      chain: (p) => affineChain(p.coef, p.intercept, 'adaptiveLasso'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { ...ADAPTIVE_DEFAULTS, ...hyper },
  )
}

/** Options of {@link adaptiveLassoPath}. */
export interface AdaptiveLassoPathOptions extends AdaptiveWeightOptions {
  /**
   * The penalties the path is read at: `'log'` (default) a log grid of `nAlphas` values, `'knots'` the exact knots of
   * the path, where a variable enters or leaves, between which every coefficient is linear.
   */
  readonly grid?: 'log' | 'knots'
  /** The size of the log grid (default 100). */
  readonly nAlphas?: number
  /** The log grid's lower end relative to its top (default 1e-3). */
  readonly eps?: number
}

/** The path of an adaptive lasso over a grid of penalties. */
export interface AdaptiveLassoPath {
  /** The penalties, decreasing from the smallest at which every coefficient is zero. */
  readonly alphas: number[]
  /** The coefficients: `coefs[j][i]` is feature j at `alphas[i]`. */
  readonly coefs: number[][]
  readonly intercepts: number[]
  readonly weights: number[]
  readonly initial: number[]
  /** The order in which the features entered. */
  readonly order: number[]
}

/**
 * The whole path of the adaptive lasso: the least angle algorithm on the columns scaled by the weights, so every knot
 * is exact, read off a log grid of penalties or at the knots themselves.
 *
 * @param data - Features, targets and weights.
 * @param options - `nu`, the first estimate, `grid`, `nAlphas` and `eps`.
 * @returns The grid, the coefficients by feature and penalty, the intercepts, the weights and the entry order.
 * @index function Whole regularisation path of the adaptive lasso.
 * @example
 * ```ts
 * import { adaptiveLassoPath } from 'omai-engine/linear'
 * const x = [[0, 1], [1, 0], [2, 3], [3, 1], [4, 2], [5, 5]]
 * const p = adaptiveLassoPath({ x, y: [0, 1, 2, 3, 4, 5] }, { nAlphas: 5 })
 * [p.alphas.length, p.coefs.length] // => [5, 2]
 * ```
 */
export function adaptiveLassoPath(data: LearnData, options: AdaptiveLassoPathOptions = {}): AdaptiveLassoPath {
  const design = designOf(data, 'adaptiveLassoPath')
  const fitIntercept = options.fitIntercept ?? true
  const { weights, initial } = adaptiveWeightsOf(design, options)
  const path = larsPath(data, { method: 'lasso', fitIntercept, penaltyFactor: Array.from(weights) })
  const knots = options.grid === 'knots'
  const alphas = knots ? [...path.alphas] : logGrid(path.alphas[0] ?? 0, options.eps ?? 1e-3, options.nAlphas ?? 100)
  const c = centre(design, fitIntercept)
  const perAlpha = knots ? path.coefs : alphas.map((a) => coefficientsAt(path, a))
  return {
    alphas,
    coefs: Array.from({ length: design.x.d }, (_, j) => perAlpha.map((coef) => coef[j] ?? 0)),
    intercepts: perAlpha.map((coef) => (fitIntercept ? c.yMean - ddot(c.xMean, coef) : 0)),
    weights: Array.from(weights),
    initial: Array.from(initial),
    order: path.order,
  }
}

/** The hyperparameters of {@link relaxedLasso}. */
export interface RelaxedLassoHyper {
  /** The lasso penalty that chooses the variables. */
  readonly alpha: number
  /** The share of `alpha` the refit on the chosen variables is penalised with: 0 is least squares, 1 the plain lasso. */
  readonly phi: number
  readonly fitIntercept: boolean
}

/** The fitted parameters of {@link relaxedLasso}. */
export type RelaxedLassoParams = {
  readonly coef: number[]
  readonly intercept: number
  /** The variables the first lasso chose, ascending. */
  readonly support: number[]
  /** The coefficients of the first lasso, before the refit. */
  readonly lasso: number[]
}

/**
 * The relaxed lasso (Meinshausen 2007): the lasso at `alpha` chooses the variables, and the model is refitted on them
 * with the penalty `phi * alpha`. At `phi = 1` it is the lasso; at `phi = 0` the least-squares fit on the lasso's
 * support, which removes the shrinkage of the large coefficients that the lasso pays for its selection.
 *
 * @param hyper - `alpha`, `phi` in [0, 1], `fitIntercept`.
 * @returns The estimator, with the usual affine verbs.
 * @throws OmaiError `value` for `phi` outside [0, 1] (at fit).
 * @reference N. Meinshausen, Relaxed lasso, Computational Statistics and Data Analysis 52 (2007).
 * @index estimator Relaxed lasso: lasso selection, refit on the support with a smaller penalty.
 * @example
 * ```ts
 * import { relaxedLasso } from 'omai-engine/linear'
 * const x = [[0, 1], [1, 0], [2, 3], [3, 1], [4, 2], [5, 5], [6, 2], [7, 4]]
 * const y = x.map(([a = 0]) => 2 * a + 1)
 * const f = relaxedLasso({ alpha: 0.5, phi: 0 }).fit({ x, y })
 * f.params.support // => [0]
 * ```
 */
export function relaxedLasso(
  hyper: Partial<RelaxedLassoHyper> = {},
): DirectLinearEstimator<RelaxedLassoHyper, RelaxedLassoParams, AffineVerbs> {
  checkOptions('relaxed-lasso', hyper, { alpha: 'number', phi: 'number', fitIntercept: 'boolean' })
  return observableEstimator<
    RelaxedLassoHyper,
    RelaxedLassoParams,
    AffineVerbs,
    RegressorAnswers,
    NoFitChannels,
    LinearPredictChannels
  >(
    {
      name: 'relaxed-lasso',
      kind: 'regressor',
      defaults: { alpha: 0.1, phi: 0.5, fitIntercept: true },
      channels: { fit: NO_FIT, predict: LINEAR_PREDICT },
      fit: (data, h) => {
        if (!(h.phi >= 0 && h.phi <= 1))
          throw new OmaiError('value', `relaxedLasso: phi must be in [0, 1], got ${'¤'}{h.phi}`)
        const design = designOf(data, 'relaxedLasso')
        const { d } = design.x
        const lasso = linearModel({ alpha: h.alpha, l1Ratio: 1, fitIntercept: h.fitIntercept }).fit(data)
        const support = lasso.params.coef.flatMap((b, j) => (b !== 0 ? [j] : []))
        const coef = Array.from(toFlat(zeros([d])))
        let intercept = lasso.params.intercept
        if (support.length > 0) {
          const sub = {
            x: matrixTensor(takeColumns(design.x, support).data, design.x.n, support.length),
            y: vectorTensor(design.y),
            weights: vectorTensor(design.w),
          }
          const refit = linearModel({ alpha: h.alpha * h.phi, l1Ratio: 1, fitIntercept: h.fitIntercept }).fit(sub)
          support.forEach((j, k) => {
            coef[j] = refit.params.coef[k] ?? 0
          })
          intercept = refit.params.intercept
        }
        return { coef, intercept, support, lasso: lasso.params.coef }
      },
      chain: (p) => affineChain(p.coef, p.intercept, 'relaxedLasso'),
      verbs: (p, _h, chain) => affineVerbs(p.coef, chain),
    },
    { alpha: 0.1, phi: 0.5, fitIntercept: true, ...hyper },
  )
}
