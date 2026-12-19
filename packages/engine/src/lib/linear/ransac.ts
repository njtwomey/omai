/**
 * RANSAC regression (scikit-learn's `RANSACRegressor`): any regression estimator of the library as the base, fitted
 * to random minimal samples of the rows; a trial's consensus set is the rows whose residual is within a threshold, the
 * best consensus (the most inliers, ties to the smaller residual sum) wins, and the base is refitted to its inliers.
 * It runs on the library's traced `ransacAlgorithm`, so a session records each trial's sample and consensus set, and the
 * number of trials stops early once an outlier-free sample is likely at the stated probability.
 */

import { type Json, OmaiError } from '../base/index.ts'
import {
  type Chain,
  type Estimator,
  type Fitted,
  type Holding,
  holding,
  type LearnData,
  observable,
  type RegressorAnswers,
  withDefaultScore,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView, takeData, targetVector } from '../estimator/validation.ts'
import { dict, int, real } from '../space/index.ts'
import { median, type RansacModel, type RansacState, ransacAlgorithm } from '../stats/index.ts'
import { abs, arange, asTensor, full, sub, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { contributionsOf } from './_chains.ts'
import {
  type LinearEstimator,
  MAYBE_LINEAR_PREDICT,
  type MaybeLinearPredictChannels,
  RANSAC_FIT,
  type RansacFitChannels,
} from './channels.ts'
import { rowScores, vectorTensor } from './design.ts'
import { linearModel } from './model.ts'

/** The hyperparameters of {@link ransacRegressor}. */
export interface RansacRegressorHyper {
  /** The regression estimator fitted to samples and, at the end, to the inliers (default ordinary least squares). */
  /** The base regression estimator. */
  readonly estimator: Estimator
  /** Rows per minimal sample (default `null`: one more than the features, as scikit-learn). */
  readonly minSamples: number | null
  /** A row is an inlier when its absolute residual is at most this; `'mad'` is the median absolute deviation of y (scikit-learn's default). */
  readonly residualThreshold: number | 'mad'
  /** The most trials. */
  readonly maxTrials: number
  /** Stop once this probability of at least one outlier-free sample is reached. */
  readonly stopProbability: number
}

/** The fitted parameters of {@link ransacRegressor}. */
export type RansacRegressorParams = {
  /** The base estimator's parameters, refitted on the inliers. */
  readonly model: Json
  /** The slopes and intercept of the refitted model, when the base is an affine model that reports them. */
  readonly coef: number[] | null
  readonly intercept: number | null
  /** Whether each training row is an inlier of the winning consensus set. */
  readonly inliers: boolean[]
  readonly trials: number
  /** The threshold used. */
  readonly threshold: number
}

/** What a fitted RANSAC regressor offers. */
export interface RansacRegressorVerbs {
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
  readonly featureImportances?: number[]
}

/** The model of one trial: the base's fitted parameters and the residual of every training row under them. */
type Trial = { readonly params: Json | null; readonly residuals: readonly number[] }

const defaultsOf = (): RansacRegressorHyper => ({
  estimator: linearModel({ family: 'gaussian' }) as unknown as Estimator,
  minSamples: null,
  residualThreshold: 'mad',
  maxTrials: 100,
  stopProbability: 0.99,
})

/**
 * The query chain of a consensus model: the base estimator's prediction, and, when the base is affine in its features
 * (a coefficient per feature and an intercept), its linear predictor and contributions.
 */
function ransacChain(p: RansacRegressorParams, fitted: Fitted): Chain<RegressorAnswers, MaybeLinearPredictChannels> {
  const { coef, intercept } = p
  const linear =
    coef !== null &&
    intercept !== null &&
    coef.length === fitted.nFeaturesIn &&
    coef.every((v) => typeof v === 'number')
  return (x, step) => {
    const predicted = step('predicted', (): Tensor => {
      if (fitted.predict === undefined)
        throw new OmaiError('value', 'ransacRegressor: the base estimator has no predict')
      return fitted.predict(x)
    })
    const rows = step('design', () => matrixView(x, 'ransacRegressor', { nFeatures: fitted.nFeaturesIn ?? 0 }))
    return {
      answers: { predicted },
      channels: {
        'query/score': step('query/score', () => {
          if (!linear) return predicted() as Tensor<'float64'>
          return vectorTensor(rowScores(rows(), coef, intercept)) as Tensor<'float64'>
        }),
        'query/contributions': step('query/contributions', () => (linear ? contributionsOf(rows(), coef) : null)),
      },
    }
  }
}

/**
 * RANSAC regression: fit the base estimator to random minimal samples, call a row an inlier when the sample's model
 * predicts it within the threshold, keep the sample with the largest consensus and refit the base on that consensus.
 * Robust to a large share of gross outliers in the targets and in the features, because a sample without an outlier
 * is drawn with near certainty after a few tens of trials. A session adds one trial per step (`solver/inliers`,
 * `solver/trialInliers`, `solver/sample`, `solver/consensus`). It takes a `key`.
 *
 * @param hyper - `estimator` (the base), `minSamples`, `residualThreshold` (a number or `'mad'`), `maxTrials`, `stopProbability`.
 * @returns The estimator.
 * @throws OmaiError with code `convergence` when no trial has any inlier, `value` for `minSamples` outside [1, n].
 * @index estimator RANSAC regression of a base estimator on random minimal samples.
 * @example
 * ```ts
 * import { ransacRegressor } from 'omai-engine/linear'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
 * const y = [1, 3, 5, 7, 9, 11, 13, 40, -20, 60]
 * const f = ransacRegressor({ residualThreshold: 0.5 }).fit({ x, y }, { key: key(0) })
 * toArray(f.predict([[10]])).map((v) => Math.round(v * 1000) / 1000) // => [21]
 * ```
 */
export function ransacRegressor<E extends Estimator = Estimator>(
  hyper: Partial<RansacRegressorHyper> & { readonly estimator?: E } = {},
): Holding<
  LinearEstimator<
    RansacRegressorHyper,
    RansacState<Trial>,
    RansacRegressorParams,
    RansacRegressorVerbs,
    RansacFitChannels,
    MaybeLinearPredictChannels
  >,
  E,
  'estimator'
> {
  checkOptions('ransac-regressor', hyper, {
    estimator: 'any',
    minSamples: 'number',
    residualThreshold: 'any',
    maxTrials: 'number',
    stopProbability: 'number',
  })
  return holding(
    observable<
      RansacRegressorHyper,
      RansacState<Trial>,
      RansacRegressorParams,
      RansacRegressorVerbs,
      never,
      RegressorAnswers,
      RansacFitChannels,
      MaybeLinearPredictChannels
    >(
      {
        name: 'ransac-regressor',
        kind: 'regressor',
        defaults: { ...defaultsOf(), ...hyper },
        hyperSpace: (h) =>
          dict({
            maxTrials: int(1, Math.max(1000, h.maxTrials), { default: h.maxTrials, label: 'trials' }),
            stopProbability: real(0.5, 0.9999, { default: h.stopProbability, label: 'stop probability' }),
          }),
        algorithm: (data, h) => {
          const { n, y, threshold, minSamples } = problemOf(data, h)
          const rows = Array.from(toFlat(arange(n)))
          return ransacAlgorithm(rows, trialModel(data, h, y), {
            minSamples,
            residualThreshold: threshold,
            maxTrials: h.maxTrials,
            stopProbability: h.stopProbability,
          })
        },
        maxSteps: (h) => h.maxTrials,
        params: (s, data, h) => {
          const { n, threshold } = problemOf(data, h)
          // Before the first trial (a session's first state) the model is the base fitted to every row.
          if (s.bestInliers.length === 0 && s.trials > 0)
            throw new OmaiError('convergence', 'ransacRegressor: no trial found any inlier (raise the threshold)')
          const consensus = s.trials === 0 ? Array.from(toFlat(arange(n))) : s.bestInliers
          const fitted = h.estimator.fit(takeData(data, consensus), { explain: false })
          const members = new Set(consensus)
          const reported = fitted.params as { coef?: unknown; intercept?: unknown }
          return {
            model: fitted.params,
            coef: Array.isArray(reported.coef) ? (reported.coef as number[]) : null,
            intercept: typeof reported.intercept === 'number' ? reported.intercept : null,
            inliers: Array.from({ length: n }, (_, i) => members.has(i)),
            trials: s.trials,
            threshold,
          }
        },
        chain: (p, h) => ransacChain(p, h.estimator.revive(p.model) as Fitted),
        channels: { fit: RANSAC_FIT, predict: MAYBE_LINEAR_PREDICT },
        verbs: (p, h, chain) => {
          const fitted = h.estimator.revive(p.model) as Fitted
          const predict = fitted.predict
          if (predict === undefined) throw new OmaiError('value', 'ransacRegressor: the base estimator has no predict')
          const base = {
            nFeaturesIn: fitted.nFeaturesIn ?? 0,
            predict: (x: TensorLike): Tensor => chain(x).answers.predicted(),
            ...(fitted.featureImportances === undefined ? {} : { featureImportances: [...fitted.featureImportances] }),
          }
          return {
            ...base,
            score: fitted.score ?? withDefaultScore('regressor', base).score ?? ((): number => Number.NaN),
          }
        },
      },
      { ...defaultsOf(), ...hyper },
    ),
    'estimator',
    hyper.estimator,
  )
}

/** The data the trials share: the row count, the targets, the threshold and the minimal sample size. */
function problemOf(
  data: LearnData,
  h: RansacRegressorHyper,
): { n: number; y: Float64Array; threshold: number; minSamples: number } {
  const x = matrixView(data.x, 'ransacRegressor')
  const y = targetVector(data.y ?? [], 'ransacRegressor', x.n)
  const threshold = h.residualThreshold === 'mad' ? madThreshold(y) : h.residualThreshold
  if (!(threshold >= 0))
    throw new OmaiError('value', `ransacRegressor: residualThreshold must be non-negative, got ${threshold}`)
  return { n: x.n, y, threshold, minSamples: h.minSamples ?? x.d + 1 }
}

const madThreshold = (y: Float64Array): number => median(abs(sub(asTensor(y), median(y))))

/** The RANSAC model of the regressor: fit the base to rows, then the residual of every row under the fit (once per fit). */
function trialModel(data: LearnData, h: RansacRegressorHyper, y: Float64Array): RansacModel<number, Trial> {
  return {
    fit: (rows) => {
      try {
        const fitted = h.estimator.fit(takeData(data, rows), { explain: false })
        if (fitted.predict === undefined)
          throw new OmaiError('value', 'ransacRegressor: the base estimator has no predict')
        return { params: fitted.params, residuals: Array.from(toFlat(sub(asTensor(y), fitted.predict(data.x)))) }
      } catch (e) {
        // A degenerate sample (collinear rows, say) cannot be fitted: it has no inliers.
        if (e instanceof OmaiError)
          return { params: null, residuals: Array.from(toFlat(full([y.length], Number.POSITIVE_INFINITY))) }
        throw e
      }
    },
    residual: (model, row) => model.residuals[row] as number,
  }
}
