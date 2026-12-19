/**
 * The kernel density detector: a row is anomalous where the training rows are sparse. The density is a Gaussian kernel
 * estimate with the shape of the data's covariance, its width chosen by how well each row is predicted by the others, and
 * a training row is scored with its own kernel left out, so that it cannot vouch for itself. A query shows which training
 * rows its density comes from.
 */

import { OmaiError } from '../base/index.ts'
import { fromView, matrixView, type ObservableEstimator, type OutlierAnswers, observable } from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { dict, real } from '../space/index.ts'
import {
  type KdeBandwidthChannels,
  type KdeBandwidthRule,
  type KdeBandwidthState,
  kdeBandwidthAlgorithm,
  kdeBandwidthChannels,
  kdeLeaveOneOut,
  kdeLogDensity,
  kdeRows,
} from '../stats/index.ts'
import { neg, softmax, type Tensor, type TensorLike, toArray, toFlat } from '../tensor/index.ts'
import { chainVerbs, outlierAnswers } from './_chains.ts'
import { DENSITY_DETECTOR_PREDICT, type DensityDetectorPredictChannels } from './channels.ts'
import { contaminationThreshold, type OutlierVerbs } from './combine.ts'

/** The hyperparameters of {@link kernelDensityDetector}. */
export interface DensityDetectorHyper {
  /** `'cv-likelihood'` (default) searches for the factor; `'scott'`, `'silverman'` or a number give it. */
  readonly bandwidth: KdeBandwidthRule
  /** The fraction of training rows flagged. */
  readonly contamination: number
  /** Score each training row without its own kernel when setting the threshold (default true). */
  readonly leaveOneOut: boolean
}

/** The fitted parameters of {@link kernelDensityDetector}. */
export type DensityDetectorParams = {
  /** The training rows `[n][d]`. */
  readonly rows: number[][]
  /** The bandwidth factor: the kernel covariance is the data covariance times its square. */
  readonly factor: number
  /** The score of each training row, the negative log density, at which the threshold was set. */
  readonly trainingScores: number[]
  readonly threshold: number
}

/** What a fitted kernel density detector offers beyond the outlier verbs. */
export interface DensityDetectorVerbs extends OutlierVerbs {
  /** The log density of each row under the estimate. */
  readonly logDensity: (x: TensorLike) => Tensor
  /** The share of each row's density given by each training row, `[m, n]`. */
  readonly shares: (x: TensorLike) => Tensor
  /** The bandwidth factor in use. */
  readonly factor: number
  /** The scores the training rows had when the threshold was set. */
  readonly trainingScores: readonly number[]
}

/** `kernelDensityDetector` on the observable base. */
export type DensityDetectorModel = ObservableEstimator<
  DensityDetectorHyper,
  KdeBandwidthState,
  DensityDetectorParams,
  DensityDetectorVerbs,
  never,
  OutlierAnswers,
  KdeBandwidthChannels,
  DensityDetectorPredictChannels
>

const WHO = 'kernelDensityDetector'

/**
 * Anomaly detection by a kernel density estimate: the score of a row is minus its log density, and the threshold leaves
 * the `contamination` fraction of the training rows above it. Unlike a mean and a covariance, the estimate follows
 * clusters and curved shapes, so a row in the gap between two clusters is found. The fit is the search for the
 * bandwidth, one factor a step.
 *
 * @param hyper - `bandwidth` (default `'cv-likelihood'`), `contamination` (0.1) and `leaveOneOut` (true).
 * @returns The estimator; a fitted value has `scoreSamples`, `predict` (-1 outlier, 1 inlier), `logDensity` and `shares`.
 * @throws OmaiError with code `value` for a contamination out of range, `singular` for data of singular covariance.
 * @index estimator Kernel density anomaly detector with leave-one-out thresholds.
 * @example
 * ```ts
 * import { kernelDensityDetector } from 'omai-engine/anomaly'
 * import { toArray } from 'omai-engine/tensor'
 * // Two clusters; the point between them is near the mean and yet in no cluster.
 * const x = [[0], [0.2], [0.4], [0.6], [9.4], [9.6], [9.8], [10]]
 * const f = kernelDensityDetector({ bandwidth: 0.1 }).fit({ x })
 * toArray(f.predict([[0.3], [5]])) // => [1, -1]
 * ```
 */
export function kernelDensityDetector(hyper: Partial<DensityDetectorHyper> = {}): DensityDetectorModel {
  checkOptions('kernel-density-detector', hyper, { bandwidth: 'any', contamination: 'number', leaveOneOut: 'boolean' })
  const full: DensityDetectorHyper = {
    bandwidth: hyper.bandwidth ?? 'cv-likelihood',
    contamination: hyper.contamination ?? 0.1,
    leaveOneOut: hyper.leaveOneOut ?? true,
  }
  if (!(full.contamination > 0 && full.contamination < 1))
    throw new OmaiError('value', `${WHO}: contamination must be in (0, 1), got ${full.contamination}`)
  return observable<
    DensityDetectorHyper,
    KdeBandwidthState,
    DensityDetectorParams,
    DensityDetectorVerbs,
    never,
    OutlierAnswers,
    KdeBandwidthChannels,
    DensityDetectorPredictChannels
  >(
    {
      name: 'kernel-density-detector',
      kind: 'outlier',
      defaults: full,
      hyperSpace: (h) => dict({ contamination: real(0.01, 0.5, { default: h.contamination }) }),
      algorithm: (data, h) => kdeBandwidthAlgorithm(matrixRows(data.x), { bandwidth: h.bandwidth }),
      maxSteps: () => 100,
      params: (s, data, h) => {
        const x = matrixRows(data.x)
        const rows = kdeRows(x)
        const log = h.leaveOneOut ? kdeLeaveOneOut(rows, s.factor) : kdeLogDensity(rows, x, s.factor).logDensity
        const scores = toFlat(neg(log))
        return {
          rows: x,
          factor: s.factor,
          trainingScores: scores,
          threshold: contaminationThreshold(scores, h.contamination),
        }
      },
      channels: { fit: kdeBandwidthChannels, predict: DENSITY_DETECTOR_PREDICT },
      chain: (p) => {
        const rows = kdeRows(p.rows)
        return (x, step) => {
          const found = step('density', () => kdeLogDensity(rows, matrixRows(x, rows.d), p.factor))
          const scores = step('score', () => toFlat(neg(found().logDensity)))
          return {
            answers: outlierAnswers(step, scores, p.threshold),
            channels: {
              'query/logDensity': step('query/logDensity', () => found().logDensity as Tensor<'float64'>),
              'query/shares': step('query/shares', () => softmax(found().exponents, 1) as Tensor<'float64'>),
            },
          }
        }
      },
      verbs: (p, _h, query): DensityDetectorVerbs => ({
        ...chainVerbs(query, p.threshold, p.rows[0]?.length ?? 0),
        logDensity: (x) => query(x).channels['query/logDensity'](),
        shares: (x) => query(x).channels['query/shares'](),
        factor: p.factor,
        trainingScores: p.trainingScores,
      }),
    },
    full,
  )
}

/** The rows as nested numbers, checked for the number of features. */
function matrixRows(x: TensorLike, nFeatures?: number): number[][] {
  const view = matrixView(x, WHO, nFeatures === undefined ? { minSamples: 2 } : { nFeatures })
  return toArray(fromView(view)) as number[][]
}
