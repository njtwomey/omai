/**
 * The principal-component detector of multivariate statistical process control: a row is anomalous when it lies far from
 * the subspace of the leading components (the squared prediction error Q, the squared norm of the reconstruction residual,
 * flagged against Jackson and Mudholkar's control limit) or far from the centre within that subspace (Hotelling's T-squared,
 * the squared scores over their variances, flagged against its F-distribution limit). The decomposition is the library's
 * `pca`; the detector adds the two statistics, their control limits and the verbs every detector of this folder has,
 * plus the per-feature residuals that say which measurement broke the pattern.
 */

import { OmaiError } from '../base/index.ts'
import { chi2, fDistribution } from '../dists/index.ts'
import {
  type Chain,
  type DirectValue,
  type LearnData,
  matrixView,
  NO_CHANNELS,
  type NoChannels,
  type ObservableDirectEstimator,
  type OutlierAnswers,
  observableEstimator,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { svd } from '../numerics/linalg/index.ts'
import { ndtri } from '../numerics/special/index.ts'
import { dict, real } from '../space/index.ts'
import {
  abs,
  add,
  argmax,
  asTensor,
  cumsum,
  div,
  expandDims,
  fromStorage,
  item,
  less,
  matmul,
  maximum,
  mean,
  mul,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  takeAlongAxis,
  toArray,
  toFlat,
  toVector,
  where,
} from '../tensor/index.ts'
import { chainVerbs, outlierAnswers } from './_chains.ts'
import { PCA_DETECTOR_PREDICT, type PcaDetectorPredictChannels } from './channels.ts'
import { contaminationThreshold, type OutlierVerbs } from './combine.ts'

/** The statistic scored: the residual `'q'`, Hotelling's `'t2'`, or `'both'` (the larger of the two over their control limits). */
export type PcaStatistic = 'q' | 't2' | 'both'

/** The hyperparameters of {@link pcaDetector}. */
export interface PcaDetectorHyper {
  /** The components kept: a count, or a fraction in (0, 1) of the variance to explain (scikit-learn's convention). */
  readonly nComponents: number
  readonly statistic: PcaStatistic
  /** How the threshold is set: the `contamination` fraction of the training rows, or the `'control-limit'` at `confidence`. */
  readonly threshold: 'contamination' | 'control-limit'
  /** The fraction of training rows flagged for `threshold: 'contamination'`. */
  readonly contamination: number
  /** The confidence of the control limits (default 0.99). */
  readonly confidence: number
}

/** The fitted parameters of {@link pcaDetector}. */
export type PcaDetectorParams = {
  readonly mean: number[]
  /** The kept axes, `[k][d]`. */
  readonly components: number[][]
  /** The variances along the kept axes (the eigenvalues of the sample covariance). */
  readonly variances: number[]
  /** The variances along the discarded axes of the training data. */
  readonly residualVariances: number[]
  /** The control limits at `confidence`: Jackson and Mudholkar's for Q, the F-distribution one for T-squared. */
  readonly limits: { readonly q: number; readonly t2: number }
  readonly statistic: PcaStatistic
  readonly threshold: number
}

/** What a fitted PCA detector offers beyond the outlier verbs. */
export interface PcaDetectorVerbs extends OutlierVerbs {
  /** Both statistics for each row: the squared residual `q` and Hotelling's `t2`. */
  readonly statistics: (x: TensorLike) => { readonly q: Tensor; readonly t2: Tensor }
  /** The squared residual of each feature, `[m, d]`: the terms of Q, which say which measurement broke the pattern. */
  readonly contributions: (x: TensorLike) => Tensor
  /** The rows projected on the kept axes and back, `[m, d]`. */
  readonly reconstruct: (x: TensorLike) => Tensor
}

const WHO = 'pcaDetector'

/**
 * Jackson and Mudholkar's (1979) control limit of the squared prediction error from the eigenvalues of the discarded
 * directions: with theta_i the sum of their i-th powers and h0 = 1 - 2 theta_1 theta_3 / (3 theta_2^2), the limit is
 * theta_1 [c sqrt(2 theta_2 h0^2) / theta_1 + 1 + theta_2 h0 (h0 - 1) / theta_1^2]^(1 / h0) with c the normal quantile.
 *
 * @param residualVariances - The variances along the discarded directions.
 * @param confidence - The confidence level (default 0.99).
 * @returns The limit, 0 when nothing is discarded.
 * @throws OmaiError with code `value` for a confidence outside (0, 1).
 * @index function Jackson-Mudholkar control limit for PCA squared prediction error.
 * @example
 * ```ts
 * import { jacksonMudholkarLimit } from 'omai-engine/anomaly'
 * // One discarded direction of variance 1: Q is chi-square with one degree of freedom, whose 95% point is 3.84.
 * Math.round(jacksonMudholkarLimit([1], 0.95) * 100) / 100 // => 3.75
 * ```
 */
export function jacksonMudholkarLimit(residualVariances: TensorLike, confidence: number = 0.99): number {
  const residualVariancesFlat = toVector(residualVariances, 'jacksonMudholkarLimit')
  if (!(confidence > 0 && confidence < 1))
    throw new OmaiError('value', `${WHO}: confidence must be in (0, 1), got ${confidence}`)
  const theta = [1, 2, 3].map((i) => residualVariancesFlat.reduce((acc, v) => acc + v ** i, 0)) as [
    number,
    number,
    number,
  ]
  if (!(theta[0] > 0)) return 0
  const h0 = 1 - (2 * theta[0] * theta[2]) / (3 * theta[1] ** 2)
  const c = item(ndtri(confidence)) as number
  const inner = (c * Math.sqrt(2 * theta[1] * h0 * h0)) / theta[0] + 1 + (theta[1] * h0 * (h0 - 1)) / theta[0] ** 2
  return theta[0] * Math.max(inner, 0) ** (1 / h0)
}

/**
 * Hotelling's T-squared control limit for a new observation: k (n^2 - 1) / (n (n - k)) times the F quantile at the
 * confidence, with k components fitted on n rows.
 *
 * @param k - The components kept.
 * @param n - The training rows.
 * @param confidence - The confidence level (default 0.99).
 * @returns The limit.
 * @throws OmaiError with code `value` unless 1 <= k < n, or for a confidence outside (0, 1).
 * @index function Hotelling T-squared control limit for a new observation.
 * @example
 * ```ts
 * import { hotellingLimit } from 'omai-engine/anomaly'
 * Math.round(hotellingLimit(2, 100, 0.95) * 1000) / 1000 // => 6.304
 * ```
 */
export function hotellingLimit(k: number, n: number, confidence: number = 0.99): number {
  if (!(confidence > 0 && confidence < 1))
    throw new OmaiError('value', `${WHO}: confidence must be in (0, 1), got ${confidence}`)
  if (!(Number.isInteger(k) && k >= 1 && k < n))
    throw new OmaiError('value', `${WHO}: needs 1 <= components < rows, got ${k} and ${n}`)
  return ((k * (n * n - 1)) / (n * (n - k))) * (item(fDistribution(k, n - k).ppf(confidence)) as number)
}

/**
 * The large-sample limit of Hotelling's T-squared: the chi-square quantile with k degrees of freedom, which
 * {@link hotellingLimit} tends to as the training rows grow.
 *
 * @param k - The components kept.
 * @param confidence - The confidence level (default 0.99).
 * @returns The limit.
 * @throws OmaiError with code `value` for a confidence outside (0, 1).
 * @index function Chi-square limit of Hotelling's T-squared for large samples.
 * @example
 * ```ts
 * import { hotellingChiSquareLimit } from 'omai-engine/anomaly'
 * Math.round(hotellingChiSquareLimit(2, 0.95) * 1000) / 1000 // => 5.991
 * ```
 */
export function hotellingChiSquareLimit(k: number, confidence: number = 0.99): number {
  if (!(confidence > 0 && confidence < 1))
    throw new OmaiError('value', `${WHO}: confidence must be in (0, 1), got ${confidence}`)
  return item(chi2(k).ppf(confidence)) as number
}

/**
 * Box's (1954) limit of the squared prediction error: Q is matched in mean and variance by g times a chi-square with
 * h degrees of freedom, with g = theta_2 / theta_1 and h = theta_1^2 / theta_2 over the eigenvalues of the discarded
 * directions.
 *
 * @param residualVariances - The variances along the discarded directions.
 * @param confidence - The confidence level (default 0.99).
 * @returns The limit, 0 when nothing is discarded.
 * @throws OmaiError with code `value` for a confidence outside (0, 1).
 * @index function Box's scaled chi-square limit of the squared prediction error.
 * @example
 * ```ts
 * import { boxLimit } from 'omai-engine/anomaly'
 * // One discarded direction of variance 1: exactly the chi-square with one degree of freedom.
 * Math.round(boxLimit([1], 0.95) * 100) / 100 // => 3.84
 * ```
 */
export function boxLimit(residualVariances: TensorLike, confidence: number = 0.99): number {
  const residualVariancesFlat = toVector(residualVariances, 'boxLimit')
  if (!(confidence > 0 && confidence < 1))
    throw new OmaiError('value', `${WHO}: confidence must be in (0, 1), got ${confidence}`)
  const [first = 0, second = 0] = [1, 2].map((i) => residualVariancesFlat.reduce((acc, v) => acc + v ** i, 0))
  if (!(first > 0)) return 0
  return (second / first) * (item(chi2(first ** 2 / second).ppf(confidence)) as number)
}

/** The statistics of rows under fitted parameters: tensor operations on the centred rows and the kept axes. */
function statisticsOf(
  p: PcaDetectorParams,
  x: TensorLike,
  who: string,
): { q: Tensor; t2: Tensor; residual: Tensor; fitted: Tensor; projections: Tensor } {
  const view = matrixView(x, who, { nFeatures: p.mean.length })
  const rows = fromStorage(view.data, [view.n, view.d], 'float64')
  const centred = sub(rows, asTensor(p.mean))
  const axes = asTensor(p.components)
  const scores = matmul(centred, swapaxes(axes, 0, 1))
  const projected = matmul(scores, axes)
  const residual = sub(centred, projected)
  return {
    q: sum(mul(residual, residual), 1) as Tensor,
    t2: sum(div(mul(scores, scores), asTensor(p.variances)), 1) as Tensor,
    residual: residual as Tensor,
    fitted: projected as Tensor,
    projections: scores as Tensor,
  }
}

/** The number of components: the count itself, or the fewest whose variances reach the fraction of the total. */
function componentsFor(variances: readonly number[], request: number): number {
  if (request >= 1) return request
  const total = variances.reduce((acc, v) => acc + v, 0)
  const cumulative = Array.from(toFlat(cumsum(asTensor(variances))))
  const index = cumulative.findIndex((c) => c / total >= request)
  return index < 0 ? variances.length : index + 1
}

/** The score of each row from its two statistics. */
function combined(p: PcaDetectorParams, q: Tensor, t2: Tensor): number[] {
  if (p.statistic === 'q') return Array.from(toFlat(q))
  if (p.statistic === 't2') return Array.from(toFlat(t2))
  return Array.from(toFlat(maximum(div(q, Math.max(p.limits.q, 1e-300)), div(t2, p.limits.t2))))
}

function scoresOf(p: PcaDetectorParams, x: TensorLike): number[] {
  const { q, t2 } = statisticsOf(p, x, WHO)
  return combined(p, q, t2)
}

/** `pcaDetector` on the observable base. */
export type PcaDetectorModel = ObservableDirectEstimator<
  PcaDetectorHyper,
  DirectValue<PcaDetectorParams, PcaDetectorVerbs>,
  OutlierAnswers,
  NoChannels,
  PcaDetectorPredictChannels
>

/** The query chain of the detector: the projection onto the kept axes, the residual and the two statistics. */
function pcaChain(p: PcaDetectorParams): Chain<OutlierAnswers, PcaDetectorPredictChannels> {
  return (x, step) => {
    const found = step('statistics', () => statisticsOf(p, x, WHO))
    const scores = step('score', () => combined(p, found().q, found().t2))
    return {
      answers: outlierAnswers(step, scores, p.threshold),
      channels: {
        'query/projections': step('query/projections', () => found().projections as Tensor<'float64'>),
        'query/reconstruction': step(
          'query/reconstruction',
          () => add(found().fitted, asTensor(p.mean)) as Tensor<'float64'>,
        ),
        'query/contributions': step(
          'query/contributions',
          () => mul(found().residual, found().residual) as Tensor<'float64'>,
        ),
        'query/q': step('query/q', () => found().q as Tensor<'float64'>),
        'query/t2': step('query/t2', () => found().t2 as Tensor<'float64'>),
      },
    }
  }
}

/**
 * The principal-component anomaly detector: fit PCA to the training rows, score a row by the squared reconstruction
 * residual Q (rows off the main subspace), Hotelling's T-squared (rows far out within it) or whichever exceeds its control
 * limit more, and flag against the contamination fraction or the control limit at the stated confidence. Q and T-squared
 * catch different anomalies: a measurement that breaks the correlation structure raises Q, one that is merely extreme
 * along the usual directions raises T-squared.
 *
 * @param hyper - `nComponents` (a count or a variance fraction, default 0.95), `statistic`, `threshold`, `contamination`, `confidence`.
 * @returns The estimator; a fitted value has `scoreSamples`, `decisionFunction`, `predict` (-1 outlier, 1 inlier), `statistics`, `contributions` and `reconstruct`.
 * @throws OmaiError with code `value` for a contamination or confidence out of range, or components that leave nothing to project on.
 * @reference J. E. Jackson and G. S. Mudholkar, Control procedures for residuals associated with principal component analysis, Technometrics 21 (1979).
 * @index estimator PCA anomaly detector: reconstruction residual and Hotelling T-squared with control limits.
 * @example
 * ```ts
 * import { pcaDetector } from 'omai-engine/anomaly'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[0, 0.1], [1, 0.9], [2, 2.1], [3, 2.9], [4, 4.1], [5, 4.9]]
 * const f = pcaDetector({ nComponents: 1, statistic: 'q' }).fit({ x })
 * toArray(f.predict([[2.5, 2.5], [2.5, -2.5]])) // => [1, -1]
 * ```
 */
export function pcaDetector(hyper: Partial<PcaDetectorHyper> = {}): PcaDetectorModel {
  checkOptions('pca-detector', hyper, {
    nComponents: 'number',
    statistic: ['q', 't2', 'both'],
    threshold: ['contamination', 'control-limit'],
    contamination: 'number',
    confidence: 'number',
  })
  const full: PcaDetectorHyper = {
    nComponents: hyper.nComponents ?? 0.95,
    statistic: hyper.statistic ?? 'q',
    threshold: hyper.threshold ?? 'contamination',
    contamination: hyper.contamination ?? 0.1,
    confidence: hyper.confidence ?? 0.99,
  }
  if (!(full.contamination > 0 && full.contamination < 1))
    throw new OmaiError('value', `${WHO}: contamination must be in (0, 1), got ${full.contamination}`)
  if (!(full.confidence > 0 && full.confidence < 1))
    throw new OmaiError('value', `${WHO}: confidence must be in (0, 1), got ${full.confidence}`)
  if (!['q', 't2', 'both'].includes(full.statistic))
    throw new OmaiError('value', `${WHO}: statistic must be 'q', 't2' or 'both', got ${full.statistic}`)
  return observableEstimator<
    PcaDetectorHyper,
    PcaDetectorParams,
    PcaDetectorVerbs,
    OutlierAnswers,
    NoChannels,
    PcaDetectorPredictChannels
  >(
    {
      name: 'pca-detector',
      kind: 'outlier',
      defaults: full,
      channels: { fit: NO_CHANNELS, predict: PCA_DETECTOR_PREDICT },
      hyperSpace: (h) =>
        dict({
          ...(h.nComponents < 1
            ? { nComponents: real(0.5, 0.999, { default: h.nComponents, label: 'variance explained' }) }
            : {}),
          contamination: real(0.01, 0.5, { default: h.contamination }),
        }),
      fit: (data: LearnData, h): PcaDetectorParams => {
        // A closed form, in one call.

        const view = matrixView(data.x, WHO, { minSamples: 3 })
        const { n, d } = view
        // The principal axes and the variances along them are the thin SVD of the centred rows (this domain cannot import
        // `decomposition`, which reaches it through `datasets` and `covariance`; the tests check the result against `pca`).
        const rows = fromStorage(view.data, [n, d], 'float64')
        const centre = mean(rows, 0)
        const { s, vh } = svd(sub(rows, centre))
        const variances = Array.from(toFlat(div(mul(s, s), n - 1)))
        // Each axis is signed so that its largest loading is positive, as `pca` signs its components.
        const lead = takeAlongAxis(vh, expandDims(argmax(abs(vh), 1), 1), 1)
        const axes = mul(vh, where(less(lead, 0), -1, 1))
        const decomposition = { mean: Array.from(toFlat(centre)), components: toArray(axes) as number[][] }
        const k = componentsFor(variances, h.nComponents)
        if (!(Number.isInteger(k) && k >= 1 && k <= Math.min(n - 1, d)))
          throw new OmaiError(
            'value',
            `${WHO}: nComponents must be between 1 and ${Math.min(n - 1, d)}, got ${h.nComponents}`,
          )
        const params: PcaDetectorParams = {
          mean: decomposition.mean,
          components: decomposition.components.slice(0, k),
          variances: variances.slice(0, k),
          residualVariances: variances.slice(k),
          limits: {
            q: jacksonMudholkarLimit(variances.slice(k), h.confidence),
            t2: hotellingLimit(k, n, h.confidence),
          },
          statistic: h.statistic,
          threshold: 0,
        }
        if (h.statistic !== 't2' && h.threshold === 'control-limit' && !(params.limits.q > 0))
          throw new OmaiError(
            'value',
            `${WHO}: nothing is discarded, so Q has no control limit (keep fewer components)`,
          )
        const threshold =
          h.threshold === 'control-limit'
            ? h.statistic === 'q'
              ? params.limits.q
              : h.statistic === 't2'
                ? params.limits.t2
                : 1
            : contaminationThreshold(scoresOf(params, data.x), h.contamination)
        return { ...params, threshold }
      },
      chain: pcaChain,
      verbs: (p, _h, query): PcaDetectorVerbs => ({
        ...chainVerbs(query, p.threshold, p.mean.length),
        statistics: (x) => {
          const { channels } = query(x)
          return { q: channels['query/q'](), t2: channels['query/t2']() }
        },
        contributions: (x) => query(x).channels['query/contributions'](),
        reconstruct: (x) => query(x).channels['query/reconstruction'](),
      }),
    },
    full,
  )
}
