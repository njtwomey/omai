/**
 * POET, principal orthogonal complement thresholding (Fan, Liao and Mincheva 2013), the covariance estimator for
 * approximate factor models: the leading principal components of the sample covariance are kept as the low-rank factor part
 * and the residual covariance is thresholded entry by entry on the correlation scale, so that a dense, strongly correlated
 * covariance (one market factor moves every asset) is estimated by a few eigencomponents plus a sparse remainder. The
 * number of factors is given or chosen by the eigenvalue-ratio rule of Ahn and Horenstein (2013) or the information
 * criterion of Bai and Ng (2002). `poetEstimator` fits it on the iterative base beside the other covariance estimators.
 */

import { OmaiError } from '../base/index.ts'
import { type LearnData, observable } from '../learn/index.ts'
import { linalg } from '../numerics/index.ts'
import { bool, choice, dict, int, real } from '../space/index.ts'
import {
  add,
  asTensor,
  fromStorage,
  item,
  matmul,
  sub,
  type TensorLike,
  toArray,
  transpose,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { covarianceChain } from './_chains.ts'
import { moments, type Rows } from './_matrix.ts'
import {
  type CovarianceModel,
  MAHALANOBIS_PREDICT,
  type MahalanobisAnswers,
  type MahalanobisPredictChannels,
  POET_FIT,
  type PoetFitChannels,
} from './channels.ts'
import { regulariseCovariance } from './regularise.ts'
import { type CovarianceParams, type CovarianceVerbs, covarianceVerbs, mahalanobisRecord } from './shrinkage.ts'
import { eigenSpectrum } from './spectral.ts'

/** How the number of factors is chosen. */
export type FactorSelection = 'eigenvalue-ratio' | 'ic'

/** Options of {@link poetCovariance}. */
export interface PoetOptions {
  /** The number of factors, or a rule: `'eigenvalue-ratio'` (default) or `'ic'`. */
  readonly factors?: number | FactorSelection
  /** The most factors a rule may choose (default half of min(n, p), at least 1). */
  readonly maxFactors?: number
  /**
   * The threshold on the correlation scale of the residual covariance (an off-diagonal residual correlation of at most this
   * becomes zero, for the hard rule). Default `constant` times 1 / sqrt(p) + sqrt(log p / n).
   */
  readonly threshold?: number
  /** The constant of the default threshold (default 0.5). */
  readonly constant?: number
  /** The thresholding rule of the residual (default `'soft'`). */
  readonly rule?: 'soft' | 'hard' | 'adaptive' | 'scad'
  /** Take the input to be a covariance matrix `[p, p]` rather than data `[n, p]`; `n` is then needed. */
  readonly covariance?: boolean
  /** The sample size behind a covariance input. */
  readonly n?: number
  /** Whether the data are already centred (default false). */
  readonly assumeCentered?: boolean
}

/** A POET estimate. */
export interface Poet {
  /** The estimate: the factor part plus the thresholded residual `[p, p]`. */
  readonly covariance: Value
  /** The factor loadings sqrt(lambda_k) v_k as columns `[p, K]`, so that the factor part is B B^T. */
  readonly loadings: Value
  /** The thresholded residual covariance `[p, p]`. */
  readonly residual: Value
  /** The number of factors K. */
  readonly factors: number
  /** The eigenvalues of the sample covariance, descending. */
  readonly eigenvalues: number[]
  /** The threshold used on the correlation scale. */
  readonly threshold: number
}

/** The number of factors by the eigenvalue-ratio rule: the k up to kmax with the largest lambda_k / lambda_(k+1). */
function ratioFactors(eigenvalues: readonly number[], kmax: number): number {
  let best = 1
  let bestRatio = Number.NEGATIVE_INFINITY
  for (let k = 1; k <= kmax; k++) {
    const next = eigenvalues[k] ?? 0
    const ratio = next > 0 ? (eigenvalues[k - 1] ?? 0) / next : Number.POSITIVE_INFINITY
    if (ratio > bestRatio) {
      bestRatio = ratio
      best = k
    }
  }
  return best
}

/** The number of factors by Bai and Ng's IC_p2: argmin over k of log V(k) + k (n + p) / (n p) log min(n, p). */
function informationFactors(eigenvalues: readonly number[], kmax: number, n: number): number {
  const p = eigenvalues.length
  const penalty = ((n + p) / (n * p)) * Math.log(Math.min(n, p))
  let best = 0
  let bestValue = Number.POSITIVE_INFINITY
  for (let k = 0; k <= kmax; k++) {
    let rest = 0
    for (let j = k; j < p; j++) rest += Math.max(eigenvalues[j] ?? 0, 0)
    const value = Math.log(Math.max(rest / p, 1e-300)) + k * penalty
    if (value < bestValue) {
      bestValue = value
      best = k
    }
  }
  return best
}

function poetFromCovariance(s: Rows, n: number, options: PoetOptions): Poet {
  const p = s.length
  const spectrum = eigenSpectrum(s)
  const values = spectrum.eigenvalues
  const kmax = Math.min(p - 1, Math.max(1, options.maxFactors ?? Math.floor(Math.min(n, p) / 2)))
  const wanted = options.factors ?? 'eigenvalue-ratio'
  let factors: number
  if (typeof wanted === 'number') {
    if (!Number.isInteger(wanted) || wanted < 0 || wanted >= p)
      throw new OmaiError('value', `poetCovariance: factors must be an integer in [0, ${p - 1}] (got ${wanted})`)
    factors = wanted
  } else factors = wanted === 'ic' ? informationFactors(values, kmax, n) : ratioFactors(values, kmax)
  // The loadings sqrt(lambda_k) v_k as columns, from the eigenvectors given as rows.
  const columns = new Float64Array(p * factors)
  for (let k = 0; k < factors; k++) {
    const root = Math.sqrt(Math.max(values[k] ?? 0, 0))
    for (let i = 0; i < p; i++) columns[i * factors + k] = root * (spectrum.eigenvectors[k]?.[i] ?? 0)
  }
  const loadings = fromStorage(columns, [p, factors], 'float64')
  const lowRank = factors === 0 ? sub(asTensor(s), asTensor(s)) : matmul(loadings, transpose(loadings))
  const remainder = sub(asTensor(s), lowRank)
  const threshold = options.threshold ?? (options.constant ?? 0.5) * (1 / Math.sqrt(p) + Math.sqrt(Math.log(p) / n))
  const residual = regulariseCovariance(remainder, {
    rule: options.rule ?? 'soft',
    level: threshold,
    scale: 'correlation',
  })
  return { covariance: add(lowRank, residual), loadings, residual, factors, eigenvalues: values, threshold }
}

/**
 * POET: the covariance of an approximate factor model as K principal components of the sample covariance plus the
 * thresholded residual (Fan, Liao and Mincheva 2013). The low-rank part carries the strong common factors (a market mode that
 * moves every asset), which a thresholding of the whole matrix would destroy; the residual is sparse. A threshold that is
 * too large leaves the strict factor model (a diagonal residual); zero leaves the sample covariance.
 *
 * @param x - Data `[n, p]`, or with `covariance: true` a covariance matrix `[p, p]`.
 * @param options - `factors`, `threshold`, `rule`, `maxFactors`, `covariance`, `n`.
 * @returns The estimate, its loadings, the thresholded residual and the number of factors.
 * @throws OmaiError with code `value` for fewer than three observations, an invalid number of factors, or a covariance input
 *   without `n`, and `shape` for a covariance that is not square.
 * @index function POET covariance: principal components plus a thresholded residual.
 * @example
 * ```ts
 * import { poetCovariance } from 'omai-engine/covariance'
 * const s = [[2, 1, 1], [1, 2, 1], [1, 1, 2]]
 * poetCovariance(s, { covariance: true, n: 100, factors: 1, threshold: 1 }).covariance // => [[2, 1.333333, 1.333333], [1.333333, 2, 1.333333], [1.333333, 1.333333, 2]]
 * ```
 */
export function poetCovariance(x: TensorLike, options: PoetOptions = {}): Poet {
  if (options.covariance === true) {
    const t = asTensor(x)
    if (t.shape.length !== 2 || t.shape[0] !== t.shape[1])
      throw new OmaiError('shape', 'poetCovariance: a covariance must be a square matrix')
    if (options.n === undefined)
      throw new OmaiError('value', 'poetCovariance: a covariance input needs the sample size n')
    return poetFromCovariance(toArray(t) as Rows, options.n, options)
  }
  const m = moments(x, 'poetCovariance', { assumeCentered: options.assumeCentered ?? false, minSamples: 3 })
  return poetFromCovariance(m.covariance, m.n, options)
}

/** Hyperparameters of {@link poetEstimator}. */
export interface PoetHyper {
  /** How the number of factors is chosen (default `'eigenvalue-ratio'`), or `'fixed'` at `factors`. */
  readonly selection?: FactorSelection | 'fixed'
  /** The number of factors for `selection: 'fixed'` (default 1). */
  readonly factors?: number
  /** The constant of the threshold (default 0.5). */
  readonly constant?: number
  /** The thresholding rule of the residual (default `'soft'`). */
  readonly rule?: 'soft' | 'hard' | 'adaptive' | 'scad'
  /** Whether the data are already centred (default false). */
  readonly assumeCentered?: boolean
}

/** The state of a POET fit. */
export interface PoetState {
  readonly location: number[]
  readonly covariance: number[][]
  readonly precision: number[][]
  readonly shrinkage: number
  readonly logdet: number
  readonly factors: number
  readonly threshold: number
  readonly eigenvalues: number[]
  readonly done: boolean
}

/** The fitted parameters of the POET estimator. */
export type PoetParams = CovarianceParams & {
  readonly factors: number
  readonly threshold: number
  readonly eigenvalues: number[]
}

function poetState(x: TensorLike, h: Required<PoetHyper>, done: boolean): PoetState {
  const m = moments(x, 'poetEstimator', { assumeCentered: h.assumeCentered, minSamples: 3 })
  const fit = poetFromCovariance(m.covariance, m.n, {
    factors: h.selection === 'fixed' ? h.factors : h.selection,
    constant: h.constant,
    rule: h.rule,
  })
  const covariance = toArray(fit.covariance) as number[][]
  const precision = toArray(linalg.pinv(covariance)) as number[][]
  return {
    location: m.location,
    covariance,
    precision,
    shrinkage: 0,
    logdet: item(linalg.slogdet(covariance).logabsdet),
    factors: fit.factors,
    threshold: fit.threshold,
    eigenvalues: fit.eigenvalues,
    done,
  }
}

function resolved(h: PoetHyper): Required<PoetHyper> {
  return {
    selection: h.selection ?? 'eigenvalue-ratio',
    factors: h.factors ?? 1,
    constant: h.constant ?? 0.5,
    rule: h.rule ?? 'soft',
    assumeCentered: h.assumeCentered ?? false,
  }
}

/** What {@link poetAlgorithm} writes. */
export interface PoetChannels {
  readonly factors: CountSteps
  readonly threshold: RealSteps
  readonly logdet: RealSteps
  readonly covariance: TensorSteps<'float64'>
}

/**
 * The channels of {@link poetAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { poetChannels } from 'omai-engine/covariance'
 * Object.keys(poetChannels) // => ['factors', 'threshold', 'logdet', 'covariance']
 * ```
 */
export const poetChannels: ChannelTable<PoetChannels> = {
  factors: stepChannels.integer('the number of principal components kept as factors'),
  threshold: stepChannels.real('the correlation-scale threshold of the residual covariance'),
  logdet: stepChannels.real('log-determinant of the estimated covariance matrix'),
  covariance: stepChannels.float64('the POET covariance matrix', 'd', 'd'),
}

/**
 * POET as a stepped {@link Algorithm}: one step computes the estimate and observes the number of factors, the threshold and
 * the log-determinant.
 *
 * @param x - Observations `[n, p]`.
 * @param options - The hyperparameters.
 * @returns The algorithm.
 * @index algorithm POET factor-plus-sparse covariance.
 * @example
 * ```ts
 * import { poetAlgorithm } from 'omai-engine/covariance'
 * poetAlgorithm([[1, 0, 1], [0, 1, 1], [1, 1, 0], [2, 1, 2], [1, 2, 1]]).name // => 'poet'
 * ```
 */
export function poetAlgorithm(x: TensorLike, options: PoetHyper = {}): Algorithm<PoetState, keyof PoetChannels> {
  const h = resolved(options)
  const p = moments(x, 'poetAlgorithm', { minSamples: 3 }).d
  return {
    name: 'poet',
    config: { selection: h.selection, factors: h.factors, constant: h.constant, rule: h.rule },
    schema: channels({
      metrics: {
        factors: { description: poetChannels.factors.description },
        threshold: { description: poetChannels.threshold.description },
        logdet: { description: poetChannels.logdet.description },
      },
      tensors: { covariance: { role: 'param', description: poetChannels.covariance.description, shape: ['d', 'd'] } },
    }),
    init: () => poetState(x, h, false),
    step: (s) => ({ ...s, done: true }),
    done: (s) => (s.done ? (divergedIfNotFinite(s.covariance.flat()) ?? 'completed') : undefined),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the estimate is not finite' : 'a closed form: solved in one step',
    observe: (s): ObservationOf<PoetChannels> => ({
      metrics: {
        factors: s.factors,
        threshold: s.threshold,
        ...(Number.isFinite(s.logdet) ? { logdet: s.logdet } : {}),
      },
      tensors: { covariance: { role: 'param', value: s.covariance.flat(), shape: [p, p] } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as PoetState,
  }
}

/**
 * The POET estimator on the iterative base, as a covariance estimator: location, covariance, precision (pseudo-inverse),
 * `mahalanobis` and `score`, with the number of factors and the threshold in its parameters.
 *
 * @param hyper - The factor selection, threshold constant and residual rule.
 * @returns The iterative estimator.
 * @index estimator POET covariance estimator for approximate factor models.
 * @example
 * ```ts
 * import { poetEstimator } from 'omai-engine/covariance'
 * poetEstimator({ selection: 'fixed', factors: 1 }).fit({ x: [[1, 0, 1], [0, 1, 1], [1, 1, 0], [2, 1, 2], [1, 2, 1]] }).params.factors // => 1
 * ```
 */
export function poetEstimator(
  hyper: PoetHyper = {},
): CovarianceModel<Required<PoetHyper>, PoetState, PoetParams, CovarianceVerbs, PoetFitChannels> {
  return observable<
    Required<PoetHyper>,
    PoetState,
    PoetParams,
    CovarianceVerbs,
    never,
    MahalanobisAnswers,
    PoetFitChannels,
    MahalanobisPredictChannels
  >({
    name: 'poet',
    kind: 'density',
    defaults: resolved(hyper),
    hyperSpace: (h) =>
      dict({
        selection: choice(['eigenvalue-ratio', 'ic', 'fixed'] as const, {
          label: 'factors',
          description:
            'How many principal components are kept as factors: by the eigenvalue ratio, by an information criterion, or fixed.',
          default: h.selection,
        }),
        factors: int(0, 20, {
          label: 'fixed factors',
          description: 'The number of factors when the selection is fixed.',
          default: h.factors,
        }),
        constant: real(0, 2, {
          label: 'threshold constant',
          description: 'The residual threshold is this constant times 1 / sqrt(p) + sqrt(log p / n).',
          default: h.constant,
        }),
        rule: choice(['soft', 'hard', 'adaptive', 'scad'] as const, {
          label: 'threshold rule',
          description: 'How the residual entries are shrunk.',
          default: h.rule,
        }),
        assumeCentered: bool({
          label: 'assume centred',
          description: 'Treat the data as already centred (do not subtract the mean).',
          default: h.assumeCentered,
        }),
      }),
    algorithm: (data, h) => poetAlgorithm(data.x, h),
    maxSteps: () => 1,
    params: (s) => ({
      location: s.location,
      covariance: s.covariance,
      precision: s.precision,
      shrinkage: s.shrinkage,
      factors: s.factors,
      threshold: s.threshold,
      eigenvalues: s.eigenvalues,
    }),
    channels: { fit: POET_FIT, predict: MAHALANOBIS_PREDICT },
    chain: covarianceChain,
    verbs: covarianceVerbs,
    records: (s, data: LearnData) => [
      mahalanobisRecord('poet', data.x, {
        location: s.location,
        covariance: s.covariance,
        precision: s.precision,
        shrinkage: 0,
      }),
    ],
  })
}
