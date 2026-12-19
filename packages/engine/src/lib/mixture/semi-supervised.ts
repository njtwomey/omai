/**
 * The semi-supervised Gaussian mixture (Nigam et al. 2000; Zhu and Goldberg 2009, chapter 3): one Gaussian per class,
 * fitted by expectation-maximisation on labelled and unlabelled rows together. A labelled row belongs wholly to its
 * class; an unlabelled row (label -1) is shared among the classes by their posterior, with weight `unlabelledWeight`.
 * It starts from the fit of the labelled rows alone, so each step shows what the unlabelled rows change, for better when
 * the classes are Gaussian clumps and for worse when they are not.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type ObservableEstimator,
  observable,
} from '../estimator/bases/observable.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { classifierFromScores, type ScoreClassifierVerbs, scoredAnswers } from '../estimator/scored.ts'
import { type MatrixView, matrixView, targetVector } from '../estimator/validation.ts'
import { isUnlabelled, UNLABELLED, unlabelledMask } from '../learn/semi-supervised.ts'
import { choice, dict, real } from '../space/index.ts'
import {
  argmax,
  asTensor,
  div,
  exp,
  fromStorage,
  greaterEqual,
  item,
  logsumexp,
  maximum,
  mul,
  oneHot,
  reshape,
  searchsorted,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  takeAlongAxis,
  toArray,
  toFlat,
  unique,
  where,
} from '../tensor/index.ts'
import { type Algorithm, channelSchema, divergedIfNotFinite, type ObservationOf } from '../trace/index.ts'
import {
  type GaussianEmChannels,
  gaussianEmChannels,
  MIXTURE_PREDICT,
  type MixturePredictChannels,
  SEMI_SUPERVISED_FIT,
  type SemiSupervisedFitChannels,
} from './channels.ts'
import {
  type CovarianceType,
  componentLogDensities,
  type GaussianEmState,
  gaussianMStep,
  type MixtureParameters,
} from './gaussian.ts'

/** Options of {@link semiSupervisedEmAlgorithm}. */
export interface SemiSupervisedEmOptions {
  /** The target value that marks an unlabelled row (default -1); NaN always marks one. Give NaN when -1 is a class. */
  readonly unlabelled?: number
  readonly covarianceType?: CovarianceType
  /** Added to every covariance diagonal (default 1e-6). */
  readonly regCovar?: number
  /** The weight of an unlabelled row against a labelled one (default 1; 0 is the supervised fit). */
  readonly unlabelledWeight?: number
  /** Stop when the objective moves by less (default 1e-6). */
  readonly tol?: number
}

/** The rows as points and class indices `[n]` (-1 for unlabelled), and the class labels in increasing order. */
function partial(
  x: TensorLike,
  y: TensorLike,
  who: string,
  marker: number,
): { readonly m: MatrixView; readonly labels: Tensor; readonly classes: number[] } {
  const m = matrixView(x, who)
  const given = reshape(asTensor(y, 'float64'), [-1]) as Tensor
  const unknown = unlabelledMask(given, marker)
  // The labelled targets must be finite (an unlabelled row may be NaN); the count is checked with them.
  const raw = asTensor(targetVector(where(unknown, 0, given), who, m.n), 'float64') as Tensor
  const classes = toFlat(unique(where(unknown, Number.NaN, raw)).values).filter((v) => !Number.isNaN(v))
  if (classes.length < 2)
    throw new OmaiError('value', `${who}: needs labelled rows of two classes or more (label ${marker}: none)`)
  return { m, labels: where(unknown, -1, searchsorted(asTensor(classes), raw)) as Tensor, classes }
}

/**
 * EM for the semi-supervised Gaussian mixture as a traced {@link Algorithm}. Component `k` is the `k`-th class in
 * increasing order of its label. The objective, which no step lowers (without regularisation), is the log likelihood per
 * unit of weight: the joint density of a labelled row and its class, and the density of an unlabelled row times
 * `unlabelledWeight`.
 *
 * @param x - Points `[n, d]`.
 * @param y - A class label per row, -1 where unknown.
 * @param options - The covariance type, regularisation, the unlabelled weight and the tolerance.
 * @returns The algorithm; its state is a Gaussian EM state.
 * @throws OmaiError `value` unless two classes or more have labelled rows.
 * @index algorithm EM for a Gaussian mixture with some rows labelled.
 * @example
 * ```ts
 * import { semiSupervisedEmAlgorithm } from 'omai-engine/mixture'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [2], [3], [10], [11], [12], [13]]
 * const end = runAlgorithm(semiSupervisedEmAlgorithm(x, [0, -1, -1, -1, 1, -1, -1, -1], { regCovar: 0.1 }), { maxSteps: 50 })
 * end.state.means.map((v) => Number(v[0]?.toFixed(1))) // => [1.5, 11.5]
 * ```
 */
export function semiSupervisedEmAlgorithm(
  x: TensorLike,
  y: TensorLike,
  options: SemiSupervisedEmOptions = {},
): Algorithm<GaussianEmState, keyof GaussianEmChannels> {
  const { m, labels, classes } = partial(x, y, 'semiSupervisedEm', options.unlabelled ?? UNLABELLED)
  const type = options.covarianceType ?? 'full'
  const reg = options.regCovar ?? 1e-6
  const alpha = options.unlabelledWeight ?? 1
  const tol = options.tol ?? 1e-6
  if (!(alpha >= 0)) throw new OmaiError('value', `semiSupervisedEm: unlabelledWeight must be 0 or more, got ${alpha}`)
  const K = classes.length
  const n = m.n
  const known = reshape(greaterEqual(labels, 0), [n, 1])
  // Each labelled row's class as an indicator row (an unlabelled row's is never read).
  const own = reshape(maximum(labels, 0), [n, 1])
  const hot = mul(oneHot(maximum(labels, 0), K), where(known, 1, 0))
  const total = item(sum(where(known, 1, alpha)))
  /** The parameters from the responsibilities, an unlabelled row counting `weight` of a labelled one. */
  const mStep = (resp: TensorLike, weight: number): MixtureParameters => {
    const p = gaussianMStep(m, mul(resp, where(known, 1, weight)), type, reg)
    return { ...p, weights: toFlat(div(p.weights, sum(p.weights))) }
  }
  /** Responsibilities (labelled rows clamped to their class) and the objective under the parameters. */
  const eStep = (p: MixtureParameters): { readonly resp: Tensor; readonly objective: number } => {
    const joint = asTensor(componentLogDensities(x, p.weights, p.means, p.covariances))
    const logNorm = logsumexp(joint, 1, true)
    const objective = item(sum(where(known, takeAlongAxis(joint, own, 1), mul(logNorm, alpha))))
    return { resp: where(known, hot, exp(sub(joint, logNorm))) as Tensor, objective: objective / total }
  }
  return {
    name: 'semi-supervised-em',
    config: { covarianceType: type, regCovar: reg, unlabelledWeight: alpha, tol, k: K },
    schema: channelSchema(gaussianEmChannels),
    init: () => {
      // The fit of the labelled rows alone: unlabelled rows have no responsibility yet.
      const start = mStep(hot, 0)
      const resp = toArray(eStep(start).resp) as number[][]
      return { ...start, logLikelihood: -Number.MAX_VALUE, change: Number.MAX_VALUE, resp }
    },
    step: (s) => {
      const { resp, objective } = eStep(s)
      return {
        ...mStep(resp, alpha),
        logLikelihood: objective,
        change: s.logLikelihood === -Number.MAX_VALUE ? Number.MAX_VALUE : Math.abs(objective - s.logLikelihood),
        resp: toArray(resp) as number[][],
      }
    },
    done: (s) => divergedIfNotFinite(s.logLikelihood) ?? (s.change < tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'diverged' ? 'the log likelihood is not finite' : `the objective moved ${s.change}, below tol ${tol}`,
    observe: (s): ObservationOf<GaussianEmChannels> => ({
      metrics:
        s.logLikelihood === -Number.MAX_VALUE
          ? {}
          : { logLikelihood: s.logLikelihood, ...(s.change === Number.MAX_VALUE ? {} : { change: s.change }) },
      tensors: {
        responsibilities: { role: 'state', value: s.resp.flat(), shape: [m.n, K] },
        means: { role: 'param', value: s.means.flat(), shape: [K, m.d] },
        weights: { role: 'param', value: s.weights, shape: [K] },
        covariances: { role: 'param', value: s.covariances.flat(2), shape: [K, m.d, m.d] },
      },
    }),
  }
}

/** The hyperparameters of {@link semiSupervisedMixture}. */
export interface SemiSupervisedMixtureHyper {
  /** The target value that marks an unlabelled row (default -1); NaN always marks one. Give NaN when -1 is a class. */
  readonly unlabelled: number
  readonly covarianceType: CovarianceType
  readonly regCovar: number
  readonly unlabelledWeight: number
  readonly tol: number
  readonly maxIterations: number
}

/** The fitted parameters of {@link semiSupervisedMixture}. */
export type SemiSupervisedMixtureParams = {
  readonly classes: number[]
  readonly weights: number[]
  readonly means: number[][]
  readonly covariances: number[][][]
  readonly logLikelihood: number
  /** The class of every training row: the given one, or the most probable where it was unknown. */
  readonly transduction: number[]
}

/** The verbs of a fitted semi-supervised mixture. */
export type SemiSupervisedMixtureVerbs = ScoreClassifierVerbs & { readonly transduction: readonly number[] }

/** The log joint of each row and class, `[n, K]`. */
function logJointOf(p: SemiSupervisedMixtureParams, m: MatrixView): Tensor<'float64'> {
  const x = fromStorage(m.data as Float64Array<ArrayBuffer>, [m.n, m.d], 'float64')
  return asTensor(componentLogDensities(x, p.weights, p.means, p.covariances)) as Tensor<'float64'>
}

function chainOf(p: SemiSupervisedMixtureParams): Chain<ClassifierAnswers, MixturePredictChannels> {
  const d = p.means[0]?.length ?? 0
  return (x, step) => {
    const rows = step('rows', () => matrixView(x, 'semiSupervisedMixture', { nFeatures: d }))
    const joint = step('scores', () => logJointOf(p, rows()))
    return {
      answers: scoredAnswers(p.classes, step, joint),
      channels: { 'query/logJoint': step('query/logJoint', () => joint()) },
    }
  }
}

/** The estimator {@link semiSupervisedMixture}. */
export type SemiSupervisedMixtureEstimator = ObservableEstimator<
  SemiSupervisedMixtureHyper,
  GaussianEmState,
  SemiSupervisedMixtureParams,
  SemiSupervisedMixtureVerbs,
  never,
  ClassifierAnswers,
  SemiSupervisedFitChannels,
  MixturePredictChannels
>

/**
 * A classifier with one Gaussian per class, fitted on labelled and unlabelled rows together (label -1 where unknown). With
 * no unlabelled rows, or `unlabelledWeight` 0, it is quadratic discriminant analysis with maximum-likelihood covariances
 * (linear discriminant analysis with `covarianceType: 'tied'`). With only a few labelled rows per class prefer `tied` or
 * `diag`: a full covariance started from a handful of rows is nearly flat, and EM can let one class swallow the other.
 *
 * @index estimator Gaussian classifier learning from labelled and unlabelled rows by EM.
 * @example
 * ```ts
 * import { semiSupervisedMixture } from 'omai-engine/mixture'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [2], [3], [10], [11], [12], [13]]
 * const f = semiSupervisedMixture().fit({ x, y: [0, -1, 0, -1, 1, -1, 1, -1] })
 * f.transduction // => [0, 0, 0, 0, 1, 1, 1, 1]
 * toFlat(f.predict([[4], [9]])) // => [0, 1]
 * ```
 */
export const semiSupervisedMixture: EstimatorFactory<SemiSupervisedMixtureEstimator> = estimatorFactory(
  observable<
    SemiSupervisedMixtureHyper,
    GaussianEmState,
    SemiSupervisedMixtureParams,
    SemiSupervisedMixtureVerbs,
    never,
    ClassifierAnswers,
    SemiSupervisedFitChannels,
    MixturePredictChannels
  >({
    name: 'mixture/semiSupervised',
    kind: 'classifier',
    channels: { fit: SEMI_SUPERVISED_FIT, predict: MIXTURE_PREDICT },
    chain: chainOf,
    defaults: {
      unlabelled: UNLABELLED,
      covarianceType: 'full',
      regCovar: 1e-6,
      unlabelledWeight: 1,
      tol: 1e-6,
      maxIterations: 200,
    },
    hyperSpace: (h) =>
      dict({
        covarianceType: choice(['full', 'tied', 'diag', 'spherical'] as const, { default: h.covarianceType }),
        unlabelledWeight: real(0, Math.max(1, h.unlabelledWeight), {
          default: h.unlabelledWeight,
          label: 'weight of an unlabelled row',
        }),
      }),
    algorithm: (data, h) =>
      semiSupervisedEmAlgorithm(data.x, data.y ?? [], {
        unlabelled: h.unlabelled,
        covarianceType: h.covarianceType,
        regCovar: h.regCovar,
        unlabelledWeight: h.unlabelledWeight,
        tol: h.tol,
      }),
    maxSteps: (h) => h.maxIterations,
    params: (s, data, h) => {
      const { labels, classes } = partial(data.x, data.y ?? [], 'semiSupervisedMixture', h.unlabelled)
      const best = where(greaterEqual(labels, 0), labels, argmax(s.resp, 1))
      return {
        classes,
        weights: s.weights,
        means: s.means,
        covariances: s.covariances,
        logLikelihood: s.logLikelihood,
        transduction: toFlat(take(asTensor(classes), best)),
      }
    },
    verbs: (p) => ({
      ...classifierFromScores(p.classes, p.means[0]?.length ?? 0, (m) => logJointOf(p, m), 'semiSupervisedMixture'),
      transduction: p.transduction,
    }),
  }),
  {
    unlabelled: 'number',
    covarianceType: ['full', 'tied', 'diag', 'spherical'],
    regCovar: 'number',
    unlabelledWeight: 'number',
    tol: 'number',
    maxIterations: 'number',
  },
)
