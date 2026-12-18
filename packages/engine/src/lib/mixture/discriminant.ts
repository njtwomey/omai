/**
 * Mixture discriminant analysis (Hastie and Tibshirani 1996): each class is a mixture of Gaussian subclasses, so a
 * class can have several clumps and the boundaries between classes can bend. By default every subclass of every class
 * shares one covariance, which with one subclass per class is linear discriminant analysis. It is fitted by
 * expectation-maximisation in which a row's responsibility is spread over the subclasses of its own class only; one
 * step is one round, so the subclasses can be watched settling.
 */

import { OmaiError } from '../base/index.ts'
import { classifierFromScores, type ScoreClassifierVerbs, scoredAnswers } from '../learn/_classify.ts'
import { type Chain, type ClassifierAnswers, type ObservableEstimator, observable } from '../learn/bases/observable.ts'
import { encodeLabels, type MatrixView, matrixView, rowsOf } from '../learn/validation.ts'
import { foldIn, type Key } from '../random/index.ts'
import { choice, dict, int } from '../space/index.ts'
import {
  arange,
  asTensor,
  concat,
  div,
  equal,
  exp,
  floorDiv,
  fromStorage,
  item,
  logsumexp,
  mean,
  mul,
  nonzero,
  oneHot,
  reshape,
  scatter,
  slice,
  softmax,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import {
  MIXTURE_DISCRIMINANT_FIT,
  MIXTURE_DISCRIMINANT_PREDICT,
  type MixtureDiscriminantFitChannels,
  type MixtureDiscriminantPredictChannels,
} from './channels.ts'
import { componentLogDensities, gaussianMStep, initialResponsibilities, type MixtureParameters } from './gaussian.ts'

/**
 * Which subclasses share a covariance: all of them (`'pooled'`), those of one class (`'class'`), or none
 * (`'subclass'`).
 */
export type SubclassCovariance = 'pooled' | 'class' | 'subclass'

/** Where EM starts: k-means or random responsibilities within each class, or a subclass index for every row. */
export type SubclassInit = 'kmeans' | 'random' | readonly number[]

/** Options of {@link mixtureDiscriminantAlgorithm}. */
export interface MixtureDiscriminantOptions {
  /** Subclasses per class (default 3). */
  readonly subclasses?: number
  /** Which subclasses share a covariance (default `'pooled'`). */
  readonly covariance?: SubclassCovariance
  /** Added to every covariance diagonal (default 1e-6). */
  readonly regCovar?: number
  /** The change of the mean log likelihood that ends the run (default 1e-6). */
  readonly tol?: number
  readonly init?: SubclassInit
  /** The key of the start (default the run's). */
  readonly key?: Key
}

/** The state of {@link mixtureDiscriminantAlgorithm}: component `c` is subclass `c % R` of class `floor(c / R)`. */
export interface MixtureDiscriminantState {
  /** The share of all rows of each component, `[K R]`: those of one class add to its prior. */
  readonly weights: Tensor
  /** `[K R, d]`. */
  readonly means: Tensor
  /** `[K R, d, d]`. */
  readonly covariances: Tensor
  /** `[n, K R]`, zero outside each row's own class. */
  readonly responsibilities: Tensor
  /** The mean log density per row of the row and its class together. */
  readonly logLikelihood: number
  readonly change: number
}

/** What {@link mixtureDiscriminantAlgorithm} writes. */
export interface MixtureDiscriminantChannels {
  readonly logLikelihood: RealSteps
  readonly change: RealSteps
  readonly responsibilities: TensorSteps<'float64'>
  readonly means: TensorSteps<'float64'>
  readonly weights: TensorSteps<'float64'>
  readonly covariances: TensorSteps<'float64'>
}

/**
 * The channels of {@link mixtureDiscriminantAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { mixtureDiscriminantChannels } from 'omai-engine/mixture'
 * Object.keys(mixtureDiscriminantChannels).slice(0, 2) // => ['logLikelihood', 'change']
 * ```
 */
export const mixtureDiscriminantChannels: ChannelTable<MixtureDiscriminantChannels> = {
  logLikelihood: stepChannels.real('mean log density per row of the row and its class together', 'higher'),
  change: stepChannels.real('how much the log likelihood moved this step', 'lower'),
  responsibilities: stepChannels.float64('the share of each row taken by each subclass', 'n', 'c'),
  means: stepChannels.float64('the subclass means, class by class', 'c', 'd'),
  weights: stepChannels.float64('the share of all rows in each subclass', 'c'),
  covariances: stepChannels.float64('the covariance of each subclass', 'c', 'd', 'd'),
}

/** The components of every class, class by class: `[K R]`, `[K R, d]` and `[K R, d, d]`. */
type Components = Pick<MixtureDiscriminantState, 'weights' | 'means' | 'covariances'>

/** The rows of one class: their places and their values. */
function classRows(all: Tensor, codes: Tensor, k: number): { readonly rows: Tensor; readonly x: Tensor } {
  const rows = nonzero(equal(codes, k))[0] as Tensor
  return { rows, x: take(all, rows, 0) as Tensor }
}

const tensorOf = (m: MatrixView): Tensor => fromStorage(m.data as Float64Array<ArrayBuffer>, [m.n, m.d], 'float64')

const componentsOf = (p: MixtureParameters): Components => ({
  weights: asTensor(p.weights) as Tensor,
  means: asTensor(p.means) as Tensor,
  covariances: asTensor(p.covariances) as Tensor,
})

/**
 * Mixture discriminant analysis as a traced {@link Algorithm}. The first state takes the parameters of the starting
 * assignment; each step is one M-step from the responsibilities and the E-step under the new parameters.
 *
 * @param x - Rows `[n, d]`.
 * @param y - Class labels `[n]`.
 * @param options - Subclasses per class, the covariance, the start and the stopping rule.
 * @returns The algorithm.
 * @index algorithm Mixture discriminant analysis by EM, one round per step.
 * @example
 * ```ts
 * import { mixtureDiscriminantAlgorithm } from 'omai-engine/mixture'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.2], [8], [8.2], [4], [4.2]]
 * const run = runAlgorithm(mixtureDiscriminantAlgorithm(x, [0, 0, 0, 0, 1, 1], { subclasses: 2 }), { maxSteps: 50 })
 * run.state.weights.shape // => [4]
 * ```
 */
export function mixtureDiscriminantAlgorithm(
  x: TensorLike,
  y: TensorLike,
  options: MixtureDiscriminantOptions = {},
): Algorithm<MixtureDiscriminantState, keyof MixtureDiscriminantChannels> {
  const who = 'mixtureDiscriminant'
  const m = matrixView(x, who)
  const { classes, codes } = encodeLabels(y, who, m.n)
  const K = classes.length
  const R = options.subclasses ?? 3
  const covariance = options.covariance ?? 'pooled'
  const reg = options.regCovar ?? 1e-6
  const tol = options.tol ?? 1e-6
  const init = options.init ?? 'kmeans'
  if (!(Number.isInteger(R) && R >= 1)) throw new OmaiError('value', `${who}: subclasses must be at least 1`)
  const all = tensorOf(m)
  const labels = asTensor(codes, 'int32') as Tensor
  const groups = classes.map((_, k) => classRows(all, labels, k))
  for (const [k, g] of groups.entries())
    if ((g.rows.shape[0] as number) < R)
      throw new OmaiError('value', `${who}: class ${classes[k]} has ${g.rows.shape[0]} rows for ${R} subclasses`)
  if (typeof init !== 'string' && (init.length !== m.n || init.some((r) => !(Number.isInteger(r) && r >= 0 && r < R))))
    throw new OmaiError('value', `${who}: init must hold a subclass in 0..${R - 1} for each of the ${m.n} rows`)

  // One block of columns per class, filled on that class's rows only.
  const starting = (draws: Key): Tensor => {
    const given = typeof init === 'string' ? undefined : asTensor(init, 'int32')
    const blocks = groups.map((g, k) => {
      const own =
        given === undefined
          ? asTensor(initialResponsibilities(g.x, R, init as 'kmeans' | 'random', foldIn(draws, k)))
          : oneHot(take(given, g.rows, 0), R)
      return scatter(zeros([m.n, R]), reshape(g.rows, [g.rows.shape[0] as number, 1]), own)
    })
    return concat(blocks, 1) as Tensor
  }

  const maximise = (resp: Tensor): Components => {
    if (covariance !== 'class')
      return componentsOf(gaussianMStep(m, resp, covariance === 'pooled' ? 'tied' : 'full', reg))
    // One tied M-step per class, on its own rows and its own columns of the responsibilities.
    const each = groups.map((g, k) => {
      const count = g.rows.shape[0] as number
      const own = slice(take(resp, g.rows, 0), [0, k * R], [count, (k + 1) * R])
      const p = componentsOf(gaussianMStep(matrixView(g.x, who), own, 'tied', reg))
      return { ...p, weights: mul(p.weights, count / m.n) as Tensor }
    })
    return {
      weights: concat(
        each.map((p) => p.weights),
        0,
      ) as Tensor,
      means: concat(
        each.map((p) => p.means),
        0,
      ) as Tensor,
      covariances: concat(
        each.map((p) => p.covariances),
        0,
      ) as Tensor,
    }
  }

  // Which components belong to each row's class [n, K R].
  const ownClass = equal(floorDiv(arange(0, K * R, 1, { dtype: 'int32' }), R), reshape(labels, [m.n, 1]))
  const expect = (p: Components) => {
    const joint = where(
      ownClass,
      asTensor(componentLogDensities(all, p.weights, p.means, p.covariances)),
      Number.NEGATIVE_INFINITY,
    )
    const logNorm = logsumexp(joint, 1, true)
    return { responsibilities: exp(sub(joint, logNorm)) as Tensor, logLikelihood: item(mean(logNorm)) }
  }

  return {
    name: 'mixture-discriminant',
    config: { classes: K, subclasses: R, covariance, regCovar: reg, tol, n: m.n, d: m.d },
    schema: channels({
      metrics: {
        logLikelihood: {
          description: mixtureDiscriminantChannels.logLikelihood.description,
          direction: 'higher',
          quantity: 'objective',
        },
        change: { description: mixtureDiscriminantChannels.change.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        responsibilities: {
          role: 'state',
          description: mixtureDiscriminantChannels.responsibilities.description,
          shape: ['n', 'c'],
        },
        means: { role: 'param', description: mixtureDiscriminantChannels.means.description, shape: ['c', 'd'] },
        weights: { role: 'param', description: mixtureDiscriminantChannels.weights.description, shape: ['c'] },
        covariances: {
          role: 'param',
          description: mixtureDiscriminantChannels.covariances.description,
          shape: ['c', 'd', 'd'],
        },
      },
    }),
    init: (draws) => {
      const p = maximise(starting(options.key ?? draws))
      return { ...p, ...expect(p), change: Number.POSITIVE_INFINITY }
    },
    step: (s) => {
      const p = maximise(s.responsibilities)
      const next = expect(p)
      return { ...p, ...next, change: Math.abs(next.logLikelihood - s.logLikelihood) }
    },
    done: (s) => divergedIfNotFinite(s.logLikelihood) ?? (s.change <= tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged' ? `the log likelihood moved by ${s.change.toExponential(1)}` : undefined,
    observe: (s): ObservationOf<MixtureDiscriminantChannels> => ({
      metrics: {
        logLikelihood: s.logLikelihood,
        ...(Number.isFinite(s.change) ? { change: s.change } : {}),
      },
      tensors: {
        responsibilities: { role: 'state', value: s.responsibilities, shape: [m.n, K * R] },
        means: { role: 'param', value: s.means, shape: [K * R, m.d] },
        weights: { role: 'param', value: s.weights, shape: [K * R] },
        covariances: { role: 'param', value: s.covariances, shape: [K * R, m.d, m.d] },
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as MixtureDiscriminantState,
  }
}

/** Hyperparameters of {@link mixtureDiscriminant}. */
export interface MixtureDiscriminantHyper {
  readonly subclasses: number
  readonly covariance: SubclassCovariance
  readonly regCovar: number
  readonly tol: number
  readonly maxIter: number
  /** Restarts from different starts; the highest likelihood wins (default 1; a given start runs once). */
  readonly nInit: number
  readonly init: SubclassInit
}

/** A fitted mixture discriminant, class by class. */
export type MixtureDiscriminantParams = {
  readonly classes: number[]
  /** The share of each class among the training rows. */
  readonly priors: number[]
  /** `[K, R]`: the weight of each subclass within its class. */
  readonly weights: number[][]
  /** `[K, R, d]`. */
  readonly means: number[][][]
  /** `[K, R, d, d]` (the shared ones repeated). */
  readonly covariances: number[][][][]
  readonly logLikelihood: number
}

/** The verbs of a fitted mixture discriminant. */
export interface MixtureDiscriminantVerbs extends ScoreClassifierVerbs {
  /** The posterior of every subclass of every class `[m, K R]`, class by class. */
  readonly subclassProba: (x: TensorLike) => Tensor
}

/** The answers of a mixture discriminant's query. */
export interface MixtureDiscriminantAnswers extends ClassifierAnswers {
  readonly subclassProba: Tensor
}

/** The log joint of each query with every subclass `[m, K R]`, and with every class `[m, K]`. */
function scoresOf(p: MixtureDiscriminantParams, m: MatrixView): { readonly joint: Tensor; readonly score: Tensor } {
  const K = p.classes.length
  const R = p.means[0]?.length ?? 0
  const weights = mul(p.weights, reshape(p.priors, [K, 1]))
  const joint = asTensor(
    componentLogDensities(
      tensorOf(m),
      reshape(weights, [K * R]),
      reshape(p.means, [K * R, m.d]),
      reshape(p.covariances, [K * R, m.d, m.d]),
    ),
  ) as Tensor
  return { joint, score: logsumexp(reshape(joint, [m.n, K, R]), 2) as Tensor }
}

/** The posterior of every subclass from the log joint. */
const subclassProbaOf = (joint: Tensor): Tensor<'float64'> => softmax(joint, 1) as Tensor<'float64'>

function chainOf(p: MixtureDiscriminantParams): Chain<MixtureDiscriminantAnswers, MixtureDiscriminantPredictChannels> {
  const d = p.means[0]?.[0]?.length ?? 0
  return (x, step) => {
    const rows = step('rows', () => matrixView(x, 'mixtureDiscriminant', { nFeatures: d }))
    const scored = step('scores', () => scoresOf(p, rows()))
    const score = step('score', () => scored().score)
    const subclasses = step('subclassProba', () => subclassProbaOf(scored().joint))
    return {
      answers: { ...scoredAnswers(p.classes, step, score), subclassProba: subclasses },
      channels: {
        'query/logJoint': step('query/logJoint', () => scored().joint as Tensor<'float64'>),
        'query/score': step('query/score', () => score() as Tensor<'float64'>),
        'query/subclassProba': subclasses,
      },
    }
  }
}

/** The parameters of a state, class by class. */
function paramsOf(s: MixtureDiscriminantState, classes: readonly number[]): MixtureDiscriminantParams {
  const K = classes.length
  const R = (s.weights.shape[0] as number) / K
  const d = s.means.shape[1] as number
  const shares = reshape(s.weights, [K, R])
  const priors = sum(shares, 1)
  return {
    classes: [...classes],
    priors: toFlat(priors),
    // Fitted parameters are plain JSON, so the arrays are written out here.
    weights: toArray(div(shares, reshape(priors, [K, 1]))) as number[][],
    means: toArray(reshape(s.means, [K, R, d])) as number[][][],
    covariances: toArray(reshape(s.covariances, [K, R, d, d])) as number[][][][],
    logLikelihood: s.logLikelihood,
  }
}

/** The estimator {@link mixtureDiscriminant}. */
export type MixtureDiscriminantEstimator = ObservableEstimator<
  MixtureDiscriminantHyper,
  MixtureDiscriminantState,
  MixtureDiscriminantParams,
  MixtureDiscriminantVerbs,
  never,
  MixtureDiscriminantAnswers,
  MixtureDiscriminantFitChannels,
  MixtureDiscriminantPredictChannels
>

/**
 * Mixture discriminant analysis (Hastie and Tibshirani 1996; R's `mda::mda` without its optimal scoring step) on the
 * iterative base: each class a mixture of Gaussians, fitted by EM, predicting by Bayes' rule. With one subclass and a
 * pooled covariance it is linear discriminant analysis. `subclassProba` says which clump of which class a row falls in.
 *
 * @index estimator Mixture discriminant analysis: classes as Gaussian mixtures.
 * @example
 * ```ts
 * import { mixtureDiscriminant } from 'omai-engine/mixture'
 * import { toFlat } from 'omai-engine/tensor'
 * // Class 0 has a clump on each side of class 1.
 * const x = [[0], [0.2], [8], [8.2], [4], [4.2]]
 * const f = mixtureDiscriminant.with({ subclasses: 2 }).fit({ x, y: [0, 0, 0, 0, 1, 1] })
 * toFlat(f.predict([[0.1], [4.1], [8.1]])) // => [0, 1, 0]
 * ```
 */
export const mixtureDiscriminant: MixtureDiscriminantEstimator = observable<
  MixtureDiscriminantHyper,
  MixtureDiscriminantState,
  MixtureDiscriminantParams,
  MixtureDiscriminantVerbs,
  never,
  MixtureDiscriminantAnswers,
  MixtureDiscriminantFitChannels,
  MixtureDiscriminantPredictChannels
>({
  name: 'mixture/discriminant',
  kind: 'classifier',
  channels: { fit: MIXTURE_DISCRIMINANT_FIT, predict: MIXTURE_DISCRIMINANT_PREDICT },
  chain: chainOf,
  defaults: {
    subclasses: 3,
    covariance: 'pooled',
    regCovar: 1e-6,
    tol: 1e-6,
    maxIter: 100,
    nInit: 1,
    init: 'kmeans',
  },
  hyperSpace: (h) =>
    dict({
      subclasses: int(1, 64, { default: h.subclasses, label: 'subclasses per class' }),
      covariance: choice(['pooled', 'class', 'subclass'] as const, { default: h.covariance }),
      nInit: int(1, 100, { default: h.nInit, label: 'restarts' }),
    }),
  algorithm: (data, h, key) =>
    mixtureDiscriminantAlgorithm(data.x, data.y ?? [], {
      subclasses: h.subclasses,
      covariance: h.covariance,
      regCovar: h.regCovar,
      tol: h.tol,
      init: h.init,
      key,
    }),
  maxSteps: (h) => h.maxIter,
  restarts: {
    count: (h) => (typeof h.init === 'string' ? h.nInit : 1),
    better: (a, b) => a.logLikelihood > b.logLikelihood,
  },
  params: (s, data) => paramsOf(s, encodeLabels(data.y ?? [], 'mixtureDiscriminant', rowsOf(data.x)).classes),
  verbs: (p) => {
    const d = p.means[0]?.[0]?.length ?? 0
    return {
      ...classifierFromScores(p.classes, d, (m) => scoresOf(p, m).score, 'mixtureDiscriminant'),
      subclassProba: (x) => subclassProbaOf(scoresOf(p, matrixView(x, 'mixtureDiscriminant', { nFeatures: d })).joint),
    }
  },
})
