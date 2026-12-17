/**
 * Mixture discriminant analysis (Hastie and Tibshirani 1996): each class is a mixture of Gaussian subclasses, so a
 * class can have several clumps and the boundaries between classes can bend. By default every subclass of every class
 * shares one covariance, which with one subclass per class is linear discriminant analysis. It is fitted by
 * expectation-maximisation in which a row's responsibility is spread over the subclasses of its own class only; one
 * step is one round, so the subclasses can be watched settling.
 */

import { logSumExpOf, OmaiError } from '../base/index.ts'
import { classifierFromScores, type ScoreClassifierVerbs, scoredAnswers } from '../learn/_classify.ts'
import { type Chain, type ClassifierAnswers, type ObservableEstimator, observable } from '../learn/bases/observable.ts'
import { encodeLabels, type MatrixView, matrixView, rowsOf } from '../learn/validation.ts'
import { foldIn, type Key } from '../random/index.ts'
import { choice, dict, int } from '../space/index.ts'
import { fromStorage, type Tensor, type TensorLike } from '../tensor/index.ts'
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
import { componentLogDensities, gaussianMStep, initialResponsibilities, normaliseLogDensities } from './gaussian.ts'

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
  readonly weights: number[]
  /** `[K R, d]`. */
  readonly means: number[][]
  /** `[K R, d, d]`. */
  readonly covariances: number[][][]
  /** `[n, K R]`, zero outside each row's own class. */
  readonly responsibilities: number[][]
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

/** The rows of one class and their places. */
function classRows(m: MatrixView, codes: Int32Array, k: number): { rows: number[]; x: MatrixView } {
  const rows: number[] = []
  for (let i = 0; i < m.n; i++) if (codes[i] === k) rows.push(i)
  const data = new Float64Array(rows.length * m.d)
  for (const [a, i] of rows.entries()) data.set(m.data.subarray(i * m.d, (i + 1) * m.d), a * m.d)
  return { rows, x: { n: rows.length, d: m.d, data } }
}

const tensorOf = (m: MatrixView): Tensor => fromStorage(m.data as Float64Array<ArrayBuffer>, [m.n, m.d], 'float64')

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
 * run.state.weights.length // => 4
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
  const groups = classes.map((_, k) => classRows(m, codes, k))
  for (const [k, g] of groups.entries())
    if (g.rows.length < R)
      throw new OmaiError('value', `${who}: class ${classes[k]} has ${g.rows.length} rows for ${R} subclasses`)
  if (typeof init !== 'string' && (init.length !== m.n || init.some((r) => !(Number.isInteger(r) && r >= 0 && r < R))))
    throw new OmaiError('value', `${who}: init must hold a subclass in 0..${R - 1} for each of the ${m.n} rows`)
  const all = tensorOf(m)

  const blank = (): number[] => new Array<number>(K * R).fill(0)
  const starting = (draws: Key): number[][] => {
    const resp = Array.from({ length: m.n }, blank)
    for (const [k, g] of groups.entries()) {
      const own =
        typeof init === 'string'
          ? initialResponsibilities(tensorOf(g.x), R, init, foldIn(draws, k))
          : g.rows.map((i) => Array.from({ length: R }, (_, r) => (init[i] === r ? 1 : 0)))
      for (const [a, i] of g.rows.entries())
        for (let r = 0; r < R; r++) (resp[i] as number[])[k * R + r] = own[a]?.[r] ?? 0
    }
    return resp
  }

  const maximise = (resp: readonly (readonly number[])[]) => {
    if (covariance !== 'class') return gaussianMStep(m, resp, covariance === 'pooled' ? 'tied' : 'full', reg)
    // One tied M-step per class, on its own rows and its own columns of the responsibilities.
    const each = groups.map((g, k) => {
      const own = g.rows.map((i) => (resp[i] as number[]).slice(k * R, (k + 1) * R))
      const p = gaussianMStep(g.x, own, 'tied', reg)
      return { ...p, weights: p.weights.map((w) => (w * g.rows.length) / m.n) }
    })
    return {
      weights: each.flatMap((p) => p.weights),
      means: each.flatMap((p) => p.means),
      covariances: each.flatMap((p) => p.covariances),
    }
  }

  const expect = (p: { weights: number[]; means: number[][]; covariances: number[][][] }) => {
    const joint = componentLogDensities(all, p.weights, p.means, p.covariances).map((row, i) =>
      row.map((v, c) => (Math.floor(c / R) === codes[i] ? v : Number.NEGATIVE_INFINITY)),
    )
    const { resp, logNorm } = normaliseLogDensities(joint)
    return { responsibilities: resp, logLikelihood: logNorm.reduce((a, v) => a + v, 0) / m.n }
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
        responsibilities: { role: 'state', value: s.responsibilities.flat(), shape: [m.n, K * R] },
        means: { role: 'param', value: s.means.flat(), shape: [K * R, m.d] },
        weights: { role: 'param', value: s.weights, shape: [K * R] },
        covariances: { role: 'param', value: s.covariances.flat(2), shape: [K * R, m.d, m.d] },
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
function scoresOf(p: MixtureDiscriminantParams, m: MatrixView): { joint: number[][]; score: Float64Array } {
  const K = p.classes.length
  const R = p.means[0]?.length ?? 0
  const joint = componentLogDensities(
    tensorOf(m),
    p.weights.flatMap((w, k) => w.map((v) => v * (p.priors[k] ?? 0))),
    p.means.flat(),
    p.covariances.flat(),
  )
  const score = new Float64Array(m.n * K)
  for (let i = 0; i < m.n; i++)
    for (let k = 0; k < K; k++) score[i * K + k] = logSumExpOf((joint[i] as number[]).slice(k * R, (k + 1) * R))
  return { joint, score }
}

const matrix = (rows: readonly (readonly number[])[], columns: number): Tensor<'float64'> =>
  fromStorage(Float64Array.from(rows.flat()), [rows.length, columns], 'float64') as Tensor<'float64'>

const subclassProbaOf = (joint: readonly (readonly number[])[], columns: number): Tensor<'float64'> =>
  matrix(normaliseLogDensities(joint).resp, columns)

function chainOf(p: MixtureDiscriminantParams): Chain<MixtureDiscriminantAnswers, MixtureDiscriminantPredictChannels> {
  const d = p.means[0]?.[0]?.length ?? 0
  const columns = p.means.flat().length
  return (x, step) => {
    const rows = step('rows', () => matrixView(x, 'mixtureDiscriminant', { nFeatures: d }))
    const scored = step('scores', () => scoresOf(p, rows()))
    const score = step('score', () => scored().score)
    const subclasses = step('subclassProba', () => subclassProbaOf(scored().joint, columns))
    return {
      answers: { ...scoredAnswers(p.classes, step, score), subclassProba: subclasses },
      channels: {
        'query/logJoint': step('query/logJoint', () => matrix(scored().joint, columns)),
        'query/score': step(
          'query/score',
          () =>
            fromStorage(
              score() as Float64Array<ArrayBuffer>,
              [rows().n, p.classes.length],
              'float64',
            ) as Tensor<'float64'>,
        ),
        'query/subclassProba': subclasses,
      },
    }
  }
}

/** The parameters of a state, class by class. */
function paramsOf(s: MixtureDiscriminantState, classes: readonly number[]): MixtureDiscriminantParams {
  const R = s.weights.length / classes.length
  const perClass = <T>(values: readonly T[]): T[][] => classes.map((_, k) => values.slice(k * R, (k + 1) * R))
  const weights = perClass(s.weights)
  const priors = weights.map((w) => w.reduce((a, v) => a + v, 0))
  return {
    classes: [...classes],
    priors,
    weights: weights.map((w, k) => w.map((v) => v / (priors[k] ?? 1))),
    means: perClass(s.means),
    covariances: perClass(s.covariances),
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
    const columns = p.means.flat().length
    return {
      ...classifierFromScores(p.classes, d, (m) => scoresOf(p, m).score, 'mixtureDiscriminant'),
      subclassProba: (x) =>
        subclassProbaOf(scoresOf(p, matrixView(x, 'mixtureDiscriminant', { nFeatures: d })).joint, columns),
    }
  },
})
