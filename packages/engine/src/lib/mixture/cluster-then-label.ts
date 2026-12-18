/**
 * Cluster-then-label: a semi-supervised classifier that clusters all the rows, labelled or not, without looking at the
 * labels, and then gives each cluster the class that most of its labelled mass belongs to. A point takes the class of the
 * clusters it is shared among, weighted by how much of it each holds. It works when the classes are clumps (the cluster
 * assumption) and fails in a way worth watching when they are not: a cluster that mixes two classes is named for one of
 * them, and a cluster that no labelled row touches is named for none. {@link clusterThenLabel} is the naming step on its
 * own, for the responsibilities of any clustering; {@link clusterThenLabelClassifier} runs a Gaussian mixture first, one
 * EM step at a time, and shows the naming settle as the clusters do.
 */

import { OmaiError } from '../base/index.ts'
import { classifierFromScores, type ScoreClassifierVerbs, scoredAnswers } from '../learn/_classify.ts'
import { type ClassifierAnswers, type ObservableEstimator, observable } from '../learn/bases/observable.ts'
import type { LearnData } from '../learn/estimator.ts'
import { type MatrixView, matrixView } from '../learn/validation.ts'
import type { Key } from '../random/index.ts'
import { choice, dict, int } from '../space/index.ts'
import {
  any,
  argmax,
  asTensor,
  cast,
  div,
  equal,
  fromStorage,
  greater,
  isfinite,
  isnan,
  logicalOr,
  logsumexp,
  matmul,
  max,
  maximum,
  mean,
  oneHot,
  reshape,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
  unique,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import {
  GAUSSIAN_MIXTURE_FIT,
  type GaussianMixtureFitChannels,
  MIXTURE_PREDICT,
  type MixturePredictChannels,
} from './channels.ts'
import {
  type CovarianceType,
  componentLogDensities,
  type GaussianEmChannels,
  type GaussianEmState,
  gaussianEmAlgorithm,
  gaussianEmChannels,
  initialMixture,
  type MixtureInit,
  mixturePosterior,
} from './gaussian.ts'

/** A tiny positive number that keeps a division of zero by zero out of the answer. */
const TINY = 1e-300

/** What {@link clusterThenLabel} reads besides the responsibilities and the labels. */
export interface ClusterThenLabelOptions {
  /** The class labels, in the order of the columns of the probabilities (default the distinct labels, increasing). */
  readonly classes?: readonly number[]
  /** A cluster whose labelled mass is not above this is named for no class (default 1e-6, a millionth of a row). */
  readonly minMass?: number
}

/** A naming of clusters by class, and the class probabilities it gives a point. */
export interface ClusterLabelling {
  /** The class labels, in the order of the columns of `mass` and of what `proba` returns. */
  readonly classes: readonly number[]
  /** The class each cluster is named for `[clusters]`: the label with most labelled mass, -1 where there is next to none. */
  readonly clusterClass: Tensor<'float64'>
  /** The responsibility the labelled rows put on each cluster, by class `[clusters, classes]`. */
  readonly mass: Tensor<'float64'>
  /** The share of each cluster's labelled mass that is in its class `[clusters]` (0 for a cluster named for none). */
  readonly purity: Tensor<'float64'>
  /** The class probabilities `[points, classes]` of points given by their responsibilities `[points, clusters]`. */
  readonly proba: (responsibilities: TensorLike) => Tensor
}

/**
 * Name each cluster for the class most of its labelled mass belongs to, and give points the class probabilities of the
 * clusters they are shared among. The mass of a cluster in a class is the sum, over the rows with that label, of the
 * responsibility the row puts on the cluster (a hard clustering is one-hot responsibilities); a tie goes to the first
 * class. The probabilities of a point are its responsibilities summed over the clusters of each class and divided by the
 * total on named clusters, and uniform when it has none. This is the whole of cluster-then-label once there are
 * responsibilities, from any clustering.
 *
 * @param responsibilities - How much each row belongs to each cluster, `[rows, clusters]`.
 * @param labels - The class of each row `[rows]`, -1 (or NaN) where unknown.
 * @param options - The class labels, when they are not just the labels that occur.
 * @returns The naming (`clusterClass`, `mass`, `purity`) and `proba` for new responsibilities.
 * @throws OmaiError with code `shape` unless the labels are one per row, and `value` for a label that is not among the
 * classes or for no labelled row at all.
 * @reference X. Zhu and A. Goldberg, Introduction to semi-supervised learning, Morgan and Claypool (2009), chapter 2.
 * @concept semi-supervised-learning
 * @index function Name clusters by the class of their labelled rows; class probabilities of points.
 * @example
 * ```ts
 * import { clusterThenLabel } from 'omai-engine/mixture'
 * import { toFlat } from 'omai-engine/tensor'
 * // Three clusters; the first two rows are labelled (0 and 1), the third cluster has no labelled row.
 * const resp = [[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0], [0, 0.2, 0.8]]
 * const named = clusterThenLabel(resp, [0, 1, -1, -1])
 * toFlat(named.clusterClass) // => [0, 1, -1]
 * toFlat(named.proba([[0.5, 0.5, 0], [0, 0, 1]])) // => [0.5, 0.5, 0.5, 0.5]
 * ```
 */
export function clusterThenLabel(
  responsibilities: TensorLike,
  labels: TensorLike,
  options: ClusterThenLabelOptions = {},
): ClusterLabelling {
  const who = 'clusterThenLabel'
  const r = asTensor(responsibilities) as Tensor
  const y = asTensor(labels, 'float64') as Tensor
  if (r.shape.length !== 2) throw new OmaiError('shape', `${who}: responsibilities must be [rows, clusters]`)
  const n = r.shape[0] ?? 0
  const k = r.shape[1] ?? 0
  if (y.shape.length !== 1 || y.shape[0] !== n)
    throw new OmaiError('shape', `${who}: expected ${n} labels, one per row of the responsibilities`)
  const unknown = logicalOr(equal(y, -1), isnan(y))
  const classes = options.classes ?? toFlat(unique(y).values).filter((v) => v !== -1 && !Number.isNaN(v))
  const c = classes.length
  if (c < 1) throw new OmaiError('value', `${who}: needs at least one labelled row`)
  const hot = cast(equal(reshape(y, [n, 1]), reshape(tensor([...classes]), [1, c])), 'float64') as Tensor
  const stray = sum(where(unknown, 0, sub(1, sum(hot, 1))))
  if (toFlat(stray)[0] !== 0) throw new OmaiError('value', `${who}: a label is not among the classes`)
  const mass = matmul(transpose(r), hot) as Tensor<'float64'>
  const top = max(mass, 1)
  const named = greater(top, options.minMass ?? 1e-6)
  const best = argmax(mass, 1)
  const clusterClass = where(named, take(tensor([...classes]), best), -1) as Tensor<'float64'>
  const purity = where(named, div(top, maximum(sum(mass, 1), TINY)), 0) as Tensor<'float64'>
  const assign = oneHot(cast(where(named, best, -1), 'int32'), c)
  const proba = (rows: TensorLike): Tensor => {
    const q = asTensor(rows) as Tensor
    if (q.shape.length !== 2 || q.shape[1] !== k)
      throw new OmaiError('shape', `${who}: responsibilities must be [points, ${k}]`)
    const per = matmul(q, assign)
    const total = sum(per, 1, true)
    return where(greater(total, 0), div(per, maximum(total, TINY)), 1 / c) as Tensor
  }
  return { classes, clusterClass, mass, purity, proba }
}

/** The hyperparameters of {@link clusterThenLabelClassifier}: those of a Gaussian mixture, with the clusters left open. */
export interface ClusterThenLabelHyper {
  /** The number of clusters (default one per class). With more, a class may have several; with fewer, clusters mix classes. */
  readonly nComponents?: number
  /** How covariances are shared and shaped (default `full`). */
  readonly covarianceType: CovarianceType
  /** The tolerance on the change of the mean log likelihood (default 1e-3). */
  readonly tol: number
  /** Added to every covariance diagonal (default 1e-6). */
  readonly regCovar: number
  /** The step budget, one EM iteration each (default 100). */
  readonly maxIter: number
  /** A cluster whose labelled mass is not above this is named for no class (default 1e-6, a millionth of a row). */
  readonly minMass: number
  /** Restarts from different starts; the highest likelihood wins, whatever the labels say (default 1). */
  readonly nInit: number
  /** The start: `kmeans` (default), `random` responsibilities, or given weights, means and covariances. */
  readonly init: MixtureInit
}

/** The state of {@link clusterThenLabelAlgorithm}: an EM state, and the naming its responsibilities give. */
export interface ClusterThenLabelState extends GaussianEmState {
  /** The class each cluster is named for, -1 for none. */
  readonly clusterClass: number[]
  /** The responsibility of the labelled rows on each cluster, by class `[clusters][classes]`. */
  readonly mass: number[][]
  /** The share of the labelled rows that the naming gets right, from the responsibilities of the step. */
  readonly labelledAccuracy: number
}

/** What {@link clusterThenLabelAlgorithm} writes: those of the EM, and the naming. */
export interface ClusterThenLabelChannels extends GaussianEmChannels {
  readonly labelledAccuracy: RealSteps
  readonly unnamed: CountSteps
  readonly clusterClass: TensorSteps<'float64'>
  readonly mass: TensorSteps<'float64'>
}

const NAMING = {
  labelledAccuracy: stepChannels.real(
    'the share of the labelled rows given their own class by the clusters they are shared among',
    'higher',
  ),
  unnamed: stepChannels.integer('clusters no labelled row has any mass on, named for no class'),
  clusterClass: stepChannels.float64('the class each cluster is named for, -1 for none', 'k'),
  mass: stepChannels.float64('the responsibility of the labelled rows on each cluster, by class', 'k', 'classes'),
}

/**
 * The channels of {@link clusterThenLabelAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { clusterThenLabelChannels } from 'omai-engine/mixture'
 * Object.keys(clusterThenLabelChannels).length // => 10
 * ```
 */
export const clusterThenLabelChannels: ChannelTable<ClusterThenLabelChannels> = { ...gaussianEmChannels, ...NAMING }

/** The values of the labels of a fit: the classes, the labels as given, and where they are known. */
function labelsOf(
  data: LearnData,
  who: string,
): { readonly m: MatrixView; readonly y: Tensor<'float64'>; readonly classes: number[] } {
  const m = matrixView(data.x, who)
  if (data.y === undefined) throw new OmaiError('value', `${who}: needs labels y, with -1 where a row has none`)
  const y = asTensor(data.y, 'float64') as Tensor<'float64'>
  if (y.shape.length !== 1 || y.shape[0] !== m.n)
    throw new OmaiError('shape', `${who}: expected ${m.n} labels, one per row`)
  const classes = toFlat(unique(y).values).filter((v) => v !== -1 && !Number.isNaN(v))
  if (classes.length < 1) throw new OmaiError('value', `${who}: needs at least one labelled row (label -1: none)`)
  return { m, y, classes }
}

/** The naming of the clusters by the responsibilities, with how well it agrees with the labelled rows. */
function naming(
  resp: readonly (readonly number[])[],
  y: Tensor,
  classes: readonly number[],
  minMass: number,
): Pick<ClusterThenLabelState, 'clusterClass' | 'mass' | 'labelledAccuracy'> {
  const labelling = clusterThenLabel(resp, y, { classes, minMass })
  const known = logicalOr(equal(y, -1), isnan(y))
  const guess = take(tensor([...classes]), argmax(labelling.proba(resp), 1))
  const right = where(known, 0, where(equal(guess, y), 1, 0))
  const labelled = sum(where(known, 0, 1))
  return {
    clusterClass: toFlat(labelling.clusterClass),
    mass: toArray(labelling.mass) as number[][],
    labelledAccuracy: toFlat(sum(right))[0] === undefined ? 0 : (toFlat(div(sum(right), maximum(labelled, 1)))[0] ?? 0),
  }
}

/**
 * Cluster-then-label as a traced {@link Algorithm}: Gaussian EM on all the rows, the labels unread, from the given start,
 * and after each step the naming of the clusters by the responsibilities of that step. The tape holds the EM's own
 * (`logLikelihood`, `change`, `responsibilities`, `means`, `weights`, `covariances`) and, beside them, `clusterClass` (the
 * class each cluster would be named for now, -1 for none), `mass` (what the labelled rows put on each cluster, by class),
 * `labelledAccuracy` and `unnamed`: the clusters settle and the naming follows, or does not.
 *
 * @param data - Points and labels, -1 where unknown.
 * @param hyper - The mixture's options (`nComponents` defaults to the number of classes).
 * @param key - Randomness of the start.
 * @returns The algorithm.
 * @throws OmaiError with code `value` without labels or without a labelled row.
 * @concept semi-supervised-learning
 * @index algorithm Gaussian EM on all rows, naming clusters by their labelled rows each step.
 * @example
 * ```ts
 * import { clusterThenLabelAlgorithm } from 'omai-engine/mixture'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.2], [0.4], [10], [10.2], [10.4]]
 * const hyper = { covarianceType: 'full', tol: 1e-6, regCovar: 1e-3, minMass: 1e-6, maxIter: 50, nInit: 1, init: 'kmeans' } as const
 * const end = runAlgorithm(clusterThenLabelAlgorithm({ x, y: [0, -1, -1, 1, -1, -1] }, hyper, key(0)), { maxSteps: 50 })
 * [...end.state.clusterClass].sort() // => [0, 1]
 * end.state.labelledAccuracy // => 1
 * ```
 */
export function clusterThenLabelAlgorithm(
  data: LearnData,
  hyper: ClusterThenLabelHyper,
  key: Key,
): Algorithm<ClusterThenLabelState, keyof ClusterThenLabelChannels> {
  const { y, classes } = labelsOf(data, 'clusterThenLabel')
  const k = hyper.nComponents ?? classes.length
  const start = initialMixture(
    data.x,
    { nComponents: k, covarianceType: hyper.covarianceType, regCovar: hyper.regCovar, init: hyper.init },
    key,
  )
  const inner = gaussianEmAlgorithm(data.x, start, {
    covarianceType: hyper.covarianceType,
    regCovar: hyper.regCovar,
    tol: hyper.tol,
  })
  const c = classes.length
  const named = (s: GaussianEmState): ClusterThenLabelState => ({ ...s, ...naming(s.resp, y, classes, hyper.minMass) })
  return {
    name: 'cluster-then-label',
    config: { ...(inner.config as object), classes: c, k },
    schema: channels({
      metrics: {
        logLikelihood: {
          description: gaussianEmChannels.logLikelihood.description,
          direction: 'higher',
          quantity: 'objective',
        },
        change: { description: gaussianEmChannels.change.description, direction: 'lower', quantity: 'change' },
        labelledAccuracy: { description: NAMING.labelledAccuracy.description, direction: 'higher' },
        unnamed: { description: NAMING.unnamed.description, direction: 'lower' },
      },
      tensors: {
        responsibilities: {
          role: 'state',
          description: gaussianEmChannels.responsibilities.description,
          shape: ['n', 'k'],
        },
        means: { role: 'param', description: gaussianEmChannels.means.description, shape: ['k', 'd'] },
        weights: { role: 'param', description: gaussianEmChannels.weights.description, shape: ['k'] },
        covariances: { role: 'param', description: gaussianEmChannels.covariances.description, shape: ['k', 'd', 'd'] },
        clusterClass: { role: 'state', description: NAMING.clusterClass.description, shape: ['k'] },
        mass: { role: 'state', description: NAMING.mass.description, shape: ['k', 'classes'] },
      },
    }),
    init: (key0, watching) => named(inner.init(key0, watching)),
    step: (s, ctx) => named(inner.step(s, ctx as never)),
    observe: (s, t): ObservationOf<ClusterThenLabelChannels> => {
      const em = (inner.observe?.(s, t) ?? { metrics: {}, tensors: {} }) as {
        readonly metrics: Record<string, number>
        readonly tensors: Record<
          string,
          { readonly role: 'state' | 'param'; readonly value: number[]; readonly shape: number[] }
        >
      }
      return {
        metrics: {
          ...em.metrics,
          labelledAccuracy: s.labelledAccuracy,
          unnamed: s.clusterClass.filter((v) => v === -1).length,
        },
        tensors: {
          ...em.tensors,
          clusterClass: { role: 'state', value: s.clusterClass, shape: [k] },
          mass: { role: 'state', value: s.mass.flat(), shape: [k, c] },
        },
      } as ObservationOf<ClusterThenLabelChannels>
    },
    done: (s, t) => inner.done?.(s, t),
    reason: (s, t, status) => inner.reason?.(s, t, status),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ClusterThenLabelState,
  }
}

/** What a fit of {@link clusterThenLabelClassifier} can report, one value per EM step. */
export interface ClusterThenLabelFitChannels extends GaussianMixtureFitChannels {
  readonly 'solver/labelledAccuracy': RealSteps
  readonly 'solver/unnamed': CountSteps
  readonly 'solver/clusterClass': TensorSteps<'float64'>
  readonly 'solver/mass': TensorSteps<'float64'>
}

/** The fit channels of {@link clusterThenLabelClassifier}: those of the Gaussian mixture, and the naming. */
export const CLUSTER_THEN_LABEL_FIT: ChannelTable<ClusterThenLabelFitChannels> = {
  ...GAUSSIAN_MIXTURE_FIT,
  'solver/labelledAccuracy': NAMING.labelledAccuracy,
  'solver/unnamed': NAMING.unnamed,
  'solver/clusterClass': NAMING.clusterClass,
  'solver/mass': NAMING.mass,
}

/** The fitted parameters of {@link clusterThenLabelClassifier}. */
export type ClusterThenLabelParams = {
  readonly classes: number[]
  readonly weights: number[]
  readonly means: number[][]
  readonly covariances: number[][][]
  /** The class each cluster is named for, -1 for none. */
  readonly clusterClass: number[]
  /** The responsibility of the labelled rows on each cluster, by class `[clusters][classes]`. */
  readonly mass: number[][]
  /** The mean log likelihood per row of the training rows under the mixture. */
  readonly logLikelihood: number
  /** The share of the labelled rows the naming gets right. */
  readonly labelledAccuracy: number
  /** The class of every training row: the given one, or the one the clusters it is shared among give it. */
  readonly transduction: number[]
}

/** The verbs of a fitted cluster-then-label classifier. */
export type ClusterThenLabelVerbs = ScoreClassifierVerbs & {
  /** The class of every training row: the given one, or what the clusters say where it was unknown. */
  readonly transduction: readonly number[]
  /** The class each cluster is named for, -1 for none. */
  readonly clusterClass: readonly number[]
}

/** The score of each class for the rows of `joint` `[n, clusters]`: the log of the mass on the clusters named for it. */
function classScores(p: ClusterThenLabelParams, joint: Tensor): Tensor {
  const named = reshape(tensor([...p.clusterClass]), [1, p.clusterClass.length])
  const columns = p.classes.map((label) => logsumexp(where(equal(named, label), joint, Number.NEGATIVE_INFINITY), 1))
  const scores = stack(columns, 1) as Tensor
  // A row with no mass on any named cluster has no class to prefer: equal scores, uniform probabilities.
  const some = reshape(any(isfinite(scores), 1), [-1, 1])
  return where(some, scores, 0) as Tensor
}

/** The log joint of each cluster and row `[n, clusters]` of a matrix of rows. */
function jointOf(p: ClusterThenLabelParams, m: MatrixView): Tensor {
  const x = fromStorage(m.data as Float64Array<ArrayBuffer>, [m.n, m.d], 'float64')
  return asTensor(componentLogDensities(x, p.weights, p.means, p.covariances)) as Tensor
}

/** The estimator {@link clusterThenLabelClassifier}. */
export type ClusterThenLabelEstimator = ObservableEstimator<
  ClusterThenLabelHyper,
  ClusterThenLabelState,
  ClusterThenLabelParams,
  ClusterThenLabelVerbs,
  never,
  ClassifierAnswers,
  ClusterThenLabelFitChannels,
  MixturePredictChannels
>

/**
 * A semi-supervised classifier by cluster-then-label: a Gaussian mixture fitted to all the rows by EM, the labels unread;
 * each cluster named for the class most of its labelled mass belongs to (see {@link clusterThenLabel}); a point takes the
 * class probabilities of the clusters it is shared among. Label -1 (or NaN) marks an unknown class. It is the cluster
 * assumption taken at its word: with one clump per class, a handful of labels classify everything, and with classes that
 * overlap or split across clusters the unlabelled rows lead it astray. `.session(data)` steps the EM and shows the naming
 * follow the clusters.
 *
 * @index estimator Semi-supervised classifier: cluster all rows, name each cluster by its labelled rows.
 * @example
 * ```ts
 * import { clusterThenLabelClassifier } from 'omai-engine/mixture'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [0.2], [0.4], [0.1], [10], [10.2], [10.4], [10.1]]
 * const f = clusterThenLabelClassifier.with({ regCovar: 1e-3 }).fit({ x, y: [0, -1, -1, -1, 1, -1, -1, -1] })
 * f.transduction // => [0, 0, 0, 0, 1, 1, 1, 1]
 * toFlat(f.predict([[1], [9]])) // => [0, 1]
 * ```
 */
export const clusterThenLabelClassifier: ClusterThenLabelEstimator = observable<
  ClusterThenLabelHyper,
  ClusterThenLabelState,
  ClusterThenLabelParams,
  ClusterThenLabelVerbs,
  never,
  ClassifierAnswers,
  ClusterThenLabelFitChannels,
  MixturePredictChannels
>({
  name: 'mixture/clusterThenLabel',
  kind: 'classifier',
  channels: { fit: CLUSTER_THEN_LABEL_FIT, predict: MIXTURE_PREDICT },
  chain: (p) => {
    const d = p.means[0]?.length ?? 0
    return (x, step) => {
      const rows = step('rows', () => matrixView(x, 'clusterThenLabel', { nFeatures: d }))
      const joint = step('logJoint', () => jointOf(p, rows()))
      const scores = step('scores', () => classScores(p, joint()))
      return {
        answers: scoredAnswers(p.classes, step, scores),
        channels: { 'query/logJoint': step('query/logJoint', () => joint() as Tensor<'float64'>) },
      }
    }
  },
  defaults: {
    covarianceType: 'full',
    tol: 1e-3,
    regCovar: 1e-6,
    minMass: 1e-6,
    maxIter: 100,
    nInit: 1,
    init: 'kmeans',
  },
  hyperSpace: (h) =>
    dict({
      ...(h.nComponents === undefined
        ? {}
        : { nComponents: int(1, 12, { default: h.nComponents, label: 'clusters' }) }),
      covarianceType: choice(['full', 'tied', 'diag', 'spherical'] as const, { default: h.covarianceType }),
    }),
  algorithm: (data, h, key) => clusterThenLabelAlgorithm(data, h, key),
  maxSteps: (h) => h.maxIter,
  restarts: {
    count: (h) => (typeof h.init === 'string' ? h.nInit : 1),
    better: (a, b) => a.logLikelihood > b.logLikelihood,
  },
  params: (s, data, h) => {
    const { y, classes } = labelsOf(data, 'clusterThenLabel')
    const fitted = { weights: s.weights, means: s.means, covariances: s.covariances }
    // The naming under the final parameters, which are what a query meets.
    const { resp, logNorm } = mixturePosterior(data.x, fitted)
    const labelling = clusterThenLabel(resp, y, { classes, minMass: h.minMass })
    const own = naming(resp, y, classes, h.minMass)
    const unknown = logicalOr(equal(y, -1), isnan(y))
    const guess = take(tensor([...classes]), argmax(labelling.proba(resp), 1))
    return {
      classes,
      ...fitted,
      clusterClass: own.clusterClass,
      mass: own.mass,
      logLikelihood: toFlat(mean(tensor(logNorm)))[0] ?? Number.NaN,
      labelledAccuracy: own.labelledAccuracy,
      transduction: toFlat(where(unknown, guess, y)),
    }
  },
  verbs: (p) => ({
    ...classifierFromScores(
      p.classes,
      p.means[0]?.length ?? 0,
      (m) => classScores(p, jointOf(p, m)),
      'clusterThenLabel',
    ),
    transduction: p.transduction,
    clusterClass: p.clusterClass,
  }),
})
