/**
 * Zero-shot classification through attributes (direct attribute prediction, Lampert et al., 2014): classes are described
 * by attribute vectors, one classifier per attribute is learned on the seen classes, and any class, seen or not, is scored
 * by how well the predicted attribute probabilities match its description. `calibratedStacking` (Chao et al., 2016)
 * subtracts a constant from the seen classes' scores to offset their advantage in the generalised setting, and
 * `generalisedZeroShot` measures the per-class accuracy of seen and unseen classes and their harmonic mean.
 */

import type { Json } from '../base/index.ts'
import { OmaiError } from '../base/index.ts'
import {
  argmax,
  asTensor,
  cast,
  clip,
  concat,
  div,
  equal,
  full,
  greaterEqual,
  item,
  log,
  matmul,
  max,
  maximum,
  min,
  mul,
  oneHot,
  reshape,
  sliceAxis,
  softmax,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import { startRun } from '../trace/index.ts'
import { type ClassifierAnswers, NO_CHANNELS, type NoChannels } from './bases/observable.ts'
import { ATTRIBUTE_PREDICT, type AttributePredictChannels } from './channels.ts'
import {
  type Estimator,
  type FitOptions,
  type FittedFacts,
  type Holding,
  holding,
  type LearnData,
  type Verbs,
} from './estimator.ts'
import { type SteppedEstimator, steppedEstimator } from './stepped.ts'
import { matrixView } from './validation.ts'

/** The hyperparameters of {@link attributeClassifier}. */
export interface AttributeClassifierHyper {
  /** The attribute vector of every class `[classes][attributes]`, in [0, 1] (binary in the usual case). */
  readonly attributes: readonly (readonly number[])[]
  /** The classifier of one attribute: any binary classifier with `predictProba` (or a `predict` of probabilities). */
  readonly estimator: Estimator
  /** The attribute probabilities are clipped to [clip, 1 - clip] before the logarithm (default 1e-6). */
  readonly clip: number
}

/** The fitted parameters of {@link attributeClassifier}. */
export type AttributeClassifierParams = {
  /** The classes the attribute models were fitted on. */
  readonly seen: number[]
  /** The number of input features. */
  readonly features: number
  /** The fitted parameters of each attribute's model (null where the attribute is constant on the seen classes). */
  readonly models: (Json | null)[]
  /** The probability of a constant attribute (null where a model was fitted). */
  readonly constants: (number | null)[]
}

/** The verbs of a fitted attribute classifier. */
export interface AttributeClassifierVerbs extends Verbs, FittedFacts {
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  readonly seen: readonly number[]
  /** The probability of each attribute `[m, attributes]`. */
  readonly attributeProbabilities: (x: TensorLike) => Tensor
  /** The log-score of each class `[m, classes]`, the sum over attributes of log p(a_k = a_ck | x), for the given classes (default all). */
  readonly scores: (x: TensorLike, classes?: readonly number[]) => Tensor
  /** The class of highest score among the given classes (default all). */
  readonly predict: (x: TensorLike, classes?: readonly number[]) => Tensor
  /** The softmax of the scores over all classes. */
  readonly predictProba: (x: TensorLike) => Tensor
}

const positiveColumn = (probabilities: Tensor): Value =>
  probabilities.shape.length === 2 && probabilities.shape[1] === 2
    ? reshape(sliceAxis(probabilities, 1, 1, 2), [-1])
    : reshape(probabilities, [-1])

/** What a query of `attributeClassifier` can be asked about. */
export interface AttributeQueryOptions {
  /** The class indices to choose among (default every class); the scores and probabilities are over these. */
  readonly classes?: readonly number[]
}

/**
 * `attributeClassifier` with typed observables: a query reports the attribute probabilities and each class's score.
 * Nothing is recorded unless switched on.
 */
export type AttributeClassifierEstimator = SteppedEstimator<
  AttributeClassifierHyper,
  AttributeClassifierParams,
  AttributeClassifierVerbs,
  ClassifierAnswers,
  NoChannels,
  AttributePredictChannels,
  NoChannels,
  NoChannels,
  AttributeQueryOptions
>

/**
 * Direct attribute prediction for zero-shot classification: `fit` takes examples of the seen classes (labelled by class
 * index, a row of `attributes`), learns a classifier per attribute on the attribute's value for each example's class,
 * and the fitted model scores every class, seen or not, by the log-likelihood of its attribute vector under the predicted
 * probabilities. An attribute that is the same for all seen classes cannot be learned and is taken as constant.
 *
 * @param hyper - The class descriptions, the per-attribute estimator and the clipping.
 * @returns The estimator.
 * @throws OmaiError with code `value` for attribute values outside [0, 1], unequal attribute vectors or labels outside the classes.
 * @concept zero-shot-learning
 * @index estimator Direct attribute prediction: zero-shot class scores from per-attribute classifiers.
 * @example
 * ```ts
 * import { attributeClassifier } from 'omai-engine/learn'
 * import { linearModel } from 'omai-engine/linear'
 * import { toArray } from 'omai-engine/tensor'
 * // Classes 0, 1, 2 have attributes (0, 0), (1, 0), (0, 1); class 3 = (1, 1) is never seen.
 * const attributes = [[0, 0], [1, 0], [0, 1], [1, 1]]
 * const x = [[0, 0], [0.1, 0], [3, 0], [3.1, 0.2], [0, 3], [0.2, 3.1]]
 * const estimator = linearModel({ family: 'binomial', alpha: 0.01 })
 * const f = attributeClassifier({ attributes, estimator }).fit({ x, y: [0, 0, 1, 1, 2, 2] })
 * toArray(f.predict([[3, 3]])) // => [3]
 * ```
 */
export function attributeClassifier<E extends Estimator>(
  hyper: Pick<AttributeClassifierHyper, 'attributes' | 'estimator'> &
    Partial<Pick<AttributeClassifierHyper, 'clip'>> & { readonly estimator: E },
): Holding<AttributeClassifierEstimator, E> {
  const full_ = checked({ clip: 1e-6, ...hyper })
  const descriptionOf = (h: AttributeClassifierHyper): Tensor => tensor(h.attributes.map((row) => [...row]))
  return holding(
    steppedEstimator<
      AttributeClassifierHyper,
      AttributeClassifierParams,
      AttributeClassifierVerbs,
      ClassifierAnswers,
      NoChannels,
      AttributePredictChannels,
      readonly AttributeModel[],
      AttributeQueryOptions
    >(
      {
        name: 'attribute-classifier',
        kind: 'classifier',
        defaults: full_,
        update: (h, changes) => checked({ ...h, ...changes } as AttributeClassifierHyper),
        channels: { fit: NO_CHANNELS, predict: ATTRIBUTE_PREDICT },
        fit: (data: LearnData, h, options, report): AttributeClassifierParams => {
          const problem = report.span('init', () => attributeProblem(data, h))
          // Each attribute's classifier is a run of its own under this fit, so that their steps do not mix into one series.
          const { tracer, policy, ...rest } = options
          const own =
            options.parent === undefined && tracer?.enabled === true
              ? startRun(tracer, {
                  name: 'attribute-classifier',
                  seed: null,
                  config: {},
                  ...(policy === undefined ? {} : { policy }),
                })
              : undefined
          const parent = options.parent ?? own
          const inner: FitOptions = parent === undefined ? options : { ...rest, parent }
          const fitted = Array.from({ length: problem.width }, (_, k) =>
            report.span('step', () => problem.fit(k, inner)),
          )
          own?.end(
            'completed',
            problem.width,
            {},
            'one classifier for each attribute that varies over the seen classes',
          )
          return problem.params(fitted)
        },
        chain: (p, h) => {
          const description = descriptionOf(h)
          const probabilities = (x: TensorLike): Tensor => {
            const rows = matrixView(x, 'attributeClassifier', { nFeatures: p.features }).n
            const columns = p.models.map((params, k) => {
              if (params === null) return full([rows, 1], p.constants[k] ?? 0.5)
              const fitted = h.estimator.revive(params)
              const out = fitted.predictProba !== undefined ? fitted.predictProba(x) : (fitted.predict?.(x) as Tensor)
              return reshape(positiveColumn(out), [rows, 1])
            })
            return clip(concat(columns, 1), h.clip, 1 - h.clip) as Tensor
          }
          // score[i, c] = sum_k a_ck log p_ik + (1 - a_ck) log (1 - p_ik)
          const scoresOf = (p1: Tensor, classes: readonly number[] | undefined): Tensor => {
            const a = classes === undefined ? description : take(description, [...classes], 0)
            return add2(matmul(log(p1), transpose(a)), matmul(log(sub(1, p1)), transpose(sub(1, a)))) as Tensor
          }
          return (x, step, options) => {
            const classes = options?.classes
            const attributes = step('attributes', () => probabilities(x))
            const scores = step('score', () => scoresOf(attributes(), classes))
            return {
              answers: {
                predicted: step('predicted', () => {
                  const index = argmax(scores(), 1)
                  return (classes === undefined ? index : take(tensor([...classes]), index)) as Tensor
                }),
                proba: step('proba', () => softmax(scores(), 1) as Tensor),
              },
              channels: {
                'query/attributes': step('query/attributes', () => ({ values: attributes() as Tensor<'float64'> })),
                'query/score': step('query/score', () => ({ values: scores() as Tensor<'float64'> })),
              },
            }
          }
        },
        verbs: (p, h, chain) => ({
          classes: h.attributes.map((_, c) => c),
          nFeaturesIn: p.features,
          seen: p.seen,
          attributeProbabilities: (x) => chain(x).channels['query/attributes']().values,
          scores: (x, classes) => chain(x, asked(classes)).channels['query/score']().values,
          predict: (x, classes) => chain(x, asked(classes)).answers.predicted(),
          predictProba: (x) => chain(x).answers.proba(),
        }),
      },
      {
        open: (data, h, options) => {
          const problem = attributeProblem(data, h)
          return {
            algorithm: {
              name: 'attribute-classifier',
              config: { attributes: problem.width },
              // One attribute a step: its classifier, or its constant when it does not vary over the seen classes.
              init: (): readonly AttributeModel[] => [],
              step: (s) => [...s, problem.fit(s.length, options)],
              done: (s) => (s.length >= problem.width ? 'completed' : undefined),
              reason: () => 'one classifier for each attribute that varies over the seen classes',
            },
            params: (s) => problem.params(s),
            observe: () => ({}),
            maxSteps: problem.width,
          }
        },
      },
      full_,
    ),
    'estimator',
    hyper.estimator,
  )
}

/** The model of one attribute: the parameters of its classifier, or its probability when it is constant. */
type AttributeModel = { readonly model: Json | null; readonly constant: number | null }

// The classifiers of the attributes, one at a time, and the parameters they make.
function attributeProblem(
  data: LearnData,
  h: AttributeClassifierHyper,
): {
  readonly width: number
  fit(k: number, options: FitOptions): AttributeModel
  params(fitted: readonly AttributeModel[]): AttributeClassifierParams
} {
  const width = h.attributes[0]?.length ?? 0
  const description = tensor(h.attributes.map((row) => [...row]))
  const column = (k: number): Value => reshape(sliceAxis(description, 1, k, k + 1), [-1])
  if (data.y === undefined) throw new OmaiError('value', 'attributeClassifier: needs class labels y')
  const labels = asTensor(data.y)
  const y = Array.from(toFlat(labels))
  if (y.some((c) => !Number.isInteger(c) || c < 0 || c >= h.attributes.length)) {
    throw new OmaiError('value', 'attributeClassifier: labels must be class indices into the attributes')
  }
  const seen = [...new Set(y)].sort((a, b) => a - b)
  return {
    width,
    fit: (k, options) => {
      const onSeen = take(column(k), seen, 0)
      const varies = item(max(onSeen)) >= 0.5 && item(min(onSeen)) < 0.5
      if (!varies) return { model: null, constant: item(max(onSeen)) >= 0.5 ? 1 : 0 }
      const target = cast(greaterEqual(take(column(k), labels, 0), 0.5), 'float64')
      return { model: h.estimator.fit({ x: data.x, y: target }, options).params, constant: null }
    },
    // An attribute not yet fitted has neither a model nor a constant, and a query takes a half for it.
    params: (fitted) => ({
      seen,
      features: matrixView(data.x, 'attributeClassifier').d,
      models: Array.from({ length: width }, (_, k) => fitted[k]?.model ?? null),
      constants: Array.from({ length: width }, (_, k) => fitted[k]?.constant ?? null),
    }),
  }
}

/** The options of a query about the classes asked for. */
const asked = (classes: readonly number[] | undefined): AttributeQueryOptions =>
  classes === undefined ? {} : { classes }

/** The hyperparameters, if the class descriptions are a matrix of values in [0, 1]. */
function checked(hyper: AttributeClassifierHyper): AttributeClassifierHyper {
  const width = hyper.attributes[0]?.length ?? 0
  if (hyper.attributes.some((row) => row.length !== width)) {
    throw new OmaiError('value', 'attributeClassifier: every class needs the same number of attributes')
  }
  if (hyper.attributes.some((row) => row.some((v) => !(v >= 0 && v <= 1)))) {
    throw new OmaiError('value', 'attributeClassifier: attribute values must lie in [0, 1]')
  }
  return hyper
}

const add2 = (a: Value, b: Value): Value => sub(a, mul(b, -1))

/**
 * Calibrated stacking for generalised zero-shot classification (Chao et al., 2016): subtract `gamma` from the scores of the
 * seen classes, so that a classifier trained on them does not always prefer them to the unseen classes. A larger gamma
 * trades accuracy on seen classes for accuracy on unseen ones.
 *
 * @param scores - Class scores `[n, classes]`.
 * @param seen - The indices of the seen classes.
 * @param gamma - The amount to subtract.
 * @returns The calibrated scores.
 * @concept zero-shot-learning
 * @index function Calibrated stacking for generalised zero-shot classification.
 * @example
 * ```ts
 * import { calibratedStacking } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(calibratedStacking([[-1, -2, -1.5]], [0, 1], 0.75)) // => [[-1.75, -2.75, -1.5]]
 * ```
 */
export function calibratedStacking(scores: TensorLike, seen: readonly number[], gamma: number): Tensor {
  const s = asTensor(scores)
  const classes = s.shape[s.shape.length - 1] ?? 0
  const mask = sum(oneHot(seen, classes), 0)
  return sub(s, mul(mask, gamma)) as Tensor
}

/** The accuracies of {@link generalisedZeroShot}. */
export interface GeneralisedZeroShot {
  /** The mean per-class accuracy over the seen classes that occur in the truth. */
  readonly seen: number
  /** The mean per-class accuracy over the unseen classes that occur in the truth. */
  readonly unseen: number
  /** The harmonic mean of the two (0 when either is 0). */
  readonly harmonic: number
  /** The accuracy of every class `[classes]` (NaN for a class that does not occur in the truth). */
  readonly perClass: Tensor
}

/**
 * The generalised zero-shot metric (Xian et al., 2018): the accuracy of each class on the examples of that class,
 * averaged over the seen classes and over the unseen ones, and their harmonic mean, which is high only when both are.
 *
 * @param predicted - The predicted class of each example `[n]`.
 * @param truth - The true class of each example `[n]`.
 * @param seen - The indices of the seen classes.
 * @param classes - The number of classes (default: one more than the largest label).
 * @returns The seen, unseen and harmonic accuracies and the accuracy of each class.
 * @throws OmaiError with code `shape` when the predictions and the truth differ in length.
 * @concept zero-shot-learning
 * @index function Generalised zero-shot accuracy: per-class accuracy on seen and unseen classes and its harmonic mean.
 * @example
 * ```ts
 * import { generalisedZeroShot } from 'omai-engine/learn'
 * // Classes 0 and 1 are seen: both right. Class 2 is unseen: 1 of 2 right. Harmonic mean 2 * 1 * 0.5 / 1.5.
 * generalisedZeroShot([0, 1, 2, 0], [0, 1, 2, 2], [0, 1]).harmonic.toFixed(4) // => '0.6667'
 * ```
 */
export function generalisedZeroShot(
  predicted: TensorLike,
  truth: TensorLike,
  seen: readonly number[],
  classes?: number,
): GeneralisedZeroShot {
  const p = asTensor(predicted)
  const t = asTensor(truth)
  if (p.shape[0] !== t.shape[0])
    throw new OmaiError('shape', 'generalisedZeroShot: predictions and truth differ in length')
  const C = classes ?? Math.max(item(max(t)), item(max(p))) + 1
  const member = oneHot(t, C)
  const right = sum(mul(member, reshape(cast(equal(p, t), 'float64'), [-1, 1])), 0)
  const count = sum(member, 0)
  const perClass = div(right, maximum(count, 1))
  const present = toFlat(count)
  const accuracy = toFlat(perClass)
  const isSeen = new Set(seen)
  const mean = (wanted: boolean): number => {
    const classesOf = Array.from({ length: C }, (_, c) => c).filter(
      (c) => isSeen.has(c) === wanted && (present[c] ?? 0) > 0,
    )
    return classesOf.length === 0
      ? Number.NaN
      : classesOf.reduce((s, c) => s + (accuracy[c] ?? 0), 0) / classesOf.length
  }
  const [s, u] = [mean(true), mean(false)]
  return {
    seen: s,
    unseen: u,
    harmonic: s + u > 0 ? (2 * s * u) / (s + u) : 0,
    perClass: div(perClass, div(count, maximum(count, 1e-300))) as Tensor,
  }
}
