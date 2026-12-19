/**
 * What a classifier built from per-class scores offers, for the estimators of every domain: the verbs read from the
 * scores (labels by argmax, probabilities by softmax, the decision function), the answers of a query read from one
 * evaluation of them, and the default scores of a classifier (accuracy) and of a regressor (R squared).
 */

import { argmaxOf, logSumExpOf } from '../base/index.ts'
import { accuracyScore, r2Score } from '../metrics/index.ts'
import { fromStorage, type Tensor, type TensorLike } from '../tensor/index.ts'
import type { Step, Steps } from '../trace/index.ts'
import type { LearnData } from './estimator.ts'
import { type MatrixView, matrixView } from './validation.ts'

/** The verbs every classifier built from class scores offers. */
export interface ScoreClassifierVerbs {
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  readonly predictLogProba: (x: TensorLike) => Tensor
  readonly decisionFunction: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
}

const optionalWeights = (data: LearnData): { readonly sampleWeight?: TensorLike } =>
  data.weights === undefined ? {} : { sampleWeight: data.weights }

/**
 * The default score of a classifier: accuracy.
 *
 * @param predict - The classifier's predict.
 * @returns The score of a dataset: the accuracy of the predictions, weighted by the dataset's weights.
 * @example
 * ```ts
 * import { accuracyOf } from 'omai-engine/estimator'
 * import { tensor } from 'omai-engine/tensor'
 * accuracyOf(() => tensor([0, 1, 1]))({ x: [[0], [1], [2]], y: [0, 1, 1] }) // => 1
 * ```
 */
export function accuracyOf(predict: (x: TensorLike) => Tensor): (data: LearnData) => number {
  return (data) => accuracyScore(data.y ?? [], predict(data.x), optionalWeights(data)).estimate.value
}

/**
 * The default score of a regressor: R squared.
 *
 * @param predict - The regressor's predict.
 * @returns The score of a dataset: the coefficient of determination, weighted by the dataset's weights.
 * @example
 * ```ts
 * import { r2Of } from 'omai-engine/estimator'
 * import { tensor } from 'omai-engine/tensor'
 * r2Of(() => tensor([1, 2, 3]))({ x: [[0], [1], [2]], y: [1, 2, 3] }) // => 1
 * ```
 */
export function r2Of(predict: (x: TensorLike) => Tensor): (data: LearnData) => number {
  return (data) => r2Score(data.y ?? [], predict(data.x), optionalWeights(data)).estimate.value
}

/** Class scores `[n, k]`: a float64 tensor, or its values row by row. */
export type ClassScores = Float64Array | Tensor

const scoreValues = (s: ClassScores): Float64Array => (s instanceof Float64Array ? s : (s.data as Float64Array))

/** The log posterior of each class from the scores, row-major `[n, k]`. */
function logProbaFrom(s: Float64Array, k: number): Float64Array {
  const out = new Float64Array(s.length)
  for (let i = 0; i < s.length / k; i++) {
    const row = s.subarray(i * k, (i + 1) * k)
    const z = logSumExpOf(row)
    for (let c = 0; c < k; c++) out[i * k + c] = Number.isFinite(z) ? (row[c] ?? 0) - z : Number.NEGATIVE_INFINITY
  }
  return out
}

/**
 * The label of the best score of each row of `[n, k]` scores (ties to the first class).
 *
 * @param classes - The class labels, one per score column.
 * @param s - The scores, row-major `[n, k]`.
 * @returns The labels `[n]`.
 * @example
 * ```ts
 * import { labelsFromScores } from 'omai-engine/estimator'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(labelsFromScores([3, 7], Float64Array.from([0.1, 0.9, 2, 1]))) // => [7, 3]
 * ```
 */
export function labelsFromScores(classes: readonly number[], s: Float64Array): Tensor {
  const k = classes.length
  const out = new Float64Array(s.length / k)
  for (let i = 0; i < out.length; i++) out[i] = classes[argmaxOf(s.subarray(i * k, (i + 1) * k))] ?? Number.NaN
  return fromStorage(out, [out.length], 'float64')
}

/**
 * The posterior of each class, `[n, k]`, by the softmax of the scores.
 *
 * @param s - The scores, row-major `[n, k]`.
 * @param k - The number of classes.
 * @returns The probabilities `[n, k]`.
 * @example
 * ```ts
 * import { probaFromScores } from 'omai-engine/estimator'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(probaFromScores(Float64Array.from([0, 0]), 2)) // => [0.5, 0.5]
 * ```
 */
export function probaFromScores(s: Float64Array, k: number): Tensor {
  const out = logProbaFrom(s, k).map((v) => Math.exp(v))
  return fromStorage(out, [s.length / k, k], 'float64')
}

/**
 * The answers of a classifier, both read from one evaluation of its class scores.
 *
 * @param classes - The class labels, one per score column.
 * @param step - The query's steps.
 * @param scored - The step that gives the class scores `[n, k]`.
 * @returns The `predicted` and `proba` steps.
 * @example
 * ```ts
 * import { scoredAnswers } from 'omai-engine/estimator'
 * import { toFlat } from 'omai-engine/tensor'
 * import { steps } from 'omai-engine/trace'
 * const step = steps()
 * const answers = scoredAnswers([0, 1], step, step('score', () => Float64Array.from([1, 3])))
 * toFlat(answers.predicted()) // => [1]
 * ```
 */
export function scoredAnswers(
  classes: readonly number[],
  step: Steps,
  scored: Step<ClassScores>,
): { readonly predicted: Step<Tensor>; readonly proba: Step<Tensor> } {
  return {
    predicted: step('predicted', () => labelsFromScores(classes, scoreValues(scored()))),
    proba: step('proba', () => probaFromScores(scoreValues(scored()), classes.length)),
  }
}

/**
 * The verbs of a classifier from its per-class joint log scores (`log prior + log likelihood`, up to a constant): the
 * posterior by softmax, the labels by argmax (ties to the first class), and the decision function (the difference of
 * the two scores for two classes, the scores otherwise, as scikit-learn).
 *
 * @param classes - The class labels, one per score column.
 * @param d - The number of features.
 * @param scores - The class scores `[n, k]` of the rows of a matrix view.
 * @param who - The caller's name, for errors.
 * @returns The verbs.
 * @example
 * ```ts
 * import { classifierFromScores } from 'omai-engine/estimator'
 * import { toFlat } from 'omai-engine/tensor'
 * const verbs = classifierFromScores([0, 1], 1, (m) => Float64Array.from([0, m.data[0] ?? 0]), 'demo')
 * toFlat(verbs.predict([[2]])) // => [1]
 * ```
 */
export function classifierFromScores(
  classes: readonly number[],
  d: number,
  scores: (m: MatrixView) => ClassScores,
  who: string,
): ScoreClassifierVerbs {
  const k = classes.length
  const read = (x: TensorLike): { readonly m: MatrixView; readonly s: Float64Array } => {
    const m = matrixView(x, who, { nFeatures: d })
    return { m, s: scoreValues(scores(m)) }
  }
  const logProba = (x: TensorLike): Float64Array => logProbaFrom(read(x).s, k)
  const predict = (x: TensorLike): Tensor => labelsFromScores(classes, read(x).s)
  return {
    classes,
    nFeaturesIn: d,
    predict,
    predictProba: (x) => probaFromScores(read(x).s, k),
    predictLogProba: (x) => {
      const lp = logProba(x)
      return fromStorage(lp, [lp.length / k, k], 'float64')
    },
    decisionFunction: (x) => {
      const { m, s } = read(x)
      if (k !== 2) return fromStorage(Float64Array.from(s), [m.n, k], 'float64')
      const out = new Float64Array(m.n)
      for (let i = 0; i < m.n; i++) out[i] = (s[i * 2 + 1] ?? 0) - (s[i * 2] ?? 0)
      return fromStorage(out, [m.n], 'float64')
    },
    score: accuracyOf(predict),
  }
}
