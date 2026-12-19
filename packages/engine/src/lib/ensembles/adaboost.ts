/**
 * AdaBoost (Freund and Schapire 1997; Zhu et al. 2009 for the multiclass forms; Drucker 1997 for regression) over any
 * base estimator, a decision stump by default: weak learners fitted in sequence, each on rows reweighted towards those
 * the ensemble so far gets wrong, one round per step. SAMME votes with each member's weight log((1 - err) / err) +
 * log(K - 1); SAMME.R uses the members' class probabilities and weights none; AdaBoost.R2 fits regression trees to
 * weighted resamples and predicts the weighted median. The search for the best weighted decision stump over a pool of
 * feature columns is shared with the Haar-feature cascade of `vision`, which is the same algorithm over a different
 * pool of features.
 */

import type { Json } from '../base/index.ts'
import { argmaxOf, maxOf, OmaiError } from '../base/index.ts'
import { categorical, type Distribution } from '../dists/index.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type ObservableEstimator,
  observable,
} from '../estimator/bases/observable.ts'
import {
  type Estimator,
  type Fitted,
  type FittedFacts,
  type Holding,
  holding,
  type LearnData,
  type Verbs,
  withDefaultScore,
} from '../estimator/estimator.ts'
import { fittedEnd, innerFitOptions, type MemberEnd, membersFault } from '../estimator/members.ts'
import { checkOptions } from '../estimator/options.ts'
import { encodeLabels, matrixView, rowsOf, sampleWeightsOf, takeData, targetVector } from '../estimator/validation.ts'
import type { Exposition } from '../exposition/index.ts'
import { type BalancedBagOptions, balancedBag } from '../learn/preprocessing/resampling.ts'
import { choice as drawRows, foldIn, type Key } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  asTensor,
  div,
  fromStorage,
  matmul,
  stack,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type Contract,
  channelWriter,
  defineContract,
  derived,
  divergedIfNotFinite,
} from '../trace/index.ts'
import { decisionTreeClassifier, decisionTreeRegressor } from '../trees/decision-tree.ts'
import { memberProba, stagesFromRun, stagesOf } from './_stages.ts'
import {
  ADABOOST_CLASSIFIER_PREDICT,
  ADABOOST_FIT,
  ADABOOST_REGRESSOR_PREDICT,
  type AdaBoostFitChannels,
  type AdaBoostPredictChannels,
  type EnsembleAnswers,
  type MemberChannels,
} from './channels.ts'

/** A decision stump on one feature column: votes 1 when `polarity * value < polarity * threshold`. */
export interface Stump {
  readonly feature: number
  readonly threshold: number
  readonly polarity: 1 | -1
  /** The weighted error of the stump on the labels it was searched against. */
  readonly error: number
}

/**
 * The decision stump of least weighted error over a pool of feature columns, both polarities, thresholds between
 * consecutive sorted values (and beyond both ends). Ties go to the first feature, then to the earlier threshold, then to
 * polarity 1. The weak-learner search of Viola and Jones's cascade and of AdaBoost over stumps.
 *
 * @param values - `values[j][i]` is feature j of row i.
 * @param order - `order[j]` lists the rows by increasing `values[j]` (sort once, reuse each round).
 * @param positive - Whether row i is a positive example.
 * @param weights - The row weights (they need not sum to one; the error is in their units).
 * @returns The best stump and its weighted error.
 * @concept boosting
 * @example
 * ```ts
 * import { bestStump } from 'omai-engine/ensembles'
 * const values = [[0.1, 0.4, 0.6, 0.9]]
 * const stump = bestStump(values, [[0, 1, 2, 3]], (i) => i >= 2, [0.25, 0.25, 0.25, 0.25])
 * [stump.threshold, stump.polarity, stump.error] // => [0.5, -1, 0]
 * ```
 */
export function bestStump(
  values: readonly ArrayLike<number>[],
  order: readonly (readonly number[])[],
  positive: (row: number) => boolean,
  weights: ArrayLike<number>,
): Stump {
  const n = weights.length
  let tPos = 0
  let tNeg = 0
  for (let i = 0; i < n; i++) {
    if (positive(i)) tPos += weights[i] ?? 0
    else tNeg += weights[i] ?? 0
  }
  let best: Stump = { error: Number.POSITIVE_INFINITY, feature: 0, threshold: 0, polarity: 1 }
  for (const [j, idx] of order.entries()) {
    const v = values[j] as ArrayLike<number>
    let sPos = 0
    let sNeg = 0
    for (let q = 0; q <= n; q++) {
      // Split before sorted position q: below are the first q rows.
      if (q === 0 || q === n || (v[idx[q] ?? 0] ?? 0) !== (v[idx[q - 1] ?? 0] ?? 0)) {
        const threshold =
          q === 0
            ? (v[idx[0] ?? 0] ?? 0) - 1
            : q === n
              ? (v[idx[n - 1] ?? 0] ?? 0) + 1
              : ((v[idx[q] ?? 0] ?? 0) + (v[idx[q - 1] ?? 0] ?? 0)) / 2
        // Polarity 1 votes positive below the threshold; -1 above.
        const e1 = sNeg + (tPos - sPos)
        const e2 = sPos + (tNeg - sNeg)
        if (e1 < best.error) best = { error: e1, feature: j, threshold, polarity: 1 }
        if (e2 < best.error) best = { error: e2, feature: j, threshold, polarity: -1 }
      }
      if (q < n) {
        const i = idx[q] ?? 0
        if (positive(i)) sPos += weights[i] ?? 0
        else sNeg += weights[i] ?? 0
      }
    }
  }
  return best
}

/**
 * The rows ordered by increasing value, for {@link bestStump} (a stable sort).
 *
 * @param values - One feature column.
 * @returns The row indices, smallest value first.
 * @example
 * ```ts
 * import { sortedRows } from 'omai-engine/ensembles'
 * sortedRows([0.3, 0.1, 0.2]) // => [1, 2, 0]
 * ```
 */
export function sortedRows(values: ArrayLike<number>): number[] {
  return Array.from({ length: values.length }, (_, i) => i).sort((a, b) => (values[a] ?? 0) - (values[b] ?? 0))
}

/** Which AdaBoost: SAMME votes, SAMME.R averages log probabilities. */
export type AdaBoostAlgorithm = 'SAMME' | 'SAMME.R'

/** Hyperparameters of the AdaBoost estimators. */
export interface AdaBoostHyper {
  /** The weak learner (default a stump for classification, a depth-3 tree for regression). */
  readonly estimator: Estimator
  readonly nEstimators: number
  readonly learningRate: number
  /** Classification: SAMME (default) or SAMME.R (the base must give probabilities). */
  readonly algorithm: AdaBoostAlgorithm
  /** Regression: the loss of AdaBoost.R2. */
  readonly loss: 'linear' | 'square' | 'exponential'
  /**
   * Classification: fit each member on a class-balanced random sample of the rows (RUSBoost, see {@link balancedBag}),
   * with the row weights of the sample; the errors and the reweighting still use all the rows.
   */
  readonly balance?: BalancedBagOptions
}

/** The state of the AdaBoost algorithms. */
export interface AdaBoostState {
  /** The row weights the next member will be fitted to. */
  readonly sampleWeight: Float64Array
  readonly members: readonly Json[]
  /** Each member's weight in the vote (all 1 for SAMME.R), and its weighted error. */
  readonly weights: readonly number[]
  readonly errors: readonly number[]
  /** The row weights each member was fitted to. */
  readonly fittedTo: readonly Float64Array[]
  /** Classification: the running decision over the training rows, `[n * k]`. */
  readonly decision: Float64Array
  /** After each member: the ensemble's training accuracy (classification) or R^2 (regression). */
  readonly scores: readonly number[]
  readonly stopped: boolean
  /** What ended boosting before its rounds were done. */
  readonly why?: string
  /** How that stop ends the run: converged for a perfect member, completed for one no better than chance. */
  readonly verdict?: 'converged' | 'completed'
  /** How each member's fit ended (null for one with no run), for the ensemble's end. */
  readonly ends?: readonly (MemberEnd | null)[]
}

/** Parameters of a fitted AdaBoost ensemble. */
export type AdaBoostParams = {
  readonly members: Json[]
  readonly weights: number[]
  readonly classes: number[]
  readonly nFeatures: number
  readonly algorithm: AdaBoostAlgorithm
}

/** Verbs and facts of a fitted AdaBoost ensemble. */
export interface AdaBoostVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba?: (x: TensorLike) => Tensor
  readonly predictDistribution?: (x: TensorLike) => Distribution
  /**
   * Classification: the decision after each member (scikit-learn's `staged_decision_function`), one entry per member:
   * `[m]` margins of the second class for two classes, `[m * k]` row-major otherwise.
   */
  readonly stagedDecisionFunction?: (x: TensorLike) => Float64Array[]
  /** The prediction after each member (scikit-learn's `staged_predict`): labels, or the weighted median for R2. */
  readonly stagedPredict: (x: TensorLike) => Tensor[]
  readonly nFeaturesIn: number
  /**
   * The members' importances weighted by their weights (scikit-learn's `feature_importances_`), when every member
   * has importances.
   */
  readonly featureImportances?: readonly number[]
}

/**
 * The paths of AdaBoost: the member's error and weight, the ensemble's training error and score, the row weights the
 * member was fitted to, the stop event, and the derived `boost/weights`, `boost/stump` and `model/margins`.
 *
 * @example
 * ```ts
 * import type { AdaBoostPath } from 'omai-engine/ensembles'
 * const path: AdaBoostPath = 'boost/alpha'
 * path // => 'boost/alpha'
 * ```
 */
export type AdaBoostPath =
  | 'boost/error'
  | 'boost/alpha'
  | 'boost/trainingError'
  | 'boost/stumps'
  | 'ensemble/trainScore'
  | 'ensemble/target'
  | 'boost/stopped'
  | 'boost/weights'
  | 'boost/stump'
  | 'model/margins'

/** An AdaBoost estimator of either task. */
export type AdaBoostEstimator = ObservableEstimator<
  AdaBoostHyper,
  AdaBoostState,
  AdaBoostParams,
  AdaBoostVerbs,
  AdaBoostPath,
  EnsembleAnswers,
  AdaBoostFitChannels,
  MemberChannels
>

/** An AdaBoost classifier: its queries answer `proba` and report the decision for each class. */
export type AdaBoostClassifierEstimator = ObservableEstimator<
  AdaBoostHyper,
  AdaBoostState,
  AdaBoostParams,
  AdaBoostVerbs,
  AdaBoostPath,
  ClassifierAnswers,
  AdaBoostFitChannels,
  AdaBoostPredictChannels
>

const EPS = Number.EPSILON

/** SAMME.R's per-class contribution of one member's class probabilities: (K - 1) (log p_c - mean log p). */
function realDecision(proba: Float64Array, k: number): Float64Array {
  const out = new Float64Array(proba.length)
  for (let i = 0; i < proba.length / k; i++) {
    let mean = 0
    for (let c = 0; c < k; c++) mean += Math.log(Math.max(proba[i * k + c] ?? 0, EPS)) / k
    for (let c = 0; c < k; c++) out[i * k + c] = (k - 1) * (Math.log(Math.max(proba[i * k + c] ?? 0, EPS)) - mean)
  }
  return out
}

/** A one-hot vote in SAMME's coding: 1 for the voted class, -1 / (K - 1) for the others. */
function codedVote(vote: Float64Array, k: number): Float64Array {
  return vote.map((v) => (v > 0 ? 1 : -1 / (k - 1)))
}

/** The decision of a SAMME or SAMME.R ensemble: the summed votes, over the summed weights for SAMME. */
function decisionOf(
  members: readonly (readonly [Float64Array, number])[],
  k: number,
  algorithm: AdaBoostAlgorithm,
): Float64Array {
  const len = members[0]?.[0].length ?? 0
  const sum = new Float64Array(len)
  let total = 0
  for (const [out, w] of members) {
    total += w
    const contribution = algorithm === 'SAMME.R' ? realDecision(out, k) : codedVote(out, k)
    for (let i = 0; i < len; i++) sum[i] = (sum[i] ?? 0) + (algorithm === 'SAMME.R' ? 1 : w) * (contribution[i] ?? 0)
  }
  if (algorithm === 'SAMME') for (let i = 0; i < len; i++) sum[i] = (sum[i] ?? 0) / (total || 1)
  else for (let i = 0; i < len; i++) sum[i] = (sum[i] ?? 0) / (members.length || 1)
  return sum
}

/** Softmax rows of the decision divided by K - 1 (binary SAMME: of [-d, d] / 2), as scikit-learn's predict_proba. */
function probaOf(decision: Float64Array, k: number): Float64Array {
  const m = decision.length / k
  const out = new Float64Array(m * k)
  for (let i = 0; i < m; i++) {
    const row = Array.from({ length: k }, (_, c) => (decision[i * k + c] ?? 0) / (k - 1))
    const z = k === 2 ? [((row[0] ?? 0) - (row[1] ?? 0)) / 2, ((row[1] ?? 0) - (row[0] ?? 0)) / 2] : row
    const max = maxOf(z)
    const e = z.map((v) => Math.exp(v - max))
    const s = e.reduce((a, b) => a + b, 0)
    for (let c = 0; c < k; c++) out[i * k + c] = (e[c] ?? 0) / s
  }
  return out
}

/** The weighted median of member predictions (AdaBoost.R2's combination). */
function weightedMedianPredict(preds: readonly Float64Array[], weights: readonly number[]): Float64Array {
  const m = preds[0]?.length ?? 0
  const total = weights.reduce((a, b) => a + b, 0)
  return Float64Array.from({ length: m }, (_, i) => {
    const order = preds.map((_, s) => s).sort((a, b) => (preds[a]?.[i] ?? 0) - (preds[b]?.[i] ?? 0))
    let acc = 0
    for (const s of order) {
      acc += weights[s] ?? 0
      if (acc >= 0.5 * total) return preds[s]?.[i] ?? 0
    }
    return preds[order[order.length - 1] ?? 0]?.[i] ?? 0
  })
}

/**
 * The weighted median of the members' outputs at every row, stage after stage (AdaBoost.R2's combination, as
 * {@link weightedMedianPredict} reads it). Each row keeps the members ordered by output, ties by member index as a stable
 * sort of the members gives them; a new member is inserted into every row's order and the median is read by adding the
 * weights in that order, so a stage costs O(rows x members) where sorting the members of every row costs O(rows x
 * members x log members). The order belongs to one list of members: given another (a run resumed from a checkpoint, a
 * step taken from an earlier state) it is built again from the members given.
 */
function medianTracker(
  rows: number,
  capacity: number,
): (
  previous: readonly Json[],
  members: readonly Json[],
  outputs: readonly Float64Array[],
  weights: readonly number[],
) => Float64Array {
  let list: readonly Json[] | undefined
  let stride = capacity
  let order = new Int32Array(0)
  return (previous, members, outputs, weights) => {
    const m = members.length
    let from = previous.length
    if (list !== previous || m > stride || order.length === 0) {
      stride = Math.max(stride, m)
      order = new Int32Array(rows * stride)
      from = 0
    }
    for (let s = from; s < m; s++) {
      const out = outputs[s] as Float64Array
      for (let i = 0; i < rows; i++) {
        const base = i * stride
        const v = out[i] ?? 0
        // After the last member whose output is not above this one: a later member goes behind its equals.
        let lo = 0
        let hi = s
        while (lo < hi) {
          const mid = (lo + hi) >> 1
          if ((outputs[order[base + mid] ?? 0]?.[i] ?? 0) <= v) lo = mid + 1
          else hi = mid
        }
        order.copyWithin(base + lo + 1, base + lo, base + s)
        order[base + lo] = s
      }
    }
    list = members
    const half = 0.5 * weights.reduce((a, b) => a + b, 0)
    const median = new Float64Array(rows)
    for (let i = 0; i < rows; i++) {
      const base = i * stride
      let pick = order[base + m - 1] ?? 0
      let acc = 0
      for (let q = 0; q < m; q++) {
        const s = order[base + q] ?? 0
        acc += weights[s] ?? 0
        if (acc >= half) {
          pick = s
          break
        }
      }
      median[i] = outputs[pick]?.[i] ?? 0
    }
    return median
  }
}

/** Each member's prediction of the rows. */
function memberValuesOf(fitted: readonly Fitted[], x: TensorLike): Float64Array[] {
  return fitted.map((f) => Float64Array.from(toFlat((f.predict as NonNullable<Verbs['predict']>)(x))))
}

/** Each member's output on the rows and its weight: probabilities (SAMME.R) or one-hot votes (SAMME). */
function memberVotes(p: AdaBoostParams, fitted: readonly Fitted[], x: TensorLike): (readonly [Float64Array, number])[] {
  const k = p.classes.length
  return fitted.map((f, i) => {
    if (p.algorithm === 'SAMME.R') return [memberProba(f, x, p.classes), 1] as const
    const pred = toFlat((f.predict as NonNullable<Verbs['predict']>)(x))
    const out = new Float64Array(pred.length * k)
    pred.forEach((v, r) => {
      out[r * k + p.classes.indexOf(v)] = 1
    })
    return [out, p.weights[i] ?? 0] as const
  })
}

/** The class of the largest decision of each row. */
function labelsOfDecision(d: Float64Array, classes: readonly number[]): Tensor {
  const k = classes.length
  const m = d.length / k
  return fromStorage(
    Float64Array.from({ length: m }, (_, i) => classes[argmaxOf(d.subarray(i * k, (i + 1) * k))] ?? 0),
    [m],
    'float64',
  )
}

/** The weighted median of member predictions, as a vector. */
function medianOfMembers(preds: readonly Float64Array[], weights: readonly number[]): Tensor {
  const v = weightedMedianPredict(preds, weights)
  return fromStorage(v, [v.length], 'float64')
}

/**
 * The members' feature importances averaged with the members' weights (scikit-learn's `feature_importances_` of a
 * weight-boosting ensemble), or undefined when a member has none.
 */
function weightedImportances(fitted: readonly Fitted[], weights: readonly number[]): number[] | undefined {
  const each = fitted.map((f) => (f as { readonly featureImportances?: readonly number[] }).featureImportances)
  if (each.length === 0 || each.some((v) => v === undefined)) return undefined
  const total = weights.reduce((a, b) => a + b, 0)
  const summed = matmul(tensor([weights.slice(0, each.length)]), stack(each as (readonly number[])[]))
  return toFlat(div(summed, total > 0 ? total : 1))
}

/** Prediction of a fitted AdaBoost classifier: the members' votes, the weighted decision, and the classes from it. */
function classifierChain(
  p: AdaBoostParams,
  fitted: readonly Fitted[],
): Chain<EnsembleAnswers, AdaBoostPredictChannels> {
  const k = p.classes.length
  return (x, step) => {
    const outs = step('members', () => memberVotes(p, fitted, x))
    const decision = step('decision', () => decisionOf(outs(), k, p.algorithm))
    const predicted = step('predicted', () => labelsOfDecision(decision(), p.classes))
    const proba = step('proba', () => {
      const d = decision()
      return fromStorage(probaOf(d, k), [d.length / k, k], 'float64')
    })
    const members = step(
      'table',
      () =>
        stack(
          outs().map(([out]) => fromStorage(out, [out.length / k, k], 'float64')),
          1,
        ) as Tensor<'float64'>,
    )
    const score = step('score', () => {
      const d = decision()
      return fromStorage(d, [d.length / k, k], 'float64')
    })
    return { answers: { predicted, proba }, channels: { 'query/members': members, 'query/score': score } }
  }
}

/** Prediction of a fitted AdaBoost.R2 ensemble: the members' predictions and their weighted median. */
function regressorChain(p: AdaBoostParams, fitted: readonly Fitted[]): Chain<EnsembleAnswers, MemberChannels> {
  return (x, step) => {
    const preds = step('members', () => memberValuesOf(fitted, x))
    const predicted = step('predicted', () => medianOfMembers(preds(), p.weights))
    const members = step(
      'table',
      () =>
        stack(
          preds().map((o) => fromStorage(o, [o.length], 'float64')),
          1,
        ) as Tensor<'float64'>,
    )
    return { answers: { predicted }, channels: { 'query/members': members } }
  }
}

/**
 * The AdaBoost estimator under a name: the engine of {@link adaBoostClassifier}, {@link adaBoostRegressor} and RUSBoost.
 *
 * @param name - The estimator's name.
 * @param classifier - Classification (SAMME, SAMME.R) or regression (R2).
 * @param defaults - The hyperparameters in full.
 * @returns The estimator.
 * @example
 * ```ts
 * import { adaBoostEstimator } from 'omai-engine/ensembles'
 * import { decisionTreeClassifier } from 'omai-engine/trees'
 * const estimator = adaBoostEstimator('my-boost', true, {
 *   estimator: decisionTreeClassifier({ maxDepth: 1, record: 0 }),
 *   nEstimators: 5,
 *   learningRate: 1,
 *   algorithm: 'SAMME',
 *   loss: 'linear',
 * })
 * estimator.name // => 'my-boost'
 * ```
 */
export function adaBoostEstimator(name: string, classifier: boolean, defaults: AdaBoostHyper): AdaBoostEstimator {
  const classesOf = (data: LearnData): readonly number[] => (classifier ? encodeLabels(data.y ?? [], name).classes : [])
  const algorithmOf = (given: LearnData, h: AdaBoostHyper): Algorithm<AdaBoostState, AdaBoostPath> => {
    // Every member and every prediction reads the features. Nested arrays are built into a new matrix by each read, and
    // a matrix of its own has a split index of its own, so the matrix is built once: the members then share one index.
    const data: LearnData = { ...given, x: asTensor(given.x) }
    // Infinite features are refused here, under the ensemble's name, and not by its first member.
    matrixView(data.x, name, { allowNaN: true })
    const n = rowsOf(data.x)
    const classes = classesOf(data)
    const k = classes.length
    const y = classifier ? encodeLabels(data.y ?? [], name).codes : targetVector(data.y ?? [], name)
    const w0 = sampleWeightsOf(data.weights, n, name)
    const total0 = w0.reduce((a, b) => a + b, 0)
    if (classifier && k < 2) throw new OmaiError('value', `${name}: needs two classes`)
    /** The rows of a class-balanced sample, with the row weights they carry (RUSBoost). */
    const balancedData = (sw: Float64Array, key: Key): LearnData => {
      const counts = balancedBag(
        Array.from(y, (code) => classes[code] ?? code),
        new Float64Array(n).fill(1),
        h.balance as BalancedBagOptions,
        key,
      )
      const rows = Array.from(counts.keys()).flatMap((i) => new Array<number>(counts[i] ?? 0).fill(i))
      return takeData({ ...data, weights: sw }, rows)
    }
    /** The member's outputs on the training rows: labels as one-hot (SAMME), probabilities (SAMME.R), values. */
    const outputsOf = (params: Json): Float64Array => {
      const f = h.estimator.revive(params)
      if (!classifier) return Float64Array.from(toFlat((f.predict as NonNullable<Verbs['predict']>)(data.x)))
      if (h.algorithm === 'SAMME.R') {
        if (f.predictProba === undefined)
          throw new OmaiError('value', `${name}: SAMME.R needs a base with predictProba`)
        return memberProba(f, data.x, classes)
      }
      const pred = toFlat((f.predict as NonNullable<Verbs['predict']>)(data.x))
      const out = new Float64Array(n * k)
      pred.forEach((v, i) => {
        out[i * k + classes.indexOf(v)] = 1
      })
      return out
    }
    // The regressor's combination reads every earlier member's outputs at every stage. A member's parameters are never
    // changed, so its outputs are computed once, when the member is fitted (or first met, after a resume from a checkpoint).
    const memberOutputs = new WeakMap<object, Float64Array>()
    const cachedOutputsOf = (params: Json): Float64Array => {
      if (typeof params !== 'object' || params === null) return outputsOf(params)
      let out = memberOutputs.get(params)
      if (out === undefined) {
        out = outputsOf(params)
        memberOutputs.set(params, out)
      }
      return out
    }
    const medianOf = medianTracker(n, h.nEstimators)
    return {
      name,
      config: {
        nEstimators: h.nEstimators,
        learningRate: h.learningRate,
        algorithm: classifier ? h.algorithm : h.loss,
      },
      init: () => ({
        sampleWeight: Float64Array.from(w0, (w) => w / total0),
        members: [],
        weights: [],
        errors: [],
        fittedTo: [],
        decision: new Float64Array(n * Math.max(k, 1)),
        scores: [],
        stopped: false,
      }),
      step: (s, ctx) => {
        const sw = s.sampleWeight
        const record = {
          fittedTo: [...s.fittedTo, sw],
        }
        let fitted: Json
        let err: number
        let weight: number
        let next: Float64Array
        let contribution: Float64Array
        let end: MemberEnd | undefined
        let stopNow = false
        if (classifier) {
          const fitData = h.balance === undefined ? { ...data, weights: sw } : balancedData(sw, foldIn(ctx.key, 1))
          const made = h.estimator.fit(fitData, innerFitOptions({}, foldIn(ctx.key, 0), ctx.run))
          fitted = made.params
          end = fittedEnd(made)
          const out = outputsOf(fitted)
          const samme = h.algorithm === 'SAMME'
          // The member's labels, for its weighted error.
          const labels = Array.from({ length: n }, (_, i) => argmaxOf(out.subarray(i * k, (i + 1) * k)))
          const wrong: number[] = labels.map((l, i) => (l === y[i] ? 0 : 1))
          err = wrong.reduce((a, v, i) => a + v * (sw[i] ?? 0), 0) / sw.reduce((a, b) => a + b, 0)
          contribution = out
          if (err <= 0) {
            weight = 1
            next = sw
            stopNow = true
          } else if (samme && err >= 1 - 1 / k) {
            if (s.members.length === 0)
              throw new OmaiError('value', `${name}: the first weak learner is no better than chance`)
            ctx.emit('boost/stopped', { round: s.members.length, reason: 'no better than chance', error: err })
            return { ...s, stopped: true, why: 'a member no better than chance', verdict: 'completed' }
          } else if (samme) {
            weight = h.learningRate * (Math.log((1 - err) / err) + Math.log(k - 1))
            next = Float64Array.from(sw, (v, i) => (wrong[i] && v > 0 ? v * Math.exp(weight) : v))
          } else {
            // SAMME.R: reweight by the member's log probabilities of the true class.
            weight = 1
            next = Float64Array.from(sw, (v, i) => {
              let sum = 0
              for (let c = 0; c < k; c++) {
                const code = c === y[i] ? 1 : -1 / (k - 1)
                sum += code * Math.log(Math.max(out[i * k + c] ?? 0, EPS))
              }
              const exponent = -1 * h.learningRate * ((k - 1) / k) * sum
              return v * Math.exp(exponent * (v > 0 || exponent < 0 ? 1 : 0))
            })
          }
        } else {
          const rows = Array.from(
            toFlat(drawRows(foldIn(ctx.key, 0), n, n, { replace: true, weights: Array.from(sw) })),
          )
          const made = h.estimator.fit(takeData(data, rows), innerFitOptions({}, foldIn(ctx.key, 1), ctx.run))
          fitted = made.params
          end = fittedEnd(made)
          const pred = cachedOutputsOf(fitted)
          contribution = pred
          const abs = Array.from(pred, (p, i) => Math.abs(p - (y[i] ?? 0)))
          const max = maxOf(abs)
          const loss = abs.map((e) => {
            const r = max > 0 ? e / max : 0
            return h.loss === 'square' ? r * r : h.loss === 'exponential' ? 1 - Math.exp(-r) : r
          })
          err = loss.reduce((a, l, i) => a + l * (sw[i] ?? 0), 0)
          if (err <= 0) {
            weight = 1
            next = sw
            stopNow = true
          } else if (err >= 0.5) {
            if (s.members.length === 0) throw new OmaiError('value', `${name}: the first weak learner is too weak`)
            ctx.emit('boost/stopped', { round: s.members.length, reason: 'error of one half or more', error: err })
            return { ...s, stopped: true, why: 'a member with an error of one half or more', verdict: 'completed' }
          } else {
            const beta = err / (1 - err)
            weight = h.learningRate * Math.log(1 / beta)
            next = Float64Array.from(sw, (v, i) => v * beta ** ((1 - (loss[i] ?? 0)) * h.learningRate))
          }
        }
        const total = next.reduce((a, b) => a + b, 0)
        const normalised = total > 0 ? next.map((v) => v / total) : next
        // The ensemble so far, on the training rows.
        let decision = s.decision
        let score: number
        const members = [...s.members, fitted]
        const weights = [...s.weights, weight]
        if (classifier) {
          decision = Float64Array.from(s.decision)
          const add = h.algorithm === 'SAMME.R' ? realDecision(contribution, k) : codedVote(contribution, k)
          for (let i = 0; i < decision.length; i++)
            decision[i] = (decision[i] ?? 0) + (h.algorithm === 'SAMME.R' ? 1 : weight) * (add[i] ?? 0)
          let right = 0
          for (let i = 0; i < n; i++) if (argmaxOf(decision.subarray(i * k, (i + 1) * k)) === y[i]) right++
          score = right / n
        } else {
          const med = medianOf(
            s.members,
            members,
            members.map((m) => cachedOutputsOf(m)),
            weights,
          )
          let sse = 0
          let sst = 0
          const mean = Array.from(y).reduce((a, b) => a + b, 0) / n
          for (let i = 0; i < n; i++) {
            sse += ((y[i] ?? 0) - (med[i] ?? 0)) ** 2
            sst += ((y[i] ?? 0) - mean) ** 2
          }
          score = sst > 0 ? 1 - sse / sst : 1
        }
        if (stopNow) ctx.emit('boost/stopped', { round: members.length, reason: 'a perfect member', error: err })
        const write = channelWriter(ctx, ADABOOST_FIT)
        write('boost/error', () => err)
        write('boost/alpha', () => weight)
        write('boost/trainingError', () => 1 - score)
        write('boost/stumps', () => members.length)
        write('ensemble/trainScore', () => score)
        write('ensemble/target', () => fromStorage(sw, [n], 'float64'))
        return {
          sampleWeight: stopNow ? sw : Float64Array.from(normalised),
          members,
          weights,
          errors: [...s.errors, err],
          fittedTo: record.fittedTo,
          decision,
          scores: [...s.scores, score],
          stopped: stopNow,
          ...(stopNow ? { why: 'a perfect member', verdict: 'converged' as const } : {}),
          ends: [...(s.ends ?? []), end ?? null],
        }
      },
      // Its own tests end the boosting: a perfect member converges it; a member no better than chance ends it
      // completed, with that reason; the rounds running out end it completed. A member whose fit diverged or
      // failed makes it so (membersEnd); the members' counts do not lower it.
      done: (s) => {
        const lost = divergedIfNotFinite(s.errors.at(-1) ?? 0)
        if (lost !== undefined) return lost
        const own = s.stopped ? (s.verdict ?? 'completed') : s.members.length >= h.nEstimators ? 'completed' : undefined
        if (own === undefined) return undefined
        return membersFault(s.ends ?? [])?.status ?? own
      },
      reason: (s, _t, status) => {
        if (status === 'diverged' && !Number.isFinite(s.errors.at(-1) ?? 0))
          return 'the weighted error of a member is not finite'
        if (status === 'diverged' || status === 'failed') return membersFault(s.ends ?? [])?.reason
        return s.stopped ? s.why : `all ${h.nEstimators} rounds done`
      },
    }
  }
  return observable<
    AdaBoostHyper,
    AdaBoostState,
    AdaBoostParams,
    AdaBoostVerbs,
    AdaBoostPath,
    EnsembleAnswers,
    AdaBoostFitChannels,
    MemberChannels
  >(
    {
      // The classifier declares the decision for each class as well; the regressor's table has the members alone.
      channels: { fit: ADABOOST_FIT, predict: classifier ? ADABOOST_CLASSIFIER_PREDICT : ADABOOST_REGRESSOR_PREDICT },
      name,
      kind: classifier ? 'classifier' : 'regressor',
      defaults,
      hyperSpace: (h) =>
        dict({
          nEstimators: int(1, Math.max(300, h.nEstimators), { default: h.nEstimators, label: 'rounds' }),
          learningRate: real(0.01, Math.max(2, h.learningRate), {
            label: 'learning rate',
            description: 'How much each weak learner’s vote counts.',
            log: true,
            default: h.learningRate,
          }),
          ...(classifier
            ? { algorithm: choice(['SAMME', 'SAMME.R'] as const, { default: h.algorithm }) }
            : { loss: choice(['linear', 'square', 'exponential'] as const, { default: h.loss }) }),
        }),
      algorithm: (data, h) => algorithmOf(data, h),
      params: (state, data, h) => ({
        members: [...state.members],
        weights: [...state.weights],
        classes: [...classesOf(data)],
        nFeatures: matrixView(data.x, name, { allowNaN: true }).d,
        algorithm: h.algorithm,
      }),
      chain: (p, h) => {
        const fitted = p.members.map((m) => h.estimator.revive(m))
        return classifier ? classifierChain(p, fitted) : regressorChain(p, fitted)
      },
      verbs: (p, h, chain) => {
        const fitted = p.members.map((m) => h.estimator.revive(m))
        const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
        const importances = weightedImportances(fitted, p.weights)
        const facts = importances === undefined ? {} : { featureImportances: importances }
        if (!classifier) {
          return withDefaultScore('regressor', {
            ...facts,
            predict,
            stagedPredict: (x: TensorLike) => {
              const preds = memberValuesOf(fitted, x)
              return preds.map((_, s) => medianOfMembers(preds.slice(0, s + 1), p.weights.slice(0, s + 1)))
            },
            nFeaturesIn: p.nFeatures,
          })
        }
        const k = p.classes.length
        // The decision after each member: running sums of the votes, normalised as decisionOf normalises.
        const staged = (x: TensorLike): Float64Array[] => {
          const outs = memberVotes(p, fitted, x)
          const len = outs[0]?.[0].length ?? 0
          const sum = new Float64Array(len)
          let total = 0
          return outs.map(([out, w], s) => {
            total += w
            const contribution = p.algorithm === 'SAMME.R' ? realDecision(out, k) : codedVote(out, k)
            for (let i = 0; i < len; i++)
              sum[i] = (sum[i] ?? 0) + (p.algorithm === 'SAMME.R' ? 1 : w) * (contribution[i] ?? 0)
            const by = p.algorithm === 'SAMME' ? total || 1 : s + 1
            return Float64Array.from(sum, (v) => v / by)
          })
        }
        const margins = (d: Float64Array): Float64Array =>
          Float64Array.from({ length: d.length / 2 }, (_, i) => (d[i * 2 + 1] ?? 0) - (d[i * 2] ?? 0))
        const proba = (x: TensorLike): Tensor => chain(x).answers.proba?.() as Tensor
        return withDefaultScore('classifier', {
          ...facts,
          predict,
          stagedPredict: (x: TensorLike) => staged(x).map((d) => labelsOfDecision(d, p.classes)),
          stagedDecisionFunction: (x: TensorLike) => staged(x).map((d) => (k === 2 ? margins(d) : d)),
          predictProba: proba,
          predictDistribution: (x: TensorLike) => categorical({ probs: proba(x) }),
          decisionFunction: (x: TensorLike) => {
            const d = decisionOf(memberVotes(p, fitted, x), k, p.algorithm)
            const m = d.length / k
            // Binary problems give one score per row: the margin of the second class over the first.
            return k === 2 ? fromStorage(margins(d), [m], 'float64') : fromStorage(d, [m, k], 'float64')
          },
          classes: p.classes,
          nFeaturesIn: p.nFeatures,
        })
      },
      maxSteps: (h) => h.nEstimators,
      contract: (data, h): Contract<AdaBoostState, AdaBoostPath> =>
        // The fit channels are declared in `channels`; here is what is computed from the state when asked for.
        defineContract({
          'boost/weights': derived<AdaBoostState>({
            description: 'the row weights the next member will be fitted to (concentrating on the misclassified)',
            compute: (state) => Array.from(state.sampleWeight),
          }),
          'boost/stump': derived<AdaBoostState>({
            description: 'the parameters of one member (args: member)',
            compute: (state, args) => {
              const a = (args ?? {}) as { readonly member?: number }
              return state.members[Math.min(a.member ?? state.members.length - 1, state.members.length - 1)] ?? null
            },
          }),
          'model/margins': derived<AdaBoostState>({
            description:
              'the margin of each training row: the vote for its class minus the strongest vote against, in [-1, 1]',
            compute: (state) => {
              const k = classesOf(data).length
              if (k === 0 || state.members.length === 0) return []
              const y = encodeLabels(data.y ?? [], name).codes
              const scale =
                h.algorithm === 'SAMME'
                  ? (state.weights.reduce((a, b) => a + b, 0) * k) / (k - 1)
                  : 2 * Math.max(maxOf(state.decision.map(Math.abs)), EPS)
              return Array.from(y, (c, i) => {
                let against = Number.NEGATIVE_INFINITY
                for (let j = 0; j < k; j++) if (j !== c) against = Math.max(against, state.decision[i * k + j] ?? 0)
                return ((state.decision[i * k + c] ?? 0) - against) / (scale || 1)
              })
            },
          }),
        }) as unknown as Contract<AdaBoostState, AdaBoostPath>,
      projections: {
        'ensemble/stages': (run, _data, _h, state) =>
          (state === undefined
            ? stagesFromRun(run, {
                method: name,
                scoreName: classifier ? 'training accuracy' : 'training R²',
                higherIsBetter: true,
                weight: 'boost/alpha',
                train: 'ensemble/trainScore',
                target: 'ensemble/target',
              })
            : stagesOf({
                method: name,
                scoreName: classifier ? 'training accuracy' : 'training R²',
                higherIsBetter: true,
                weights: state.weights,
                train: state.scores,
                targets: state.fittedTo,
              })) as Exposition | undefined,
      },
    },
    defaults,
  )
}

function adaDefaults(hyper: Partial<AdaBoostHyper>, estimator: Estimator): AdaBoostHyper {
  return {
    estimator: hyper.estimator ?? estimator,
    nEstimators: hyper.nEstimators ?? 50,
    learningRate: hyper.learningRate ?? 1,
    algorithm: hyper.algorithm ?? 'SAMME',
    loss: hyper.loss ?? 'linear',
    ...(hyper.balance === undefined ? {} : { balance: hyper.balance }),
  }
}

/**
 * AdaBoost for classification (sklearn.ensemble.AdaBoostClassifier) over any base estimator that takes sample
 * weights (a stump by default), SAMME or SAMME.R, one boosting round per step. A session answers the probes
 * `boost/weights` (the row weights the next member will see), `boost/stump` (a member's parameters) and
 * `model/margins` (the margin distribution, which keeps widening after the training error reaches zero); its fit
 * records the stages with the row weights each member was fitted to. `withObservables` switches on the fit channels
 * (`boost/error`, `boost/alpha`, `boost/trainingError`, `ensemble/target`, `boost/stopped`, ...) and the predict
 * channels `query/members` and `query/score`. `stagedDecisionFunction` and `stagedPredict` give the ensemble's
 * decision and labels after each member.
 *
 * @param hyper - Base estimator, rounds (default 50), learning rate (1) and algorithm (SAMME).
 * @returns The estimator.
 * @concept boosting
 * @index estimator AdaBoost (SAMME) over any base estimator.
 * @example
 * ```ts
 * import { adaBoostClassifier } from 'omai-engine/ensembles'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = Array.from({ length: 40 }, (_, i) => [i / 40, ((i * 7) % 11) / 11])
 * const y = x.map(([a = 0, b = 0]) => (a + b > 0.9 ? 1 : 0))
 * const fitted = adaBoostClassifier({ nEstimators: 20 }).fit({ x, y })
 * toFlat(fitted.predict([[0.05, 0.05], [0.9, 0.9]])) // => [0, 1]
 * // One decision per member: the margins of class 1 after each round.
 * fitted.stagedDecisionFunction?.([[0.9, 0.9]]).length === fitted.params.members.length // => true
 * ```
 */
export function adaBoostClassifier<E extends Estimator = Estimator>(
  hyper: Partial<AdaBoostHyper> & { readonly estimator?: E } = {},
): Holding<AdaBoostClassifierEstimator, E> {
  checkOptions('ada-boost-classifier', hyper, {
    estimator: 'any',
    nEstimators: 'number',
    learningRate: 'number',
    algorithm: ['SAMME', 'SAMME.R'],
    loss: ['linear', 'square', 'exponential'],
    balance: 'any',
  })
  return holding(
    adaBoostEstimator(
      'ada-boost-classifier',
      true,
      adaDefaults(hyper, decisionTreeClassifier({ maxDepth: 1, record: 0 })),
    ) as AdaBoostClassifierEstimator,
    'estimator',
    hyper.estimator,
  )
}

/**
 * AdaBoost.R2 for regression (sklearn.ensemble.AdaBoostRegressor): base regressors on keyed weighted resamples,
 * weighted by log(1 / beta), combined by the weighted median. The fit channels are those of
 * {@link adaBoostClassifier}; a query reports `query/members`, the predictions the median is taken over.
 *
 * @param hyper - Base estimator (default a depth-3 regression tree), rounds, learning rate and loss.
 * @returns The estimator.
 * @concept boosting
 * @index estimator AdaBoost.R2 regression.
 * @example
 * ```ts
 * import { adaBoostRegressor } from 'omai-engine/ensembles'
 * import { key } from 'omai-engine/random'
 * const x = Array.from({ length: 30 }, (_, i) => [i / 30])
 * adaBoostRegressor({ nEstimators: 4 }).fit({ x, y: x.map(([a = 0]) => a * a) }, { key: key(0) }).params.classes // => []
 * ```
 */
export function adaBoostRegressor<E extends Estimator = Estimator>(
  hyper: Partial<AdaBoostHyper> & { readonly estimator?: E } = {},
): Holding<AdaBoostEstimator, E> {
  checkOptions('ada-boost-regressor', hyper, {
    estimator: 'any',
    nEstimators: 'number',
    learningRate: 'number',
    algorithm: ['SAMME', 'SAMME.R'],
    loss: ['linear', 'square', 'exponential'],
    balance: 'any',
  })
  return holding(
    adaBoostEstimator(
      'ada-boost-regressor',
      false,
      adaDefaults(hyper, decisionTreeRegressor({ maxDepth: 3, record: 0 })),
    ),
    'estimator',
    hyper.estimator,
  )
}
