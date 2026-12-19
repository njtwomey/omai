/**
 * TrAdaBoost (Dai, Yang, Xue and Yu, 2007), boosting that transfers instances from a source domain to a target domain
 * with few labels. The training table joins source and labelled target rows; each round fits the weak learner to all the
 * rows under the current weights and measures its error on the target rows only. Misclassified target rows are
 * up-weighted as in AdaBoost; misclassified source rows are down-weighted by a fixed factor, so a source row that keeps
 * disagreeing with the target fades and one that agrees keeps its weight. The vote is taken over the second half of the
 * rounds, whose weights have settled. `dynamic` adds Al-Stouhi and Reddy's (2011) correction, which stops the source from
 * draining when the target error is small. The per-round weights, target errors and source shares are in the fitted
 * parameters, for figures of how the weight moves between the domains.
 */

import { type Json, OmaiError } from '../base/index.ts'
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
import { encodeLabels, matrixView, rowsOf } from '../estimator/validation.ts'
import { foldIn } from '../random/index.ts'
import { bool, dict, int, real } from '../space/index.ts'
import { asTensor, fromStorage, stack, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import { type Algorithm, channelWriter } from '../trace/index.ts'
import { decisionTreeClassifier } from '../trees/decision-tree.ts'
import {
  TRADABOOST_FIT,
  TRADABOOST_PREDICT,
  type TrAdaBoostFitChannels,
  type TrAdaBoostPredictChannels,
} from './channels.ts'

/** Rows of two domains in one table: `domain[i]` is 0 for a source row and 1 for a labelled target row. */
export interface TransferData extends LearnData {
  readonly domain: TensorLike
}

/**
 * Data of a source and a target domain in one table.
 *
 * @param x - Features `[n, d]`, the source rows and the labelled target rows.
 * @param y - Labels `[n]`.
 * @param domain - 0 for each source row and 1 for each target row `[n]`.
 * @returns The data, as `trAdaBoostClassifier` takes it.
 * @concept transfer-learning
 * @index function Source and target domain data in one table for TrAdaBoost.
 * @example
 * ```ts
 * import { transferData } from 'omai-engine/ensembles'
 * transferData([[1], [2], [3]], [0, 1, 1], [0, 0, 1]).domain // => [0, 0, 1]
 * ```
 */
export function transferData(x: TensorLike, y: TensorLike, domain: TensorLike): TransferData {
  return { x, y, domain }
}

/** Hyperparameters of {@link trAdaBoostClassifier}. */
export interface TrAdaBoostHyper {
  /** The weak learner, any classifier that takes sample weights (default a depth-3 tree). */
  readonly estimator: Estimator
  /** Boosting rounds. */
  readonly rounds: number
  /** The share of the starting weight on the target rows (default: their share of the rows). */
  readonly targetShare?: number
  /** Multiply the source weights by `2 (1 - error)` each round (Al-Stouhi and Reddy, 2011). */
  readonly dynamic: boolean
  /** The target error is clamped to `[minError, 1/2 - minError]` so that the weights stay finite. */
  readonly minError: number
}

/** The state of the boosting: the row weights the next member will see, and what the rounds so far recorded. */
export interface TrAdaBoostState {
  readonly weights: Float64Array
  readonly members: readonly Json[]
  readonly betas: readonly number[]
  readonly targetErrors: readonly number[]
  readonly sourceShares: readonly number[]
  /** The row weights each member was fitted to, normalised to sum to one. */
  readonly fittedTo: readonly Float64Array[]
  /** How each member's fit ended (null for one with no run), for the ensemble's end. */
  readonly ends?: readonly (MemberEnd | null)[]
}

/** Parameters of a fitted TrAdaBoost ensemble. */
export type TrAdaBoostParams = {
  readonly members: Json[]
  /** The vote weight of each member, `ln(1 / beta)`. */
  readonly alphas: number[]
  /** The factor `beta = error / (1 - error)` of each round, with the error clamped. */
  readonly betas: number[]
  /** The weighted error on the target rows of each member, before clamping. */
  readonly targetErrors: number[]
  /** The share of the weight on the source rows when each member was fitted. */
  readonly sourceShares: number[]
  /** The row weights each member was fitted to, in the order of the training rows, summing to one. */
  readonly weights: number[][]
  readonly classes: number[]
  readonly nFeatures: number
}

/** Verbs and facts of a fitted TrAdaBoost ensemble. */
export interface TrAdaBoostVerbs extends Verbs, FittedFacts {
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  readonly predictDistribution: (x: TensorLike) => Distribution
  /**
   * The labels of the vote after each round: entry `t` (0-based) is the vote of the members of rounds `ceil((t + 1) / 2)`
   * to `t + 1` (1-based), the vote a run stopped after `t + 1` rounds would give.
   */
  readonly stagedPredict: (x: TensorLike) => Tensor[]
  readonly nFeaturesIn: number
}

/** The paths of TrAdaBoost: the member's target error, factor and source share, and the weights it was fitted to. */
export type TrAdaBoostPath = 'transfer/targetError' | 'transfer/beta' | 'transfer/sourceShare' | 'transfer/weights'

/** A TrAdaBoost estimator. */
export type TrAdaBoostEstimator = ObservableEstimator<
  TrAdaBoostHyper,
  TrAdaBoostState,
  TrAdaBoostParams,
  TrAdaBoostVerbs,
  TrAdaBoostPath,
  ClassifierAnswers,
  TrAdaBoostFitChannels,
  TrAdaBoostPredictChannels
>

const who = 'trAdaBoostClassifier'

/** The domain of each row as a 0/1 vector, checked. */
function domainsOf(data: LearnData, n: number): Uint8Array {
  const given = (data as Partial<TransferData>).domain
  if (given === undefined)
    throw new OmaiError('value', `${who}: the data needs a domain (0 source, 1 target) for every row`)
  const d = toFlat(asTensor(given))
  if (d.length !== n) throw new OmaiError('shape', `${who}: ${d.length} domains for ${n} rows`)
  const out = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    const v = d[i]
    if (v !== 0 && v !== 1) throw new OmaiError('value', `${who}: the domain of row ${i} is ${v}, not 0 or 1`)
    out[i] = v
  }
  return out
}

/** The vote of members `first` to `upTo - 1` (0-based, upTo exclusive): the weight each class received, `[m * k]`. */
function votes(
  predictions: readonly Float64Array[],
  alphas: readonly number[],
  classes: readonly number[],
  first: number,
  upTo: number,
): Float64Array {
  const m = predictions[0]?.length ?? 0
  const k = classes.length
  const score = new Float64Array(m * k)
  for (let t = first; t < upTo; t++) {
    const pred = predictions[t]
    const alpha = alphas[t] ?? 0
    for (let i = 0; i < m; i++) {
      const c = classes.indexOf(pred?.[i] ?? Number.NaN)
      if (c >= 0) score[i * k + c] = (score[i * k + c] ?? 0) + alpha
    }
  }
  return score
}

/** The class of the largest vote; a tie goes to the larger class, so that two classes vote 1 at half the weight or more. */
function labelsOf(score: Float64Array, classes: readonly number[]): Tensor {
  const k = classes.length
  const m = score.length / k
  const out = new Float64Array(m)
  for (let i = 0; i < m; i++) {
    let best = 0
    for (let c = 1; c < k; c++) if ((score[i * k + c] ?? 0) >= (score[i * k + best] ?? 0)) best = c
    out[i] = classes[best] ?? 0
  }
  return fromStorage(out, [m], 'float64')
}

/** Each member's labels for some rows. */
function memberLabels(fitted: readonly Fitted[], x: TensorLike): Float64Array[] {
  return fitted.map((f) => Float64Array.from(toFlat((f.predict as NonNullable<Verbs['predict']>)(x))))
}

/** Prediction of a fitted ensemble: each member's label, the weighted votes of the second half, and their winner. */
function transferChain(
  p: TrAdaBoostParams,
  fitted: readonly Fitted[],
): Chain<ClassifierAnswers, TrAdaBoostPredictChannels> {
  const rounds = p.members.length
  const k = p.classes.length
  return (x, step) => {
    const predictions = step('members', () => memberLabels(fitted, x))
    const score = step('votes', () => votes(predictions(), p.alphas, p.classes, Math.ceil(rounds / 2) - 1, rounds))
    const predicted = step('predicted', () => labelsOf(score(), p.classes))
    const proba = step('proba', () => {
      const s = score()
      const out = new Float64Array(s.length)
      for (let i = 0; i < s.length / k; i++) {
        let row = 0
        for (let c = 0; c < k; c++) row += s[i * k + c] ?? 0
        for (let c = 0; c < k; c++) out[i * k + c] = (s[i * k + c] ?? 0) / (row || 1)
      }
      return fromStorage(out, [s.length / k, k], 'float64')
    })
    const members = step(
      'table',
      () =>
        stack(
          predictions().map((o) => fromStorage(o, [o.length], 'float64')),
          1,
        ) as Tensor<'float64'>,
    )
    const table = step('vote table', () => fromStorage(score(), [score().length / k, k], 'float64'))
    return { answers: { predicted, proba }, channels: { 'query/members': members, 'query/score': table } }
  }
}

function defaultsOf(hyper: Partial<TrAdaBoostHyper>): TrAdaBoostHyper {
  return {
    estimator: hyper.estimator ?? decisionTreeClassifier({ maxDepth: 3, record: 0 }),
    rounds: hyper.rounds ?? 20,
    dynamic: hyper.dynamic ?? false,
    minError: hyper.minError ?? 1e-3,
    ...(hyper.targetShare === undefined ? {} : { targetShare: hyper.targetShare }),
  }
}

/**
 * TrAdaBoost for classification with a few labelled target rows beside a large source sample (Dai et al., 2007): the
 * weak learner (a depth-3 tree by default, any classifier that takes row weights) is fitted to all rows each round,
 * its error `e` is measured on the target rows only and `beta = e / (1 - e)`; target rows it misses are multiplied by
 * `1 / beta`, source rows it misses by the fixed `1 / (1 + sqrt(2 ln n / rounds))`, and the vote is over the second half
 * of the rounds, weighted by `ln(1 / beta)`. With `dynamic` every source weight is also multiplied by `2 (1 - e)` each
 * round. The fit keeps each round's error, factor and row weights in its parameters, and `stagedPredict` gives the
 * vote a run of any shorter length would have given; `withObservables` switches the same on as channels
 * (`transfer/targetError`, `transfer/beta`, `transfer/sourceShare`, `transfer/weights`) and reports each member's label
 * and the weighted votes of a query. Rows are marked by `domain` in the data (see {@link transferData}).
 *
 * @param hyper - The weak `estimator`, `rounds` (20), `targetShare` of the starting weight, `dynamic` (false) and `minError`.
 * @returns The estimator.
 * @throws OmaiError with code `value` at fit time for data with no domain, a domain other than 0 and 1, no source rows or
 *   no target rows, and for sample weights, which the estimator sets itself.
 * @concept transfer-learning
 * @index estimator TrAdaBoost: boosting that moves weight between source and target rows.
 * @example
 * ```ts
 * import { trAdaBoostClassifier, transferData } from 'omai-engine/ensembles'
 * import { toFlat } from 'omai-engine/tensor'
 * // Six source rows with a threshold at 2.75, and three target rows that follow it.
 * const x = [[0], [1], [2], [3], [4], [5], [0.5], [2.5], [4.5]]
 * const y = [0, 0, 0, 1, 1, 1, 0, 0, 1]
 * const data = transferData(x, y, [0, 0, 0, 0, 0, 0, 1, 1, 1])
 * const fitted = trAdaBoostClassifier({ rounds: 6 }).fit(data)
 * toFlat(fitted.predict([[0.2], [4.8]])) // => [0, 1]
 * // One row of weights per round, over the nine rows.
 * fitted.params.weights.length // => 6
 * ```
 */
export function trAdaBoostClassifier<E extends Estimator = Estimator>(
  hyper: Partial<TrAdaBoostHyper> & { readonly estimator?: E } = {},
): Holding<TrAdaBoostEstimator, E> {
  checkOptions('tr-ada-boost-classifier', hyper, {
    estimator: 'any',
    rounds: 'number',
    targetShare: 'number',
    dynamic: 'boolean',
    minError: 'number',
  })
  const defaults = defaultsOf(hyper)
  const algorithmOf = (given: LearnData, h: TrAdaBoostHyper): Algorithm<TrAdaBoostState, TrAdaBoostPath> => {
    // The matrix is built once, so that every member shares one split index.
    const data: LearnData = { ...given, x: asTensor(given.x) }
    const n = rowsOf(data.x)
    if (data.weights !== undefined) throw new OmaiError('value', `${who}: sample weights are set by the algorithm`)
    const { classes } = encodeLabels(data.y ?? [], who)
    if (classes.length < 2) throw new OmaiError('value', `${who}: needs two classes`)
    const y = Float64Array.from(toFlat(asTensor(data.y ?? [])))
    const domain = domainsOf(data, n)
    const nTarget = domain.reduce((a, v) => a + v, 0)
    const nSource = n - nTarget
    if (nSource === 0 || nTarget === 0) throw new OmaiError('value', `${who}: needs source rows and target rows`)
    const share = h.targetShare ?? nTarget / n
    if (!(share > 0 && share < 1)) throw new OmaiError('value', `${who}: targetShare must be in (0, 1)`)
    // The fixed factor of the source rows (the Hedge rate of the paper).
    const betaSource = 1 / (1 + Math.sqrt((2 * Math.log(Math.max(nSource, 2))) / h.rounds))
    return {
      name: who,
      config: { rounds: h.rounds, dynamic: h.dynamic, targetShare: share, minError: h.minError },
      init: () => ({
        weights: Float64Array.from(domain, (d) => (d === 1 ? share / nTarget : (1 - share) / nSource)),
        members: [],
        betas: [],
        targetErrors: [],
        sourceShares: [],
        fittedTo: [],
      }),
      step: (s, ctx) => {
        let total = 0
        for (const v of s.weights) total += v
        const p = Float64Array.from(s.weights, (v) => v / total)
        const fitted = h.estimator.fit({ x: data.x, y, weights: p }, innerFitOptions({}, foldIn(ctx.key, 0), ctx.run))
        const predicted = toFlat((fitted.predict as NonNullable<Verbs['predict']>)(data.x))
        let targetWeight = 0
        let targetMiss = 0
        const miss = new Uint8Array(n)
        for (let i = 0; i < n; i++) {
          miss[i] = predicted[i] === y[i] ? 0 : 1
          if (domain[i] === 1) {
            targetWeight += p[i] ?? 0
            targetMiss += (p[i] ?? 0) * (miss[i] ?? 0)
          }
        }
        const raw = targetMiss / Math.max(targetWeight, 1e-12)
        const eps = Math.min(0.5 - h.minError, Math.max(h.minError, raw))
        const beta = eps / (1 - eps)
        const correction = h.dynamic ? 2 * (1 - eps) : 1
        const next = Float64Array.from(p, (v, i) =>
          domain[i] === 1 ? v * beta ** -(miss[i] ?? 0) : correction * v * betaSource ** (miss[i] ?? 0),
        )
        const sourceShare = 1 - targetWeight
        const write = channelWriter(ctx, TRADABOOST_FIT)
        write('transfer/targetError', () => raw)
        write('transfer/beta', () => beta)
        write('transfer/sourceShare', () => sourceShare)
        write('transfer/weights', () => fromStorage(p, [n], 'float64'))
        return {
          weights: next,
          members: [...s.members, fitted.params],
          betas: [...s.betas, beta],
          targetErrors: [...s.targetErrors, raw],
          sourceShares: [...s.sourceShares, sourceShare],
          fittedTo: [...s.fittedTo, p],
          ends: [...(s.ends ?? []), fittedEnd(fitted) ?? null],
        }
      },
      // A count of rounds: completed, unless a member's fit broke down (membersFault).
      done: (s) => (s.members.length >= h.rounds ? (membersFault(s.ends ?? [])?.status ?? 'completed') : undefined),
      reason: (s) => membersFault(s.ends ?? [])?.reason ?? `all ${h.rounds} rounds done`,
    }
  }
  return holding(
    observable<
      TrAdaBoostHyper,
      TrAdaBoostState,
      TrAdaBoostParams,
      TrAdaBoostVerbs,
      TrAdaBoostPath,
      ClassifierAnswers,
      TrAdaBoostFitChannels,
      TrAdaBoostPredictChannels
    >(
      {
        channels: { fit: TRADABOOST_FIT, predict: TRADABOOST_PREDICT },
        name: 'tr-ada-boost-classifier',
        kind: 'classifier',
        defaults,
        hyperSpace: (h) =>
          dict({
            rounds: int(1, Math.max(200, h.rounds), { default: h.rounds, label: 'rounds' }),
            dynamic: bool({ default: h.dynamic, label: 'dynamic' }),
            minError: real(1e-9, 0.25, { default: h.minError, log: true, label: 'smallest error' }),
          }),
        algorithm: (data, h) => algorithmOf(data, h),
        params: (state, data) => ({
          members: [...state.members],
          alphas: state.betas.map((b) => Math.log(1 / b)),
          betas: [...state.betas],
          targetErrors: [...state.targetErrors],
          sourceShares: [...state.sourceShares],
          weights: state.fittedTo.map((w) => Array.from(w)),
          classes: [...encodeLabels(data.y ?? [], who).classes],
          nFeatures: matrixView(data.x, who, { allowNaN: true }).d,
        }),
        chain: (p, h) =>
          transferChain(
            p,
            p.members.map((m) => h.estimator.revive(m)),
          ),
        verbs: (p, h, chain) => {
          const fitted = p.members.map((m) => h.estimator.revive(m))
          const proba = (x: TensorLike): Tensor => chain(x).answers.proba()
          return withDefaultScore('classifier', {
            predict: (x: TensorLike) => chain(x).answers.predicted(),
            predictProba: proba,
            predictDistribution: (x: TensorLike) => categorical({ probs: proba(x) }),
            stagedPredict: (x: TensorLike) => {
              const preds = memberLabels(fitted, x)
              return preds.map((_, t) =>
                labelsOf(votes(preds, p.alphas, p.classes, Math.ceil((t + 1) / 2) - 1, t + 1), p.classes),
              )
            },
            classes: p.classes,
            nFeaturesIn: p.nFeatures,
          })
        },
        maxSteps: (h) => h.rounds,
      },
      defaults,
    ),
    'estimator',
    hyper.estimator,
  )
}
