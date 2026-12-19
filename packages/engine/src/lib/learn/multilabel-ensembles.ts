/**
 * Multilabel ensembles over a base classifier: an ensemble of classifier chains, which averages chains fitted in different
 * label orders so that the order matters less (Read et al.), and RAkEL, random k-labelsets, which fits a label powerset on
 * each of many small random subsets of the labels and lets the subsets vote (Tsoumakas, Katakis and Vlahavas). Each fits
 * one member per step, so a session shows the ensemble growing and `fittedAt(t)` is the ensemble of the first `t + 1`
 * members.
 */

import { type Json, OmaiError } from '../base/index.ts'
import { type Chain, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type Estimator, type Holding, holding, type LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { matrixView } from '../estimator/validation.ts'
import { foldIn, type Key, permutation } from '../random/index.ts'
import {
  cast,
  div,
  equal,
  greaterEqual,
  matmul,
  maximum,
  mean,
  oneHot,
  primalOf,
  promoteFloat,
  stack,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type StagedState, stagedAlgorithm } from './_staged.ts'
import {
  ENSEMBLE_OF_CHAINS_PREDICT,
  type EnsembleOfChainsPredictChannels,
  PROBLEM_FIT,
  type ProblemFitChannels,
  RAKEL_PREDICT,
  type RakelPredictChannels,
} from './channels.ts'
import { classifierChain, labelPowerset } from './multilabel.ts'
import type { ChainMethod } from './multioutput.ts'

const tensorOf = (x: TensorLike): Tensor => primalOf(promoteFloat(x)[0] as Value)

/** The 0/1 label matrix of the data, checked, and its number of labels. */
function labelsOf(data: LearnData, who: string): { readonly y: Tensor; readonly labels: number } {
  if (data.y === undefined) throw new OmaiError('value', `${who}: needs a label matrix y [n, labels]`)
  const view = matrixView(data.y, who)
  return { y: tensorOf(data.y), labels: view.d }
}

/** The subset accuracy of predictions against the data's label matrix. */
function subsetAccuracy(predicted: Tensor, data: LearnData, who: string): number {
  const { y, labels } = labelsOf(data, who)
  const right = sum(cast(equal(predicted, y), 'float64'), 1)
  return toFlat(mean(cast(equal(right, labels), 'float64')))[0] ?? Number.NaN
}

/** The label matrix of what each member says, stacked and averaged over the members. */
const averaged = (members: readonly Tensor[]): Tensor => primalOf(mean(stack(members), 0))

// ---------------------------------------------------------------------------------------------------------------------
// Ensembles of classifier chains
// ---------------------------------------------------------------------------------------------------------------------

/** The hyperparameters of {@link ensembleOfChains}. */
export interface EnsembleOfChainsHyper {
  readonly estimator: Estimator
  /** The label order of each chain; without it `nChains` random orders are drawn. */
  readonly orders?: readonly (readonly number[])[]
  /** How many chains with random orders (default 10); ignored when `orders` is given. */
  readonly nChains: number
  /** The key the random orders come from (default the run's key). */
  readonly key?: Key
  /** What a chain passes on to the next classifier (default the hard prediction). */
  readonly chainMethod: ChainMethod
  /** A label is predicted when its mean probability reaches this (default 0.5). */
  readonly threshold: number
}

/** The plan of the ensemble: the order of each chain. */
export type EnsembleOfChainsPlan = { readonly orders: number[][] }

/** The fitted parameters: the orders and the parameters of each chain. */
export type EnsembleOfChainsParams = {
  readonly nLabels: number
  readonly nFeatures: number
  readonly plan: EnsembleOfChainsPlan
  readonly models: Json[]
}

/** The answers of a multilabel ensemble's query. */
export interface LabelAnswers {
  readonly predicted: Tensor
  readonly proba: Tensor
}

/**
 * An ensemble of classifier chains with typed observables: a query reports each chain's label probabilities. Nothing
 * is recorded unless switched on.
 */
export type EnsembleOfChainsEstimator = ObservableEstimator<
  EnsembleOfChainsHyper,
  StagedState<EnsembleOfChainsPlan>,
  EnsembleOfChainsParams,
  EnsembleOfChainsVerbs,
  never,
  LabelAnswers,
  ProblemFitChannels,
  EnsembleOfChainsPredictChannels
>

/**
 * RAkEL with typed observables: a query reports each model's labels and the votes per label. Nothing is recorded unless
 * switched on.
 */
export type RakelEstimator = ObservableEstimator<
  RakelHyper,
  StagedState<RakelPlan>,
  RakelParams,
  RakelVerbs,
  never,
  LabelAnswers,
  ProblemFitChannels,
  RakelPredictChannels
>

/** What a fitted ensemble of chains offers. */
export interface EnsembleOfChainsVerbs {
  readonly nFeaturesIn: number
  /** The labels predicted for each row, `[m, L]` of 0 and 1: the mean probability against the threshold. */
  readonly predict: (x: TensorLike) => Tensor
  /** The mean over the chains of each label's probability, `[m, L]`. */
  readonly predictProba: (x: TensorLike) => Tensor
  /** The probabilities of each chain, one `[m, L]` tensor per chain, in the order of the plan. */
  readonly predictProbaChains: (x: TensorLike) => Tensor[]
  /** The subset accuracy of the thresholded mean. */
  readonly score: (data: LearnData) => number
  /** How many chains are fitted. */
  readonly nProblems: number
}

const ENSEMBLE_DEFAULTS = { nChains: 10, chainMethod: 'predict', threshold: 0.5 } as const

function checkOrder(order: readonly number[], labels: number): void {
  const sorted = [...order].sort((a, b) => a - b)
  if (order.length !== labels || sorted.some((v, i) => v !== i))
    throw new OmaiError(
      'value',
      `ensembleOfChains: the order ${order.join(',')} is not a permutation of 0..${labels - 1}`,
    )
}

/**
 * An ensemble of classifier chains (Read, Pfahringer, Holmes and Frank): one {@link classifierChain} per label order,
 * each fitted on all the rows, with the label probabilities averaged over the chains. The order a chain follows changes
 * what the later classifiers see, so averaging over orders makes the answer depend less on any one of them. Orders
 * come from `orders` or are `nChains` independent random permutations from the key. A base classifier without
 * `predictProba` contributes its hard predictions, so the mean is a vote share.
 *
 * @param estimator - The binary base classifier.
 * @param options - `orders`, or `nChains` (default 10) with a `key`; `chainMethod` and `threshold` (default 0.5).
 * @returns The estimator on a 0/1 label matrix `y` of shape `[n, labels]`.
 * @throws OmaiError with code `value` when an order is not a permutation of the labels, `nChains` is below 1, the
 *   threshold is outside [0, 1] or there is no `y`.
 * @reference J. Read, B. Pfahringer, G. Holmes and E. Frank, Classifier chains for multi-label classification, Machine
 * Learning 85 (2011).
 * @index estimator Ensemble of classifier chains over label orders, probabilities averaged.
 * @example
 * ```ts
 * import { ensembleOfChains, kNeighboursClassifier } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[0], [1], [10], [11]]
 * const y = [[1, 0], [1, 0], [0, 1], [1, 1]]
 * const base = kNeighboursClassifier({ nNeighbors: 1 })
 * const f = ensembleOfChains({ estimator: base, orders: [[0, 1], [1, 0]] }).fit({ x, y })
 * toArray(f.predict([[0.4], [10.6]])) // => [[1, 0], [1, 1]]
 * f.nProblems // => 2
 * ```
 */
export function ensembleOfChains<E extends Estimator>({
  estimator,
  ...options
}: Partial<Omit<EnsembleOfChainsHyper, 'estimator'>> & { readonly estimator: E }): Holding<
  EnsembleOfChainsEstimator,
  E
> {
  checkOptions(
    'ensemble-of-chains',
    { ...options, estimator },
    {
      key: 'any',
      threshold: 'number',
      orders: 'any',
      nChains: 'number',
      chainMethod: ['predict', 'predict_proba', 'decision_function'],
      estimator: 'any',
    },
  )
  const hyper: EnsembleOfChainsHyper = { ...ENSEMBLE_DEFAULTS, ...options, estimator }
  const chainOf = (h: EnsembleOfChainsHyper, order: readonly number[]): Estimator =>
    classifierChain({ estimator: h.estimator, order, chainMethod: h.chainMethod })
  // The queries and the verbs of one set of parameters read the same revived chains.
  const readings = new WeakMap<EnsembleOfChainsParams, ReturnType<typeof readingOf>>()
  const readingOf = (p: EnsembleOfChainsParams, h: EnsembleOfChainsHyper) => {
    const chains = p.models.map((m, i) => chainOf(h, p.plan.orders[i] ?? []).revive(m))
    const each = (x: TensorLike): Tensor[] =>
      chains.map((c) => {
        const probability = (c as { predictProba?: (x: TensorLike) => Tensor }).predictProba
        return tensorOf(probability !== undefined ? probability(x) : (c.predict as (x: TensorLike) => Tensor)(x))
      })
    const chain: Chain<LabelAnswers, EnsembleOfChainsPredictChannels> = (x, step) => {
      const members = step('members', () => each(x))
      const proba = step('proba', () => averaged(members()))
      return {
        answers: {
          proba,
          predicted: step('predicted', () => primalOf(cast(greaterEqual(proba(), h.threshold), 'float64'))),
        },
        channels: {
          'query/members': step('query/members', () => primalOf(stack(members(), 1)) as Tensor<'float64'>),
        },
      }
    }
    return { each, chain, count: chains.length }
  }
  const reading = (p: EnsembleOfChainsParams, h: EnsembleOfChainsHyper): ReturnType<typeof readingOf> => {
    let found = readings.get(p)
    if (found === undefined) {
      found = readingOf(p, h)
      readings.set(p, found)
    }
    return found
  }
  return holding(
    observable<
      EnsembleOfChainsHyper,
      StagedState<EnsembleOfChainsPlan>,
      EnsembleOfChainsParams,
      EnsembleOfChainsVerbs,
      never,
      LabelAnswers,
      ProblemFitChannels,
      EnsembleOfChainsPredictChannels
    >(
      {
        channels: { fit: PROBLEM_FIT, predict: ENSEMBLE_OF_CHAINS_PREDICT },
        chain: (p, h) => reading(p, h).chain,
        name: 'ensemble-of-chains',
        kind: 'other',
        defaults: hyper,
        algorithm: (data, h) => {
          const { labels } = labelsOf(data, 'ensembleOfChains')
          if (!(h.threshold >= 0 && h.threshold <= 1))
            throw new OmaiError('value', `ensembleOfChains: threshold must be in [0, 1], got ${h.threshold}`)
          if (h.orders === undefined && (!Number.isInteger(h.nChains) || h.nChains < 1))
            throw new OmaiError('value', `ensembleOfChains: nChains must be a positive integer, got ${h.nChains}`)
          if (h.orders !== undefined && h.orders.length < 1)
            throw new OmaiError('value', 'ensembleOfChains: orders is empty')
          for (const order of h.orders ?? []) checkOrder(order, labels)
          return stagedAlgorithm<EnsembleOfChainsPlan>(h.estimator, {
            name: 'ensemble-of-chains',
            plan: (key) => ({
              orders:
                h.orders?.map((order) => [...order]) ??
                Array.from({ length: h.nChains }, (_, c) =>
                  Array.from(toFlat(permutation(foldIn(h.key ?? key, c), labels)), Number),
                ),
            }),
            total: (plan) => plan.orders.length,
            stage: () => data,
            estimator: (plan, index) => chainOf(h, plan.orders[index] ?? []),
          })
        },
        maxSteps: (h) => h.orders?.length ?? h.nChains,
        params: (s, data) => {
          const { labels } = labelsOf(data, 'ensembleOfChains')
          return {
            nLabels: labels,
            nFeatures: matrixView(data.x, 'ensembleOfChains').d,
            plan: s.plan,
            models: s.models,
          }
        },
        verbs: (p, h, chain) => {
          const { each, count } = reading(p, h)
          const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
          return {
            nFeaturesIn: p.nFeatures,
            predict,
            predictProba: (x) => chain(x).answers.proba(),
            predictProbaChains: each,
            score: (data) => subsetAccuracy(predict(data.x), data, 'ensembleOfChains'),
            nProblems: count,
          }
        },
      },
      hyper,
    ),
    'estimator',
    estimator,
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// RAkEL
// ---------------------------------------------------------------------------------------------------------------------

/** The hyperparameters of {@link rakel}. */
export interface RakelHyper {
  readonly estimator: Estimator
  /** The size of each label subset (default 3, at most the number of labels). */
  readonly k: number
  /** How many subsets to draw (default twice the number of labels). */
  readonly nSets?: number
  /** The label subsets themselves, instead of drawing them; a label in none is never predicted. */
  readonly sets?: readonly (readonly number[])[]
  /** The key the subsets are drawn from (default the run's key). */
  readonly key?: Key
  /** A label is predicted when this share of the subsets holding it predict it (default 0.5). */
  readonly threshold: number
}

/** The plan of RAkEL: the label subsets. */
export type RakelPlan = { readonly sets: number[][] }

/** The fitted parameters of RAkEL. */
export type RakelParams = {
  readonly nLabels: number
  readonly nFeatures: number
  readonly plan: RakelPlan
  readonly models: Json[]
}

/** What a fitted RAkEL offers. */
export interface RakelVerbs {
  readonly nFeaturesIn: number
  /** The labels predicted for each row, `[m, L]` of 0 and 1: the vote share against the threshold. */
  readonly predict: (x: TensorLike) => Tensor
  /** For each label, the share of the subsets containing it whose combination predicts it, `[m, L]` (0 for a label in no subset). */
  readonly predictProba: (x: TensorLike) => Tensor
  /** In how many subsets each label is, `[L]`. */
  readonly coverage: Tensor
  readonly score: (data: LearnData) => number
  /** How many subsets are fitted. */
  readonly nProblems: number
}

/**
 * The label subsets of a RAkEL ensemble: `nSets` subsets of `k` distinct labels out of `labels`, each sorted. They are cut
 * in turn from a stream of random permutations of the labels, so each label is in about `nSets * k / labels` subsets and
 * every label is in at least one.
 *
 * @param labels - The number of labels.
 * @param k - The size of a subset (at most `labels`, a larger value is cut to it).
 * @param nSets - How many subsets.
 * @param key - The key of the permutations.
 * @returns The subsets, as lists of label indices.
 * @throws OmaiError with code `value` when an argument is not a positive integer, or `nSets * k` is below the number of
 *   labels (a label would be left out).
 * @index function Label subsets of a RAkEL multilabel ensemble.
 * @example
 * ```ts
 * import { labelsets } from 'omai-engine/learn'
 * import { key } from 'omai-engine/random'
 * const sets = labelsets(5, 2, 3, key(0))
 * sets.map((s) => s.length) // => [2, 2, 2]
 * new Set(sets.flat()).size // => 5
 * ```
 */
export function labelsets(labels: number, k: number, nSets: number, key: Key): number[][] {
  for (const [name, value] of [
    ['labels', labels],
    ['k', k],
    ['nSets', nSets],
  ] as const)
    if (!Number.isInteger(value) || value < 1)
      throw new OmaiError('value', `labelsets: ${name} must be a positive integer, got ${value}`)
  const size = Math.min(k, labels)
  if (nSets * size < labels)
    throw new OmaiError('value', `labelsets: ${nSets} subsets of ${size} cannot cover ${labels} labels`)
  const out: number[][] = []
  let stream: number[] = []
  let draw = 0
  while (out.length < nSets) {
    const subset: number[] = []
    while (subset.length < size) {
      if (stream.length === 0) stream = Array.from(toFlat(permutation(foldIn(key, draw++), labels)), Number)
      const next = stream.shift() ?? 0
      // A permutation ended inside the subset: skip a label it already holds.
      if (!subset.includes(next)) subset.push(next)
    }
    out.push(subset.sort((a, b) => a - b))
  }
  return out
}

/**
 * RAkEL, random k-labelsets (Tsoumakas, Katakis and Vlahavas): one {@link labelPowerset} of the base classifier on
 * each of `nSets` small subsets of `k` labels, which keeps each powerset small (at most `2^k` classes) while still
 * learning the dependences inside a subset. A label's probability is the share of the subsets containing it whose
 * predicted combination includes it, and it is predicted when that reaches the threshold. Subsets are cut from a stream
 * of permutations so every label is covered; `sets` gives them directly.
 *
 * @param estimator - The multiclass base classifier of each label powerset.
 * @param options - `k` (default 3), `nSets` (default twice the labels), `sets`, `key`, `threshold` (default 0.5).
 * @returns The estimator on a 0/1 label matrix `y` of shape `[n, labels]`.
 * @throws OmaiError with code `value` for a bad `k`, subsets that cannot cover the labels, a set with a label outside
 *   0..L-1 or repeated, a threshold outside [0, 1] or no `y`.
 * @reference G. Tsoumakas, I. Katakis and I. Vlahavas, Random k-labelsets for multilabel classification, IEEE
 * Transactions on Knowledge and Data Engineering 23 (2011).
 * @index estimator RAkEL: label powersets on random k-labelsets, voting per label.
 * @example
 * ```ts
 * import { kNeighboursClassifier, rakel } from 'omai-engine/learn'
 * import { toArray } from 'omai-engine/tensor'
 * const x = [[0], [1], [10], [11]]
 * const y = [[1, 0, 1], [1, 0, 1], [0, 1, 1], [0, 1, 0]]
 * const f = rakel({ estimator: kNeighboursClassifier({ nNeighbors: 1 }), sets: [[0, 1], [1, 2], [0, 2]] }).fit({ x, y })
 * toArray(f.predict([[0.4], [10.6]])) // => [[1, 0, 1], [0, 1, 0]]
 * toArray(f.coverage) // => [2, 2, 2]
 * ```
 */
export function rakel<E extends Estimator>({
  estimator,
  ...options
}: Partial<Omit<RakelHyper, 'estimator'>> & { readonly estimator: E }): Holding<RakelEstimator, E> {
  checkOptions(
    'rakel',
    { ...options, estimator },
    { key: 'any', threshold: 'number', k: 'number', nSets: 'number', sets: 'any', estimator: 'any' },
  )
  const hyper: RakelHyper = { k: 3, threshold: 0.5, ...options, estimator }
  // The queries and the verbs of one set of parameters read the same revived models.
  const readings = new WeakMap<RakelParams, ReturnType<typeof readingOf>>()
  const readingOf = (p: RakelParams, h: RakelHyper) => {
    const L = p.nLabels
    const models = p.models.map((m) => labelPowerset({ estimator: h.estimator }).revive(m))
    // A subset as an indicator matrix [|s|, L]: its predictions times it put the columns back at their labels.
    const spread = models.map((_, i) => tensorOf(oneHot(p.plan.sets[i] ?? [], L)))
    const coverage = primalOf(sum(stack(spread.map((s) => sum(s, 0))), 0))
    const chain: Chain<LabelAnswers, RakelPredictChannels> = (x, step) => {
      const members = step('members', () =>
        models.map((m, i) => primalOf(matmul(tensorOf(m.predict(x)), spread[i] ?? zeros([0, L])))),
      )
      const votes = step('votes', () => primalOf(sum(stack(members()), 0)))
      const proba = step('proba', () => primalOf(div(votes(), maximum(coverage, 1))))
      return {
        answers: {
          proba,
          predicted: step('predicted', () => primalOf(cast(greaterEqual(proba(), h.threshold), 'float64'))),
        },
        channels: {
          'query/members': step('query/members', () => primalOf(stack(members(), 1)) as Tensor<'float64'>),
          'query/votes': step('query/votes', () => votes() as Tensor<'float64'>),
        },
      }
    }
    return { coverage, chain, count: models.length }
  }
  const reading = (p: RakelParams, h: RakelHyper): ReturnType<typeof readingOf> => {
    let found = readings.get(p)
    if (found === undefined) {
      found = readingOf(p, h)
      readings.set(p, found)
    }
    return found
  }
  return holding(
    observable<
      RakelHyper,
      StagedState<RakelPlan>,
      RakelParams,
      RakelVerbs,
      never,
      LabelAnswers,
      ProblemFitChannels,
      RakelPredictChannels
    >(
      {
        channels: { fit: PROBLEM_FIT, predict: RAKEL_PREDICT },
        chain: (p, h) => reading(p, h).chain,
        name: 'rakel',
        kind: 'other',
        defaults: hyper,
        algorithm: (data, h) => {
          const { y, labels } = labelsOf(data, 'rakel')
          if (!(h.threshold >= 0 && h.threshold <= 1))
            throw new OmaiError('value', `rakel: threshold must be in [0, 1], got ${h.threshold}`)
          for (const set of h.sets ?? []) {
            if (
              set.length < 1 ||
              new Set(set).size !== set.length ||
              set.some((l) => !Number.isInteger(l) || l < 0 || l >= labels)
            )
              throw new OmaiError('value', `rakel: the set ${set.join(',')} is not distinct labels in 0..${labels - 1}`)
          }
          if (h.sets !== undefined && h.sets.length < 1) throw new OmaiError('value', 'rakel: sets is empty')
          return stagedAlgorithm<RakelPlan>(h.estimator, {
            name: 'rakel',
            plan: (key) => ({
              sets: h.sets?.map((set) => [...set]) ?? labelsets(labels, h.k, h.nSets ?? 2 * labels, h.key ?? key),
            }),
            total: (plan) => plan.sets.length,
            stage: (plan, index) => ({ ...data, y: primalOf(take(y, plan.sets[index] ?? [], 1)) }),
            estimator: () => labelPowerset({ estimator: h.estimator }),
          })
        },
        maxSteps: (h, data) => h.sets?.length ?? h.nSets ?? 2 * labelsOf(data, 'rakel').labels,
        params: (s, data) => {
          const { labels } = labelsOf(data, 'rakel')
          return { nLabels: labels, nFeatures: matrixView(data.x, 'rakel').d, plan: s.plan, models: s.models }
        },
        verbs: (p, h, chain) => {
          const { coverage, count } = reading(p, h)
          const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
          return {
            nFeaturesIn: p.nFeatures,
            predict,
            predictProba: (x) => chain(x).answers.proba(),
            coverage,
            score: (data) => subsetAccuracy(predict(data.x), data, 'rakel'),
            nProblems: count,
          }
        },
      },
      hyper,
    ),
    'estimator',
    estimator,
  )
}
