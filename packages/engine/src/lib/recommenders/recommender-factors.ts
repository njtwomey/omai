/**
 * Recommenders with latent factors learnt by stochastic gradient descent: `svdppRecommender`, the SVD++ of Koren, in
 * which a user's vector is their own factor plus a part made from which items they took at all. The algorithm is
 * `svdppAlgorithm` of `numerics/linalg`; implicit-feedback ALS is in `recommender.ts`.
 */

import {
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { type SvdppChannels, type SvdppState, svdppAlgorithm, svdppChannels } from '../numerics/linalg/index.ts'
import { bool, dict, int, real } from '../space/index.ts'
import { add, asTensor, full, matmul, mul, reshape, sum, type Tensor, take, toFlat } from '../tensor/index.ts'
import { indices, logOf, noRows, pairsTaken, userOf, verbsOf } from './_recommender.ts'
import type { RecommenderVerbs } from './recommender.ts'

/** The hyperparameters of {@link svdppRecommender}. */
export interface SvdppHyper {
  /** The number of latent factors (default 16). */
  readonly rank: number
  /** The penalty on the factors and biases (default 0.05). */
  readonly lambda: number
  /** The step size of the gradient descent (default 0.02). */
  readonly learningRate: number
  /** Passes over the data (default 30). */
  readonly epochs: number
  /** Items the user did not take, drawn each epoch per item taken and fitted to 0 (default 2; 0 for ratings). */
  readonly negatives: number
  /** Fit the value of the row (a rating) and not 1 for having taken it (default false). */
  readonly useValues: boolean
}

/** The fitted parameters of {@link svdppRecommender}. */
export type SvdppParams = {
  readonly nItems: number
  readonly history: number[][]
  readonly rank: number
  readonly mean: number
  readonly userBias: number[]
  readonly itemBias: number[]
  /** `[users, rank]`, flat. */
  readonly userFactors: number[]
  /** `[items, rank]`, flat. */
  readonly itemFactors: number[]
  /** `[items, rank]`, flat. */
  readonly implicitFactors: number[]
}

/** The type of {@link svdppRecommender}. */
export type SvdppRecommender = ObservableEstimator<
  SvdppHyper,
  SvdppState,
  SvdppParams,
  RecommenderVerbs,
  string,
  NoAnswers,
  SvdppChannels,
  NoChannels
>

/**
 * SVD++ as a recommender. With the defaults it learns from who took what: the items a user took are fitted to 1 and,
 * each epoch, a few they did not take to 0. With `negatives: 0` and `useValues: true` it is the rating predictor of
 * the paper, and `scoresFor(user)` is the predicted rating of every item. `session` steps through the epochs; the
 * objective, the error, both sets of item factors and the biases can be recorded (`svdppChannels`).
 *
 * @param hyper - The size of the vectors, the penalty, the step size, the epochs, the negatives and what is fitted.
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator SVD++ recommender, factors with implicit feedback.
 * @example
 * ```ts
 * import { svdppRecommender } from 'omai-engine/recommenders'
 * const x = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2], [3, 3], [4, 2]]
 * const fitted = svdppRecommender({ rank: 2, epochs: 200, learningRate: 0.05 }).fit({ x })
 * fitted.recommend(2, 1).items // => [1]
 * ```
 */
export function svdppRecommender(hyper: Partial<SvdppHyper> = {}): SvdppRecommender {
  checkOptions('recommenders/svdpp-recommender', hyper, {
    rank: 'number',
    lambda: 'number',
    learningRate: 'number',
    epochs: 'number',
    negatives: 'number',
    useValues: 'boolean',
  })
  const defaults: SvdppHyper = {
    rank: 16,
    lambda: 0.05,
    learningRate: 0.02,
    epochs: 30,
    negatives: 2,
    useValues: false,
  }
  const problem = (data: LearnData, h: SvdppHyper) => {
    const log = logOf(data, 'svdppRecommender')
    const taken = pairsTaken(log)
    return {
      log,
      entries: {
        shape: [log.history.length, log.nItems] as const,
        rows: taken.users,
        cols: taken.items,
        values: h.useValues ? taken.values : toFlat(full([taken.users.length], 1)),
      },
    }
  }
  return observable<
    SvdppHyper,
    SvdppState,
    SvdppParams,
    RecommenderVerbs,
    string,
    NoAnswers,
    SvdppChannels,
    NoChannels
  >(
    {
      name: 'recommenders/svdpp-recommender',
      kind: 'other',
      channels: { fit: svdppChannels, predict: NO_CHANNELS },
      defaults,
      hyperSpace: (h) =>
        dict({
          rank: int(1, 512, { default: h.rank, label: 'factors' }),
          lambda: real(0, 10, { default: h.lambda, label: 'penalty' }),
          learningRate: real(1e-5, 1, { default: h.learningRate, log: true, label: 'step size' }),
          epochs: int(1, 1000, { default: h.epochs, label: 'epochs' }),
          negatives: int(0, 100, { default: h.negatives, label: 'negatives per item' }),
          useValues: bool({ default: h.useValues, label: 'fit the values' }),
        }),
      algorithm: (data, h) => svdppAlgorithm(problem(data, h).entries, h),
      maxSteps: (h) => h.epochs,
      params: (s, data, h) => {
        const { history, nItems } = logOf(data, 'svdppRecommender')
        return {
          nItems,
          history,
          rank: h.rank,
          mean: s.mean,
          userBias: [...s.rowBias],
          itemBias: [...s.colBias],
          userFactors: [...s.u],
          itemFactors: [...s.v],
          implicitFactors: [...s.y],
        }
      },
      chain: () => noRows,
      verbs: svdppVerbs,
      records: () => [],
    },
    { ...defaults, ...hyper },
  )
}

function svdppVerbs(p: SvdppParams): RecommenderVerbs {
  const users = reshape(asTensor(p.userFactors, 'float64'), [p.history.length, p.rank])
  const items = reshape(asTensor(p.itemFactors, 'float64'), [p.nItems, p.rank])
  const implicit = reshape(asTensor(p.implicitFactors, 'float64'), [p.nItems, p.rank])
  const userBias = asTensor(p.userBias, 'float64')
  const itemBias = asTensor(p.itemBias, 'float64')
  return verbsOf(p, 'svdppRecommender', (user) => {
    const mine = [...new Set(userOf(p, user, 'svdppRecommender'))]
    const own = reshape(take(users, indices([user]), 0), [p.rank])
    const taste =
      mine.length === 0 ? own : add(own, mul(sum(take(implicit, indices(mine), 0), 0), 1 / Math.sqrt(mine.length)))
    const base = add(add(p.mean, take(userBias, indices([user]), 0)), itemBias)
    return add(base, matmul(items, taste)) as Tensor<'float64'>
  })
}
