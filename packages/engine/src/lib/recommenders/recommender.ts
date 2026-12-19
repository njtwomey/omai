/**
 * Recommenders from a log of who took what, behind `fit` and `recommend(user, k)`: popularity (the baseline to beat),
 * item-based and user-based nearest neighbours and implicit-feedback ALS. A fit takes rows `x = [user, item]` with the
 * value of each in `y`, which `interactionRows` makes from interaction data. `leaveLastOut` holds out each user's last
 * item, and `evaluateRecommenders` reports how often each recommender has it among its k best, how high, and how much
 * of the catalogue it ever shows. The linear, factor and graph recommenders are in the files beside this one.
 */

import { OmaiError } from '../base/index.ts'
import { type InteractionData, take } from '../data/index.ts'
import {
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from '../estimator/bases/observable.ts'
import { type ObservableDirectEstimator, observableEstimator } from '../estimator/bases/observable-direct.ts'
import type { FitOptions, Fitted, FittedFacts, LearnData, Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { catalogCoverage, ndcgScore, recallAtK } from '../metrics/index.ts'
import {
  type FactorChannels,
  type FactorState,
  factorChannels,
  implicitAlsAlgorithm,
} from '../numerics/linalg/index.ts'
import { columnNeighbours, fromCoo } from '../numerics/sparse/index.ts'
import type { Key } from '../random/index.ts'
import { bool, dict, int, real } from '../space/index.ts'
import {
  arange,
  asTensor,
  bincount,
  broadcastTo,
  cast,
  equal,
  full,
  matmul,
  pad,
  reshape,
  scatterAdd,
  stack,
  sub,
  type Tensor,
  take as takeValues,
  tensor,
  toFlat,
} from '../tensor/index.ts'
import { type ChannelTable, onceChannel, type Run, valueTypes } from '../trace/index.ts'
import { indices, logOf, noRows, pairsTaken, takenMatrix, userOf, verbsOf } from './_recommender.ts'

/** The k best items for a user, the best first. */
export interface Recommendation {
  readonly items: number[]
  readonly scores: number[]
}

/** What a fitted recommender does. */
export interface RecommenderVerbs extends Verbs, FittedFacts {
  /** The k items (default 10) with the highest scores among those the user did not have in the fit. */
  recommend(user: number, k?: number): Recommendation
  /** The score of every item for the user `[items]`, those already had included. */
  scoresFor(user: number): Tensor<'float64'>
}

/**
 * The rows a recommender fits: `x = [user, item]` of each interaction and `y` its value.
 *
 * @param data - The interactions.
 * @returns The rows.
 * @example
 * ```ts
 * import { interactions } from 'omai-engine/data'
 * import { interactionRows } from 'omai-engine/recommenders'
 * interactionRows(interactions({ users: [0, 1], items: [2, 0], values: [5, 3] })).x.shape // => [2, 2]
 * ```
 */
export function interactionRows(data: InteractionData): { readonly x: Tensor; readonly y: Tensor } {
  return { x: stack([data.users, data.items], 1) as Tensor, y: data.values }
}

/** The fitted parameters of {@link popularityRecommender}. */
export type PopularityParams = {
  readonly nItems: number
  readonly history: number[][]
  /** How many interactions each item has. */
  readonly counts: number[]
}

/** What the fit of {@link popularityRecommender} can report. */
export interface PopularityFitChannels {
  /** How many interactions each item has: the long tail that popularity never reaches. */
  readonly 'solver/counts': Tensor<'float64'>
}

/**
 * The fit channels of {@link popularityRecommender}.
 *
 * @example
 * ```ts
 * import { POPULARITY_FIT } from 'omai-engine/recommenders'
 * Object.keys(POPULARITY_FIT) // => ['solver/counts']
 * ```
 */
export const POPULARITY_FIT: ChannelTable<PopularityFitChannels> = {
  'solver/counts': onceChannel('the interactions of each item', valueTypes.float64(['items'])),
}

/** The type of {@link popularityRecommender}. */
export type PopularityRecommender = ObservableDirectEstimator<
  Record<string, never>,
  Fitted<PopularityParams> & RecommenderVerbs & { readonly run: Run },
  NoAnswers,
  PopularityFitChannels,
  NoChannels
>

/**
 * The popularity recommender: every user is offered the items with the most interactions that they do not have yet.
 * It is the baseline a personal recommender has to beat, and on sparse logs that is not a formality.
 *
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator Popularity recommender, the baseline.
 * @example
 * ```ts
 * import { popularityRecommender } from 'omai-engine/recommenders'
 * const fitted = popularityRecommender().fit({ x: [[0, 2], [1, 2], [1, 0], [2, 2], [2, 0]] })
 * fitted.recommend(0, 1).items // => [0]
 * ```
 */
export function popularityRecommender(options: Readonly<Record<string, never>> = {}): PopularityRecommender {
  checkOptions('popularity-recommender', options, {})
  return observableEstimator<
    Record<string, never>,
    PopularityParams,
    RecommenderVerbs,
    NoAnswers,
    PopularityFitChannels,
    NoChannels
  >({
    name: 'recommenders/popularity-recommender',
    kind: 'other',
    defaults: {},
    hyperSpace: () => dict({}),
    channels: { fit: POPULARITY_FIT, predict: NO_CHANNELS },
    fit: (data, _hyper, _options, report) => {
      const log = logOf(data, 'popularityRecommender')
      // With a weight of one a row the counts are float64, as the channel is.
      const counts = bincount(indices(log.items), log.nItems, full([log.items.length], 1)) as Tensor<'float64'>
      report.at(0)('solver/counts', () => counts)
      return { nItems: log.nItems, history: log.history, counts: Array.from(toFlat(counts)) }
    },
    chain: () => noRows,
    verbs: popularityVerbs,
  })
}

function popularityVerbs(p: PopularityParams): RecommenderVerbs {
  const scores = asTensor(p.counts, 'float64') as Tensor<'float64'>
  return verbsOf(p, 'popularityRecommender', (user) => {
    userOf(p, user, 'popularityRecommender')
    return scores
  })
}

/** The hyperparameters of {@link itemKnnRecommender}. */
export interface ItemKnnHyper {
  /** How many of the most similar items each item keeps (default 10). */
  readonly neighbours: number
  /** Similarities of items that few users share are shrunk by `c / (c + shrinkage)` (default 10). */
  readonly shrinkage: number
}

/** The fitted parameters of {@link itemKnnRecommender}. */
export type ItemKnnParams = {
  readonly nItems: number
  readonly history: number[][]
  readonly neighbours: number
  /** The kept neighbours of every item, `neighbours` per item, flat. */
  readonly indices: number[]
  readonly similarities: number[]
}

/** What the fit of {@link itemKnnRecommender} can report. */
export interface ItemKnnFitChannels {
  /** The similarities each item keeps, the largest first. */
  readonly 'solver/similarities': Tensor<'float64'>
}

/**
 * The fit channels of {@link itemKnnRecommender}.
 *
 * @example
 * ```ts
 * import { ITEM_KNN_FIT } from 'omai-engine/recommenders'
 * Object.keys(ITEM_KNN_FIT) // => ['solver/similarities']
 * ```
 */
export const ITEM_KNN_FIT: ChannelTable<ItemKnnFitChannels> = {
  'solver/similarities': onceChannel(
    'the similarities of the neighbours kept for each item',
    valueTypes.float64(['items', 'neighbours']),
  ),
}

/** The type of {@link itemKnnRecommender}. */
export type ItemKnnRecommender = ObservableDirectEstimator<
  ItemKnnHyper,
  Fitted<ItemKnnParams> & RecommenderVerbs & { readonly run: Run },
  NoAnswers,
  ItemKnnFitChannels,
  NoChannels
>

/**
 * Item-based nearest neighbours: two items are alike when the same users took both (cosine similarity of the columns
 * of the user by item matrix), and a user is offered the items most like those they have, each item of their history
 * voting for its nearest neighbours with their similarity.
 *
 * @param hyper - The neighbourhood and the shrinkage.
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator Item-based nearest-neighbour recommender.
 * @example
 * ```ts
 * import { itemKnnRecommender } from 'omai-engine/recommenders'
 * const fitted = itemKnnRecommender({ shrinkage: 0 }).fit({ x: [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0]] })
 * fitted.recommend(2, 1).items // => [1]
 * ```
 */
export function itemKnnRecommender(hyper: Partial<ItemKnnHyper> = {}): ItemKnnRecommender {
  checkOptions('recommenders/item-knn-recommender', hyper, { neighbours: 'number', shrinkage: 'number' })
  const defaults: ItemKnnHyper = { neighbours: 10, shrinkage: 10 }
  return observableEstimator<ItemKnnHyper, ItemKnnParams, RecommenderVerbs, NoAnswers, ItemKnnFitChannels, NoChannels>(
    {
      name: 'recommenders/item-knn-recommender',
      kind: 'other',
      defaults,
      hyperSpace: (h) =>
        dict({
          neighbours: int(1, 1000, { default: h.neighbours, label: 'neighbours' }),
          shrinkage: real(0, 1000, { default: h.shrinkage, label: 'shrinkage' }),
        }),
      channels: { fit: ITEM_KNN_FIT, predict: NO_CHANNELS },
      fit: (data, { neighbours, shrinkage }, _options, report) => {
        const log = logOf(data, 'itemKnnRecommender')
        const taken = pairsTaken(log)
        const matrix = fromCoo(taken.users, taken.items, full([taken.users.length], 1), [
          log.history.length,
          log.nItems,
        ])
        const near = columnNeighbours(matrix, neighbours, { shrinkage })
        report.at(0)('solver/similarities', () => near.similarities)
        return {
          nItems: log.nItems,
          history: log.history,
          neighbours,
          indices: Array.from(toFlat(near.indices)),
          similarities: Array.from(toFlat(near.similarities)),
        }
      },
      chain: () => noRows,
      verbs: itemKnnVerbs,
    },
    { ...defaults, ...hyper },
  )
}

function itemKnnVerbs(p: ItemKnnParams): RecommenderVerbs {
  const shape = [p.nItems, p.neighbours]
  const near = reshape(indices(p.indices), shape)
  const alike = reshape(asTensor(p.similarities, 'float64'), shape)
  return verbsOf(p, 'itemKnnRecommender', (user) => {
    const mine = indices([...new Set(userOf(p, user, 'itemKnnRecommender'))])
    const votedFor = reshape(takeValues(near, mine, 0), [-1])
    const votes = reshape(takeValues(alike, mine, 0), [-1])
    return scatterAdd([p.nItems], votedFor, votes, 0) as Tensor<'float64'>
  })
}

/** The hyperparameters of {@link userKnnRecommender}. */
export interface UserKnnHyper {
  /** How many of the most similar users each user keeps (default 20). */
  readonly neighbours: number
  /** Similarities of users that share few items are shrunk by `c / (c + shrinkage)` (default 10). */
  readonly shrinkage: number
}

/** The fitted parameters of {@link userKnnRecommender}. */
export type UserKnnParams = {
  readonly nItems: number
  readonly history: number[][]
  readonly neighbours: number
  /** The kept neighbours of every user, `neighbours` per user, flat. */
  readonly indices: number[]
  readonly similarities: number[]
}

/** What the fit of {@link userKnnRecommender} can report. */
export interface UserKnnFitChannels {
  /** The users most like each user, the most similar first. */
  readonly 'solver/neighbours': Tensor<'int32'>
  /** Their similarities; 0 where there is no neighbour. */
  readonly 'solver/similarities': Tensor<'float64'>
}

/**
 * The fit channels of {@link userKnnRecommender}.
 *
 * @example
 * ```ts
 * import { USER_KNN_FIT } from 'omai-engine/recommenders'
 * Object.keys(USER_KNN_FIT) // => ['solver/neighbours', 'solver/similarities']
 * ```
 */
export const USER_KNN_FIT: ChannelTable<UserKnnFitChannels> = {
  'solver/neighbours': onceChannel('the users most like each user', valueTypes.int32(['users', 'neighbours'])),
  'solver/similarities': onceChannel(
    'the similarities of the neighbours kept for each user',
    valueTypes.float64(['users', 'neighbours']),
  ),
}

/** The type of {@link userKnnRecommender}. */
export type UserKnnRecommender = ObservableDirectEstimator<
  UserKnnHyper,
  Fitted<UserKnnParams> & RecommenderVerbs & { readonly run: Run },
  NoAnswers,
  UserKnnFitChannels,
  NoChannels
>

/**
 * User-based nearest neighbours: two users are alike when they took the same items (cosine similarity of the rows of
 * the user by item matrix), and a user is offered what the users most like them have, each neighbour voting for every
 * item of theirs with their similarity.
 *
 * @param hyper - The neighbourhood and the shrinkage.
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator User-based nearest-neighbour recommender.
 * @example
 * ```ts
 * import { userKnnRecommender } from 'omai-engine/recommenders'
 * const fitted = userKnnRecommender({ shrinkage: 0 }).fit({ x: [[0, 0], [0, 1], [1, 0], [2, 2], [2, 3]] })
 * fitted.recommend(1, 1).items // => [1]
 * ```
 */
export function userKnnRecommender(hyper: Partial<UserKnnHyper> = {}): UserKnnRecommender {
  checkOptions('recommenders/user-knn-recommender', hyper, { neighbours: 'number', shrinkage: 'number' })
  const defaults: UserKnnHyper = { neighbours: 20, shrinkage: 10 }
  return observableEstimator<UserKnnHyper, UserKnnParams, RecommenderVerbs, NoAnswers, UserKnnFitChannels, NoChannels>(
    {
      name: 'recommenders/user-knn-recommender',
      kind: 'other',
      defaults,
      hyperSpace: (h) =>
        dict({
          neighbours: int(1, 1000, { default: h.neighbours, label: 'neighbours' }),
          shrinkage: real(0, 1000, { default: h.shrinkage, label: 'shrinkage' }),
        }),
      channels: { fit: USER_KNN_FIT, predict: NO_CHANNELS },
      fit: (data, { neighbours, shrinkage }, _options, report) => {
        const log = logOf(data, 'userKnnRecommender')
        const taken = pairsTaken(log)
        // Items down, users across: the nearest columns are then the nearest users.
        const matrix = fromCoo(taken.items, taken.users, full([taken.users.length], 1), [
          log.nItems,
          log.history.length,
        ])
        const near = columnNeighbours(matrix, neighbours, { shrinkage })
        report.at(0)('solver/neighbours', () => near.indices)
        report.at(0)('solver/similarities', () => near.similarities)
        return {
          nItems: log.nItems,
          history: log.history,
          neighbours,
          indices: Array.from(toFlat(near.indices)),
          similarities: Array.from(toFlat(near.similarities)),
        }
      },
      chain: () => noRows,
      verbs: userKnnVerbs,
    },
    { ...defaults, ...hyper },
  )
}

function userKnnVerbs(p: UserKnnParams): RecommenderVerbs {
  const shape = [p.history.length, p.neighbours]
  const near = reshape(indices(p.indices), shape)
  const alike = reshape(asTensor(p.similarities, 'float64'), shape)
  const taken = takenMatrix(p)
  return verbsOf(p, 'userKnnRecommender', (user) => {
    userOf(p, user, 'userKnnRecommender')
    const mine = indices([user])
    const theirs = takeValues(taken, reshape(takeValues(near, mine, 0), [-1]), 0)
    return reshape(matmul(takeValues(alike, mine, 0), theirs), [p.nItems]) as Tensor<'float64'>
  })
}

/** The hyperparameters of {@link implicitAlsRecommender}. */
export interface ImplicitAlsHyper {
  /** The number of latent factors (default 16). */
  readonly rank: number
  /** The ridge penalty on the factors (default 10). */
  readonly lambda: number
  /** An item the user took weighs `1 + alpha x` against 1 for one they did not (default 10). */
  readonly alpha: number
  /** Passes over both sides, users then items (default 10). */
  readonly sweeps: number
  /** Take `x` above from the value of the row (a count, a rating) and not 1 for having taken it (default false). */
  readonly useValues: boolean
}

/** The fitted parameters of {@link implicitAlsRecommender}. */
export type ImplicitAlsParams = {
  readonly nItems: number
  readonly history: number[][]
  readonly rank: number
  /** `[users, rank]`, flat. */
  readonly userFactors: number[]
  /** `[items, rank]`, flat. */
  readonly itemFactors: number[]
}

/** The type of {@link implicitAlsRecommender}. */
export type ImplicitAlsRecommender = ObservableEstimator<
  ImplicitAlsHyper,
  FactorState,
  ImplicitAlsParams,
  RecommenderVerbs,
  string,
  NoAnswers,
  FactorChannels,
  NoChannels
>

/**
 * Implicit-feedback ALS (Hu, Koren and Volinsky) as a recommender: every user and item gets a vector, an item the user
 * took should score 1 with the more weight the larger `alpha`, every other item 0 with weight 1, and the two sides are
 * solved in turn. `session` steps through the half sweeps; the objective, the error on the taken pairs and both sets of
 * factors can be recorded (`factorChannels`).
 *
 * @param hyper - The size of the vectors, the penalty, the confidence and the sweeps.
 * @returns The estimator: `fit(interactionRows(data))` gives `recommend(user, k)`.
 * @index estimator Implicit-feedback ALS recommender.
 * @example
 * ```ts
 * import { implicitAlsRecommender } from 'omai-engine/recommenders'
 * const x = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2], [3, 3], [4, 2]]
 * const fitted = implicitAlsRecommender({ rank: 2, lambda: 0.1 }).fit({ x })
 * fitted.recommend(2, 1).items // => [1]
 * fitted.recommend(4, 1).items // => [3]
 * ```
 */
export function implicitAlsRecommender(hyper: Partial<ImplicitAlsHyper> = {}): ImplicitAlsRecommender {
  checkOptions('recommenders/implicit-als-recommender', hyper, {
    rank: 'number',
    lambda: 'number',
    alpha: 'number',
    sweeps: 'number',
    useValues: 'boolean',
  })
  const defaults: ImplicitAlsHyper = { rank: 16, lambda: 10, alpha: 10, sweeps: 10, useValues: false }
  const problem = (data: LearnData, h: ImplicitAlsHyper) => {
    const log = logOf(data, 'implicitAlsRecommender')
    const taken = pairsTaken(log)
    const algorithm = implicitAlsAlgorithm(
      {
        shape: [log.history.length, log.nItems],
        rows: taken.users,
        cols: taken.items,
        values: h.useValues ? taken.values : toFlat(full([taken.users.length], 1)),
      },
      { rank: h.rank, lambda: h.lambda, alpha: h.alpha },
    )
    return { log, algorithm }
  }
  return observable<
    ImplicitAlsHyper,
    FactorState,
    ImplicitAlsParams,
    RecommenderVerbs,
    string,
    NoAnswers,
    FactorChannels,
    NoChannels
  >(
    {
      name: 'recommenders/implicit-als-recommender',
      kind: 'other',
      channels: { fit: factorChannels, predict: NO_CHANNELS },
      defaults,
      hyperSpace: (h) =>
        dict({
          rank: int(1, 512, { default: h.rank, label: 'factors' }),
          lambda: real(0, 1000, { default: h.lambda, label: 'penalty' }),
          alpha: real(0, 1000, { default: h.alpha, label: 'confidence' }),
          sweeps: int(1, 200, { default: h.sweeps, label: 'sweeps' }),
          useValues: bool({ default: h.useValues, label: 'weigh by value' }),
        }),
      algorithm: (data, h) => problem(data, h).algorithm,
      maxSteps: (h) => 2 * h.sweeps,
      params: (s, data, h) => {
        const { history, nItems } = logOf(data, 'implicitAlsRecommender')
        return { nItems, history, rank: h.rank, userFactors: [...s.u], itemFactors: [...s.v] }
      },
      chain: () => noRows,
      verbs: implicitAlsVerbs,
      records: () => [],
    },
    { ...defaults, ...hyper },
  )
}

function implicitAlsVerbs(p: ImplicitAlsParams): RecommenderVerbs {
  const users = reshape(asTensor(p.userFactors, 'float64'), [p.history.length, p.rank])
  const items = reshape(asTensor(p.itemFactors, 'float64'), [p.nItems, p.rank])
  return verbsOf(p, 'implicitAlsRecommender', (user) => {
    userOf(p, user, 'implicitAlsRecommender')
    return matmul(items, reshape(takeValues(users, indices([user]), 0), [p.rank])) as Tensor<'float64'>
  })
}

/** Anything that fits rows of `[user, item]` and recommends. */
export interface Recommender {
  fit(data: LearnData, options?: FitOptions): RecommenderVerbs
}

/**
 * Hold out the last item of each user: the latest in time, or the last row where there are no times. A user with one
 * interaction keeps it and has nothing held out. Where there are no times the order of the rows decides, so rows sorted
 * by item (as those of `implicitFeedback` are) hold out each user's highest item, and the top items never reach the fit:
 * shuffle the rows first (`take` with a `permutation`) to hold out an item at random.
 *
 * @param data - The interactions.
 * @returns The interactions to fit, and the one held out per user.
 * @index function Hold out each user's last interaction.
 * @example
 * ```ts
 * import { interactions } from 'omai-engine/data'
 * import { leaveLastOut } from 'omai-engine/recommenders'
 * import { toFlat } from 'omai-engine/tensor'
 * const log = interactions({ users: [0, 0, 1], items: [1, 2, 3], values: [1, 1, 1], times: [5, 3, 1] })
 * toFlat(leaveLastOut(log).test.items) // => [1]
 * ```
 */
export function leaveLastOut(data: InteractionData): {
  readonly train: InteractionData
  readonly test: InteractionData
} {
  const users = toFlat(data.users)
  const times = data.times === undefined ? undefined : toFlat(data.times)
  const last = new Map<number, number>()
  const several = new Set<number>()
  for (let row = 0; row < users.length; row++) {
    const user = users[row] ?? 0
    const held = last.get(user)
    if (held !== undefined) several.add(user)
    if (held === undefined || (times?.[row] ?? row) >= (times?.[held] ?? held)) last.set(user, row)
  }
  const test = [...several].sort((a, b) => a - b).map((user) => last.get(user) ?? 0)
  const out = new Set(test)
  const train = Array.from(users.keys()).filter((row) => !out.has(row))
  return { train: take(data, train), test: take(data, test) }
}

/** How one recommender did on the held-out items. */
export interface RecommenderScore {
  readonly name: string
  /** The share of users whose held-out item is among the k recommended. */
  readonly recall: number
  /** The same, discounted by the place in the list (NDCG with one relevant item). */
  readonly ndcg: number
  /** The share of the catalogue that appears in anyone's list. */
  readonly coverage: number
}

/** What {@link evaluateRecommenders} measured. */
export interface RecommenderReport {
  readonly k: number
  /** The users with a held-out item. */
  readonly users: number
  readonly scores: readonly RecommenderScore[]
}

/**
 * Fit each recommender on all but each user's last item and see who has that item among its k best.
 *
 * @param recommenders - The recommenders by name.
 * @param data - The interactions.
 * @param options - The length of a list (default 10) and the key of the fits.
 * @returns Recall, NDCG and catalogue coverage at k of each.
 * @throws OmaiError with code `value` when no user has two interactions.
 * @index function Compare recommenders on each user's held-out last item.
 * @example
 * ```ts
 * import { evaluateRecommenders, popularityRecommender } from 'omai-engine/recommenders'
 * import { interactions } from 'omai-engine/data'
 * const log = interactions({ users: [0, 0, 1, 1, 2, 2], items: [0, 1, 0, 2, 2, 0], values: [1, 1, 1, 1, 1, 1] })
 * evaluateRecommenders({ popular: popularityRecommender() }, log, { k: 1 }).scores[0]?.recall // => 0.6666666666666666
 * ```
 */
export function evaluateRecommenders(
  recommenders: Readonly<Record<string, Recommender>>,
  data: InteractionData,
  options: { readonly k?: number; readonly key?: Key } = {},
): RecommenderReport {
  const k = options.k ?? 10
  const { train, test } = leaveLastOut(data)
  const users = toFlat(test.users)
  if (users.length === 0) throw new OmaiError('value', 'evaluateRecommenders: no user has two interactions')
  const rows = interactionRows(train)
  // The lists are ranked already: a falling score by place keeps their order in the metrics.
  const places = broadcastTo(sub(k, arange(0, k)), [users.length, k])
  const scores = Object.entries(recommenders).map(([name, recommender]) => {
    const fitted = recommender.fit(rows, options.key === undefined ? {} : { key: options.key })
    const lists = Array.from(users, (user) => fitted.recommend(user, k).items)
    // A list shorter than k is padded with a place no item has.
    const shown = stack(lists.map((list) => pad(tensor(list), [[0, k - list.length]], -1)))
    const hits = cast(equal(shown, reshape(test.items, [-1, 1])), 'float64')
    return {
      name,
      recall: recallAtK(hits, places, { k }).estimate.value,
      ndcg: ndcgScore(hits, places, { k }).estimate.value,
      coverage: catalogCoverage(lists, data.nItems).estimate.value,
    }
  })
  return { k, users: users.length, scores }
}
