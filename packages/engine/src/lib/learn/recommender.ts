/**
 * Recommenders from a log of who took what, behind `fit` and `recommend(user, k)`: popularity (the baseline to beat),
 * item-based nearest neighbours and implicit-feedback ALS. A fit takes rows `x = [user, item]` with the value of each
 * in `y`, which `interactionRows` makes from interaction data. `leaveLastOut` holds out each user's last item, and
 * `evaluateRecommenders` reports how often each recommender has it among its k best, how high, and how much of the
 * catalogue it ever shows.
 */

import { OmaiError } from '../base/index.ts'
import { type InteractionData, take } from '../data/index.ts'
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
  add,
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
  topk,
} from '../tensor/index.ts'
import { type ChannelTable, onceChannel, type Run, valueTypes } from '../trace/index.ts'
import {
  type Chain,
  NO_CHANNELS,
  type NoAnswers,
  type NoChannels,
  type ObservableEstimator,
  observable,
} from './bases/observable.ts'
import { type ObservableDirectEstimator, observableEstimator } from './bases/observable-direct.ts'
import type { FitOptions, Fitted, FittedFacts, LearnData, Verbs } from './estimator.ts'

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
 * import { interactionRows } from 'omai-engine/learn'
 * interactionRows(interactions({ users: [0, 1], items: [2, 0], values: [5, 3] })).x.shape // => [2, 2]
 * ```
 */
export function interactionRows(data: InteractionData): { readonly x: Tensor; readonly y: Tensor } {
  return { x: stack([data.users, data.items], 1) as Tensor, y: data.values }
}

/** The fitted history every recommender keeps: whose items are left out of what it recommends. */
type History = {
  readonly nItems: number
  /** The items each user had. */
  readonly history: number[][]
}

interface Log extends History {
  readonly users: number[]
  readonly items: number[]
  readonly values: number[]
}

function logOf(data: LearnData, who: string): Log {
  const x = asTensor(data.x)
  if (x.shape.length !== 2 || x.shape[1] !== 2 || x.shape[0] === 0)
    throw new OmaiError('shape', `${who}: x must be rows of [user, item], see interactionRows`)
  const flat = toFlat(x)
  const n = x.shape[0] ?? 0
  const values = data.y === undefined ? toFlat(full([n], 1)) : toFlat(asTensor(data.y))
  if (values.length !== n) throw new OmaiError('shape', `${who}: y needs one value per row`)
  const users: number[] = []
  const items: number[] = []
  const history: number[][] = []
  let nItems = 0
  for (let row = 0; row < n; row++) {
    const user = flat[2 * row] ?? -1
    const item = flat[2 * row + 1] ?? -1
    if (!(Number.isInteger(user) && user >= 0 && Number.isInteger(item) && item >= 0))
      throw new OmaiError('value', `${who}: row ${row} is not a user and an item index`)
    users.push(user)
    items.push(item)
    while (history.length <= user) history.push([])
    history[user]?.push(item)
    nItems = Math.max(nItems, item + 1)
  }
  return { users, items, values: Array.from(values), history, nItems }
}

const indices = (values: readonly number[]): Tensor<'int32'> => asTensor(values as number[], 'int32') as Tensor<'int32'>

function userOf(h: History, user: number, who: string): number[] {
  const mine = h.history[user]
  if (mine === undefined)
    throw new OmaiError('value', `${who}: user ${user} is not one of the ${h.history.length} users of the fit`)
  return mine
}

/** The verbs every recommender has, from the scores it gives every item for a user. */
function verbsOf(h: History, who: string, scores: (user: number) => Tensor<'float64'>): RecommenderVerbs {
  return {
    scoresFor: scores,
    recommend: (user, k = 10) => {
      const mine = [...new Set(userOf(h, user, who))]
      if (!(Number.isInteger(k) && k >= 1)) throw new OmaiError('value', `${who}: k must be a positive integer`)
      // What the user has already is put out of reach.
      const hidden = scatterAdd([h.nItems], indices(mine), full([mine.length], Number.NEGATIVE_INFINITY), 0)
      const best = topk(add(scores(user), hidden), Math.min(k, h.nItems - mine.length))
      return { items: Array.from(toFlat(best.indices)), scores: Array.from(toFlat(best.values)) }
    },
  }
}

/** A recommender answers nothing about new rows: what it says is which items a user of the fit would take. */
const noRows: Chain<NoAnswers, NoChannels> = () => ({ answers: {}, channels: {} })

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
 * import { POPULARITY_FIT } from 'omai-engine/learn'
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
 * import { popularityRecommender } from 'omai-engine/learn'
 * const fitted = popularityRecommender().fit({ x: [[0, 2], [1, 2], [1, 0], [2, 2], [2, 0]] })
 * fitted.recommend(0, 1).items // => [0]
 * ```
 */
export function popularityRecommender(): PopularityRecommender {
  return observableEstimator<
    Record<string, never>,
    PopularityParams,
    RecommenderVerbs,
    NoAnswers,
    PopularityFitChannels,
    NoChannels
  >({
    name: 'learn/popularity-recommender',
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
 * import { ITEM_KNN_FIT } from 'omai-engine/learn'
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
 * import { itemKnnRecommender } from 'omai-engine/learn'
 * const fitted = itemKnnRecommender({ shrinkage: 0 }).fit({ x: [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0]] })
 * fitted.recommend(2, 1).items // => [1]
 * ```
 */
export function itemKnnRecommender(hyper: Partial<ItemKnnHyper> = {}): ItemKnnRecommender {
  const defaults: ItemKnnHyper = { neighbours: 10, shrinkage: 10 }
  return observableEstimator<ItemKnnHyper, ItemKnnParams, RecommenderVerbs, NoAnswers, ItemKnnFitChannels, NoChannels>(
    {
      name: 'learn/item-knn-recommender',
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

/** Each (user, item) pair of a log once, with the sum of its values. */
function pairsTaken(log: Log): { users: number[]; items: number[]; values: number[] } {
  const at = new Map<number, number>()
  const out = { users: [] as number[], items: [] as number[], values: [] as number[] }
  for (const [row, user] of log.users.entries()) {
    const item = log.items[row] ?? 0
    const cell = user * log.nItems + item
    const seen = at.get(cell)
    if (seen === undefined) {
      at.set(cell, out.users.length)
      out.users.push(user)
      out.items.push(item)
      out.values.push(log.values[row] ?? 0)
    } else out.values[seen] = (out.values[seen] ?? 0) + (log.values[row] ?? 0)
  }
  return out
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
 * import { implicitAlsRecommender } from 'omai-engine/learn'
 * const x = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [3, 2], [3, 3], [4, 2]]
 * const fitted = implicitAlsRecommender({ rank: 2, lambda: 0.1 }).fit({ x })
 * fitted.recommend(2, 1).items // => [1]
 * fitted.recommend(4, 1).items // => [3]
 * ```
 */
export function implicitAlsRecommender(hyper: Partial<ImplicitAlsHyper> = {}): ImplicitAlsRecommender {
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
      name: 'learn/implicit-als-recommender',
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
 * interaction keeps it and has nothing held out.
 *
 * @param data - The interactions.
 * @returns The interactions to fit, and the one held out per user.
 * @index function Hold out each user's last interaction.
 * @example
 * ```ts
 * import { interactions } from 'omai-engine/data'
 * import { leaveLastOut } from 'omai-engine/learn'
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
 * import { evaluateRecommenders, popularityRecommender } from 'omai-engine/learn'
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
