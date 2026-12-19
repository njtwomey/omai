/**
 * What the recommenders share: the log of who took what read from rows `[user, item]`, the items each user had, and
 * the verbs `recommend` and `scoresFor` built on the scores a model gives every item for a user.
 */

import { OmaiError } from '../base/index.ts'
import type { Chain, NoAnswers, NoChannels } from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { add, asTensor, full, reshape, scatterAdd, type Tensor, toFlat, topk } from '../tensor/index.ts'
import type { RecommenderVerbs } from './recommender.ts'

/** The fitted history every recommender keeps: whose items are left out of what it recommends. */
export type History = {
  readonly nItems: number
  /** The items each user had. */
  readonly history: number[][]
}

/** The rows of a fit, read and checked. */
export interface Log extends History {
  readonly users: number[]
  readonly items: number[]
  readonly values: number[]
}

/** The log of rows `x = [user, item]` with the value of each in `y` (1 where there is no `y`). */
export function logOf(data: LearnData, who: string): Log {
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

/** A list of indices as an int32 tensor. */
export const indices = (values: readonly number[]): Tensor<'int32'> =>
  asTensor(values as number[], 'int32') as Tensor<'int32'>

/** The items of one user of the fit. */
export function userOf(h: History, user: number, who: string): number[] {
  const mine = h.history[user]
  if (mine === undefined)
    throw new OmaiError('value', `${who}: user ${user} is not one of the ${h.history.length} users of the fit`)
  return mine
}

/** The verbs every recommender has, from the scores it gives every item for a user. */
export function verbsOf(h: History, who: string, scores: (user: number) => Tensor<'float64'>): RecommenderVerbs {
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
export const noRows: Chain<NoAnswers, NoChannels> = () => ({ answers: {}, channels: {} })

/** Each (user, item) pair of a log once, with the sum of its values. */
export function pairsTaken(log: Log): { users: number[]; items: number[]; values: number[] } {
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

/** The user by item matrix of who took what `[users, items]`: 1 where the user had the item, 0 elsewhere. */
export function takenMatrix(h: History): Tensor<'float64'> {
  const cells = h.history.flatMap((items, user) => [...new Set(items)].map((item) => user * h.nItems + item))
  const flat = scatterAdd([h.history.length * h.nItems], indices(cells), full([cells.length], 1), 0)
  return reshape(flat, [h.history.length, h.nItems]) as Tensor<'float64'>
}
