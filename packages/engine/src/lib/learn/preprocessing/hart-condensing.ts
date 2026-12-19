/**
 * Hart's condensed nearest neighbour rule (1968), whole and traced: a store of training rows that classifies every other
 * training row correctly by the nearest-neighbour rule, built by scanning the rows in an order, seeding the store with the
 * first, and adding each row the rule on the store gets wrong; passes repeat until one adds nothing. Unlike the
 * one-sided `condensedNearestNeighbour` of the under-samplers, which condenses chosen classes against the whole minority
 * class, this condenses every class against the store alone, so the store is a consistent subset of the whole data set.
 * The run is an `Algorithm` that examines one row per step, so the walk, the row it looked at and the growing store are
 * on the tape.
 */

import { OmaiError } from '../../base/index.ts'
import type { LearnData } from '../../estimator/estimator.ts'
import { type Key, permutation } from '../../random/index.ts'
import { arange, toFlat } from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stepChannels,
} from '../../trace/index.ts'
import { type Classes, classesOf, vote } from './_sampling.ts'

/** What the rule needs besides the data. */
export interface HartOptions {
  /** The neighbours that vote (default 1: Hart's rule; with more, a stored row is never re-examined). */
  readonly nNeighbors?: number
  /** The most passes over the rows (default 50). */
  readonly maxPasses?: number
  /** The order the rows are scanned in: a permutation of the row indices (default the order of the data). */
  readonly order?: readonly number[]
  /** A key that draws a random order when `order` is not given. */
  readonly key?: Key
  /**
   * Whether a later pass takes a step on each row already in the store (default true). With false the scan passes over
   * them, so there is one step per row examined outside the store.
   */
  readonly recordRevisits?: boolean
}

/** One step of the scan: the row examined, whether it joined the store, and the pass it was in. */
export interface HartStep {
  readonly row: number
  readonly added: boolean
  /** The pass, counted from 1. */
  readonly pass: number
}

/** The state of Hart's rule: the store, and where the scan is. */
export interface HartState {
  /** The rows in the store, in the order they were added. */
  readonly store: number[]
  /** The pass in progress, counted from 1. */
  readonly pass: number
  /** The next position in the scan order. */
  readonly position: number
  /** Rows added so far in the pass in progress. */
  readonly addedInPass: number
  /** Every step so far. */
  readonly steps: HartStep[]
  /** How the scan ended: `'consistent'` after a pass that added nothing, `'capped'` at the pass limit, `null` while running. */
  readonly ended: 'consistent' | 'capped' | null
}

/** What {@link hartCondensingAlgorithm} writes. */
export interface HartCondensingChannels {
  readonly storeSize: RealSteps
  readonly row: RealSteps
  readonly added: CountSteps
  readonly pass: RealSteps
}

/**
 * The channels of {@link hartCondensingAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { hartCondensingChannels } from 'omai-engine/learn/preprocessing'
 * Object.keys(hartCondensingChannels) // => ['storeSize', 'row', 'added', 'pass']
 * ```
 */
export const hartCondensingChannels: ChannelTable<HartCondensingChannels> = {
  storeSize: stepChannels.real('the rows in the store', 'lower'),
  row: stepChannels.real('the row examined by the last step'),
  added: stepChannels.integer(
    '1 when the last step added its row to the store, 0 when the store already classified it',
  ),
  pass: stepChannels.real('the pass over the rows, from 1'),
}

const schema = channels({
  metrics: {
    storeSize: { description: hartCondensingChannels.storeSize.description, direction: 'lower' },
    row: { description: hartCondensingChannels.row.description },
    added: { description: hartCondensingChannels.added.description },
    pass: { description: hartCondensingChannels.pass.description },
  },
  tensors: {},
})

function orderOf(n: number, options: HartOptions): number[] {
  if (options.order !== undefined) {
    const valid =
      options.order.length === n &&
      new Set(options.order).size === n &&
      options.order.every((r) => Number.isInteger(r) && r >= 0 && r < n)
    if (!valid) throw new OmaiError('value', `hartCondensing: order must be a permutation of the ${n} row indices`)
    return [...options.order]
  }
  return Array.from(toFlat(options.key === undefined ? arange(n) : permutation(options.key, n)))
}

/**
 * Hart's rule as a traced algorithm: each step examines the next row of the scan order. The first row seeds the store; a
 * later row is added when the nearest-neighbour vote of the store gets its label wrong; a row already stored is passed
 * over. When the scan reaches the end of the order a pass is complete: a pass that added nothing ends the run
 * (`'converged'`, and then every row outside the store is classified correctly by the store when `nNeighbors` is 1),
 * and the pass limit ends it as `'completed'`, with that reason. The run logs the store size, the row examined, whether it was added and the pass.
 *
 * @param data - Features and class labels.
 * @param options - `nNeighbors`, `maxPasses`, `order` or `key`.
 * @returns The algorithm; its state's `store` is the rows kept.
 * @throws OmaiError with code `value` for an order that is not a permutation, `nNeighbors` or `maxPasses` below 1, or data without labels.
 * @example
 * ```ts
 * import { hartCondensingAlgorithm } from 'omai-engine/learn/preprocessing'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const data = { x: [[0], [1], [2], [3], [4], [5]], y: [0, 0, 0, 1, 1, 1] }
 * runAlgorithm(hartCondensingAlgorithm(data), { maxSteps: 100 }).state.store // => [0, 3, 2]
 * ```
 */
export function hartCondensingAlgorithm(
  data: LearnData,
  options: HartOptions = {},
): Algorithm<HartState, keyof HartCondensingChannels> {
  const k = options.nNeighbors ?? 1
  const maxPasses = options.maxPasses ?? 50
  if (!(Number.isInteger(k) && k >= 1))
    throw new OmaiError('value', `hartCondensing: nNeighbors must be a positive integer, got ${k}`)
  if (!(Number.isInteger(maxPasses) && maxPasses >= 1))
    throw new OmaiError('value', `hartCondensing: maxPasses must be a positive integer, got ${maxPasses}`)
  const c: Classes = classesOf(data, 'hartCondensing')
  const n = c.m.n
  if (n === 0) throw new OmaiError('value', 'hartCondensing: no rows')
  const order = orderOf(n, options)
  const revisits = options.recordRevisits ?? true
  // The next position with something to examine: the given one, or past the stored rows when revisits are not recorded.
  const ahead = (from: number, store: readonly number[]): number => {
    let position = from
    while (!revisits && position < n && store.includes(order[position] as number)) position++
    return position
  }
  return {
    name: 'hart-condensing',
    config: { nNeighbors: k, maxPasses, order },
    schema,
    init: () => ({ store: [], pass: 1, position: 0, addedInPass: 0, steps: [], ended: null }),
    step: (s) => {
      const row = order[s.position] as number
      const stored = s.store.includes(row)
      const added = !stored && (s.store.length === 0 || vote(c, s.store, row, k) !== c.labels[row])
      const store = added ? [...s.store, row] : s.store
      const steps = [...s.steps, { row, added, pass: s.pass }]
      const addedInPass = s.addedInPass + (added ? 1 : 0)
      const position = ahead(s.position + 1, store)
      if (position < n) return { ...s, store, steps, position, addedInPass }
      // The end of a pass: stop when it added nothing or the passes are used up, else start the next.
      if (addedInPass === 0) return { store, steps, pass: s.pass, position: 0, addedInPass, ended: 'consistent' }
      if (s.pass >= maxPasses) return { store, steps, pass: s.pass, position: 0, addedInPass, ended: 'capped' }
      const start = ahead(0, store)
      // Every row is in the store, so the next pass has nothing to examine.
      if (start === n) return { store, steps, pass: s.pass + 1, position: 0, addedInPass: 0, ended: 'consistent' }
      return { store, steps, pass: s.pass + 1, position: start, addedInPass: 0, ended: null }
    },
    done: (s) => (s.ended === 'consistent' ? 'converged' : s.ended === 'capped' ? 'completed' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? `a pass added no row: the store classifies the rest (pass ${s.pass})`
        : status === 'completed'
          ? `the pass limit (${maxPasses}) is reached`
          : undefined,
    observe: (s): ObservationOf<HartCondensingChannels> => {
      const last = s.steps.at(-1)
      return {
        metrics: {
          storeSize: s.store.length,
          row: last?.row ?? -1,
          added: last?.added ? 1 : 0,
          pass: last?.pass ?? 1,
        },
      }
    },
  }
}

/** What {@link hartCondensing} returns. */
export interface HartResult {
  /** The rows kept, in the order they were added (the first scanned row first). */
  readonly store: number[]
  /** Every row examined, in order. */
  readonly steps: HartStep[]
  /** The passes over the rows, including the last, which added nothing when the store is consistent. */
  readonly passes: number
  /** Whether the scan ended on a pass that added nothing, so that every row is classified by the store (for one neighbour). */
  readonly consistent: boolean
}

/**
 * Hart's condensed nearest neighbour: the store the rule builds from the rows, and the walk that built it.
 *
 * @param data - Features and class labels.
 * @param options - `nNeighbors` (1), `maxPasses` (50), `order` or `key` for the scan order (default the order of the data).
 * @returns The `store` (row indices), the `steps` taken, the `passes` and whether the store is `consistent`.
 * @throws OmaiError with code `value` for an order that is not a permutation, `nNeighbors` or `maxPasses` below 1, or data without labels.
 * @reference P. E. Hart, The condensed nearest neighbor rule, IEEE Transactions on Information Theory 14 (1968).
 * @index function Hart's condensed nearest neighbour: a consistent store and the walk that built it.
 * @example
 * ```ts
 * import { hartCondensing } from 'omai-engine/learn/preprocessing'
 * // The labels change at 3; the store needs a point of each class and, after the second pass, the point at 2.
 * const r = hartCondensing({ x: [[0], [1], [2], [3], [4], [5]], y: [0, 0, 0, 1, 1, 1] })
 * [r.store, r.passes, r.consistent] // => [[0, 3, 2], 3, true]
 * ```
 */
export function hartCondensing(data: LearnData, options: HartOptions = {}): HartResult {
  const algorithm = hartCondensingAlgorithm(data, options)
  const n = classesOf(data, 'hartCondensing').m.n
  const run = runAlgorithm(algorithm, {
    maxSteps: n * (options.maxPasses ?? 50),
    ...(options.key === undefined ? {} : { key: options.key }),
  })
  return {
    store: run.state.store,
    steps: run.state.steps,
    passes: run.state.pass,
    consistent: run.state.ended === 'consistent',
  }
}
