/**
 * k-prototypes (Huang 1998): k-means for rows that mix numeric and categorical columns. A prototype holds the mean of
 * each numeric column and the most frequent level of each categorical one, and a row's dissimilarity to it is the
 * squared Euclidean distance of the numeric part plus `gamma` times the number of categorical columns that differ.
 * With every column categorical this is k-modes. The algorithm takes one half-step at a time (assign the rows, then
 * update the prototypes), so each can be watched.
 */

import { OmaiError } from '../base/index.ts'
import { type Chain, type ClustererAnswers, matrixView, observable } from '../learn/index.ts'
import { type Key, subsample, uniform } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import {
  add,
  any,
  arange,
  argmax,
  argmin,
  asTensor,
  concat,
  cumsum,
  div,
  equal,
  full,
  greater,
  item,
  matmul,
  maximum,
  mean,
  minimum,
  mul,
  nonzero,
  notEqual,
  oneHot,
  reshape,
  searchsorted,
  sqrt,
  square,
  stack,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  takeAlongAxis,
  toArray,
  toFlat,
  unique,
  unstack,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { predictVerbs } from './_chains.ts'
import { clusterCount, rowsTensor } from './_support.ts'
import {
  type ObservableClusterer,
  PROTOTYPE_FIT,
  PROTOTYPE_PREDICT,
  type PrototypeFitChannels,
  type PrototypePredictChannels,
} from './channels.ts'

/** What a row is compared with: which columns are categorical and what a mismatch costs. */
export interface MixedColumns {
  /** The indices of the categorical columns. */
  readonly categorical: readonly number[]
  /** The weight of one categorical mismatch against the squared numeric distance. */
  readonly gamma: number
}

/** The state of {@link kPrototypesAlgorithm}. */
export interface KPrototypesState {
  /** What the last step did. */
  readonly phase: 'assign' | 'update'
  /** `[k, d]`: means in the numeric columns, modes in the categorical ones. */
  readonly prototypes: Tensor
  /** The prototype of each row `[n]`. */
  readonly labels: Tensor
  /** The total dissimilarity of the rows to their prototypes. */
  readonly cost: number
  /** The rows that changed cluster at the last assignment (every row at the start). */
  readonly moved: number
}

/** What {@link kPrototypesAlgorithm} writes. */
export interface KPrototypesChannels {
  readonly cost: RealSteps
  readonly moved: CountSteps
  readonly prototypes: TensorSteps<'float64'>
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of {@link kPrototypesAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { kPrototypesChannels } from 'omai-engine/cluster'
 * Object.keys(kPrototypesChannels) // => ['cost', 'moved', 'prototypes', 'labels']
 * ```
 */
export const kPrototypesChannels: ChannelTable<KPrototypesChannels> = {
  cost: stepChannels.real('the total dissimilarity of the rows to their prototypes', 'lower'),
  moved: stepChannels.integer('rows that changed cluster at the last assignment'),
  prototypes: stepChannels.float64('the mean or modal level of each column, per cluster', 'k', 'd'),
  labels: stepChannels.int32('the prototype of each row', 'n'),
}

/** Which columns are categorical, as a boolean mask `[d]`; refuses an index that is not a column. */
function maskOf(d: number, categorical: readonly number[], who: string): Tensor {
  for (const j of categorical)
    if (!(Number.isInteger(j) && j >= 0 && j < d)) throw new OmaiError('value', `${who}: no column ${j} among ${d}`)
  const columns = reshape(arange(0, d, 1, { dtype: 'int32' }), [d, 1])
  return any(equal(columns, asTensor(categorical, 'int32')), 1) as Tensor
}

/**
 * Huang's default weight of a mismatch: half the mean standard deviation of the numeric columns (1 when there is no
 * numeric column, or none that varies).
 *
 * @param x - Rows `[n, d]`.
 * @param categorical - The categorical columns.
 * @returns The weight.
 * @example
 * ```ts
 * import { prototypeGamma } from 'omai-engine/cluster'
 * prototypeGamma([[0, 1], [4, 0]], [1]) // => 1
 * ```
 */
export function prototypeGamma(x: TensorLike, categorical: readonly number[]): number {
  const m = matrixView(x, 'prototypeGamma')
  const mask = maskOf(m.d, categorical, 'prototypeGamma')
  const rows = rowsTensor(m)
  const numeric = where(mask, 0, 1)
  const gap = sub(rows, mean(rows, 0))
  const total = item(sum(mul(sqrt(mean(square(gap), 0)), numeric)))
  const count = item(sum(numeric))
  return count === 0 || total === 0 ? 1 : (0.5 * total) / count
}

/** The numeric part (squared distance) and the mismatches of every row against every prototype, `[n, k]` each. */
function parts(
  rows: Tensor,
  mask: Tensor,
  prototypes: TensorLike,
): { numeric: Tensor<'float64'>; mismatches: Tensor<'float64'> } {
  const [n, d] = rows.shape as readonly [number, number]
  const spread = reshape(rows, [n, 1, d])
  const centres = asTensor(prototypes, 'float64')
  const squares = where(mask, 0, square(sub(spread, centres)))
  const differ = where(mask, asTensor(notEqual(spread, centres), 'float64'), 0)
  return { numeric: sum(squares, 2) as Tensor<'float64'>, mismatches: sum(differ, 2) as Tensor<'float64'> }
}

const combined = (numeric: Tensor, mismatches: Tensor, gamma: number): Tensor<'float64'> =>
  add(numeric, mul(gamma, mismatches)) as Tensor<'float64'>

/** The sum over the rows of the dissimilarity of each to the prototype it is labelled with. */
const costOf = (d: Tensor, labels: Tensor): number =>
  item(sum(takeAlongAxis(d, reshape(labels, [labels.shape[0] as number, 1]), 1)))

/**
 * The prototype of each cluster: means of the numeric columns, the most frequent level (the smallest of equals) of the
 * categorical ones. A cluster with no row keeps its previous prototype.
 */
function updated(rows: Tensor, mask: Tensor, labels: Tensor, previous: Tensor): Tensor {
  const k = previous.shape[0] as number
  const member = oneHot(labels, k)
  const share = swapaxes(member, 0, 1)
  const sizes = sum(member, 0)
  const means = div(matmul(share, rows), reshape(maximum(sizes, 1), [k, 1]))
  const columns = unstack(means, 1)
  for (const j of toFlat(nonzero(mask)[0] as Tensor)) {
    // The levels in increasing order, and how often each occurs in each cluster [k, levels].
    const column = take(rows, j, 1)
    const levels = unique(column).values
    const counts = matmul(share, oneHot(searchsorted(levels, column), levels.shape[0] as number))
    columns[j] = take(levels, argmax(counts, 1), 0)
  }
  return where(reshape(greater(sizes, 0), [k, 1]), stack(columns, 1), previous) as Tensor
}

/** Options of {@link kPrototypesAlgorithm}. */
export interface KPrototypesOptions {
  readonly nClusters: number
  /** The categorical columns (default none, which is k-means). */
  readonly categorical?: readonly number[]
  /** The weight of a mismatch (default {@link prototypeGamma}). */
  readonly gamma?: number
  /**
   * The first prototypes: `'k-means++'` (default) draws rows apart from those drawn, `'random'` draws distinct rows,
   * or give the row indices.
   */
  readonly init?: 'k-means++' | 'random' | readonly number[]
  /** The key of the draws (default the run's). */
  readonly key?: Key
}

/** The indices of the rows the first prototypes are taken from `[k]`. */
function seeds(
  rows: Tensor,
  mask: Tensor,
  k: number,
  gamma: number,
  init: 'k-means++' | 'random' | readonly number[],
  draws: Key,
): Tensor {
  const n = rows.shape[0] as number
  if (typeof init !== 'string') {
    if (init.length !== k || init.some((i) => !(Number.isInteger(i) && i >= 0 && i < n)))
      throw new OmaiError('value', `kPrototypes: init must hold ${k} row indices`)
    return asTensor(init, 'int32') as Tensor
  }
  if (init === 'random') return subsample(draws, n, k)
  const u = toFlat(uniform(draws, [k]))
  let last = Math.min(n - 1, Math.floor((u[0] ?? 0) * n))
  let chosen = asTensor([last], 'int32') as Tensor
  let closest = full([n], Number.POSITIVE_INFINITY) as Tensor
  for (let c = 1; c < k; c++) {
    const { numeric, mismatches } = parts(rows, mask, take(rows, [last], 0))
    closest = minimum(closest, reshape(combined(numeric, mismatches, gamma), [n])) as Tensor
    const total = item(sum(closest))
    if (!(total > 0)) {
      // Every row coincides with a chosen one: take the first not chosen.
      const taken = any(equal(reshape(arange(0, n, 1, { dtype: 'int32' }), [n, 1]), chosen), 1)
      last = item(argmax(where(taken, 0, 1)))
    } else {
      // A row in proportion to its dissimilarity: the first whose running total passes the draw.
      last = Math.min(n - 1, item(searchsorted(cumsum(closest) as Tensor, (u[c] ?? 0) * total, 'right')))
    }
    chosen = concat([chosen, asTensor([last], 'int32')], 0) as Tensor
  }
  return chosen
}

/** Nearest-prototype labels and the total dissimilarity. */
function assign(rows: Tensor, mask: Tensor, prototypes: Tensor, gamma: number): { labels: Tensor; cost: number } {
  const { numeric, mismatches } = parts(rows, mask, prototypes)
  const d = combined(numeric, mismatches, gamma)
  const labels = argmin(d, 1) as Tensor
  return { labels, cost: costOf(d, labels) }
}

/**
 * k-prototypes as a traced {@link Algorithm}: the first state assigns the rows to the starting prototypes, then the
 * steps alternate, updating the prototypes (means and modes) and assigning the rows again, until an assignment moves no
 * row. The cost never rises.
 *
 * @param x - Rows `[n, d]`; a categorical column holds any numbers, one per level.
 * @param options - The number of clusters, the categorical columns, the mismatch weight and the start.
 * @returns The algorithm.
 * @index algorithm k-prototypes and k-modes, one half-step at a time.
 * @example
 * ```ts
 * import { kPrototypesAlgorithm } from 'omai-engine/cluster'
 * import { toFlat } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // A number and a colour code.
 * const x = [[0, 1], [0.2, 1], [5, 2], [5.3, 2]]
 * const run = runAlgorithm(kPrototypesAlgorithm(x, { nClusters: 2, categorical: [1], init: [0, 2] }), { maxSteps: 20 })
 * toFlat(run.state.labels) // => [0, 0, 1, 1]
 * ```
 */
export function kPrototypesAlgorithm(
  x: TensorLike,
  options: KPrototypesOptions,
): Algorithm<KPrototypesState, keyof KPrototypesChannels> {
  const m = matrixView(x, 'kPrototypesAlgorithm')
  const k = options.nClusters
  if (!(Number.isInteger(k) && k >= 1 && k <= m.n))
    throw new OmaiError('value', `kPrototypesAlgorithm: nClusters must be in 1..${m.n}`)
  const categorical = options.categorical ?? []
  const mask = maskOf(m.d, categorical, 'kPrototypesAlgorithm')
  const data = rowsTensor(m)
  const gamma = options.gamma ?? prototypeGamma(x, categorical)
  if (!(gamma >= 0)) throw new OmaiError('value', 'kPrototypesAlgorithm: gamma must not be negative')
  const observeState = (s: KPrototypesState): ObservationOf<KPrototypesChannels> => ({
    metrics: { cost: s.cost, moved: s.moved },
    tensors: {
      prototypes: { role: 'state', value: s.prototypes, shape: [k, m.d] },
      labels: { role: 'state', value: s.labels, shape: [m.n] },
    },
  })
  return {
    name: 'k-prototypes',
    config: { k, n: m.n, d: m.d, categorical: [...categorical], gamma },
    schema: channels({
      metrics: {
        cost: { description: kPrototypesChannels.cost.description, direction: 'lower', quantity: 'objective' },
        moved: { description: kPrototypesChannels.moved.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        prototypes: { role: 'state', description: kPrototypesChannels.prototypes.description, shape: ['k', 'd'] },
        labels: { role: 'state', description: kPrototypesChannels.labels.description, shape: ['n'] },
      },
    }),
    init: (draws) => {
      const chosen = seeds(data, mask, k, gamma, options.init ?? 'k-means++', options.key ?? draws)
      const prototypes = take(data, chosen, 0) as Tensor
      return { phase: 'assign', prototypes, ...assign(data, mask, prototypes, gamma), moved: m.n }
    },
    step: (s) => {
      if (s.phase === 'assign') {
        const prototypes = updated(data, mask, s.labels, s.prototypes)
        const { numeric, mismatches } = parts(data, mask, prototypes)
        const cost = costOf(combined(numeric, mismatches, gamma), s.labels)
        return { phase: 'update', prototypes, labels: s.labels, cost, moved: s.moved }
      }
      const next = assign(data, mask, s.prototypes, gamma)
      const moved = item(sum(where(notEqual(next.labels, s.labels), 1, 0)))
      return { phase: 'assign', prototypes: s.prototypes, ...next, moved }
    },
    done: (s) => divergedIfNotFinite(s.cost) ?? (s.phase === 'assign' && s.moved === 0 ? 'converged' : undefined),
    reason: (_s, _t, status) => (status === 'converged' ? 'an assignment moved no row' : undefined),
    observe: observeState,
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as KPrototypesState,
  }
}

/** Hyperparameters of {@link kPrototypes}. */
export interface KPrototypesHyper {
  readonly nClusters: number
  /** The categorical columns (default none). */
  readonly categorical: readonly number[]
  /** The weight of a mismatch (`null`: half the mean numeric standard deviation). */
  readonly gamma: number | null
  readonly init: 'k-means++' | 'random' | readonly number[]
  /** Restarts from different prototypes; the lowest cost wins (default 1; given rows run once). */
  readonly nInit: number
  readonly maxIter: number
}

/** The fitted parameters of {@link kPrototypes} and {@link kModes}. */
export type PrototypeParams = {
  /** `[k, d]`: means in the numeric columns, modes in the categorical ones. */
  readonly centres: number[][]
  readonly labels: number[]
  /** The total dissimilarity of the rows to their prototypes. */
  readonly inertia: number
  readonly categorical: number[]
  readonly gamma: number
}

/** The verbs of a fitted k-prototypes model: nearest-prototype labels. */
export interface PrototypeVerbs {
  readonly predict: (x: TensorLike) => Tensor
}

/** One query: each row's squared numeric distance and mismatches to every prototype, their sum and the nearest. */
const prototypeChain =
  (p: PrototypeParams): Chain<ClustererAnswers, PrototypePredictChannels> =>
  (x, step) => {
    const d = p.centres[0]?.length ?? 0
    const rows = step('design', () => matrixView(x, 'kPrototypes.predict', { nFeatures: d }))
    const split = step('split', () => parts(rowsTensor(rows()), maskOf(d, p.categorical, 'kPrototypes'), p.centres))
    const distances = step('query/distances', () => combined(split().numeric, split().mismatches, p.gamma))
    const numeric = step('query/numeric', () => split().numeric)
    const mismatches = step('query/mismatches', () => split().mismatches)
    const predicted = step('predicted', () => asTensor(argmin(distances(), 1), 'float64') as Tensor)
    return {
      answers: { predicted },
      channels: { 'query/distances': distances, 'query/numeric': numeric, 'query/mismatches': mismatches },
    }
  }

const paramsOf = (s: KPrototypesState, categorical: readonly number[], gamma: number): PrototypeParams => ({
  centres: toArray(s.prototypes) as number[][],
  labels: toFlat(s.labels),
  inertia: s.cost,
  categorical: [...categorical],
  gamma,
})

const lower = (a: KPrototypesState, b: KPrototypesState): boolean => a.cost < b.cost

/** A clusterer by prototypes: {@link kPrototypes} and {@link kModes}. */
export type PrototypeClusterer<H extends object> = ObservableClusterer<
  H,
  KPrototypesState,
  PrototypeParams,
  PrototypeVerbs,
  PrototypeFitChannels,
  PrototypePredictChannels
>

/**
 * k-prototypes (Huang 1998; the `kmodes` package's `KPrototypes`) on the iterative base: k-means over rows of numeric
 * and categorical columns. New rows take the nearest prototype.
 *
 * @index estimator k-prototypes for mixed numeric and categorical columns.
 * @example
 * ```ts
 * import { kPrototypes } from 'omai-engine/cluster'
 * const x = [[0, 1], [0.2, 1], [5, 2], [5.3, 2]]
 * const model = kPrototypes.with({ nClusters: 2, categorical: [1], init: [0, 2] }).fit({ x })
 * model.params.centres // => [[0.1, 1], [5.15, 2]]
 * ```
 */
export const kPrototypes: PrototypeClusterer<KPrototypesHyper> = observable<
  KPrototypesHyper,
  KPrototypesState,
  PrototypeParams,
  PrototypeVerbs,
  never,
  ClustererAnswers,
  PrototypeFitChannels,
  PrototypePredictChannels
>({
  name: 'cluster/k-prototypes',
  kind: 'clusterer',
  defaults: { nClusters: 3, categorical: [], gamma: null, init: 'k-means++', nInit: 1, maxIter: 300 },
  hyperSpace: (h) =>
    dict({
      nClusters: clusterCount(h.nClusters),
      nInit: int(1, 100, { default: h.nInit, label: 'restarts' }),
    }),
  algorithm: (data, h, key) =>
    kPrototypesAlgorithm(data.x, {
      nClusters: h.nClusters,
      categorical: h.categorical,
      init: h.init,
      key,
      ...(h.gamma === null ? {} : { gamma: h.gamma }),
    }),
  maxSteps: (h) => h.maxIter,
  restarts: { count: (h) => (typeof h.init === 'string' ? h.nInit : 1), better: lower },
  params: (s, data, h) => paramsOf(s, h.categorical, h.gamma ?? prototypeGamma(data.x, h.categorical)),
  channels: { fit: PROTOTYPE_FIT, predict: PROTOTYPE_PREDICT },
  chain: prototypeChain,
  verbs: (_p, _h, chain) => predictVerbs(chain),
})

/** Hyperparameters of {@link kModes}. */
export interface KModesHyper {
  readonly nClusters: number
  readonly init: 'k-means++' | 'random' | readonly number[]
  /** Restarts from different prototypes; the lowest cost wins (default 1; given rows run once). */
  readonly nInit: number
  readonly maxIter: number
}

const everyColumn = (x: TensorLike): number[] =>
  toArray(arange(0, matrixView(x, 'kModes').d, 1, { dtype: 'int32' })) as number[]

/**
 * k-modes (Huang 1998; the `kmodes` package's `KModes`): k-means for rows of categorical columns, with the number of
 * differing columns as the dissimilarity and each column's most frequent level as the centre.
 *
 * @index estimator k-modes for categorical rows.
 * @example
 * ```ts
 * import { kModes } from 'omai-engine/cluster'
 * const x = [[0, 0, 0], [0, 0, 1], [1, 1, 1], [1, 1, 0]]
 * kModes.with({ nClusters: 2, init: [0, 2] }).fit({ x }).params.inertia // => 2
 * ```
 */
export const kModes: PrototypeClusterer<KModesHyper> = observable<
  KModesHyper,
  KPrototypesState,
  PrototypeParams,
  PrototypeVerbs,
  never,
  ClustererAnswers,
  PrototypeFitChannels,
  PrototypePredictChannels
>({
  name: 'cluster/k-modes',
  kind: 'clusterer',
  defaults: { nClusters: 3, init: 'k-means++', nInit: 1, maxIter: 300 },
  hyperSpace: (h) =>
    dict({
      nClusters: clusterCount(h.nClusters),
      nInit: int(1, 100, { default: h.nInit, label: 'restarts' }),
    }),
  algorithm: (data, h, key) =>
    kPrototypesAlgorithm(data.x, {
      nClusters: h.nClusters,
      categorical: everyColumn(data.x),
      gamma: 1,
      init: h.init,
      key,
    }),
  maxSteps: (h) => h.maxIter,
  restarts: { count: (h) => (typeof h.init === 'string' ? h.nInit : 1), better: lower },
  params: (s, data) => paramsOf(s, everyColumn(data.x), 1),
  channels: { fit: PROTOTYPE_FIT, predict: PROTOTYPE_PREDICT },
  chain: prototypeChain,
  verbs: (_p, _h, chain) => predictVerbs(chain),
})
