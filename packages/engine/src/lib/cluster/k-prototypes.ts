/**
 * k-prototypes (Huang 1998): k-means for rows that mix numeric and categorical columns. A prototype holds the mean of
 * each numeric column and the most frequent level of each categorical one, and a row's dissimilarity to it is the
 * squared Euclidean distance of the numeric part plus `gamma` times the number of categorical columns that differ.
 * With every column categorical this is k-modes. The algorithm takes one half-step at a time (assign the rows, then
 * update the prototypes), so each can be watched.
 */

import { OmaiError } from '../base/index.ts'
import { type Chain, type ClustererAnswers, type MatrixView, matrixView, observable } from '../learn/index.ts'
import { type Key, subsample, uniform } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  cumsum,
  fromStorage,
  full,
  item,
  mean,
  minimum,
  mul,
  notEqual,
  reshape,
  searchsorted,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  takeAlongAxis,
  tensor,
  toArray,
  toFlat,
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
import { clusterCount, rowsAt, smallestOfRows } from './_support.ts'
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
  readonly prototypes: number[][]
  /** The prototype of each row. */
  readonly labels: number[]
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

/** Which columns are categorical, as a mask; refuses an index that is not a column. */
function maskOf(d: number, categorical: readonly number[], who: string): boolean[] {
  for (const j of categorical)
    if (!(Number.isInteger(j) && j >= 0 && j < d)) throw new OmaiError('value', `${who}: no column ${j} among ${d}`)
  const chosen = new Set(categorical)
  return (toArray(arange(0, d)) as number[]).map((j) => chosen.has(j))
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
  const rows = fromStorage(m.data, [m.n, m.d], 'float64')
  const numeric = sub(1, asTensor(mask.map(Number)))
  const gap = sub(rows, mean(rows, 0))
  const spread = sum(mul(sqrt(mean(square(gap), 0)), numeric))
  const total = item(spread) as number
  const count = item(sum(numeric)) as number
  return count === 0 || total === 0 ? 1 : (0.5 * total) / count
}

/** The numeric part (squared distance) and the mismatches of every row against every prototype, `[n, k]` each. */
function parts(
  m: MatrixView,
  mask: readonly boolean[],
  prototypes: readonly (readonly number[])[],
): { numeric: Tensor<'float64'>; mismatches: Tensor<'float64'> } {
  const rows = fromStorage(m.data, [m.n, 1, m.d], 'float64')
  const centres = asTensor(prototypes.map((row) => [...row]))
  const categorical = asTensor(mask.map(Number))
  const squares = mul(square(sub(rows, centres)), sub(1, categorical))
  const differ = mul(asTensor(notEqual(rows, centres), 'float64'), categorical)
  return { numeric: sum(squares, 2) as Tensor<'float64'>, mismatches: sum(differ, 2) as Tensor<'float64'> }
}

const combined = (numeric: Tensor, mismatches: Tensor, gamma: number): Tensor<'float64'> =>
  add(numeric, mul(gamma, mismatches)) as Tensor<'float64'>

/** The sum over the rows of the dissimilarity of each to the prototype it is labelled with. */
const costOf = (d: Tensor, labels: readonly number[]): number =>
  item(
    sum(
      takeAlongAxis(
        d,
        asTensor(
          labels.map((c) => [c]),
          'int32',
        ),
        1,
      ),
    ),
  ) as number

/**
 * The prototype of each cluster: means of the numeric columns, the most frequent level (the smallest of equals) of the
 * categorical ones. A cluster with no row keeps its previous prototype.
 */
function updated(
  m: MatrixView,
  mask: readonly boolean[],
  labels: readonly number[],
  previous: readonly (readonly number[])[],
): number[][] {
  const members: number[][] = previous.map(() => [])
  for (const [i, c] of labels.entries()) members[c]?.push(i)
  return previous.map((old, c) => {
    const rows = members[c] ?? []
    if (rows.length === 0) return [...old]
    return old.map((_, j) => {
      if (!mask[j]) return rows.reduce((s, i) => s + (m.data[i * m.d + j] ?? 0), 0) / rows.length
      const count = new Map<number, number>()
      for (const i of rows) {
        const v = m.data[i * m.d + j] ?? 0
        count.set(v, (count.get(v) ?? 0) + 1)
      }
      let best = Number.POSITIVE_INFINITY
      let most = 0
      for (const [level, n] of count)
        if (n > most || (n === most && level < best)) {
          best = level
          most = n
        }
      return best
    })
  })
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

/** The rows the first prototypes are taken from. */
function seeds(
  m: MatrixView,
  mask: readonly boolean[],
  k: number,
  gamma: number,
  init: 'k-means++' | 'random' | readonly number[],
  draws: Key,
): number[] {
  if (typeof init !== 'string') {
    if (init.length !== k || init.some((i) => !(Number.isInteger(i) && i >= 0 && i < m.n)))
      throw new OmaiError('value', `kPrototypes: init must hold ${k} row indices`)
    return [...init]
  }
  if (init === 'random') return Array.from(subsample(draws, m.n, k).data)
  const u = toFlat(uniform(draws, [k]))
  const chosen = [Math.min(m.n - 1, Math.floor((u[0] ?? 0) * m.n))]
  let closest = full([m.n], Number.POSITIVE_INFINITY) as Tensor
  for (let c = 1; c < k; c++) {
    const last = rowsAt(m.data, m.d, [chosen[c - 1] as number])
    const { numeric, mismatches } = parts(m, mask, last)
    closest = minimum(closest, reshape(combined(numeric, mismatches, gamma), [m.n])) as Tensor
    const total = item(sum(closest)) as number
    // Every row coincides with a chosen one: take the first not chosen.
    if (!(total > 0)) {
      let free = 0
      while (chosen.includes(free)) free++
      chosen.push(free)
      continue
    }
    // A row in proportion to its dissimilarity: the first whose running total passes the draw.
    const at = item(searchsorted(cumsum(closest) as Tensor, (u[c] ?? 0) * total, 'right')) as number
    chosen.push(Math.min(m.n - 1, at))
  }
  return chosen
}

/** Nearest-prototype labels and the total dissimilarity. */
function assign(
  m: MatrixView,
  mask: readonly boolean[],
  prototypes: readonly (readonly number[])[],
  gamma: number,
): { labels: number[]; cost: number } {
  const { numeric, mismatches } = parts(m, mask, prototypes)
  const d = combined(numeric, mismatches, gamma)
  const k = prototypes.length
  const labels = smallestOfRows(toFlat(d), m.n, k)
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
 * import { runAlgorithm } from 'omai-engine/trace'
 * // A number and a colour code.
 * const x = [[0, 1], [0.2, 1], [5, 2], [5.3, 2]]
 * runAlgorithm(kPrototypesAlgorithm(x, { nClusters: 2, categorical: [1], init: [0, 2] }), { maxSteps: 20 }).state.labels // => [0, 0, 1, 1]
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
  const gamma = options.gamma ?? prototypeGamma(x, categorical)
  if (!(gamma >= 0)) throw new OmaiError('value', 'kPrototypesAlgorithm: gamma must not be negative')
  const observeState = (s: KPrototypesState): ObservationOf<KPrototypesChannels> => ({
    metrics: { cost: s.cost, moved: s.moved },
    tensors: {
      prototypes: { role: 'state', value: s.prototypes.flat(), shape: [k, m.d] },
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
      const rows = seeds(m, mask, k, gamma, options.init ?? 'k-means++', options.key ?? draws)
      const prototypes = rowsAt(m.data, m.d, rows)
      return { phase: 'assign', prototypes, ...assign(m, mask, prototypes, gamma), moved: m.n }
    },
    step: (s) => {
      if (s.phase === 'assign') {
        const prototypes = updated(m, mask, s.labels, s.prototypes)
        const { numeric, mismatches } = parts(m, mask, prototypes)
        const cost = costOf(combined(numeric, mismatches, gamma), s.labels)
        return { phase: 'update', prototypes, labels: s.labels, cost, moved: s.moved }
      }
      const next = assign(m, mask, s.prototypes, gamma)
      const moved = next.labels.reduce((a, c, i) => a + (c === s.labels[i] ? 0 : 1), 0)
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
    const k = p.centres.length
    const d = p.centres[0]?.length ?? 0
    const rows = step('design', () => matrixView(x, 'kPrototypes.predict', { nFeatures: d }))
    const split = step('split', () => parts(rows(), maskOf(d, p.categorical, 'kPrototypes'), p.centres))
    const distances = step('query/distances', () => combined(split().numeric, split().mismatches, p.gamma))
    const numeric = step('query/numeric', () => split().numeric)
    const mismatches = step('query/mismatches', () => split().mismatches)
    const predicted = step('predicted', () => tensor(smallestOfRows(toFlat(distances()), rows().n, k)))
    return {
      answers: { predicted },
      channels: { 'query/distances': distances, 'query/numeric': numeric, 'query/mismatches': mismatches },
    }
  }

const paramsOf = (s: KPrototypesState, categorical: readonly number[], gamma: number): PrototypeParams => ({
  centres: s.prototypes.map((row) => [...row]),
  labels: [...s.labels],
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

const everyColumn = (x: TensorLike): number[] => {
  const m = matrixView(x, 'kModes')
  return Array.from({ length: m.d }, (_, j) => j)
}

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
