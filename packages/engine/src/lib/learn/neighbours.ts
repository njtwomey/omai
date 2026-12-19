/**
 * Nearest-neighbour learners over the spatial indexes: the k-nearest classifier and regressor with uniform or
 * distance weights and any metric of `distances` (brute force, or a KD or ball tree where the metric allows), their
 * radius twins with an outlier label, and the nearest centroid classifier with Tibshirani's shrinkage (and its path
 * over the threshold). All are estimators on the iterative base that absorb the training rows one per step, so a
 * session shows the decision surface roughening as the memory fills and `fittedAt(t)` is the model on the first `t`
 * rows. `neighbourIndex` is the search itself, usable by anything that needs the neighbours of a point.
 */

import { type Json, OmaiError } from '../base/index.ts'
import {
  type DistanceAlias,
  type DistanceName,
  type DistanceOptions,
  distanceAliases,
  pairwiseDistances,
} from '../distances/index.ts'
import type { FittedFacts, LearnData, Verbs } from '../estimator/estimator.ts'
import {
  type Chain,
  type ClassifierAnswers,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { accuracyOf, classifierFromScores, labelsFromScores, probaFromScores, r2Of } from '../estimator/scored.ts'
import { encodeLabels, type MatrixView, matrixView, rowsOf, targetVector } from '../estimator/validation.ts'
import { inv } from '../numerics/linalg/index.ts'
import { ballTree, kdTree, nearestColumns, type SpatialTree } from '../numerics/spatial/index.ts'
import { choice, type DictSpace, dict, int, real } from '../space/index.ts'
import { median } from '../stats/index.ts'
import { fromStorage, primalOf, type Tensor, type TensorLike, toFlat, toVector } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  onceChannel,
  type Stepped,
  type Steps,
  stepChannel,
  valueTypes,
} from '../trace/index.ts'
import { prefixOf, type RowsState, rowsAlgorithm } from './_classify.ts'
import { CENTROID_PREDICT, type CentroidPredictChannels, ROWS_FIT, type RowsFitChannels } from './channels.ts'

/** How a neighbour's vote or value is weighted. */
export type NeighbourWeighting = 'uniform' | 'distance'

/**
 * How the neighbours are found: `auto` takes a KD tree when the metric allows one and the index holds more than
 * `leafSize * 2^d` points (more for the Manhattan metric, fewer for the Chebyshev and Minkowski ones: see `TREE_SCALE`),
 * else brute force.
 */
export type NeighbourAlgorithm = 'auto' | 'brute' | 'kd-tree' | 'ball-tree'

/** The search settings every neighbour learner shares. */
export interface NeighbourSearch {
  /** Any distance of `omai-engine/distances` (default `euclidean`). */
  readonly metric: DistanceName | DistanceAlias
  /** The metric's parameters (`p`, `weights`, `variance`, `covariance`); seuclidean and mahalanobis default to the training statistics. */
  readonly metricOptions: DistanceOptions
  readonly algorithm: NeighbourAlgorithm
  /** Points per tree leaf. */
  readonly leafSize: number
}

/** The neighbours of one query: indices into the indexed points and their distances, nearest first. */
export interface NeighbourHits {
  readonly indices: readonly number[]
  readonly distances: readonly number[]
}

/** A neighbour search over a fixed point set. */
export interface NeighbourIndex {
  /** The number of indexed points. */
  readonly size: number
  /** The algorithm actually used. */
  readonly algorithm: 'brute' | 'kd-tree' | 'ball-tree'
  /** The `k` nearest points of each query row (fewer when the index is smaller than `k`). */
  nearest(queries: TensorLike, k: number): NeighbourHits[]
  /** Every point within `radius` of each query row. */
  within(queries: TensorLike, radius: number): NeighbourHits[]
}

const SEARCH: NeighbourSearch = { metric: 'euclidean', metricOptions: {}, algorithm: 'auto', leafSize: 30 }

/** The distances a brute-force search holds at once: its queries go in blocks of this many entries (16 MB). */
const BRUTE_BLOCK = 2 ** 21

const canonicalMetric = (name: DistanceName | DistanceAlias): DistanceName =>
  (distanceAliases as Readonly<Record<string, DistanceName>>)[name] ?? (name as DistanceName)

const TREE_METRICS = {
  euclidean: 'euclidean',
  manhattan: 'cityblock',
  chebyshev: 'chebyshev',
  minkowski: 'minkowski',
} as const

/**
 * How many points beyond `leafSize * 2^d` the index needs before `auto` takes a tree. A tree has to split each of the d
 * coordinates once (2^d leaves of `leafSize` points) before it prunes anything, and the measured crossover sits at
 * that size times a factor per metric: uniform points in the unit cube, k = 5, 200 queries, the tree build counted,
 * brute force against the KD tree. Manhattan prunes worse than Euclidean (brute force wins up to about 4 times as many
 * points), Chebyshev prunes better (a quarter), and a general Minkowski power costs brute force a `pow` per
 * coordinate (a sixteenth). Data of low intrinsic dimension favour the tree more; k above about 10 favours brute force.
 */
const TREE_SCALE = { euclidean: 1, cityblock: 4, chebyshev: 1 / 4, minkowski: 1 / 16 } as const

/** How many entries `list.slice(0, k)` keeps of a list of n: k truncated towards zero, a negative k counted from the end. */
function headLength(k: number, n: number): number {
  const end = Math.trunc(k) || 0
  return end < 0 ? Math.max(n + end, 0) : Math.min(end, n)
}

/** Whether any of the values is NaN. */
function hasNaN(values: ArrayLike<number>): boolean {
  for (let i = 0; i < values.length; i++) if (Number.isNaN(values[i])) return true
  return false
}

/** Fill the statistics scipy takes from the data when a metric needs them and none were given. */
function withStatistics(name: DistanceName, m: MatrixView, options: DistanceOptions): DistanceOptions {
  if (name === 'seuclidean' && options.variance === undefined) {
    const variance = Float64Array.from({ length: m.d }, (_, j) => {
      let mean = 0
      for (let i = 0; i < m.n; i++) mean += (m.data[i * m.d + j] ?? 0) / m.n
      let s = 0
      for (let i = 0; i < m.n; i++) s += ((m.data[i * m.d + j] ?? 0) - mean) ** 2
      return s / Math.max(1, m.n - 1)
    })
    return { ...options, variance }
  }
  if (name === 'mahalanobis' && options.inverseCovariance === undefined && options.covariance === undefined) {
    const mean = new Float64Array(m.d)
    for (let i = 0; i < m.n; i++)
      for (let j = 0; j < m.d; j++) mean[j] = (mean[j] ?? 0) + (m.data[i * m.d + j] ?? 0) / m.n
    const cov = new Float64Array(m.d * m.d)
    for (let i = 0; i < m.n; i++)
      for (let a = 0; a < m.d; a++)
        for (let b = 0; b < m.d; b++)
          cov[a * m.d + b] =
            (cov[a * m.d + b] ?? 0) +
            (((m.data[i * m.d + a] ?? 0) - (mean[a] ?? 0)) * ((m.data[i * m.d + b] ?? 0) - (mean[b] ?? 0))) /
              Math.max(1, m.n - 1)
    return { ...options, inverseCovariance: inv(fromStorage(cov, [m.d, m.d], 'float64')) as Tensor }
  }
  return options
}

/**
 * A neighbour search over a point set: exact k-nearest and radius queries under any metric of `distances`, by brute
 * force or by a KD or ball tree (the same answers up to ties). Seuclidean and mahalanobis take their variances and
 * covariance from the indexed points, as scikit-learn does.
 *
 * @param points - The points `[n, d]`.
 * @param search - Metric, its options, the algorithm and the leaf size.
 * @returns The index.
 * @example
 * ```ts
 * import { neighbourIndex } from 'omai-engine/learn'
 * const index = neighbourIndex([[0, 0], [1, 0], [5, 5]])
 * index.nearest([[0.9, 0.1]], 2)[0].indices // => [1, 0]
 * index.within([[0, 0]], 1.5)[0].indices // => [0, 1]
 * ```
 */
export function neighbourIndex(points: TensorLike, search: Partial<NeighbourSearch> = {}): NeighbourIndex {
  const s: NeighbourSearch = { ...SEARCH, ...search }
  const m = matrixView(points, 'neighbourIndex')
  const name = canonicalMetric(s.metric)
  const options = withStatistics(name, m, s.metricOptions)
  const treeMetric = (TREE_METRICS as Readonly<Record<string, 'euclidean' | 'cityblock' | 'chebyshev' | 'minkowski'>>)[
    name
  ]
  const treeCapable = treeMetric !== undefined
  const wanted = s.algorithm
  if ((wanted === 'kd-tree' || wanted === 'ball-tree') && !treeCapable) {
    throw new OmaiError(
      'value',
      `neighbourIndex: the ${wanted} supports euclidean, manhattan, chebyshev and minkowski, not ${name}`,
    )
  }
  const algorithm: 'brute' | 'kd-tree' | 'ball-tree' =
    wanted === 'auto'
      ? treeMetric !== undefined && m.n > s.leafSize * 2 ** m.d * TREE_SCALE[treeMetric]
        ? 'kd-tree'
        : 'brute'
      : wanted
  const train = fromStorage(m.data, [m.n, m.d], 'float64')
  const wrap = (q: TensorLike): MatrixView => matrixView(q, 'neighbourIndex', { nFeatures: m.d })
  if (algorithm === 'brute') {
    // The distance matrix of a block of queries, rows from to (exclusive).
    const distances = (q: MatrixView, from: number, to: number): Tensor =>
      primalOf(
        pairwiseDistances(
          fromStorage(q.data.subarray(from * q.d, to * q.d), [to - from, q.d], 'float64'),
          train,
          s.metric,
          options,
        ),
      )
    // Apply `use` to the distance matrix of each block of queries and join its answers: the matrix holds at most
    // BRUTE_BLOCK entries (a few rows of it for a large index) instead of one per pair of query and point.
    const rowsPerBlock = Math.max(1, Math.floor(BRUTE_BLOCK / m.n))
    const byBlock = (q: MatrixView, use: (d: Tensor, rows: number) => NeighbourHits[]): NeighbourHits[] => {
      const answers: NeighbourHits[] = []
      for (let from = 0; from < q.n; from += rowsPerBlock) {
        const to = Math.min(q.n, from + rowsPerBlock)
        for (const hit of use(distances(q, from, to), to - from)) answers.push(hit)
      }
      return answers
    }
    // Columns of a row sorted by (distance, index), in place.
    const sorted = (all: ArrayLike<number>, row: number, columns: number[]): number[] =>
      columns.sort((a, b) => (all[row * m.n + a] ?? 0) - (all[row * m.n + b] ?? 0) || a - b)
    const hits = (all: ArrayLike<number>, row: number, indices: number[]): NeighbourHits => ({
      indices,
      distances: indices.map((j) => all[row * m.n + j] ?? 0),
    })
    return {
      size: m.n,
      algorithm,
      nearest: (queries, k) =>
        byBlock(wrap(queries), (d, rows) => {
          const all = d.data
          // The head of each sorted row, as `slice(0, k)` would cut it, found by a bounded heap: the same order wherever the
          // comparison is a total order. A NaN distance makes it none, and such a block keeps the full sort of each row.
          const count = headLength(k, m.n)
          if (!hasNaN(all)) {
            const columns = nearestColumns(d, count).data as Int32Array
            return Array.from({ length: rows }, (_, row) =>
              hits(all, row, Array.from(columns.subarray(row * count, (row + 1) * count))),
            )
          }
          return Array.from({ length: rows }, (_, row) =>
            hits(
              all,
              row,
              sorted(
                all,
                row,
                Array.from({ length: m.n }, (_, j) => j),
              ).slice(0, k),
            ),
          )
        }),
      within: (queries, radius) =>
        byBlock(wrap(queries), (d, rows) => {
          const all = d.data
          return Array.from({ length: rows }, (_, row) => {
            const inside: number[] = []
            for (let j = 0; j < m.n; j++) if ((all[row * m.n + j] ?? Number.POSITIVE_INFINITY) <= radius) inside.push(j)
            return hits(all, row, sorted(all, row, inside))
          })
        }),
    }
  }
  const treeOptions = {
    metric: treeMetric as 'euclidean' | 'cityblock' | 'chebyshev' | 'minkowski',
    leafSize: s.leafSize,
    ...(options.p === undefined ? {} : { p: options.p }),
    ...(options.weights === undefined ? {} : { w: options.weights }),
  }
  let tree: SpatialTree | undefined
  const built = (): SpatialTree => {
    tree ??= algorithm === 'kd-tree' ? kdTree(train, treeOptions) : ballTree(train, treeOptions)
    return tree
  }
  return {
    size: m.n,
    algorithm,
    nearest: (queries, k) => {
      const q = wrap(queries)
      const kk = Math.min(k, m.n)
      if (kk === 0) return Array.from({ length: q.n }, () => ({ indices: [], distances: [] }))
      const r = built().query(fromStorage(q.data, [q.n, q.d], 'float64'), kk)
      const ix = toFlat(r.indices)
      const dx = toFlat(r.distances)
      return Array.from({ length: q.n }, (_, row) => ({
        indices: Array.from(ix.slice(row * kk, (row + 1) * kk)),
        distances: Array.from(dx.slice(row * kk, (row + 1) * kk)),
      }))
    },
    within: (queries, radius) => {
      const q = wrap(queries)
      const r = built().queryRadius(fromStorage(q.data, [q.n, q.d], 'float64'), radius)
      return Array.from({ length: q.n }, (_, row) => ({
        indices: r.indices[row] ?? [],
        distances: r.distances[row] ?? [],
      }))
    },
  }
}

/**
 * The weights of neighbours by distance: all ones for `uniform`; `1 / d` for `distance`, except that a neighbour at
 * distance zero takes all the weight (scikit-learn's rule).
 *
 * @param distances - The neighbours' distances.
 * @param weighting - The scheme.
 * @returns One weight per neighbour.
 * @example
 * ```ts
 * import { neighbourWeights } from 'omai-engine/learn'
 * neighbourWeights([1, 2, 4], 'distance') // => [1, 0.5, 0.25]
 * neighbourWeights([0, 2], 'distance') // => [1, 0]
 * ```
 */
export function neighbourWeights(distances: readonly number[], weighting: NeighbourWeighting): number[] {
  if (weighting === 'uniform') return distances.map(() => 1)
  if (distances.some((d) => d === 0)) return distances.map((d) => (d === 0 ? 1 : 0))
  return distances.map((d) => 1 / d)
}

/** The hyperparameters of the k-nearest-neighbour learners. */
export interface KNeighboursHyper extends NeighbourSearch {
  readonly nNeighbors: number
  readonly weights: NeighbourWeighting
}

/** The hyperparameters of the radius-neighbour learners. */
export interface RadiusNeighboursHyper extends NeighbourSearch {
  readonly radius: number
  readonly weights: NeighbourWeighting
  /** The label of a query with no neighbour in the radius (classifier): a class, or `'most-frequent'`; none raises. */
  readonly outlierLabel?: number | 'most-frequent'
}

/** The `k` nearest training rows of each query, nearest first. */
export interface Neighbours {
  /** The training rows `[queries, k]` (fewer than `k` columns while the memory holds fewer rows). */
  readonly indices: Tensor<'int32'>
  /** Their distances to the query `[queries, k]`. */
  readonly distances: Tensor<'float64'>
}

/**
 * The training rows within the radius of each query, nearest first. Queries have different numbers of them, so they lie
 * one after another: those of query `i` are the entries `offsets[i]` up to `offsets[i + 1]`.
 */
export interface RadiusNeighbours {
  /** Where each query's entries start, and the total `[queries + 1]`. */
  readonly offsets: Tensor<'int32'>
  /** The training rows `[hits]`. */
  readonly indices: Tensor<'int32'>
  /** Their distances to their query `[hits]`. */
  readonly distances: Tensor<'float64'>
}

/** What the fit of a neighbour learner can report. */
export interface NeighbourFitChannels {
  /** The training rows held in memory after each step. */
  readonly 'solver/rows': Stepped<Tensor<'int32'>>
}

/** What a query of the k-nearest classifier can report. */
export interface KNeighboursClassifierChannels {
  readonly 'query/neighbours': Neighbours
  /** The summed weight of the neighbours of each class `[queries, classes]`. */
  readonly 'query/votes': Tensor<'float64'>
}

/** What a query of the k-nearest regressor can report. */
export interface KNeighboursRegressorChannels {
  readonly 'query/neighbours': Neighbours
  /** The weight of each neighbour in the mean `[queries, k]`. */
  readonly 'query/weights': Tensor<'float64'>
}

/** What a query of the radius classifier can report. */
export interface RadiusNeighboursClassifierChannels {
  readonly 'query/neighbours': RadiusNeighbours
  /** The summed weight of the neighbours of each class `[queries, classes]`; all zero with no neighbour. */
  readonly 'query/votes': Tensor<'float64'>
}

/** What a query of the radius regressor can report. */
export interface RadiusNeighboursRegressorChannels {
  readonly 'query/neighbours': RadiusNeighbours
  /** The weight of each neighbour in the mean `[hits]`, in the order of `query/neighbours`. */
  readonly 'query/weights': Tensor<'float64'>
}

const FIT_CHANNELS: ChannelTable<NeighbourFitChannels> = {
  'solver/rows': stepChannel('training rows held in memory', valueTypes.integer(), 'higher'),
}

const kNeighbourType = valueTypes.record({
  indices: valueTypes.int32(['queries', 'k'], 'training rows, nearest first'),
  distances: valueTypes.float64(['queries', 'k'], 'their distances to the query'),
})

const radiusNeighbourType = valueTypes.record({
  offsets: valueTypes.int32(['queries + 1'], 'where the entries of each query start'),
  indices: valueTypes.int32(['hits'], 'training rows, nearest first within a query'),
  distances: valueTypes.float64(['hits'], 'their distances to their query'),
})

const VOTES = onceChannel('summed weight of the neighbours of each class', valueTypes.float64(['queries', 'classes']))

/** The channels a query of the k-nearest classifier can report. */
export const K_CLASSIFIER_CHANNELS: ChannelTable<KNeighboursClassifierChannels> = {
  'query/neighbours': onceChannel('the k nearest training rows of each query', kNeighbourType),
  'query/votes': VOTES,
}

const K_REGRESSOR_CHANNELS: ChannelTable<KNeighboursRegressorChannels> = {
  'query/neighbours': onceChannel('the k nearest training rows of each query', kNeighbourType),
  'query/weights': onceChannel('weight of each neighbour in the mean', valueTypes.float64(['queries', 'k'])),
}

const RADIUS_CLASSIFIER_CHANNELS: ChannelTable<RadiusNeighboursClassifierChannels> = {
  'query/neighbours': onceChannel('the training rows within the radius of each query', radiusNeighbourType),
  'query/votes': VOTES,
}

const RADIUS_REGRESSOR_CHANNELS: ChannelTable<RadiusNeighboursRegressorChannels> = {
  'query/neighbours': onceChannel('the training rows within the radius of each query', radiusNeighbourType),
  'query/weights': onceChannel('weight of each neighbour in the mean', valueTypes.float64(['hits'])),
}

/** The fitted parameters of the neighbour classifiers: the memory. */
export type NeighbourClassifierParams = {
  readonly classes: number[]
  readonly x: number[][]
  readonly codes: number[]
}

/** The fitted parameters of the neighbour regressors: the memory. */
export type NeighbourRegressorParams = {
  readonly x: number[][]
  readonly y: number[]
}

/** What a fitted neighbour learner offers beyond the regression or classification verbs. */
export interface NeighboursVerbs<N = Neighbours> {
  /** The neighbours of each query as tensors: the `k` nearest, or those within the radius (`RadiusNeighbours`). */
  readonly neighbours: (x: TensorLike) => N
}

/** The verbs of a fitted neighbour classifier. */
export interface NeighbourClassifierVerbs<N = Neighbours> extends NeighboursVerbs<N> {
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
}

/** The verbs of a fitted neighbour regressor. */
export interface NeighbourRegressorVerbs<N = Neighbours> extends NeighboursVerbs<N> {
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
}

const rowsToArrays = (m: MatrixView): number[][] =>
  Array.from({ length: m.n }, (_, i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d)))

const arraysToTensor = (rows: readonly (readonly number[])[]): Tensor => {
  const d = rows[0]?.length ?? 0
  return fromStorage(Float64Array.from(rows.flat()), [rows.length, d], 'float64')
}

const searchSpace = (h: NeighbourSearch): { readonly metric: ReturnType<typeof choice<string>> } => {
  const named: readonly string[] = ['euclidean', 'manhattan', 'chebyshev', 'cosine']
  return { metric: choice(named.includes(h.metric) ? named : [...named, h.metric], { default: h.metric }) }
}

const readSearch = (h: NeighbourSearch): Partial<NeighbourSearch> => ({
  metric: h.metric,
  metricOptions: h.metricOptions,
  algorithm: h.algorithm,
  leafSize: h.leafSize,
})

function memoryOf(data: LearnData, n: number, who: string): { readonly m: MatrixView; readonly head: LearnData } {
  const head = prefixOf(data, n)
  return { m: matrixView(head.x, who, { minSamples: 0 }), head }
}

type Finder = (queries: TensorLike) => NeighbourHits[]

/** A search over the memory: the hits of each query, and how hits and one value per hit become tensors. */
interface Search<N> {
  readonly find: Finder
  readonly neighbours: (hits: readonly NeighbourHits[]) => N
  readonly values: (hits: readonly NeighbourHits[], rows: readonly (readonly number[])[]) => Tensor<'float64'>
}

function memoryIndex(x: number[][], h: NeighbourSearch, who: string): NeighbourIndex {
  if (x.length === 0) throw new OmaiError('value', `${who}: no training rows yet`)
  return neighbourIndex(arraysToTensor(x), readSearch(h))
}

const int32s = <S extends number[]>(values: readonly number[], shape: S): Tensor<'int32'> =>
  fromStorage(Int32Array.from(values), shape, 'int32')

const float64s = <S extends number[]>(values: readonly number[], shape: S): Tensor<'float64'> =>
  fromStorage(Float64Array.from(values), shape, 'float64')

/**
 * The rows a k-neighbour fit holds, once it has read `n` of them: more neighbours than rows is an error once every row
 * is read (scikit-learn's "Expected n_neighbors <= n_samples_fit"); while a session is still reading rows, a query uses
 * all it has.
 */
function kFitted(n: number, data: LearnData, h: KNeighboursHyper, who: string): number {
  if (n >= rowsOf(data.x) && h.nNeighbors > n)
    throw new OmaiError('value', `${who}: nNeighbors = ${h.nNeighbors} is more than the ${n} rows fitted`)
  return n
}

/** The `k` nearest: every query has the same number of hits, `k` or the whole memory when it is smaller. */
function kSearch(x: number[][], h: KNeighboursHyper, who: string): Search<Neighbours> {
  const index = memoryIndex(x, h, who)
  const k = Math.min(h.nNeighbors, index.size)
  return {
    find: (q) => index.nearest(q, h.nNeighbors),
    neighbours: (hits) => ({
      indices: int32s(
        hits.flatMap((hit) => hit.indices),
        [hits.length, k],
      ),
      distances: float64s(
        hits.flatMap((hit) => hit.distances),
        [hits.length, k],
      ),
    }),
    values: (hits, rows) => float64s(rows.flat(), [hits.length, k]),
  }
}

/** Those within the radius: queries differ in how many, so the hits lie one after another with offsets. */
function radiusSearch(x: number[][], h: RadiusNeighboursHyper, who: string): Search<RadiusNeighbours> {
  const index = memoryIndex(x, h, who)
  return {
    find: (q) => index.within(q, h.radius),
    neighbours: (hits) => {
      const offsets = [0]
      for (const hit of hits) offsets.push((offsets[offsets.length - 1] as number) + hit.indices.length)
      const total = offsets[offsets.length - 1] as number
      return {
        offsets: int32s(offsets, [offsets.length]),
        indices: int32s(
          hits.flatMap((hit) => hit.indices),
          [total],
        ),
        distances: float64s(
          hits.flatMap((hit) => hit.distances),
          [total],
        ),
      }
    },
    values: (_hits, rows) => {
      const flat = rows.flat()
      return float64s(flat, [flat.length])
    },
  }
}

/**
 * How a classifier answers a query, once: search, neighbours, weighted votes, probabilities, label. The verbs and
 * `query` read these steps.
 */
function classifierChain<N>(
  p: NeighbourClassifierParams,
  h: KNeighboursHyper | RadiusNeighboursHyper,
  search: Search<N>,
  who: string,
): (
  x: TensorLike,
  step: Steps,
) => PredictChain<ClassifierAnswers, { 'query/neighbours': N; 'query/votes': Tensor<'float64'> }> {
  const k = p.classes.length
  const outlier = 'outlierLabel' in h ? h.outlierLabel : undefined
  const mostFrequent = ((): number => {
    const counts = new Array<number>(k).fill(0)
    for (const c of p.codes) counts[c] = (counts[c] ?? 0) + 1
    return counts.reduce((best, v, c) => (v > (counts[best] ?? 0) ? c : best), 0)
  })()
  return (x, step) => {
    const hits = step('search', () => search.find(x))
    const votes = step('query/votes', () => {
      const found = hits()
      const out = new Float64Array(found.length * k)
      found.forEach((hit, i) => {
        const w = neighbourWeights(hit.distances, h.weights)
        hit.indices.forEach((j, r) => {
          const c = p.codes[j] ?? 0
          out[i * k + c] = (out[i * k + c] ?? 0) + (w[r] ?? 0)
        })
      })
      return fromStorage(out, [found.length, k], 'float64')
    })
    const proba = step('proba', () => {
      const found = hits()
      const cast = votes().data
      const out = new Float64Array(found.length * k)
      found.forEach((hit, i) => {
        if (hit.indices.length === 0) {
          if (outlier === undefined) {
            throw new OmaiError(
              'value',
              `${who}: no neighbours within radius ${'radius' in h ? h.radius : ''}; set outlierLabel`,
            )
          }
          const c = outlier === 'most-frequent' ? mostFrequent : p.classes.indexOf(outlier)
          if (c >= 0) out[i * k + c] = 1
          return
        }
        let total = 0
        for (let c = 0; c < k; c++) total += cast[i * k + c] as number
        for (let c = 0; c < k; c++) out[i * k + c] = (cast[i * k + c] as number) / total
      })
      return fromStorage(out, [found.length, k], 'float64')
    })
    const label = step('predicted', () => {
      const pr = proba().data
      // A label outside the classes has no probability column: it is put on the queries with no neighbour.
      const stranger = typeof outlier === 'number' && !p.classes.includes(outlier) ? outlier : undefined
      const labels = Float64Array.from(hits(), (hit, i) => {
        if (stranger !== undefined && hit.indices.length === 0) return stranger
        let best = 0
        for (let c = 1; c < k; c++) if ((pr[i * k + c] as number) > (pr[i * k + best] as number)) best = c
        return p.classes[best] ?? Number.NaN
      })
      return fromStorage(labels, [labels.length], 'float64')
    })
    return {
      answers: { predicted: label, proba },
      channels: { 'query/neighbours': step('query/neighbours', () => search.neighbours(hits())), 'query/votes': votes },
    }
  }
}

/** How a regressor answers a query, once: search, neighbours, weights, mean. */
function regressorChain<N>(
  p: NeighbourRegressorParams,
  h: KNeighboursHyper | RadiusNeighboursHyper,
  search: Search<N>,
): (
  x: TensorLike,
  step: Steps,
) => PredictChain<RegressorAnswers, { 'query/neighbours': N; 'query/weights': Tensor<'float64'> }> {
  return (x, step) => {
    const hits = step('search', () => search.find(x))
    const weights = step('weights', () => hits().map((hit) => neighbourWeights(hit.distances, h.weights)))
    const mean = step('predicted', () => {
      const w = weights()
      const values = Float64Array.from(hits(), (hit, i) => {
        if (hit.indices.length === 0) return Number.NaN
        let s = 0
        let t = 0
        hit.indices.forEach((j, r) => {
          s += (w[i]?.[r] ?? 0) * (p.y[j] ?? 0)
          t += w[i]?.[r] ?? 0
        })
        return s / t
      })
      return fromStorage(values, [values.length], 'float64')
    })
    return {
      answers: { predicted: mean },
      channels: {
        'query/neighbours': step('query/neighbours', () => search.neighbours(hits())),
        'query/weights': step('query/weights', () => search.values(hits(), weights())),
      },
    }
  }
}

function classifierVerbs<N>(
  p: NeighbourClassifierParams,
  chain: (x: TensorLike) => PredictChain<ClassifierAnswers, { 'query/neighbours': N }>,
): NeighbourClassifierVerbs<N> {
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    classes: p.classes,
    nFeaturesIn: p.x[0]?.length ?? 0,
    predict,
    predictProba: (x) => chain(x).answers.proba(),
    neighbours: (x) => chain(x).channels['query/neighbours'](),
    score: accuracyOf(predict),
  }
}

function regressorVerbs<N>(
  p: NeighbourRegressorParams,
  chain: (x: TensorLike) => PredictChain<RegressorAnswers, { 'query/neighbours': N }>,
): NeighbourRegressorVerbs<N> {
  const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
  return {
    nFeaturesIn: p.x[0]?.length ?? 0,
    predict,
    neighbours: (x) => chain(x).channels['query/neighbours'](),
    score: r2Of(predict),
  }
}

const K_DEFAULTS: KNeighboursHyper = { ...SEARCH, nNeighbors: 5, weights: 'uniform' }
const RADIUS_DEFAULTS: RadiusNeighboursHyper = { ...SEARCH, radius: 1, weights: 'uniform' }

const kSpace = (h: KNeighboursHyper): DictSpace =>
  dict({
    nNeighbors: int(1, Math.max(50, h.nNeighbors), { default: h.nNeighbors, label: 'neighbours' }),
    weights: choice(['uniform', 'distance'] as const, { default: h.weights }),
    ...searchSpace(h),
  })

const radiusSpace = (h: RadiusNeighboursHyper): DictSpace =>
  dict({
    radius: real(Math.min(0.01, h.radius), Math.max(10, h.radius), { default: h.radius, log: true }),
    weights: choice(['uniform', 'distance'] as const, { default: h.weights }),
    ...searchSpace(h),
  })

function classifierParams(data: LearnData, n: number, who: string): NeighbourClassifierParams {
  const { classes } = encodeLabels(data.y ?? [], who, rowsOf(data.x))
  const { m, head } = memoryOf(data, n, who)
  const labels = targetVector(head.y ?? [], who)
  const index = new Map(classes.map((c, i) => [c, i]))
  return { classes: [...classes], x: rowsToArrays(m), codes: Array.from(labels, (v) => index.get(v) ?? 0) }
}

function regressorParams(data: LearnData, n: number, who: string): NeighbourRegressorParams {
  const { m, head } = memoryOf(data, n, who)
  return { x: rowsToArrays(m), y: Array.from(targetVector(head.y ?? [], who)) }
}

/** An estimator of the neighbour learners: the iterative base over the rows read, with typed channels. */
type NeighbourEstimator<H extends object, P extends Json, V extends Verbs & FittedFacts, A, Q> = ObservableEstimator<
  H,
  RowsState,
  P,
  V,
  never,
  A,
  NeighbourFitChannels,
  Q
>

/** The k-nearest classifier's type: nothing is observed until `withObservables` switches it on. */
export type KNeighboursClassifierEstimator = NeighbourEstimator<
  KNeighboursHyper,
  NeighbourClassifierParams,
  NeighbourClassifierVerbs,
  ClassifierAnswers,
  KNeighboursClassifierChannels
>

/** The k-nearest regressor's type. */
export type KNeighboursRegressorEstimator = NeighbourEstimator<
  KNeighboursHyper,
  NeighbourRegressorParams,
  NeighbourRegressorVerbs,
  RegressorAnswers,
  KNeighboursRegressorChannels
>

/** The radius classifier's type. */
export type RadiusNeighboursClassifierEstimator = NeighbourEstimator<
  RadiusNeighboursHyper,
  NeighbourClassifierParams,
  NeighbourClassifierVerbs<RadiusNeighbours>,
  ClassifierAnswers,
  RadiusNeighboursClassifierChannels
>

/** The radius regressor's type. */
export type RadiusNeighboursRegressorEstimator = NeighbourEstimator<
  RadiusNeighboursHyper,
  NeighbourRegressorParams,
  NeighbourRegressorVerbs<RadiusNeighbours>,
  RegressorAnswers,
  RadiusNeighboursRegressorChannels
>

/**
 * The k-nearest-neighbour classifier (`sklearn.neighbors.KNeighborsClassifier`): the vote of the `k` nearest training
 * rows, uniform or weighted by inverse distance, under any metric of `distances`. The probability of a class is its
 * share of the weight. On the iterative base the training rows arrive one per step, so a session's `fittedAt(t)` is
 * the classifier on the first `t` rows. Nothing is observed unless switched on with `withObservables`: the fit can
 * report `solver/rows`, a query `query/neighbours` and `query/votes`; `query(x)` gives the answers and those in one
 * pass.
 *
 * @param hyper - `nNeighbors`, `weights`, `metric`, `metricOptions`, `algorithm`, `leafSize`.
 * @returns The estimator.
 * @index estimator k-nearest-neighbour classifier under any distance.
 * @example
 * ```ts
 * import { kNeighboursClassifier } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const data = { x: [[0], [1], [2], [10], [11], [12]], y: [0, 0, 0, 1, 1, 1] }
 * const knn = kNeighboursClassifier({ nNeighbors: 3 }).fit(data)
 * toFlat(knn.predict([[1.5], [10.5]])) // => [0, 1]
 * const watched = knn.withObservables({ predict: { 'query/neighbours': true, 'query/votes': true } })
 * const q = watched.query([[1.5]])
 * toFlat(q.predicted) // => [0]
 * toFlat(q.observed['query/neighbours'].indices) // => [1, 2, 0]
 * toFlat(q.observed['query/votes']) // => [3, 0]
 * ```
 */
export function kNeighboursClassifier(hyper: Partial<KNeighboursHyper> = {}): KNeighboursClassifierEstimator {
  checkOptions('k-neighbours-classifier', hyper, {
    nNeighbors: 'number',
    weights: ['uniform', 'distance'],
    metric: [
      'euclidean',
      'squaredEuclidean',
      'manhattan',
      'chebyshev',
      'minkowski',
      'seuclidean',
      'cosine',
      'correlation',
      'mahalanobis',
      'hamming',
      'jaccard',
      'canberra',
      'braycurtis',
      'haversine',
      'l1',
      'l2',
      'cityblock',
      'sqeuclidean',
      'linf',
    ],
    metricOptions: 'any',
    algorithm: ['auto', 'brute', 'kd-tree', 'ball-tree'],
    leafSize: 'number',
  })
  const who = 'kNeighboursClassifier'
  return observable(
    {
      name: 'k-neighbours-classifier',
      kind: 'classifier',
      defaults: K_DEFAULTS,
      hyperSpace: kSpace,
      channels: { fit: FIT_CHANNELS, predict: K_CLASSIFIER_CHANNELS },
      algorithm: (data, h): Algorithm<RowsState, never> =>
        rowsAlgorithm('k-neighbours', rowsOf(data.x), { k: h.nNeighbors }),
      maxSteps: (_h, data) => rowsOf(data.x),
      params: (s, data, h) => classifierParams(data, kFitted(s.n, data, h, who), who),
      chain: (p, h) => classifierChain(p, h, kSearch(p.x, h, who), who),
      verbs: (p, _h, chain) => classifierVerbs(p, chain),
    },
    { ...K_DEFAULTS, ...hyper },
  )
}

/**
 * The k-nearest-neighbour regressor (`sklearn.neighbors.KNeighborsRegressor`): the mean of the `k` nearest targets,
 * uniform or weighted by inverse distance. Its channels are those of {@link kNeighboursClassifier}, with
 * `query/weights` (the weight of each neighbour in the mean) where the classifier has votes.
 *
 * @param hyper - As {@link kNeighboursClassifier}.
 * @returns The estimator.
 * @index estimator k-nearest-neighbour regression.
 * @example
 * ```ts
 * import { kNeighboursRegressor } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const knn = kNeighboursRegressor({ nNeighbors: 2 }).fit({ x: [[0], [1], [2], [3]], y: [0, 2, 4, 6] })
 * toFlat(knn.predict([[1.4]])) // => [3]
 * ```
 */
export function kNeighboursRegressor(hyper: Partial<KNeighboursHyper> = {}): KNeighboursRegressorEstimator {
  checkOptions('k-neighbours-regressor', hyper, {
    nNeighbors: 'number',
    weights: ['uniform', 'distance'],
    metric: [
      'euclidean',
      'squaredEuclidean',
      'manhattan',
      'chebyshev',
      'minkowski',
      'seuclidean',
      'cosine',
      'correlation',
      'mahalanobis',
      'hamming',
      'jaccard',
      'canberra',
      'braycurtis',
      'haversine',
      'l1',
      'l2',
      'cityblock',
      'sqeuclidean',
      'linf',
    ],
    metricOptions: 'any',
    algorithm: ['auto', 'brute', 'kd-tree', 'ball-tree'],
    leafSize: 'number',
  })
  const who = 'kNeighboursRegressor'
  return observable(
    {
      name: 'k-neighbours-regressor',
      kind: 'regressor',
      defaults: K_DEFAULTS,
      hyperSpace: kSpace,
      channels: { fit: FIT_CHANNELS, predict: K_REGRESSOR_CHANNELS },
      algorithm: (data, h): Algorithm<RowsState, never> =>
        rowsAlgorithm('k-neighbours', rowsOf(data.x), { k: h.nNeighbors }),
      maxSteps: (_h, data) => rowsOf(data.x),
      params: (s, data, h) => regressorParams(data, kFitted(s.n, data, h, who), who),
      chain: (p, h) => regressorChain(p, h, kSearch(p.x, h, who)),
      verbs: (p, _h, chain) => regressorVerbs(p, chain),
    },
    { ...K_DEFAULTS, ...hyper },
  )
}

/**
 * The radius-neighbour classifier (`sklearn.neighbors.RadiusNeighborsClassifier`): the vote of every training row
 * within `radius`. A query with none takes `outlierLabel` (a class, a label outside the classes which gives a zero
 * probability row, or `'most-frequent'`), and raises without one. Channels as {@link kNeighboursClassifier}, with the
 * neighbours as values and offsets ({@link RadiusNeighbours}).
 *
 * @param hyper - `radius`, `outlierLabel`, `weights`, and the search settings.
 * @returns The estimator.
 * @index estimator Classify by the neighbours within a radius.
 * @example
 * ```ts
 * import { radiusNeighboursClassifier } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const c = radiusNeighboursClassifier({ radius: 1.5, outlierLabel: -1 }).fit({ x: [[0], [1], [10]], y: [0, 0, 1] })
 * toFlat(c.predict([[0.5], [10.2], [50]])) // => [0, 1, -1]
 * toFlat(c.neighbours([[0.5], [50]]).offsets) // => [0, 2, 2]
 * ```
 */
export function radiusNeighboursClassifier(
  hyper: Partial<RadiusNeighboursHyper> = {},
): RadiusNeighboursClassifierEstimator {
  checkOptions('radius-neighbours-classifier', hyper, {
    radius: 'number',
    weights: ['uniform', 'distance'],
    outlierLabel: 'any',
    metric: [
      'euclidean',
      'squaredEuclidean',
      'manhattan',
      'chebyshev',
      'minkowski',
      'seuclidean',
      'cosine',
      'correlation',
      'mahalanobis',
      'hamming',
      'jaccard',
      'canberra',
      'braycurtis',
      'haversine',
      'l1',
      'l2',
      'cityblock',
      'sqeuclidean',
      'linf',
    ],
    metricOptions: 'any',
    algorithm: ['auto', 'brute', 'kd-tree', 'ball-tree'],
    leafSize: 'number',
  })
  const who = 'radiusNeighboursClassifier'
  return observable(
    {
      name: 'radius-neighbours-classifier',
      kind: 'classifier',
      defaults: RADIUS_DEFAULTS,
      hyperSpace: radiusSpace,
      channels: { fit: FIT_CHANNELS, predict: RADIUS_CLASSIFIER_CHANNELS },
      algorithm: (data, h): Algorithm<RowsState, never> =>
        rowsAlgorithm('radius-neighbours', rowsOf(data.x), { radius: h.radius }),
      maxSteps: (_h, data) => rowsOf(data.x),
      params: (s, data) => classifierParams(data, s.n, who),
      chain: (p, h) => classifierChain(p, h, radiusSearch(p.x, h, who), who),
      verbs: (p, _h, chain) => classifierVerbs(p, chain),
    },
    { ...RADIUS_DEFAULTS, ...hyper },
  )
}

/**
 * The radius-neighbour regressor (`sklearn.neighbors.RadiusNeighborsRegressor`): the (weighted) mean target of the
 * rows within `radius`, NaN where there are none.
 *
 * @param hyper - `radius`, `weights` and the search settings.
 * @returns The estimator.
 * @index estimator Regress on the neighbours within a radius.
 * @example
 * ```ts
 * import { radiusNeighboursRegressor } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const r = radiusNeighboursRegressor({ radius: 1.1 }).fit({ x: [[0], [1], [2]], y: [0, 3, 6] })
 * toFlat(r.predict([[1]])) // => [3]
 * ```
 */
export function radiusNeighboursRegressor(
  hyper: Partial<RadiusNeighboursHyper> = {},
): RadiusNeighboursRegressorEstimator {
  checkOptions('radius-neighbours-regressor', hyper, {
    radius: 'number',
    weights: ['uniform', 'distance'],
    outlierLabel: 'any',
    metric: [
      'euclidean',
      'squaredEuclidean',
      'manhattan',
      'chebyshev',
      'minkowski',
      'seuclidean',
      'cosine',
      'correlation',
      'mahalanobis',
      'hamming',
      'jaccard',
      'canberra',
      'braycurtis',
      'haversine',
      'l1',
      'l2',
      'cityblock',
      'sqeuclidean',
      'linf',
    ],
    metricOptions: 'any',
    algorithm: ['auto', 'brute', 'kd-tree', 'ball-tree'],
    leafSize: 'number',
  })
  const who = 'radiusNeighboursRegressor'
  return observable(
    {
      name: 'radius-neighbours-regressor',
      kind: 'regressor',
      defaults: RADIUS_DEFAULTS,
      hyperSpace: radiusSpace,
      channels: { fit: FIT_CHANNELS, predict: RADIUS_REGRESSOR_CHANNELS },
      algorithm: (data, h): Algorithm<RowsState, never> =>
        rowsAlgorithm('radius-neighbours', rowsOf(data.x), { radius: h.radius }),
      maxSteps: (_h, data) => rowsOf(data.x),
      params: (s, data) => regressorParams(data, s.n, who),
      chain: (p, h) => regressorChain(p, h, radiusSearch(p.x, h, who)),
      verbs: (p, _h, chain) => regressorVerbs(p, chain),
    },
    { ...RADIUS_DEFAULTS, ...hyper },
  )
}

/** The hyperparameters of the nearest centroid classifier. */
export interface NearestCentroidHyper {
  /** The distance to the centroids: the centroid is the mean, or the feature-wise median under `manhattan`. */
  readonly metric: 'euclidean' | 'manhattan'
  /** Tibshirani's threshold: deviations of a class centroid from the overall centroid shrink by it (default 0, none). */
  readonly shrinkThreshold: number
  /** `uniform`, `empirical`, or the prior of each class. */
  readonly priors: 'uniform' | 'empirical' | readonly number[]
}

/** The fitted parameters of the nearest centroid classifier. */
export type NearestCentroidParams = {
  readonly classes: number[]
  /** The (shrunken) centroids `[k][d]`. */
  readonly centroids: number[][]
  readonly datasetCentroid: number[]
  /** The pooled within-class standard deviation of each feature. */
  readonly withinStd: number[]
  /** The standardised deviation of each centroid from the overall one after shrinkage, `[k][d]`. */
  readonly deviations: number[][]
  readonly priors: number[]
}

/** The verbs of a fitted nearest centroid classifier. */
export interface NearestCentroidVerbs {
  readonly classes: readonly number[]
  readonly nFeaturesIn: number
  readonly predict: (x: TensorLike) => Tensor
  readonly predictProba: (x: TensorLike) => Tensor
  /** The discriminant scores `-|(x - c) / s|^2 + 2 log prior` (Euclidean metric): `[m]` for two classes, else `[m, k]`. */
  readonly decisionFunction: (x: TensorLike) => Tensor
  readonly score: (data: LearnData) => number
}

function centroidFit(
  m: MatrixView,
  codes: Int32Array,
  k: number,
  hyper: NearestCentroidHyper,
): Omit<NearestCentroidParams, 'classes'> {
  const { n, d, data } = m
  const counts = new Array<number>(k).fill(0)
  for (const c of codes) counts[c] = (counts[c] ?? 0) + 1
  const centroids = Array.from({ length: k }, (_, c) =>
    Array.from({ length: d }, (_, j) => {
      const col: number[] = []
      for (let i = 0; i < n; i++) if (codes[i] === c) col.push(data[i * d + j] ?? 0)
      return hyper.metric === 'manhattan' ? median(col) : col.reduce((a, b) => a + b, 0) / Math.max(1, col.length)
    }),
  )
  const withinStd = Array.from({ length: d }, (_, j) => {
    let s = 0
    for (let i = 0; i < n; i++) s += ((data[i * d + j] ?? 0) - (centroids[codes[i] ?? 0]?.[j] ?? 0)) ** 2
    return n > k ? Math.sqrt(s / (n - k)) : 1
  })
  const datasetCentroid = Array.from({ length: d }, (_, j) => {
    let s = 0
    for (let i = 0; i < n; i++) s += data[i * d + j] ?? 0
    return s / n
  })
  const medianStd = median(withinStd)
  const deviations = centroids.map((cen, c) => {
    const mm = Math.sqrt(Math.max(0, 1 / (counts[c] ?? 1) - 1 / n))
    return cen.map((v, j) =>
      mm === 0 ? 0 : (v - (datasetCentroid[j] ?? 0)) / (mm * ((withinStd[j] ?? 0) + medianStd)),
    )
  })
  const priors =
    hyper.priors === 'uniform'
      ? new Array<number>(k).fill(1 / k)
      : hyper.priors === 'empirical'
        ? counts.map((c) => c / n)
        : (() => {
            const total = hyper.priors.reduce((a, b) => a + b, 0)
            return hyper.priors.map((p) => p / total)
          })()
  const threshold = hyper.shrinkThreshold
  if (threshold === 0) return { centroids, datasetCentroid, withinStd, deviations, priors }
  const shrunk = deviations.map((row) => row.map((v) => Math.sign(v) * Math.max(Math.abs(v) - threshold, 0)))
  const shrunkCentroids = shrunk.map((row, c) => {
    const mm = Math.sqrt(Math.max(0, 1 / (counts[c] ?? 1) - 1 / n))
    return row.map((v, j) => (datasetCentroid[j] ?? 0) + mm * ((withinStd[j] ?? 0) + medianStd) * v)
  })
  return { centroids: shrunkCentroids, datasetCentroid, withinStd, deviations: shrunk, priors }
}

/** The verbs of a fitted nearest centroid, and its queries as steps: the distances, the scores, the answers. */
function centroidReading(
  p: NearestCentroidParams,
  h: NearestCentroidHyper,
): {
  readonly verbs: NearestCentroidVerbs
  readonly chain: Chain<ClassifierAnswers, CentroidPredictChannels>
} {
  const k = p.classes.length
  const d = p.datasetCentroid.length
  const uniform = p.priors.every((v) => Math.abs(v - 1 / k) <= 1e-8 + 1e-5 * (1 / k))
  const rowsOfQuery = (x: TensorLike): MatrixView => matrixView(x, 'nearestCentroid', { nFeatures: d })
  /** The discriminant of each class: the scaled distance with the prior, which the probabilities are read from. */
  const discriminant = (m: MatrixView): Float64Array => {
    const s = new Float64Array(m.n * k)
    for (let i = 0; i < m.n; i++)
      for (let c = 0; c < k; c++) {
        let dist = 0
        for (let j = 0; j < d; j++) {
          const sd = p.withinStd[j] ?? 0
          const scale = sd === 0 ? 1 : sd
          const diff = ((m.data[i * d + j] ?? 0) - (p.centroids[c]?.[j] ?? 0)) / scale
          dist += h.metric === 'manhattan' ? Math.abs(diff) : diff * diff
        }
        s[i * k + c] = -(h.metric === 'manhattan' ? dist * dist : dist) + 2 * Math.log(p.priors[c] ?? 0)
      }
    return s
  }
  const distances = (m: MatrixView): Tensor =>
    primalOf(pairwiseDistances(fromStorage(m.data, [m.n, m.d], 'float64'), arraysToTensor(p.centroids), h.metric))
  const nearest = (dist: Tensor): Tensor => {
    const flat = toFlat(dist)
    const n = dist.shape[0] ?? 0
    return fromStorage(
      Float64Array.from({ length: n }, (_, i) => {
        let best = 0
        for (let c = 1; c < k; c++) if ((flat[i * k + c] ?? 0) < (flat[i * k + best] ?? 0)) best = c
        return p.classes[best] ?? Number.NaN
      }),
      [n],
      'float64',
    )
  }
  const viaScores = classifierFromScores(p.classes, d, discriminant, 'nearestCentroid')
  const predict = (x: TensorLike): Tensor => (uniform ? nearest(distances(rowsOfQuery(x))) : viaScores.predict(x))
  const chain: Chain<ClassifierAnswers, CentroidPredictChannels> = (x, step) => {
    const rows = step('rows', () => rowsOfQuery(x))
    const apart = step('distances', () => distances(rows()))
    const scored = step('score', () => discriminant(rows()))
    return {
      answers: {
        // With equal priors the label is the nearest centroid in the metric itself, as scikit-learn's.
        predicted: step('predicted', () => (uniform ? nearest(apart()) : labelsFromScores(p.classes, scored()))),
        proba: step('proba', () => probaFromScores(scored(), k)),
      },
      channels: {
        'query/distances': step('query/distances', () => apart() as Tensor<'float64'>),
        'query/score': step('query/score', () => ({
          values: fromStorage(scored(), [rows().n, k], 'float64') as Tensor<'float64'>,
        })),
      },
    }
  }
  const verbs: NearestCentroidVerbs = {
    classes: p.classes,
    nFeaturesIn: d,
    predict,
    predictProba: viaScores.predictProba,
    decisionFunction: viaScores.decisionFunction,
    score: accuracyOf(predict),
  }
  return { verbs, chain }
}

/**
 * `nearestCentroid` with typed observables: a query reports the distance to each centroid and each class's score.
 * Nothing is recorded unless switched on.
 */
export type NearestCentroidEstimator = ObservableEstimator<
  NearestCentroidHyper,
  RowsState,
  NearestCentroidParams,
  NearestCentroidVerbs,
  never,
  ClassifierAnswers,
  RowsFitChannels,
  CentroidPredictChannels
>

/**
 * The nearest centroid classifier with shrinkage (`sklearn.neighbors.NearestCentroid`, Tibshirani et al.'s nearest
 * shrunken centroids): each class is its centroid (mean, or median under the Manhattan metric); a threshold shrinks
 * the standardised deviation of every centroid from the overall centroid towards zero, so features whose classes
 * barely differ drop out. Prediction is the nearest centroid; with non-uniform priors it is the arg-max of the
 * discriminant score. The probabilities are the softmax of that score.
 *
 * @param hyper - `metric`, `shrinkThreshold`, `priors`.
 * @returns The estimator.
 * @reference R. Tibshirani, T. Hastie, B. Narasimhan and G. Chu, Diagnosis of multiple cancer types by shrunken
 * centroids of gene expression, PNAS 99 (2002).
 * @index estimator Nearest (shrunken) centroid classifier.
 * @example
 * ```ts
 * import { nearestCentroid } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * const c = nearestCentroid().fit({ x: [[0, 0], [0, 1], [9, 9], [9, 8]], y: [0, 0, 1, 1] })
 * toFlat(c.predict([[1, 1], [8, 8]])) // => [0, 1]
 * ```
 */
export function nearestCentroid(hyper: Partial<NearestCentroidHyper> = {}): NearestCentroidEstimator {
  checkOptions('nearest-centroid', hyper, {
    metric: ['euclidean', 'manhattan'],
    shrinkThreshold: 'number',
    priors: 'any',
  })
  const defaults: NearestCentroidHyper = { metric: 'euclidean', priors: 'uniform', shrinkThreshold: 0 }
  return observable<
    NearestCentroidHyper,
    RowsState,
    NearestCentroidParams,
    NearestCentroidVerbs,
    never,
    ClassifierAnswers,
    RowsFitChannels,
    CentroidPredictChannels
  >(
    {
      channels: { fit: ROWS_FIT, predict: CENTROID_PREDICT },
      chain: (p, h) => centroidReading(p, h).chain,
      name: 'nearest-centroid',
      kind: 'classifier',
      defaults,
      hyperSpace: (h) =>
        dict({
          shrinkThreshold: real(0, Math.max(5, h.shrinkThreshold), { default: h.shrinkThreshold }),
          metric: choice(['euclidean', 'manhattan'] as const, { default: h.metric }),
        }),
      algorithm: (data) => rowsAlgorithm('nearest-centroid', rowsOf(data.x)),
      maxSteps: (_h, data) => rowsOf(data.x),
      params: (s, data, h) => {
        const { classes } = encodeLabels(data.y ?? [], 'nearestCentroid', rowsOf(data.x))
        const { m, head } = memoryOf(data, s.n, 'nearestCentroid')
        const { codes: headCodes } = encodeAgainst(head.y ?? [], classes)
        // Classes unseen in the first rows have no centroid yet; they are dropped until they appear.
        const present = classes.map((_, c) => headCodes.includes(c))
        const keep = classes.filter((_, c) => present[c])
        const remap = new Map(keep.map((cl, i) => [classes.indexOf(cl), i]))
        const fit = centroidFit(
          m,
          Int32Array.from(headCodes, (c) => remap.get(c) ?? 0),
          keep.length,
          h,
        )
        return { classes: keep, ...fit }
      },
      verbs: (p, h) => centroidReading(p, h).verbs,
    },
    { ...defaults, ...hyper },
  )
}

function encodeAgainst(y: TensorLike, classes: readonly number[]): { readonly codes: number[] } {
  const index = new Map(classes.map((c, i) => [c, i]))
  return { codes: Array.from(targetVector(y, 'nearestCentroid'), (v) => index.get(v) ?? 0) }
}

/** One point on the path of {@link shrunkenCentroidPath}. */
export interface ShrunkenCentroids {
  readonly threshold: number
  /** The centroids at this threshold `[k][d]`. */
  readonly centroids: number[][]
  /** Whether each feature still separates some class from the overall centroid. */
  readonly active: boolean[]
  /** The number of active features. */
  readonly nActive: number
}

/**
 * The path of nearest shrunken centroids: for each threshold, the centroids and the features that still matter (those
 * with a non-zero shrunken deviation in some class), so features drop out of the classifier one by one as the
 * threshold grows.
 *
 * @param data - Features and class labels.
 * @param thresholds - The thresholds, in the order wanted.
 * @param hyper - `metric` and `priors` (the threshold is the path's).
 * @returns One entry per threshold.
 * @example
 * ```ts
 * import { shrunkenCentroidPath } from 'omai-engine/learn'
 * const x = [[0, 5], [0.2, 4], [4, 5.1], [4.2, 4.9]]
 * shrunkenCentroidPath({ x, y: [0, 0, 1, 1] }, [0, 100]).map((p) => p.nActive) // => [2, 0]
 * ```
 */
export function shrunkenCentroidPath(
  data: LearnData,
  thresholds: TensorLike,
  hyper: Partial<Omit<NearestCentroidHyper, 'shrinkThreshold'>> = {},
): ShrunkenCentroids[] {
  const thresholdsFlat = toVector(thresholds, 'shrunkenCentroidPath')
  const m = matrixView(data.x, 'shrunkenCentroidPath')
  const { classes, codes } = encodeLabels(data.y ?? [], 'shrunkenCentroidPath', m.n)
  return thresholdsFlat.map((threshold) => {
    const fit = centroidFit(m, codes, classes.length, {
      metric: 'euclidean',
      priors: 'uniform',
      ...hyper,
      shrinkThreshold: threshold,
    })
    const active = Array.from({ length: m.d }, (_, j) => fit.deviations.some((row) => (row[j] ?? 0) !== 0))
    return { threshold, centroids: fit.centroids, active, nActive: active.filter(Boolean).length }
  })
}
