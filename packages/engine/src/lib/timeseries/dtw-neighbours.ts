/**
 * Nearest neighbours under dynamic time warping, the standard baseline of time-series classification: the distance of
 * two series is that of their cheapest alignment (the square root of the summed squared differences, as the UCR
 * archive's results and tslearn have it), optionally within a Sakoe-Chiba band. The search skips a candidate whose
 * cheap lower bound (LB_Kim, LB_Keogh) is already above the worst neighbour kept, and finds what a full search finds.
 */

import { OmaiError } from '../base/index.ts'
import {
  type ClassifierAnswers,
  type DirectValue,
  encodeLabels,
  type FittedFacts,
  K_CLASSIFIER_CHANNELS,
  type Neighbours,
  type NeighbourWeighting,
  NO_CHANNELS,
  type NoChannels,
  neighbourWeights,
  type ObservableDirectEstimator,
  observableEstimator,
  type Verbs,
} from '../learn/index.ts'
import { accuracyScore } from '../metrics/index.ts'
import { type DtwOptions, type DtwResult, dtw, dtwDistance, lbKeogh, lbKim } from '../signal/index.ts'
import { bool, choice, dict, int } from '../space/index.ts'
import { asTensor, type Tensor, type TensorLike } from '../tensor/index.ts'
import { type ChannelTable, onceChannel, valueTypes } from '../trace/index.ts'
import { seriesList } from './_series-list.ts'

/** How two series are compared: every cell of the path counted once, squared differences, the square root. */
const measure = (window: number | undefined): DtwOptions => ({
  stepPattern: 'symmetric1',
  cost: 'squared',
  ...(window === undefined ? {} : { window }),
})

/** The options of a search under dynamic time warping. */
export interface DtwSearchOptions {
  /** How many neighbours (default 1). */
  readonly k?: number
  /** The Sakoe-Chiba band (default none). */
  readonly window?: number
  /** Whether to skip candidates by their lower bounds (default true); the neighbours are the same. */
  readonly prune?: boolean
}

/** The neighbours of one series and what finding them took. */
export interface DtwNeighbourHits {
  /** The candidates nearest first, ties to the earlier one. */
  readonly indices: number[]
  readonly distances: number[]
  /** A lower bound of the distance to every candidate. */
  readonly bounds: number[]
  /** How many full DTW distances were computed. */
  readonly computed: number
}

/** A lower bound of the DTW distance: LB_Kim, and LB_Keogh where the lengths agree. */
function bound(query: readonly number[], candidate: readonly number[], window: number | undefined): number {
  const q = asTensor(query as number[])
  const c = asTensor(candidate as number[])
  const kim = lbKim(q, c)
  if (query.length !== candidate.length) return kim
  return Math.max(kim, lbKeogh(q, c, window === undefined ? query.length : window))
}

function search(
  query: readonly number[],
  candidates: readonly (readonly number[])[],
  options: DtwSearchOptions,
): DtwNeighbourHits {
  const k = Math.min(options.k ?? 1, candidates.length)
  if (!(Number.isInteger(k) && k >= 1)) throw new OmaiError('value', `dtwSearch: k must be a positive whole number`)
  const prune = options.prune ?? true
  const bounds = candidates.map((c) => bound(query, c, options.window))
  // Cheapest bounds first: once a bound is above the worst neighbour kept, so are all that follow.
  const order = bounds.map((_, i) => i).sort((a, b) => (bounds[a] ?? 0) - (bounds[b] ?? 0))
  const best: { i: number; d: number }[] = []
  let computed = 0
  for (const i of order) {
    const worst = best.length === k ? (best[k - 1]?.d ?? 0) : Number.POSITIVE_INFINITY
    // The allowance is for the rounding of a bound that equals its distance.
    if (prune && (bounds[i] ?? 0) > worst * (1 + 1e-12) + 1e-12) break
    const d = dtwDistance([...query], [...(candidates[i] as readonly number[])], measure(options.window))
    computed++
    best.push({ i, d })
    best.sort((a, b) => a.d - b.d || a.i - b.i)
    if (best.length > k) best.pop()
  }
  return { indices: best.map((h) => h.i), distances: best.map((h) => h.d), bounds, computed }
}

/**
 * The nearest series to one series under dynamic time warping.
 *
 * @param query - A series.
 * @param candidates - The series searched: the rows of a matrix, or a list of any lengths.
 * @param options - How many, the band and whether to prune.
 * @returns The neighbours, the lower bounds and how many distances were computed.
 * @index function Nearest series under DTW, pruned by lower bounds.
 * @example
 * ```ts
 * import { dtwSearch } from 'omai-engine/timeseries'
 * const found = dtwSearch([0, 0, 5, 0], [[9, 9, 9, 9], [0, 5, 0, 0], [8, 8, 8, 8]])
 * found.indices // => [1]
 * found.computed // => 1
 * ```
 */
export function dtwSearch(query: TensorLike, candidates: unknown, options: DtwSearchOptions = {}): DtwNeighbourHits {
  const [q] = seriesList([query], 'dtwSearch')
  return search(q as number[], seriesList(candidates, 'dtwSearch'), options)
}

/**
 * The DTW distance of every series of one set to every series of another: what `kMedoids` and `agglomerative` take as a
 * precomputed metric.
 *
 * @param x - Series: the rows of a matrix, or a list of any lengths.
 * @param y - The other set (default `x`).
 * @param options - The band.
 * @returns `[x, y]` distances.
 * @index function All DTW distances between two sets of series.
 * @example
 * ```ts
 * import { dtwDistances } from 'omai-engine/timeseries'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(dtwDistances([[0, 1, 0], [0, 0, 1], [5, 5, 5]]))[0] // => [0, 1, 8.12403840463596]
 * ```
 */
export function dtwDistances(x: unknown, y?: unknown, options: { readonly window?: number } = {}): Tensor<'float64'> {
  const a = seriesList(x, 'dtwDistances')
  const b = y === undefined ? a : seriesList(y, 'dtwDistances')
  const out = a.map((s, i) =>
    b.map((t, j) => (y === undefined && i === j ? 0 : dtwDistance([...s], [...t], measure(options.window)))),
  )
  return asTensor(out, 'float64') as Tensor<'float64'>
}

/** The hyperparameters of {@link dtwNeighboursClassifier}. */
export interface DtwNeighboursHyper {
  readonly nNeighbors: number
  /** The Sakoe-Chiba band (default none). */
  readonly window?: number
  readonly weights: NeighbourWeighting
  readonly prune: boolean
}

/** What a fitted {@link dtwNeighboursClassifier} keeps: the training series and their classes. */
export type DtwNeighboursParams = {
  readonly classes: number[]
  readonly series: number[][]
  readonly codes: number[]
}

/** What a query of {@link dtwNeighboursClassifier} can report. */
export interface DtwNeighboursChannels {
  readonly 'query/neighbours': Neighbours
  readonly 'query/votes': Tensor<'float64'>
  /** A lower bound of the distance of each query to each training series `[queries, rows]`. */
  readonly 'query/bounds': Tensor<'float64'>
  /** How many full DTW distances each query needed. */
  readonly 'query/computed': Tensor<'float64'>
}

/**
 * The predict channels of {@link dtwNeighboursClassifier}.
 *
 * @example
 * ```ts
 * import { DTW_NEIGHBOURS_CHANNELS } from 'omai-engine/timeseries'
 * Object.keys(DTW_NEIGHBOURS_CHANNELS).includes('query/bounds') // => true
 * ```
 */
export const DTW_NEIGHBOURS_CHANNELS: ChannelTable<DtwNeighboursChannels> = {
  'query/neighbours': K_CLASSIFIER_CHANNELS['query/neighbours'],
  'query/votes': K_CLASSIFIER_CHANNELS['query/votes'],
  'query/bounds': onceChannel(
    'a lower bound of the DTW distance of each query to each training series',
    valueTypes.float64(['queries', 'rows']),
  ),
  'query/computed': onceChannel('the full DTW distances each query needed', valueTypes.float64(['queries'])),
}

/** What a fitted {@link dtwNeighboursClassifier} does. */
export interface DtwNeighboursVerbs extends Verbs, FittedFacts {
  predict(x: TensorLike): Tensor
  predictProba(x: TensorLike): Tensor
  /** The nearest training series of each query and their distances. */
  neighbours(x: TensorLike): Neighbours
  /** For each query the warping of its nearest training series onto it. */
  alignments(x: TensorLike): DtwResult[]
}

/** The type of {@link dtwNeighboursClassifier}. */
export type DtwNeighboursClassifier = ObservableDirectEstimator<
  DtwNeighboursHyper,
  DirectValue<DtwNeighboursParams, DtwNeighboursVerbs>,
  ClassifierAnswers,
  NoChannels,
  DtwNeighboursChannels
>

/**
 * The k-nearest-neighbour classifier of series under dynamic time warping. `x` is a matrix with one series a row, or a
 * list of series of any lengths. A query can report its neighbours, the lower bounds, how many distances it computed and
 * the votes; `alignments` gives the warping paths. There is nothing to fit: the training series are kept.
 *
 * @param hyper - The number of neighbours, the band, the weights and pruning.
 * @returns The estimator.
 * @index estimator Nearest neighbours of time series under DTW.
 * @example
 * ```ts
 * import { dtwNeighboursClassifier } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * // A bump early or late is class 0, a step up class 1.
 * const x = [[0, 5, 0, 0, 0, 0], [0, 0, 0, 0, 5, 0], [0, 0, 0, 5, 5, 5], [0, 5, 5, 5, 5, 5]]
 * const fitted = dtwNeighboursClassifier().fit({ x, y: [0, 0, 1, 1] })
 * toFlat(fitted.predict([[0, 0, 5, 0, 0, 0], [0, 0, 5, 5, 5, 5]])) // => [0, 1]
 * ```
 */
export function dtwNeighboursClassifier(hyper: Partial<DtwNeighboursHyper> = {}): DtwNeighboursClassifier {
  const who = 'dtwNeighboursClassifier'
  const defaults: DtwNeighboursHyper = { nNeighbors: 1, weights: 'uniform', prune: true }
  const optionsOf = (h: DtwNeighboursHyper): DtwSearchOptions => ({
    k: h.nNeighbors,
    prune: h.prune,
    ...(h.window === undefined ? {} : { window: h.window }),
  })
  return observableEstimator<
    DtwNeighboursHyper,
    DtwNeighboursParams,
    DtwNeighboursVerbs,
    ClassifierAnswers,
    NoChannels,
    DtwNeighboursChannels
  >(
    {
      name: 'timeseries/dtw-neighbours',
      kind: 'classifier',
      defaults,
      hyperSpace: (h) =>
        dict({
          nNeighbors: int(1, Math.max(15, h.nNeighbors), { default: h.nNeighbors, label: 'neighbours' }),
          ...(h.window === undefined
            ? {}
            : { window: int(0, Math.max(50, h.window), { default: h.window, label: 'Sakoe-Chiba band' }) }),
          weights: choice(['uniform', 'distance'] as const, { default: h.weights }),
          prune: bool({ default: h.prune, label: 'skip by lower bounds' }),
        }),
      channels: { fit: NO_CHANNELS, predict: DTW_NEIGHBOURS_CHANNELS },
      fit: (data) => {
        const series = seriesList(data.x, who)
        const { classes } = encodeLabels(data.y ?? [], who, series.length)
        const index = new Map(classes.map((c, i) => [c, i]))
        const labels = seriesList([data.y ?? []], who)[0] as number[]
        return { classes: [...classes], series, codes: labels.map((v) => index.get(v) ?? 0) }
      },
      chain: (p, h) => (x, step) => {
        const k = p.classes.length
        const hits = step('search', () => seriesList(x, who).map((q) => search(q, p.series, optionsOf(h))))
        const votes = step('query/votes', () => {
          const rows = hits().map((hit) => {
            const w = neighbourWeights(hit.distances, h.weights)
            const out = Array.from({ length: k }, () => 0)
            hit.indices.forEach((j, r) => {
              const c = p.codes[j] ?? 0
              out[c] = (out[c] ?? 0) + (w[r] ?? 0)
            })
            return out
          })
          return asTensor(rows, 'float64') as Tensor<'float64'>
        })
        const proba = step('proba', () => {
          const cast = votes()
          const rows = Array.from({ length: hits().length }, (_, i) => {
            const row = Array.from({ length: k }, (_, c) => cast.data[i * k + c] as number)
            const total = row.reduce((a, b) => a + b, 0)
            return row.map((v) => v / total)
          })
          return asTensor(rows, 'float64') as Tensor<'float64'>
        })
        const predicted = step('predicted', (): Tensor => {
          const pr = proba()
          const labels = hits().map((_, i) => {
            let best = 0
            for (let c = 1; c < k; c++) if ((pr.data[i * k + c] as number) > (pr.data[i * k + best] as number)) best = c
            return p.classes[best] ?? Number.NaN
          })
          return asTensor(labels, 'float64') as Tensor
        })
        return {
          answers: { predicted, proba },
          channels: {
            'query/neighbours': step('query/neighbours', () => ({
              indices: asTensor(
                hits().map((hit) => hit.indices),
                'int32',
              ) as Tensor<'int32'>,
              distances: asTensor(
                hits().map((hit) => hit.distances),
                'float64',
              ) as Tensor<'float64'>,
            })),
            'query/votes': votes,
            'query/bounds': step(
              'query/bounds',
              () =>
                asTensor(
                  hits().map((hit) => hit.bounds),
                  'float64',
                ) as Tensor<'float64'>,
            ),
            'query/computed': step(
              'query/computed',
              () =>
                asTensor(
                  hits().map((hit) => hit.computed),
                  'float64',
                ) as Tensor<'float64'>,
            ),
          },
        }
      },
      verbs: (p, h, chain) => {
        const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
        const neighbours = (x: TensorLike): Neighbours => chain(x).channels['query/neighbours']()
        return {
          classes: p.classes,
          predict,
          predictProba: (x) => chain(x).answers.proba(),
          neighbours,
          alignments: (x) =>
            seriesList(x, who).map((q) => {
              const [nearest] = search(q, p.series, { ...optionsOf(h), k: 1 }).indices
              return dtw([...q], [...(p.series[nearest ?? 0] ?? [])], measure(h.window))
            }),
          score: (data) => accuracyScore(data.y ?? [], predict(data.x)).estimate.value,
        }
      },
    },
    { ...defaults, ...hyper },
  )
}
