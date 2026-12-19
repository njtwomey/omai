/**
 * k-means of time series under dynamic time warping: each series joins the average nearest to it by DTW, and each
 * average takes one step of DTW barycentre averaging over its series. The averages keep the shape of their series even
 * where those are shifted in time, which the pointwise means of ordinary k-means smear out.
 */

import { type Json, OmaiError } from '../base/index.ts'
import {
  type Chain,
  type ClustererAnswers,
  type FittedFacts,
  type ObservableEstimator,
  observable,
  type Verbs,
} from '../estimator/index.ts'
import { labelTensor } from '../estimator/labels.ts'
import { checkOptions } from '../estimator/options.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import { dtwDistance } from '../signal/index.ts'
import { dict, int } from '../space/index.ts'
import { asTensor, type Tensor, type TensorLike, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  derived,
  type ObservationOf,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  toleranceStop,
  valueTypes,
} from '../trace/index.ts'
import { commonLength, seriesList } from './_series-list.ts'
import { alignAll, averageOf } from './barycentre.ts'

/** The options of {@link dtwKMeansAlgorithm}. */
export interface DtwKMeansOptions {
  /** The number of clusters (default 3). */
  readonly nClusters?: number
  /** The Sakoe-Chiba band (default none). */
  readonly window?: number
}

/** The state of {@link dtwKMeansAlgorithm}. */
export type DtwKMeansState = {
  /** The average series of each cluster. */
  readonly centres: number[][]
  /** The cluster of each series and its squared DTW distance to that cluster's average. */
  readonly labels: number[]
  readonly squared: number[]
  /** The sum of those, and its value a step before. */
  readonly inertia: number
  readonly previous: number
  /** How many series changed cluster in the last step. */
  readonly moved: number
  readonly steps: number
}

/** What {@link dtwKMeansAlgorithm} writes. */
export interface DtwKMeansStepChannels {
  readonly inertia: RealSteps
  readonly moved: RealSteps
  readonly centres: TensorSteps<'float64'>
  readonly labels: TensorSteps<'int32'>
}

const ABOUT = {
  inertia: 'the sum of squared DTW distances of the series to the averages of their clusters',
  moved: 'the series that changed cluster',
  centres: 'the average series of each cluster',
  labels: 'the cluster of each series',
} as const

/**
 * The channels of {@link dtwKMeansAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { DTW_KMEANS_CHANNELS } from 'omai-engine/timeseries'
 * Object.keys(DTW_KMEANS_CHANNELS) // => ['inertia', 'moved', 'centres', 'labels']
 * ```
 */
export const DTW_KMEANS_CHANNELS: ChannelTable<DtwKMeansStepChannels> = {
  inertia: stepChannels.real(ABOUT.inertia, 'lower'),
  moved: stepChannels.real(ABOUT.moved, 'lower'),
  centres: stepChannels.float64(ABOUT.centres, 'clusters', 'length'),
  labels: stepChannels.int32(ABOUT.labels, 'rows'),
}

const squaredDistance = (a: readonly number[], b: readonly number[], window: number | undefined): number =>
  dtwDistance([...a], [...b], {
    stepPattern: 'symmetric1',
    cost: 'squared',
    ...(window === undefined ? {} : { window }),
  }) ** 2

/** Every series to its nearest average. */
function assign(
  series: readonly (readonly number[])[],
  centres: readonly (readonly number[])[],
  window: number | undefined,
): { labels: number[]; squared: number[]; distances: number[][] } {
  const distances = series.map((s) => centres.map((c) => squaredDistance(s, c, window)))
  const labels = distances.map((row) => row.indexOf(Math.min(...row)))
  return { labels, squared: distances.map((row, i) => row[labels[i] ?? 0] ?? 0), distances }
}

/** k-means++ under DTW: each further average drawn with chance proportional to the squared distance to the nearest. */
function seeds(series: readonly (readonly number[])[], k: number, window: number | undefined, key: Key): number[][] {
  const draw = (i: number): number => toFlat(uniform(foldIn(key, i), [1]))[0] ?? 0
  const first = Math.min(series.length - 1, Math.floor(draw(0) * series.length))
  const centres = [[...(series[first] ?? [])]]
  const nearest = series.map((s) => squaredDistance(s, centres[0] ?? [], window))
  for (let c = 1; c < k; c++) {
    const total = nearest.reduce((a, b) => a + b, 0)
    let at = draw(c) * total
    let pick = nearest.findIndex((d) => {
      at -= d
      return at < 0
    })
    // Every series is on an average already: take the next one in turn.
    if (pick < 0) pick = c % series.length
    const centre = [...(series[pick] ?? [])]
    centres.push(centre)
    series.forEach((s, i) => {
      nearest[i] = Math.min(nearest[i] ?? 0, squaredDistance(s, centre, window))
    })
  }
  return centres
}

function seriesOfOneLength(x: unknown, who: string): { series: number[][]; length: number } {
  const series = seriesList(x, who)
  const length = commonLength(series)
  if (length === undefined) throw new OmaiError('shape', `${who}: the series must have one length`)
  return { series, length }
}

/**
 * k-means under dynamic time warping as a traced algorithm, one round of assignment and averaging a step, from a
 * k-means++ start drawn from the run's key.
 *
 * @param x - The series: the rows of a matrix, of one length.
 * @param options - The number of clusters and the band.
 * @returns The algorithm.
 * @index algorithm DTW k-means with barycentre averages, stepped.
 * @example
 * ```ts
 * import { dtwKMeansAlgorithm } from 'omai-engine/timeseries'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0, 5, 0, 0], [0, 0, 5, 0], [3, 3, 3, 3], [3, 3, 3, 4]]
 * const run = runAlgorithm(dtwKMeansAlgorithm(x, { nClusters: 2 }), { maxSteps: 20 })
 * [run.status, run.state.labels[0] === run.state.labels[1], run.state.labels[0] === run.state.labels[2]] // => ['converged', true, false]
 * ```
 */
export function dtwKMeansAlgorithm(
  x: unknown,
  options: DtwKMeansOptions = {},
): Algorithm<DtwKMeansState, keyof DtwKMeansStepChannels> {
  const { series, length } = seriesOfOneLength(x, 'dtwKMeans')
  const k = options.nClusters ?? 3
  const { window } = options
  if (!(Number.isInteger(k) && k >= 1 && k <= series.length))
    throw new OmaiError('value', `dtwKMeans: the clusters are between 1 and the ${series.length} series`)
  const n = series.length
  return {
    name: 'dtw-kmeans',
    config: { k, window: window ?? null } as Json,
    schema: channels({
      metrics: {
        inertia: { description: ABOUT.inertia, direction: 'lower', quantity: 'objective' },
        moved: { description: ABOUT.moved, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        centres: { role: 'state', description: ABOUT.centres, shape: [k, length] },
        labels: { role: 'state', description: ABOUT.labels, shape: [n] },
      },
    }),
    init: (key) => {
      const centres = seeds(series, k, window, key)
      const { labels, squared } = assign(series, centres, window)
      const inertia = squared.reduce((a, b) => a + b, 0)
      return { centres, labels, squared, inertia, previous: Number.POSITIVE_INFINITY, moved: n, steps: 0 }
    },
    step: (s) => {
      // An empty cluster takes the series furthest from its own average.
      const spare = [...s.squared]
      const centres = s.centres.map((centre, c) => {
        const members = series.filter((_, i) => s.labels[i] === c)
        if (members.length > 0) return averageOf(alignAll(centre, members, window))
        const far = spare.indexOf(Math.max(...spare))
        spare[far] = 0
        return [...(series[far] ?? centre)]
      })
      const { labels, squared } = assign(series, centres, window)
      return {
        centres,
        labels,
        squared,
        inertia: squared.reduce((a, b) => a + b, 0),
        previous: s.inertia,
        moved: labels.filter((l, i) => l !== s.labels[i]).length,
        steps: s.steps + 1,
      }
    },
    done: (s) => (s.steps > 0 && s.moved === 0 && s.previous - s.inertia <= 1e-9 * s.inertia ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop(
            'no series changed cluster and the inertia stopped falling',
            s.previous - s.inertia,
            1e-9 * s.inertia,
          )
        : undefined,
    observe: (s): ObservationOf<DtwKMeansStepChannels> => ({
      metrics: { inertia: s.inertia, moved: s.moved },
      tensors: {
        centres: { role: 'state', value: s.centres.flat(), shape: [k, length] },
        labels: { role: 'state', value: s.labels, shape: [n] },
      },
    }),
  }
}

/** The hyperparameters of {@link dtwKMeans}. */
export interface DtwKMeansHyper {
  readonly nClusters: number
  /** The Sakoe-Chiba band (default none). */
  readonly window?: number
  readonly maxIterations: number
}

/** What a fitted {@link dtwKMeans} holds. */
export type DtwKMeansParams = {
  readonly centres: number[][]
  readonly labels: number[]
  readonly inertia: number
}

/**
 * What the fit of {@link dtwKMeans} can report: the model (the averages and the clusters) under `dtw-kmeans/`, the
 * rounds' measures under `solver/`.
 */
export interface DtwKMeansFitChannels {
  readonly 'solver/inertia': RealSteps
  readonly 'solver/moved': RealSteps
  readonly 'dtw-kmeans/centres': TensorSteps<'float64'>
  readonly 'dtw-kmeans/labels': TensorSteps<'int32'>
}

/** What a query of {@link dtwKMeans} can report. */
export interface DtwKMeansPredictChannels {
  /** The DTW distance of each query to every average `[queries, clusters]`. */
  readonly 'query/distances': Tensor<'float64'>
}

/**
 * The channels of {@link dtwKMeans} by phase.
 *
 * @example
 * ```ts
 * import { DTW_KMEANS_FIT } from 'omai-engine/timeseries'
 * Object.keys(DTW_KMEANS_FIT).includes('dtw-kmeans/centres') // => true
 * ```
 */
export const DTW_KMEANS_FIT: ChannelTable<DtwKMeansFitChannels> = {
  'solver/inertia': DTW_KMEANS_CHANNELS.inertia,
  'solver/moved': DTW_KMEANS_CHANNELS.moved,
  'dtw-kmeans/centres': DTW_KMEANS_CHANNELS.centres,
  'dtw-kmeans/labels': DTW_KMEANS_CHANNELS.labels,
}

const PREDICT: ChannelTable<DtwKMeansPredictChannels> = {
  'query/distances': onceChannel(
    'the DTW distance of each query to every average',
    valueTypes.float64(['queries', 'clusters']),
  ),
}

/** What a fitted {@link dtwKMeans} does. */
export interface DtwKMeansVerbs extends Verbs, FittedFacts {
  predict(x: TensorLike): Tensor
}

/** The type of {@link dtwKMeans}. */
export type DtwKMeans = ObservableEstimator<
  DtwKMeansHyper,
  DtwKMeansState,
  DtwKMeansParams,
  DtwKMeansVerbs,
  never,
  ClustererAnswers,
  DtwKMeansFitChannels,
  DtwKMeansPredictChannels
>

/**
 * k-means of time series under dynamic time warping, the averages by DTW barycentre averaging. `session` steps through
 * the rounds; the fit channels record the inertia, the labels and the averages at each. A query takes the nearest
 * average and can report its distance to all of them.
 *
 * @param hyper - The clusters, the band and the most rounds.
 * @returns The estimator: `fit({ x })` with one series a row.
 * @index estimator k-means of time series under DTW (DBA).
 * @example
 * ```ts
 * import { dtwKMeans } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0, 5, 0, 0], [0, 0, 5, 0], [3, 3, 3, 3], [3, 3, 3, 4]]
 * const fitted = dtwKMeans({ nClusters: 2 }).fit({ x })
 * const [a, b] = toFlat(fitted.predict([[0, 4, 0, 0], [3, 3, 4, 3]]))
 * a === fitted.params.labels[0] && b === fitted.params.labels[2] // => true
 * ```
 */
export function dtwKMeans(hyper: Partial<DtwKMeansHyper> = {}): DtwKMeans {
  checkOptions('timeseries/dtw-kmeans', hyper, { nClusters: 'number', window: 'number', maxIterations: 'number' })
  const who = 'dtwKMeans'
  const defaults: DtwKMeansHyper = { nClusters: 3, maxIterations: 30 }
  const chain =
    (p: DtwKMeansParams, h: DtwKMeansHyper): Chain<ClustererAnswers, DtwKMeansPredictChannels> =>
    (x, step) => {
      const found = step('assign', () => assign(seriesList(x, who), p.centres, h.window))
      return {
        answers: { predicted: step('predicted', (): Tensor => labelTensor(found().labels)) },
        channels: {
          'query/distances': step(
            'query/distances',
            () =>
              asTensor(
                found().distances.map((row) => row.map(Math.sqrt)),
                'float64',
              ) as Tensor<'float64'>,
          ),
        },
      }
    }
  return observable<
    DtwKMeansHyper,
    DtwKMeansState,
    DtwKMeansParams,
    DtwKMeansVerbs,
    never,
    ClustererAnswers,
    DtwKMeansFitChannels,
    DtwKMeansPredictChannels
  >(
    {
      name: 'timeseries/dtw-kmeans',
      kind: 'clusterer',
      channels: { fit: DTW_KMEANS_FIT, predict: PREDICT },
      defaults,
      hyperSpace: (h) =>
        dict({
          nClusters: int(1, Math.max(10, h.nClusters), { default: h.nClusters, label: 'clusters' }),
          ...(h.window === undefined
            ? {}
            : { window: int(0, Math.max(50, h.window), { default: h.window, label: 'Sakoe-Chiba band' }) }),
        }),
      algorithm: (data, h) =>
        dtwKMeansAlgorithm(data.x, {
          nClusters: h.nClusters,
          ...(h.window === undefined ? {} : { window: h.window }),
        }),
      maxSteps: (h) => h.maxIterations,
      params: (s) => ({ centres: s.centres, labels: s.labels, inertia: s.inertia }),
      // The model's quantities at their own paths, as the algorithm observes them.
      contract: () => ({
        'dtw-kmeans/centres': derived<DtwKMeansState>({
          description: ABOUT.centres,
          compute: (s) => asTensor(s.centres, 'float64') as Tensor<'float64'>,
        }),
        'dtw-kmeans/labels': derived<DtwKMeansState>({
          description: ABOUT.labels,
          compute: (s) => asTensor(s.labels, 'int32') as Tensor<'int32'>,
        }),
      }),
      chain,
      verbs: (_p, _h, run) => ({ predict: (x) => run(x).answers.predicted() }),
    },
    { ...defaults, ...hyper },
  )
}
