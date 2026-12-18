/**
 * k-medoids: clustering around actual data rows rather than means. PAM (Kaufman and Rousseeuw 1990) as one algorithm,
 * a greedy BUILD that adds a medoid per step and then SWAP steps that exchange a medoid for a non-medoid while the
 * total dissimilarity falls, and CLARA, which runs PAM on a random sample per step and keeps the medoids that serve
 * all rows best. Works on any distance of the metric slot, or a precomputed dissimilarity matrix.
 */

import { OmaiError } from '../base/index.ts'
import {
  type DistanceAlias,
  type DistanceName,
  type DistanceOptions,
  distanceMatrix,
  type MetricSlot,
  pairwiseDistances,
} from '../distances/index.ts'
import { type Chain, type ClustererAnswers, matrixView, observable } from '../learn/index.ts'
import { subsample } from '../random/index.ts'
import { choice, dict } from '../space/index.ts'
import { type Tensor, type TensorLike, tensor, toFlat } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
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
import { clusterCount, rowsAt, rowsTensor, smallestOfRows } from './_support.ts'
import {
  type CentrePredictChannels,
  MEDOID_FIT,
  MEDOID_PREDICT,
  type MedoidFitChannels,
  type ObservableClusterer,
} from './channels.ts'

/** The state of PAM and CLARA: the medoid rows, the medoid each row is nearest (an index into `medoids`) and the cost. */
export interface MedoidState {
  readonly medoids: readonly number[]
  readonly labels: readonly number[]
  /** The total dissimilarity of the rows to their medoids. */
  readonly cost: number
  /** Whether the last step lowered the cost (PAM: made a swap or a build; CLARA: found better medoids). */
  readonly improved: boolean
  /** PAM: still adding medoids; CLARA: drawing samples. */
  readonly phase: 'build' | 'swap' | 'sample'
  /** CLARA: the samples drawn. */
  readonly round: number
  /** PAM: the fall in cost of the last round of exchanges (absent while building). */
  readonly improvement?: number
}

/** What a set of medoids costs: the labels, the total, and the total split by whether a row reaches a medoid. */
interface Assignment {
  readonly labels: number[]
  readonly cost: number
  /** Rows at an infinite dissimilarity from every medoid. */
  readonly unreached: number
  /** The total over the other rows. */
  readonly reached: number
}

/** Fewer rows left unreached is better whatever the totals (which are both Infinity then); else the smaller total. */
const serves = (a: Assignment, b: Assignment, margin = 0): boolean =>
  a.unreached < b.unreached || (a.unreached === b.unreached && a.reached < b.reached - margin)

/** Nearest-medoid labels (an index into `medoids`) and the total dissimilarity. */
function assign(d: ArrayLike<number>, n: number, medoids: readonly number[]): Assignment {
  let cost = 0
  let unreached = 0
  let reached = 0
  const labels = new Array<number>(n).fill(0)
  for (let i = 0; i < n; i++) {
    let best = 0
    for (let c = 1; c < medoids.length; c++)
      if ((d[i * n + (medoids[c] ?? 0)] ?? 0) < (d[i * n + (medoids[best] ?? 0)] ?? 0)) best = c
    const nearest = d[i * n + (medoids[best] ?? 0)] ?? 0
    cost += nearest
    if (nearest === Number.POSITIVE_INFINITY) unreached++
    else reached += nearest
    labels[i] = best
  }
  return { labels, cost, unreached, reached }
}

/**
 * The row whose addition to the medoids lowers the total dissimilarity the most (the first on ties). Where the total is
 * Infinity (rows that no medoid reaches, as between components of a precomputed matrix) the row that reaches the most.
 */
function bestAddition(d: ArrayLike<number>, n: number, medoids: readonly number[]): number {
  let best = -1
  let first = -1
  let served: Assignment = {
    labels: [],
    cost: Number.POSITIVE_INFINITY,
    unreached: n,
    reached: Number.POSITIVE_INFINITY,
  }
  for (let i = 0; i < n; i++) {
    if (medoids.includes(i)) continue
    if (first < 0) first = i
    const trial = assign(d, n, [...medoids, i])
    if (serves(trial, served)) {
      served = trial
      best = i
    }
  }
  // No row better than none (distances that overflow or are not numbers): any row, so that the run holds k rows.
  return best < 0 ? first : best
}

/** The single best exchange of a medoid for a non-medoid, or the medoids unchanged when none lowers the cost. */
function bestSwap(d: ArrayLike<number>, n: number, medoids: readonly number[]): readonly number[] {
  let best = medoids
  let served = assign(d, n, medoids)
  for (let c = 0; c < medoids.length; c++)
    for (let i = 0; i < n; i++) {
      if (medoids.includes(i)) continue
      const trial = medoids.map((m, t) => (t === c ? i : m))
      const tried = assign(d, n, trial)
      if (serves(tried, served, 1e-12)) {
        served = tried
        best = trial
      }
    }
  return best
}

/**
 * PAM's BUILD phase (Kaufman and Rousseeuw 1990): the medoid minimising the total dissimilarity, then repeatedly the
 * row whose addition lowers the cost the most.
 *
 * @param d - Dissimilarities `[n, n]`, flat row-major.
 * @param n - The number of rows.
 * @param k - Medoids.
 * @returns The medoid rows.
 * @example
 * ```ts
 * import { pamBuild } from 'omai-engine/cluster'
 * pamBuild([0, 1, 5, 1, 0, 4, 5, 4, 0], 3, 1) // => [1]
 * ```
 */
export function pamBuild(d: ArrayLike<number>, n: number, k: number): number[] {
  const medoids: number[] = []
  for (let c = 0; c < k; c++) medoids.push(bestAddition(d, n, medoids))
  return medoids
}

/**
 * PAM run to the end on a dissimilarity matrix: BUILD then SWAP until no exchange lowers the cost.
 *
 * @param d - Dissimilarities `[n, n]`, flat row-major.
 * @param n - The number of rows.
 * @param k - Medoids.
 * @param maxIter - The most swaps (default 100).
 * @returns The medoid rows, the labels (indices into the medoids) and the cost.
 * @example
 * ```ts
 * import { pamSolve } from 'omai-engine/cluster'
 * pamSolve([0, 1, 9, 9, 1, 0, 9, 9, 9, 9, 0, 1, 9, 9, 1, 0], 4, 2).medoids // => [0, 2]
 * ```
 */
export function pamSolve(
  d: ArrayLike<number>,
  n: number,
  k: number,
  maxIter = 100,
): { readonly medoids: readonly number[]; readonly labels: number[]; readonly cost: number } {
  let medoids: readonly number[] = pamBuild(d, n, k)
  let { labels, cost } = assign(d, n, medoids)
  for (let t = 0; t < maxIter; t++) {
    const next = bestSwap(d, n, medoids)
    if (next === medoids) break
    medoids = next
    ;({ labels, cost } = assign(d, n, medoids))
  }
  return { medoids, labels, cost }
}

/** Options of the medoid algorithms. */
export interface MedoidOptions {
  readonly nClusters: number
  readonly metric?: MetricSlot
  readonly distanceOptions?: DistanceOptions
}

/** What {@link pamAlgorithm} writes. */
export interface PamChannels {
  readonly cost: RealSteps
  readonly improvement: RealSteps
  readonly medoids: TensorSteps<'int32'>
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of {@link pamAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { pamChannels } from 'omai-engine/cluster'
 * Object.keys(pamChannels) // => ['cost', 'improvement', 'medoids', 'labels']
 * ```
 */
export const pamChannels: ChannelTable<PamChannels> = {
  cost: stepChannels.real('the total dissimilarity of the rows to their medoids', 'lower'),
  improvement: stepChannels.real(
    'the fall in cost of the last round of exchanges: zero when no exchange lowers it',
    'lower',
  ),
  medoids: stepChannels.int32('the medoid rows (indices)', 'k'),
  labels: stepChannels.int32('the nearest medoid of each row', 'n'),
}

/** What {@link claraAlgorithm} writes. */
export interface ClaraChannels {
  readonly cost: RealSteps
  readonly medoids: TensorSteps<'int32'>
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of {@link claraAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { claraChannels } from 'omai-engine/cluster'
 * Object.keys(claraChannels) // => ['cost', 'medoids', 'labels']
 * ```
 */
export const claraChannels: ChannelTable<ClaraChannels> = {
  cost: stepChannels.real('the total dissimilarity of the rows to their medoids', 'lower'),
  medoids: stepChannels.int32('the medoid rows (indices)', 'k'),
  labels: stepChannels.int32('the nearest medoid of each row', 'n'),
}

const medoidSchema = channels({
  metrics: {
    cost: {
      description: pamChannels.cost.description,
      direction: 'lower',
      quantity: 'objective',
    },
  },
  tensors: {
    medoids: { role: 'state', description: pamChannels.medoids.description, shape: ['k'] },
    labels: { role: 'state', description: pamChannels.labels.description, shape: ['n'] },
  },
})

const observeMedoids = (s: MedoidState, n: number): ObservationOf<ClaraChannels> => ({
  metrics: { cost: s.cost },
  tensors: {
    medoids: { role: 'state' as const, value: s.medoids, shape: [s.medoids.length] },
    labels: { role: 'state' as const, value: s.labels, shape: [n] },
  },
})

/**
 * PAM as a traced {@link Algorithm}: the first steps BUILD the medoids one at a time, then each step makes the single
 * exchange of a medoid for a non-medoid that lowers the total dissimilarity the most, until none does.
 *
 * @param x - Rows `[n, d]`, or with `metric: 'precomputed'` the dissimilarities.
 * @param options - The number of medoids and the metric.
 * @returns The algorithm.
 * @index algorithm PAM k-medoids swaps.
 * @example
 * ```ts
 * import { pamAlgorithm } from 'omai-engine/cluster'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [10], [11]]
 * runAlgorithm(pamAlgorithm(x, { nClusters: 2 }), { maxSteps: 20 }).state.medoids // => [1, 2]
 * ```
 */
export function pamAlgorithm(x: TensorLike, options: MedoidOptions): Algorithm<MedoidState, keyof PamChannels> {
  const { n, data } = distanceMatrix(x, options.metric ?? 'euclidean', options.distanceOptions)
  const k = options.nClusters
  if (!(Number.isInteger(k) && k >= 1 && k <= n))
    throw new OmaiError('value', `pamAlgorithm: nClusters must be in 1..${n}`)
  const state = (medoids: readonly number[], improved: boolean, phase: 'build' | 'swap'): MedoidState => ({
    medoids,
    ...assign(data, n, medoids),
    improved,
    phase,
    round: 0,
  })
  return {
    name: 'pam',
    config: { k, n },
    schema: channels({
      ...medoidSchema,
      metrics: {
        ...medoidSchema.metrics,
        improvement: {
          description: pamChannels.improvement.description,
          direction: 'lower',
          quantity: 'change',
        },
      },
    }),
    init: () => state([bestAddition(data, n, [])], true, k === 1 ? 'swap' : 'build'),
    step: (s) => {
      if (s.phase === 'build') {
        const medoids = [...s.medoids, bestAddition(data, n, s.medoids)]
        return state(medoids, true, medoids.length >= k ? 'swap' : 'build')
      }
      const next = bestSwap(data, n, s.medoids)
      const swapped = state(next, next !== s.medoids, 'swap')
      // Two infinite totals are no fall (their difference is not a number).
      return { ...swapped, improvement: s.cost === swapped.cost ? 0 : s.cost - swapped.cost }
    },
    // The cost is the objective once every medoid is placed, so BUILD is judged when it is done.
    done: (s) =>
      s.phase === 'swap' ? (divergedIfNotFinite(s.cost) ?? (s.improved ? undefined : 'converged')) : undefined,
    reason: (_s, _t, status) =>
      status === 'converged' ? 'no exchange of a medoid for another row lowers the cost' : undefined,
    observe: (s): ObservationOf<PamChannels> => {
      const seen = observeMedoids(s, n)
      return s.improvement === undefined ? seen : { ...seen, metrics: { ...seen.metrics, improvement: s.improvement } }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as MedoidState,
  }
}

/**
 * CLARA (Kaufman and Rousseeuw 1990) as a traced {@link Algorithm}: each step draws a random sample of rows, runs PAM
 * on it, and keeps those medoids if they serve all the rows better than the best so far.
 *
 * A cost of Infinity (a precomputed matrix whose components are not joined, or distances that overflow) only says that
 * this sample's medoids leave a row out of reach, so sampling goes on; the run ends `diverged` when `samples` samples
 * have given no finite cost, and at once on a cost that is not a number.
 *
 * @param x - Rows `[n, d]`, or with `metric: 'precomputed'` the dissimilarities.
 * @param options - The number of medoids, the metric, the sample size (default 40 + 2k, at most n), the most swaps on a
 *   sample, and `samples` (default 5), the samples after which a run with no finite cost ends: give the run's budget.
 * @returns The algorithm; a step per sample.
 * @index algorithm CLARA k-medoids on samples.
 * @example
 * ```ts
 * import { claraAlgorithm } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [10], [11], [0.5], [10.5]]
 * runAlgorithm(claraAlgorithm(x, { nClusters: 2, sampleSize: 4 }), { maxSteps: 3, key: key(0) }).state.medoids.length // => 2
 * ```
 */
export function claraAlgorithm(
  x: TensorLike,
  options: MedoidOptions & { readonly sampleSize?: number; readonly maxIter?: number; readonly samples?: number },
): Algorithm<MedoidState, keyof ClaraChannels> {
  const { n, data } = distanceMatrix(x, options.metric ?? 'euclidean', options.distanceOptions)
  const k = options.nClusters
  if (!(Number.isInteger(k) && k >= 1 && k <= n))
    throw new OmaiError('value', `claraAlgorithm: nClusters must be in 1..${n}`)
  const size = Math.max(k, Math.min(n, options.sampleSize ?? 40 + 2 * k))
  return {
    name: 'clara',
    config: { k, n, sampleSize: size },
    schema: medoidSchema,
    init: () => ({
      medoids: Array.from({ length: k }, (_, i) => i),
      labels: new Array<number>(n).fill(0),
      cost: Number.MAX_VALUE,
      improved: false,
      phase: 'sample',
      round: 0,
    }),
    step: (s, ctx) => {
      const sample = Array.from(subsample(ctx.key, n, size).data)
      const sub = new Float64Array(size * size)
      for (const [a, i] of sample.entries())
        for (const [b, j] of sample.entries()) sub[a * size + b] = data[i * n + j] ?? 0
      const medoids = pamSolve(sub, size, k, options.maxIter ?? 100).medoids.map((i) => sample[i] ?? 0)
      const { labels, cost } = assign(data, n, medoids)
      // A first sample whose cost is not finite (overflowing distances) is kept, so that `done` and the tape see it:
      // no such cost is below the starting one, and the run would otherwise keep Number.MAX_VALUE to its end.
      return cost < s.cost || (s.round === 0 && !Number.isFinite(cost))
        ? { medoids, labels, cost, improved: true, phase: 'sample', round: s.round + 1 }
        : { ...s, improved: false, round: s.round + 1 }
    },
    done: (s) =>
      s.cost === Number.POSITIVE_INFINITY && s.round < (options.samples ?? 5) ? undefined : divergedIfNotFinite(s.cost),
    observe: (s): ObservationOf<ClaraChannels> => observeMedoids(s, n),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as MedoidState,
  }
}

/** Hyperparameters of {@link kMedoids}. */
export interface KMedoidsHyper {
  readonly nClusters: number
  /** PAM on all rows, or CLARA: PAM on random samples, the best medoids on all rows. */
  readonly method: 'pam' | 'clara'
  /** CLARA's sample size (`null`: 40 + 2k). */
  readonly sampleSize: number | null
  /** CLARA's samples. */
  readonly samples: number
  readonly maxIter: number
  readonly metric: DistanceName | DistanceAlias
}

/** The fitted parameters of {@link kMedoids}. */
export type KMedoidsParams = {
  readonly medoidIndices: number[]
  readonly centres: number[][]
  readonly labels: number[]
  readonly inertia: number
  readonly metric: DistanceName | DistanceAlias
}

/** The verbs of a fitted k-medoids: nearest-medoid labels. */
export interface MedoidVerbs {
  readonly predict: (x: TensorLike) => Tensor
}

/** One query of a k-medoids model: the dissimilarity to every medoid, then the nearest. */
const medoidChain =
  (p: KMedoidsParams): Chain<ClustererAnswers, CentrePredictChannels> =>
  (x, step) => {
    const k = p.centres.length
    const rows = step('design', () => matrixView(x, 'kMedoids.predict', { nFeatures: p.centres[0]?.length ?? 0 }))
    const distances = step(
      'query/distances',
      () => pairwiseDistances(rowsTensor(rows()), p.centres, p.metric) as Tensor<'float64'>,
    )
    const predicted = step('predicted', () => tensor(smallestOfRows(toFlat(distances()), rows().n, k)))
    return { answers: { predicted }, channels: { 'query/distances': distances } }
  }

/**
 * k-medoids (sklearn_extra.cluster.KMedoids, PAM or CLARA) on the iterative base: BUILD then SWAP steps, or a sample
 * per step. New rows take the nearest medoid under the same metric.
 *
 * @index estimator k-medoids (PAM, CLARA).
 * @example
 * ```ts
 * import { kMedoids } from 'omai-engine/cluster'
 * kMedoids.with({ nClusters: 2 }).fit({ x: [[0], [1], [10], [11]] }).params.medoidIndices // => [1, 2]
 * ```
 */
export const kMedoids: ObservableClusterer<KMedoidsHyper, MedoidState, KMedoidsParams, MedoidVerbs, MedoidFitChannels> =
  observable<
    KMedoidsHyper,
    MedoidState,
    KMedoidsParams,
    MedoidVerbs,
    never,
    ClustererAnswers,
    MedoidFitChannels,
    CentrePredictChannels
  >({
    name: 'cluster/k-medoids',
    kind: 'clusterer',
    defaults: { nClusters: 3, method: 'pam', sampleSize: null, samples: 5, maxIter: 100, metric: 'euclidean' },
    hyperSpace: (h) =>
      dict({
        nClusters: clusterCount(h.nClusters),
        method: choice(['pam', 'clara'] as const, { default: h.method }),
      }),
    algorithm: (data, h) =>
      h.method === 'clara'
        ? claraAlgorithm(data.x, {
            nClusters: h.nClusters,
            metric: h.metric,
            maxIter: h.maxIter,
            samples: h.samples,
            ...(h.sampleSize === null ? {} : { sampleSize: h.sampleSize }),
          })
        : pamAlgorithm(data.x, { nClusters: h.nClusters, metric: h.metric }),
    maxSteps: (h) => (h.method === 'clara' ? h.samples : h.maxIter + h.nClusters),
    params: (s, data, h) => {
      const m = matrixView(data.x, 'kMedoids')
      return {
        medoidIndices: [...s.medoids],
        centres: rowsAt(m.data, m.d, s.medoids),
        labels: [...s.labels],
        inertia: s.cost,
        metric: h.metric,
      }
    },
    channels: { fit: MEDOID_FIT, predict: MEDOID_PREDICT },
    chain: medoidChain,
    verbs: (_p, _h, chain) => predictVerbs(chain),
  })
