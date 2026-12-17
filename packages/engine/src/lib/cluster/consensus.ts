/**
 * Consensus clustering (Monti, Tamayo, Mesirov and Golub 2003): cluster many random subsamples of the rows and count,
 * for every pair of rows drawn together, how often they land in one cluster. The matrix of those shares is crisp when
 * the number of clusters fits the data and smeared when it does not; its ambiguity (Şenbabaoğlu et al. 2014) and the
 * area under its distribution help to choose k. The final clusters are average linkage on one minus the matrix. One
 * step is one resample, so the matrix can be watched filling in.
 */

import { OmaiError } from '../base/index.ts'
import { type DistanceAlias, type DistanceName, distanceMatrix } from '../distances/index.ts'
import { type ClustererAnswers, type MatrixView, matrixView, observable } from '../learn/index.ts'
import { foldIn, type Key, subsample } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import { fromStorage, type Tensor, type TensorLike } from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  type TraceTarget,
  traceGrid,
} from '../trace/index.ts'
import { centreChain, predictVerbs } from './_chains.ts'
import { clusterCount, rowsTensor } from './_support.ts'
import {
  CENTRE_PREDICT,
  type CentrePredictChannels,
  CONSENSUS_FIT,
  type ConsensusFitChannels,
  type ObservableClusterer,
} from './channels.ts'
import { agglomerativeAlgorithm, cutTree } from './hierarchical.ts'
import { kmeansPlusPlus, lloydAlgorithm } from './kmeans.ts'
import { pamSolve } from './medoids.ts'

/**
 * The clusterer run on each subsample: k-means, average linkage, PAM, or a function of the subsample's rows, k and a key
 * that returns one label per row.
 */
export type ConsensusBase =
  | 'kmeans'
  | 'average'
  | 'pam'
  | ((rows: Tensor, nClusters: number, key: Key) => ArrayLike<number>)

/** Options of {@link consensusAlgorithm}. */
export interface ConsensusOptions {
  readonly nClusters: number
  /** The clusterer of each subsample (default `'kmeans'`). */
  readonly base?: ConsensusBase
  /** The number of subsamples (default 100). */
  readonly runs?: number
  /** The share of the rows in each (default 0.8). */
  readonly fraction?: number
  /** The distance, for `'average'` and `'pam'` (default euclidean). */
  readonly metric?: DistanceName | DistanceAlias
  /** The key of the draws (default the run's). */
  readonly key?: Key
}

/** The state of {@link consensusAlgorithm}. */
export interface ConsensusState {
  /** Subsamples clustered so far. */
  readonly run: number
  /** `[n, n]`, flat: the runs in which rows i and j were in one cluster. */
  readonly together: number[]
  /** `[n, n]`, flat: the runs in which rows i and j were both drawn. */
  readonly drawn: number[]
  /** The cluster of each row in the last run (-1: not drawn). */
  readonly labels: number[]
  /** The mean absolute change of the consensus matrix in the last run. */
  readonly change: number
  /** The share of pairs whose consensus is neither near 0 nor near 1. */
  readonly ambiguity: number
}

/** What {@link consensusAlgorithm} writes. */
export interface ConsensusChannels {
  readonly ambiguity: RealSteps
  readonly change: RealSteps
  readonly labels: TensorSteps<'int32'>
  readonly consensus: TensorSteps<'float64'>
}

/**
 * The channels of {@link consensusAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { consensusChannels } from 'omai-engine/cluster'
 * Object.keys(consensusChannels) // => ['ambiguity', 'change', 'labels', 'consensus']
 * ```
 */
export const consensusChannels: ChannelTable<ConsensusChannels> = {
  ambiguity: stepChannels.real('the share of pairs whose consensus lies between 0.1 and 0.9', 'lower'),
  change: stepChannels.real('the mean absolute change of the consensus matrix in this run', 'lower'),
  labels: stepChannels.int32('the cluster of each row in this run (-1: not drawn)', 'n'),
  consensus: stepChannels.float64('the share of the runs drawing two rows that put them together', 'n', 'n'),
}

/** The consensus matrix: `together / drawn`, ones on the diagonal, 0 for a pair never drawn together. */
function consensusOf(s: { together: readonly number[]; drawn: readonly number[] }, n: number): Float64Array {
  const m = new Float64Array(n * n)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const seen = s.drawn[i * n + j] as number
      m[i * n + j] = i === j ? 1 : seen === 0 ? 0 : (s.together[i * n + j] as number) / seen
    }
  return m
}

/** The share of the pairs drawn together at least once whose consensus lies in (0.1, 0.9). */
function ambiguityOf(m: Float64Array, drawn: readonly number[], n: number): number {
  let pairs = 0
  let unsure = 0
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      if (drawn[i * n + j] === 0) continue
      pairs++
      const v = m[i * n + j] as number
      if (v > 0.1 && v < 0.9) unsure++
    }
  return pairs === 0 ? 0 : unsure / pairs
}

/** The labels of one subsample under the base clusterer. */
function cluster(
  sample: Tensor,
  base: ConsensusBase,
  k: number,
  metric: DistanceName | DistanceAlias,
  key: Key,
): ArrayLike<number> {
  if (typeof base === 'function') return base(sample, k, key)
  const n = sample.shape[0] as number
  if (base === 'kmeans') {
    const { centres } = kmeansPlusPlus(sample, k, { key })
    return runAlgorithm(lloydAlgorithm(sample, centres), { maxSteps: 100 }).state.labels
  }
  if (base === 'pam') {
    const d = distanceMatrix(sample, metric)
    return pamSolve(d.data, n, k).labels
  }
  const tree = runAlgorithm(agglomerativeAlgorithm(sample, { linkage: 'average', metric }), { maxSteps: n }).state
  return cutTree(tree.merges, n, { nClusters: k })
}

/**
 * Consensus clustering as a traced {@link Algorithm}: each step draws a subsample without replacement, clusters it, and
 * adds what it says to the counts. It ends after `runs` subsamples.
 *
 * @param x - Rows `[n, d]`.
 * @param options - The number of clusters, the base clusterer, the runs, the share drawn and the key.
 * @returns The algorithm.
 * @index algorithm Consensus clustering, one resample per step.
 * @example
 * ```ts
 * import { consensusAlgorithm } from 'omai-engine/cluster'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.1], [0.2], [5], [5.1], [5.2]]
 * runAlgorithm(consensusAlgorithm(x, { nClusters: 2, runs: 20 }), { maxSteps: 20 }).state.ambiguity // => 0
 * ```
 */
export function consensusAlgorithm(
  x: TensorLike,
  options: ConsensusOptions,
): Algorithm<ConsensusState, keyof ConsensusChannels> {
  const m: MatrixView = matrixView(x, 'consensusClustering', { minSamples: 2 })
  const { n, d } = m
  const k = options.nClusters
  const runs = options.runs ?? 100
  const fraction = options.fraction ?? 0.8
  const size = Math.round(fraction * n)
  const base = options.base ?? 'kmeans'
  const metric = options.metric ?? 'euclidean'
  if (!(Number.isInteger(runs) && runs >= 1))
    throw new OmaiError('value', 'consensusClustering: runs must be at least 1')
  if (!(fraction > 0 && fraction <= 1)) throw new OmaiError('value', 'consensusClustering: fraction must be in (0, 1]')
  if (!(Number.isInteger(k) && k >= 1 && k <= size))
    throw new OmaiError('value', `consensusClustering: nClusters must be in 1..${size} (the subsample)`)
  return {
    name: 'consensus-clustering',
    config: { k, n, runs, fraction, base: typeof base === 'function' ? 'function' : base },
    schema: channels({
      metrics: {
        ambiguity: { description: consensusChannels.ambiguity.description, direction: 'lower' },
        change: { description: consensusChannels.change.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        labels: { role: 'state', description: consensusChannels.labels.description, shape: ['n'] },
        consensus: { role: 'state', description: consensusChannels.consensus.description, shape: ['n', 'n'] },
      },
    }),
    init: () => ({
      run: 0,
      together: new Array<number>(n * n).fill(0),
      drawn: new Array<number>(n * n).fill(0),
      labels: new Array<number>(n).fill(-1),
      change: 0,
      ambiguity: 0,
    }),
    step: (s, ctx) => {
      const draws = foldIn(options.key ?? ctx.key, s.run)
      const rows = Array.from(subsample(foldIn(draws, 0), n, size).data)
      const sample = new Float64Array(size * d)
      for (const [a, i] of rows.entries()) sample.set(m.data.subarray(i * d, (i + 1) * d), a * d)
      const found = cluster(fromStorage(sample, [size, d], 'float64') as Tensor, base, k, metric, foldIn(draws, 1))
      const together = s.together.slice()
      const drawn = s.drawn.slice()
      const labels = new Array<number>(n).fill(-1)
      for (const [a, i] of rows.entries()) labels[i] = found[a] as number
      for (const i of rows)
        for (const j of rows) {
          drawn[i * n + j] = (drawn[i * n + j] as number) + 1
          if (labels[i] === labels[j]) together[i * n + j] = (together[i * n + j] as number) + 1
        }
      const before = consensusOf(s, n)
      const after = consensusOf({ together, drawn }, n)
      let change = 0
      for (let i = 0; i < n * n; i++) change += Math.abs((after[i] as number) - (before[i] as number))
      return {
        run: s.run + 1,
        together,
        drawn,
        labels,
        change: change / Math.max(n * (n - 1), 1),
        ambiguity: ambiguityOf(after, drawn, n),
      }
    },
    done: (s) => (s.run >= runs ? 'completed' : undefined),
    reason: (s, _t, status) => (status === 'completed' ? `${s.run} subsamples clustered` : undefined),
    observe: (s): ObservationOf<ConsensusChannels> =>
      s.run === 0
        ? {}
        : {
            metrics: { ambiguity: s.ambiguity, change: s.change },
            tensors: {
              labels: { role: 'state', value: s.labels, shape: [n] },
              consensus: { role: 'state', value: consensusOf(s, n), shape: [n, n] },
            },
          },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as ConsensusState,
  }
}

/**
 * The consensus matrix of a data set for one number of clusters: {@link consensusAlgorithm} run to the end.
 *
 * @param x - Rows `[n, d]`.
 * @param options - As {@link consensusAlgorithm}.
 * @returns `[n, n]`: the share of the runs drawing rows i and j that put them in one cluster.
 * @index function Co-association matrix of clusterings of random subsamples.
 * @example
 * ```ts
 * import { coAssociation } from 'omai-engine/cluster'
 * coAssociation([[0], [0.1], [5], [5.1]], { nClusters: 2, runs: 10, fraction: 1 })[0] // => [1, 1, 0, 0]
 * ```
 */
export function coAssociation(x: TensorLike, options: ConsensusOptions): number[][] {
  const runs = options.runs ?? 100
  const state = runAlgorithm(consensusAlgorithm(x, options), { maxSteps: runs }).state
  const n = state.labels.length
  const m = consensusOf(state, n)
  return Array.from({ length: n }, (_, i) => Array.from(m.subarray(i * n, (i + 1) * n)))
}

/** A consensus partition and how sure it is. */
export type ConsensusParams = {
  /** The consensus matrix `[n, n]`. */
  readonly consensus: number[][]
  /** Average linkage on one minus the matrix, cut into `nClusters`. */
  readonly labels: number[]
  /** The rows in the order of the leaves of that tree: draw the matrix in this order to see its blocks. */
  readonly order: number[]
  /** The share of pairs whose consensus lies between 0.1 and 0.9. */
  readonly ambiguity: number
  /** Per cluster, the mean consensus between its rows (1: always together). */
  readonly clusterConsensus: number[]
  /** `[n, k]`: the mean consensus of each row with the other rows of each cluster. */
  readonly itemConsensus: number[][]
  /** The mean row of each cluster, which a new row is compared with. */
  readonly centres: number[][]
}

/** The leaves of a linkage tree, left to right. */
function leafOrder(merges: readonly (readonly number[])[], n: number): number[] {
  if (merges.length === 0) return Array.from({ length: n }, (_, i) => i)
  const out: number[] = []
  const stack = [n + merges.length - 1]
  while (stack.length > 0) {
    const node = stack.pop() as number
    if (node < n) out.push(node)
    else {
      const merge = merges[node - n] as readonly number[]
      stack.push(merge[1] as number, merge[0] as number)
    }
  }
  return out
}

/** The partition of a consensus matrix and what it says about each cluster and row. */
function partition(consensus: Float64Array, data: MatrixView, k: number): ConsensusParams {
  const { n, d } = data
  const away = Float64Array.from(consensus, (v) => 1 - v)
  for (let i = 0; i < n; i++) away[i * n + i] = 0
  const distances = fromStorage(away, [n, n], 'float64')
  const tree = runAlgorithm(agglomerativeAlgorithm(distances, { linkage: 'average', metric: 'precomputed' }), {
    maxSteps: n,
  }).state.merges
  const labels = cutTree(tree, n, { nClusters: k })
  const members: number[][] = Array.from({ length: k }, () => [])
  for (const [i, c] of labels.entries()) members[c]?.push(i)
  const mean = (values: number[]): number =>
    values.length === 0 ? 1 : values.reduce((a, v) => a + v, 0) / values.length
  const itemConsensus = Array.from({ length: n }, (_, i) =>
    members.map((rows) => mean(rows.filter((j) => j !== i).map((j) => consensus[i * n + j] as number))),
  )
  return {
    consensus: Array.from({ length: n }, (_, i) => Array.from(consensus.subarray(i * n, (i + 1) * n))),
    labels,
    order: leafOrder(tree, n),
    ambiguity: ambiguityOf(consensus, new Array<number>(n * n).fill(1), n),
    clusterConsensus: members.map((rows) =>
      mean(rows.flatMap((i, a) => rows.slice(a + 1).map((j) => consensus[i * n + j] as number))),
    ),
    itemConsensus,
    centres: members.map((rows) =>
      Array.from({ length: d }, (_, q) => mean(rows.map((i) => data.data[i * d + q] as number))),
    ),
  }
}

/** Hyperparameters of {@link consensusClustering}. */
export interface ConsensusHyper {
  readonly nClusters: number
  readonly base: 'kmeans' | 'average' | 'pam'
  readonly runs: number
  readonly fraction: number
  readonly metric: DistanceName | DistanceAlias
}

/** The verbs of a fitted consensus clustering: the nearest cluster mean. */
export interface ConsensusVerbs {
  readonly predict: (x: TensorLike) => Tensor
}

/**
 * Consensus clustering (Monti et al. 2003; R's `ConsensusClusterPlus`) on the iterative base: one subsample per step,
 * then average linkage on the consensus matrix. A new row takes the cluster whose mean is nearest.
 *
 * @index estimator Consensus clustering over random subsamples.
 * @example
 * ```ts
 * import { consensusClustering } from 'omai-engine/cluster'
 * const x = [[0], [0.1], [0.2], [5], [5.1], [5.2]]
 * const model = consensusClustering.with({ nClusters: 2, runs: 20 }).fit({ x })
 * model.params.ambiguity // => 0
 * model.params.clusterConsensus // => [1, 1]
 * ```
 */
export const consensusClustering: ObservableClusterer<
  ConsensusHyper,
  ConsensusState,
  ConsensusParams,
  ConsensusVerbs,
  ConsensusFitChannels
> = observable<
  ConsensusHyper,
  ConsensusState,
  ConsensusParams,
  ConsensusVerbs,
  never,
  ClustererAnswers,
  ConsensusFitChannels,
  CentrePredictChannels
>({
  name: 'cluster/consensus',
  kind: 'clusterer',
  defaults: { nClusters: 3, base: 'kmeans', runs: 100, fraction: 0.8, metric: 'euclidean' },
  hyperSpace: (h) =>
    dict({
      nClusters: clusterCount(h.nClusters),
      base: choice(['kmeans', 'average', 'pam'] as const, { default: h.base }),
      runs: int(1, 10_000, { default: h.runs, label: 'subsamples' }),
      fraction: real(0.1, 1, { default: h.fraction, label: 'share drawn' }),
    }),
  algorithm: (data, h, key) => consensusAlgorithm(data.x, { ...h, key }),
  maxSteps: (h) => h.runs,
  params: (s, data, h) => {
    const m = matrixView(data.x, 'consensusClustering')
    return partition(consensusOf(s, m.n), m, h.nClusters)
  },
  channels: { fit: CONSENSUS_FIT, predict: CENTRE_PREDICT },
  chain: (p) => centreChain(p.centres),
  verbs: (_p, _h, chain) => predictVerbs(chain),
})

/** What {@link consensusSweep} finds for each number of clusters. */
export interface ConsensusSweep {
  readonly ks: number[]
  /** The share of unsure pairs at each k: take the lowest. */
  readonly ambiguity: number[]
  /** The area under the distribution of the consensus values at each k. */
  readonly area: number[]
  /** The relative gain in area over the previous k of the list (the area itself for the first): Monti's delta. */
  readonly delta: number[]
  /** The distribution of the pairs' consensus values, evaluated at 0, 0.01, ..., 1, for each k. */
  readonly cdf: number[][]
  /** The partition at each k. */
  readonly fits: ConsensusParams[]
  /** The k of the lowest ambiguity (the first of equals). */
  readonly best: number
}

/**
 * Consensus clustering over several numbers of clusters, with what is used to choose among them (Monti et al.'s
 * consensus distributions and area, and the proportion of ambiguous clustering).
 *
 * @param x - Rows `[n, d]`.
 * @param ks - The numbers of clusters to try.
 * @param key - The key of the draws: every k sees the same subsamples.
 * @param options - As {@link consensusAlgorithm}, and a tracer.
 * @returns The ambiguity, area, gain, distribution and partition at each k.
 * @index function Choose the number of clusters by consensus clustering.
 * @example
 * ```ts
 * import { consensusSweep } from 'omai-engine/cluster'
 * import { key } from 'omai-engine/random'
 * const x = [[0], [0.1], [0.2], [5], [5.1], [5.2], [10], [10.1], [10.2]]
 * consensusSweep(x, [2, 3, 4], key(0), { runs: 30 }).best // => 3
 * ```
 */
export function consensusSweep(
  x: TensorLike,
  ks: readonly number[],
  key: Key,
  options: Omit<ConsensusOptions, 'nClusters' | 'key'> & TraceTarget = {},
): ConsensusSweep {
  const m = matrixView(x, 'consensusSweep', { minSamples: 2 })
  if (ks.length === 0) throw new OmaiError('value', 'consensusSweep: no number of clusters to try')
  const runs = options.runs ?? 100
  const compute = (): ConsensusSweep => {
    const fits: ConsensusParams[] = []
    const cdf: number[][] = []
    const area: number[] = []
    for (const k of ks) {
      const alg = consensusAlgorithm(rowsTensor(m), { ...options, nClusters: k, key })
      const fit = partition(consensusOf(runAlgorithm(alg, { maxSteps: runs }).state, m.n), m, k)
      fits.push(fit)
      const values: number[] = []
      for (let i = 0; i < m.n; i++) for (let j = i + 1; j < m.n; j++) values.push(fit.consensus[i]?.[j] as number)
      values.sort((a, b) => a - b)
      let at = 0
      cdf.push(
        Array.from({ length: 101 }, (_, g) => {
          while (at < values.length && (values[at] as number) <= g / 100 + 1e-12) at++
          return at / values.length
        }),
      )
      // Monti's area: the steps between sorted values times the distribution at the upper one.
      let sum = 0
      for (let i = 1; i < values.length; i++)
        sum += ((values[i] as number) - (values[i - 1] as number)) * ((i + 1) / values.length)
      area.push(sum)
    }
    const ambiguity = fits.map((f) => f.ambiguity)
    const delta = area.map((a, i) => (i === 0 ? a : (a - (area[i - 1] as number)) / ((area[i - 1] as number) || 1)))
    const best = ks[ambiguity.indexOf(Math.min(...ambiguity))] as number
    return { ks: [...ks], ambiguity, area, delta, cdf, fits, best }
  }
  return traceGrid(
    'consensusSweep',
    options,
    {
      k: { description: 'the number of clusters at this point' },
      ambiguity: { description: 'the share of pairs whose consensus lies between 0.1 and 0.9', direction: 'lower' },
      area: { description: 'the area under the distribution of the consensus values', direction: 'higher' },
      delta: { description: 'the relative gain in area over the previous k' },
    },
    compute,
    (r) => ({ k: r.ks, ambiguity: r.ambiguity, area: r.area, delta: r.delta }),
  )
}
