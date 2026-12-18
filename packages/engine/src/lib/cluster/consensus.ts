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
import {
  abs,
  add,
  arange,
  argmin,
  asTensor,
  cast,
  concat,
  div,
  equal,
  expandDims,
  eye,
  full,
  greater,
  item,
  less,
  linspace,
  logicalAnd,
  matmul,
  maximum,
  mul,
  nonzero,
  oneHot,
  ones,
  outer,
  reshape,
  scatter,
  searchsorted,
  slice,
  sort,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  transpose,
  triu,
  where,
  zeros,
} from '../tensor/index.ts'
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
export type ConsensusBase = 'kmeans' | 'average' | 'pam' | ((rows: Tensor, nClusters: number, key: Key) => TensorLike)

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
  /** `[n, n]`: the runs in which rows i and j were in one cluster. */
  readonly together: Tensor
  /** `[n, n]`: the runs in which rows i and j were both drawn. */
  readonly drawn: Tensor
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
function consensusOf(s: { together: Tensor; drawn: Tensor }, n: number): Tensor {
  // A pair never drawn together has together 0, so dividing by at least one leaves it 0.
  return where(eye(n), 1, div(s.together, maximum(s.drawn, 1))) as Tensor
}

/** The share of the pairs drawn together at least once whose consensus lies in (0.1, 0.9). */
function ambiguityOf(m: Tensor, drawn: Tensor, n: number): number {
  const counted = logicalAnd(triu(ones([n, n]), 1), greater(drawn, 0))
  const unsure = logicalAnd(counted, logicalAnd(greater(m, 0.1), less(m, 0.9)))
  const pairs = item(sum(counted)) as number
  return pairs === 0 ? 0 : (item(sum(unsure)) as number) / pairs
}

/** The labels of one subsample under the base clusterer. */
function cluster(
  sample: Tensor,
  base: ConsensusBase,
  k: number,
  metric: DistanceName | DistanceAlias,
  key: Key,
): TensorLike {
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
  const { n } = m
  const data = rowsTensor(m)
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
      together: zeros([n, n]) as Tensor,
      drawn: zeros([n, n]) as Tensor,
      labels: toArray(full([n], -1, { dtype: 'int32' })) as number[],
      change: 0,
      ambiguity: 0,
    }),
    step: (s, ctx) => {
      const draws = foldIn(options.key ?? ctx.key, s.run)
      const rows = subsample(foldIn(draws, 0), n, size)
      const found = cluster(take(data, rows, 0) as Tensor, base, k, metric, foldIn(draws, 1))
      const at = reshape(rows, [-1, 1])
      const labels = scatter(full([n], -1), at, asTensor(found)) as Tensor
      const inSample = scatter(zeros([n]), at, ones([size])) as Tensor
      const pair = outer(inSample, inSample)
      const drawn = add(s.drawn, pair) as Tensor
      const same = equal(expandDims(labels, 1), expandDims(labels, 0))
      const together = add(s.together, mul(pair, asTensor(same, 'float64'))) as Tensor
      const before = consensusOf(s, n)
      const after = consensusOf({ together, drawn }, n)
      return {
        run: s.run + 1,
        together,
        drawn,
        labels: toArray(labels) as number[],
        change: (item(sum(abs(sub(after, before)))) as number) / Math.max(n * (n - 1), 1),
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
  return toArray(consensusOf(state, n)) as number[][]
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
  if (merges.length === 0) return toArray(arange(0, n)) as number[]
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
function partition(consensus: Tensor, data: MatrixView, k: number): ConsensusParams {
  const { n } = data
  const apart = sub(1, eye(n))
  const away = mul(sub(1, consensus), apart) as Tensor
  const tree = runAlgorithm(agglomerativeAlgorithm(away, { linkage: 'average', metric: 'precomputed' }), {
    maxSteps: n,
  }).state.merges
  const labels = cutTree(tree, n, { nClusters: k })
  // Membership [n, k]; sums over the members of a cluster are products with it.
  const member = oneHot(asTensor(labels, 'int32'), k) as Tensor
  const sizes = sum(member, 0) as Tensor
  const toOthers = matmul(mul(consensus, apart), member) as Tensor
  const others = sub(sizes, member) as Tensor
  // A mean over nothing (a cluster of one row) counts as 1.
  const meanOr = (total: Tensor, count: Tensor) => where(greater(count, 0), div(total, maximum(count, 1)), 1) as Tensor
  const within = sum(mul(member, toOthers), 0) as Tensor
  return {
    consensus: toArray(consensus) as number[][],
    labels,
    order: leafOrder(tree, n),
    ambiguity: ambiguityOf(consensus, ones([n, n]) as Tensor, n),
    // Each pair inside a cluster is counted from both its ends, so both the sum and the count are twice the pairs'.
    clusterConsensus: toArray(meanOr(within, mul(sizes, sub(sizes, 1)) as Tensor)) as number[],
    itemConsensus: toArray(meanOr(toOthers, others)) as number[][],
    centres: toArray(div(matmul(transpose(member), rowsTensor(data)), expandDims(maximum(sizes, 1), 1))) as number[][],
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
    const points = ks.map((k) => {
      const alg = consensusAlgorithm(rowsTensor(m), { ...options, nClusters: k, key })
      const fit = partition(consensusOf(runAlgorithm(alg, { maxSteps: runs }).state, m.n), m, k)
      const matrix = asTensor(fit.consensus)
      const upper = nonzero(triu(ones([m.n, m.n]), 1)) as [Tensor, Tensor]
      const values = sort(take(reshape(matrix, [-1]), add(mul(upper[0], m.n), upper[1]))) as Tensor
      const count = values.shape[0] as number
      const grid = add(linspace(0, 1, 101), 1e-12)
      const cdf = toArray(div(cast(searchsorted(values, grid, 'right'), 'float64'), count)) as number[]
      // Monti's area: the steps between sorted values times the distribution at the upper one.
      const steps = sub(slice(values, [1]), slice(values, [0], [-1]))
      const area = item(sum(mul(steps, div(arange(2, count + 1), count))))
      return { fit, cdf, area }
    })
    const fits = points.map((p) => p.fit)
    const ambiguity = fits.map((f) => f.ambiguity)
    const area = points.map((p) => p.area)
    // The relative gain over the previous k (the first: the area itself).
    const areas = asTensor(area, 'float64')
    const before = slice(areas, [0], [-1])
    const gain = div(sub(slice(areas, [1]), before), where(equal(before, 0), 1, before))
    const delta = toFlat(concat([slice(areas, [0], [1]), gain], 0))
    const best = ks[item(argmin(asTensor(ambiguity)))] as number
    return { ks: [...ks], ambiguity, area, delta, cdf: points.map((p) => p.cdf), fits, best }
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
