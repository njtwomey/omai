/**
 * Deep embedded clustering (Xie, Girshick and Farhadi 2016): a small encoder is first trained to reconstruct the rows
 * through a mirrored decoder, then the decoder is dropped and the encoder and the cluster centres are moved together so
 * that the soft Student-t assignments of the codes match a sharpened copy of themselves. Keeping the decoder while
 * clustering (`gamma` above 0) is IDEC (Guo et al. 2017). Full batches and Adam: for data that fits in a tab.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import { type Chain, type ClustererAnswers, matrixView, observable } from '../learn/index.ts'
import { kmeansCodebook } from '../numerics/spatial/index.ts'
import { adam, applyUpdates } from '../optim/index.ts'
import { foldIn, type Key, key as keyOf, normal } from '../random/index.ts'
import { dict, real } from '../space/index.ts'
import {
  add,
  argmax,
  asTensor,
  cast,
  div,
  item,
  log,
  matmul,
  maximum,
  mean,
  mul,
  notEqual,
  pow,
  relu,
  reshape,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toArray,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  onceChannel,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { clusterCount, rowsTensor } from './_support.ts'
import type { ObservableClusterer } from './channels.ts'

/** The squared distance of every code to every centre `[n, k]`. */
const squaredDistances = (codes: Value, centres: Value): Value => {
  const [n = 0, e = 0] = (codes as Tensor).shape
  const k = (centres as Tensor).shape[0] ?? 0
  return sum(square(sub(reshape(codes, [n, 1, e]), reshape(centres, [1, k, e]))), 2)
}

/** The Student-t kernel of codes and centres, each row normalised. */
const studentT = (codes: Value, centres: Value, alpha: number): Value => {
  const kernel = pow(add(1, div(squaredDistances(codes, centres), alpha)), -(alpha + 1) / 2)
  return div(kernel, sum(kernel, 1, true))
}

/**
 * The soft assignments of deep embedded clustering: a Student-t kernel between each row and each centre,
 * `(1 + |z - mu|^2 / alpha)^(-(alpha + 1) / 2)`, normalised over the centres.
 *
 * @param z - The rows `[n, e]` (codes).
 * @param centres - The centres `[k, e]`.
 * @param options - `alpha`, the degrees of freedom (default 1).
 * @returns The assignments `[n, k]`, each row summing to 1.
 * @index function Student-t soft assignments of rows to cluster centres.
 * @example
 * ```ts
 * import { studentTAssignments } from 'omai-engine/cluster'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(studentTAssignments([[0]], [[0], [1]])).map((q) => Math.round(q * 1e4) / 1e4) // => [0.6667, 0.3333]
 * ```
 */
export function studentTAssignments(
  z: TensorLike,
  centres: TensorLike,
  options: { readonly alpha?: number } = {},
): Tensor {
  const alpha = options.alpha ?? 1
  if (!(alpha > 0)) throw new OmaiError('value', 'studentTAssignments: alpha must be positive')
  return studentT(asTensor(z, 'float64'), asTensor(centres, 'float64'), alpha) as Tensor
}

/** Options of {@link decTarget}. */
export interface DecTargetOptions {
  /** How much the assignments are sharpened (default 2; 1 leaves them). */
  readonly power?: number
  /** Divide each cluster's column by its total, so that large clusters do not swallow the small (default true). */
  readonly balance?: boolean
}

/**
 * The target distribution of deep embedded clustering: each assignment raised to `power`, divided by how much of the data
 * its cluster holds, and normalised over the clusters. Confident assignments grow more confident.
 *
 * @param q - Soft assignments `[n, k]`.
 * @param options - The power and whether to divide by the cluster totals.
 * @returns The target `[n, k]`, each row summing to 1.
 * @index function The sharpened target of deep embedded clustering.
 * @example
 * ```ts
 * import { decTarget } from 'omai-engine/cluster'
 * import { toFlat } from 'omai-engine/tensor'
 * toFlat(decTarget([[0.8, 0.2]], { balance: false })).map((p) => Math.round(p * 1e4) / 1e4) // => [0.9412, 0.0588]
 * ```
 */
export function decTarget(q: TensorLike, options: DecTargetOptions = {}): Tensor {
  const t = asTensor(q, 'float64')
  const sharp = pow(t, options.power ?? 2)
  const weighted = (options.balance ?? true) ? div(sharp, sum(t, 0, true)) : sharp
  return div(weighted, sum(weighted, 1, true)) as Tensor
}

/** One layer of the encoder or the decoder: `h w + b`. */
export type DenseLayer = { readonly w: Tensor; readonly b: Tensor }

type Weights = { readonly w: Value; readonly b: Value }

/** Rows through the layers, with a rectifier between them and none after the last. */
const forward = (layers: readonly Weights[], x: Value): Value =>
  layers.reduce<Value>((h, { w, b }, l) => {
    const out = add(matmul(h, w), b)
    return l === layers.length - 1 ? out : relu(out)
  }, x)

/** Layers of the given widths with He-normal weights and zero biases. */
const initialLayers = (widths: readonly number[], seed: Key): DenseLayer[] =>
  widths.slice(1).map((out, l) => {
    const into = widths[l] as number
    return {
      w: mul(normal(foldIn(seed, l), [into, out]), Math.sqrt(2 / into)) as Tensor,
      b: zeros([out]) as Tensor,
    }
  })

/** The settings of {@link deepEmbeddedClusteringAlgorithm}. */
export interface DeepClusteringOptions {
  readonly nClusters: number
  /** The widths of the encoder after the input, the last the dimension of the codes (default `[32, 2]`). */
  readonly encoder?: readonly number[]
  /** Adam steps of reconstruction before clustering starts (default 300). */
  readonly pretrain?: number
  /** Adam steps of clustering, at most (default 200). */
  readonly steps?: number
  /** How often the target is recomputed from the assignments (default 10 steps). */
  readonly updateInterval?: number
  /** See {@link decTarget} (default 2). */
  readonly power?: number
  /** See {@link decTarget} (default true). */
  readonly balance?: boolean
  /** The weight of the reconstruction error kept while clustering: 0 (default) is DEC, above 0 keeps the decoder. */
  readonly gamma?: number
  readonly learningRate?: number
  /** Stop when an update of the target finds at most this share of the rows in another cluster (default 0.001). */
  readonly tol?: number
  /** The randomness of the initial weights and of k-means (default: from the run's key). */
  readonly key?: Key
}

/** The state of {@link deepEmbeddedClusteringAlgorithm}. */
export type DeepClusteringState = {
  readonly phase: 'pretrain' | 'cluster'
  readonly iter: number
  readonly encoder: readonly DenseLayer[]
  readonly decoder: readonly DenseLayer[]
  /** The centres `[k, e]`, none until clustering starts. */
  readonly centres: Tensor | null
  readonly optimiser: unknown
  /** The target `[n, k]` the assignments are drawn towards. */
  readonly target: Tensor | null
  /** The codes of the rows `[n, e]`. */
  readonly codes: Tensor
  readonly assignments: Tensor | null
  readonly labels: Tensor | null
  /** The labels when the target was last recomputed. */
  readonly previous: Tensor | null
  /** The mean squared reconstruction error. */
  readonly reconstruction: number
  /** The KL divergence of the assignments from the target, per row. */
  readonly clustering: number
  /** The share of rows that had changed cluster at the last update of the target. */
  readonly changed: number
  readonly settled: boolean
}

/** The channels of {@link deepEmbeddedClusteringAlgorithm}. */
export interface DeepClusteringChannels {
  readonly reconstruction: RealSteps
  readonly clustering: RealSteps
  readonly changed: RealSteps
  readonly codes: TensorSteps
  readonly centres: TensorSteps
  readonly assignments: TensorSteps
  readonly target: TensorSteps
  readonly labels: TensorSteps<'int32'>
}

/** The table of {@link deepEmbeddedClusteringAlgorithm}'s channels. */
export const deepClusteringChannels: ChannelTable<DeepClusteringChannels> = {
  reconstruction: stepChannels.real('mean squared error of the rows rebuilt by the decoder', 'lower'),
  clustering: stepChannels.real('KL divergence of the soft assignments from the target, per row', 'lower'),
  changed: stepChannels.real('share of rows that changed cluster between the last two targets'),
  codes: stepChannels.float64('the encoded rows', 'rows', 'dimensions'),
  centres: stepChannels.float64('the cluster centres among the codes', 'clusters', 'dimensions'),
  assignments: stepChannels.float64('the soft Student-t assignments', 'rows', 'clusters'),
  target: stepChannels.float64('the sharpened target the assignments are drawn towards', 'rows', 'clusters'),
  labels: stepChannels.int32('the most probable cluster of each row', 'rows'),
}

const argmaxLabels = (q: Tensor): Tensor => argmax(q, 1) as Tensor

/**
 * Deep embedded clustering as an {@link Algorithm}: `pretrain` steps of reconstruction, then clustering steps with the
 * centres started by k-means (the best of ten) on the codes. Every step records the codes, so a run can be watched as the
 * clusters pull apart.
 *
 * @param x - The rows `[n, d]`, best on comparable scales.
 * @param options - The clusters, the encoder, the lengths of the two phases and the target.
 * @returns The algorithm.
 * @index algorithm Deep embedded clustering: reconstruction, then self-sharpening assignments.
 * @example
 * ```ts
 * import { deepEmbeddedClusteringAlgorithm } from 'omai-engine/cluster'
 * import { toFlat } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0, 0], [0.1, 0.2], [0.2, 0.1], [4, 4], [4.1, 4.2], [4.2, 4.1]]
 * const run = runAlgorithm(deepEmbeddedClusteringAlgorithm(x, { nClusters: 2, pretrain: 50, steps: 30 }), { maxSteps: 90 })
 * const labels = toFlat(run.state.labels!)
 * labels.map((c) => (c === labels[0] ? 'a' : 'b')).join('') // => 'aaabbb'
 * ```
 */
export function deepEmbeddedClusteringAlgorithm(
  x: TensorLike,
  options: DeepClusteringOptions,
): Algorithm<DeepClusteringState, keyof DeepClusteringChannels> {
  const who = 'deepEmbeddedClustering'
  const m = matrixView(x, who)
  const data = rowsTensor(m)
  const k = options.nClusters
  if (!(Number.isInteger(k) && k >= 1 && k <= m.n))
    throw new OmaiError('value', `${who}: nClusters must be in 1..${m.n}`)
  const widths = [m.d, ...(options.encoder ?? [32, 2])]
  if (widths.length < 2 || widths.some((w) => !(Number.isInteger(w) && w >= 1)))
    throw new OmaiError('value', `${who}: the encoder needs widths of 1 or more`)
  const pretrain = options.pretrain ?? 300
  const steps = options.steps ?? 200
  const interval = options.updateInterval ?? 10
  const gamma = options.gamma ?? 0
  const tol = options.tol ?? 0.001
  if (!(gamma >= 0)) throw new OmaiError('value', `${who}: gamma must not be negative`)
  if (!(Number.isInteger(interval) && interval >= 1))
    throw new OmaiError('value', `${who}: updateInterval must be 1 or more`)
  const target = (q: Tensor): Tensor => decTarget(q, { power: options.power ?? 2, balance: options.balance ?? true })
  const optimiser = adam({ learningRate: options.learningRate ?? 0.01 })
  const encode = (encoder: readonly Weights[]): Value => forward(encoder, data)
  const rebuild = (net: { readonly encoder: readonly Weights[]; readonly decoder: readonly Weights[] }): Value =>
    mean(square(sub(forward(net.decoder, encode(net.encoder)), data)))
  type Trainable = { encoder: DenseLayer[]; decoder?: DenseLayer[]; centres: Tensor }
  const trainable = (s: Pick<DeepClusteringState, 'encoder' | 'decoder'>, centres: Tensor): Trainable => ({
    encoder: [...s.encoder],
    ...(gamma > 0 ? { decoder: [...s.decoder] } : {}),
    centres,
  })

  /** The first clustering state: centres by k-means on the codes, the assignments and the first target. */
  const startClustering = (
    encoder: readonly DenseLayer[],
    decoder: readonly DenseLayer[],
    iter: number,
    seed: Key,
  ): DeepClusteringState => {
    const codes = encode(encoder) as Tensor
    let book = kmeansCodebook(codes, k, { key: foldIn(seed, 0) })
    for (let r = 1; r < 10; r++) {
      const other = kmeansCodebook(codes, k, { key: foldIn(seed, r) })
      if (other.inertia < book.inertia) book = other
    }
    const centres = book.centroids
    const assignments = studentT(codes, centres, 1) as Tensor
    const labels = argmaxLabels(assignments)
    return {
      phase: 'cluster',
      iter,
      encoder,
      decoder,
      centres,
      optimiser: optimiser.init(trainable({ encoder, decoder }, centres)),
      target: target(assignments),
      codes,
      assignments,
      labels,
      previous: labels,
      reconstruction: item(rebuild({ encoder, decoder })),
      clustering: item(divergence(target(assignments), assignments)),
      changed: 1,
      settled: false,
    }
  }

  return {
    name: 'deep-embedded-clustering',
    config: { n: m.n, d: m.d, k, encoder: widths.slice(1), pretrain, steps, gamma },
    schema: channels({
      metrics: {
        reconstruction: { description: deepClusteringChannels.reconstruction.description, direction: 'lower' },
        clustering: {
          description: deepClusteringChannels.clustering.description,
          direction: 'lower',
          quantity: 'objective',
        },
        changed: {
          description: deepClusteringChannels.changed.description,
          direction: 'lower',
          quantity: 'change',
        },
      },
      tensors: {
        codes: { role: 'state', description: deepClusteringChannels.codes.description, shape: ['n', 'e'] },
        centres: { role: 'param', description: deepClusteringChannels.centres.description, shape: ['k', 'e'] },
        assignments: {
          role: 'state',
          description: deepClusteringChannels.assignments.description,
          shape: ['n', 'k'],
        },
        target: { role: 'state', description: deepClusteringChannels.target.description, shape: ['n', 'k'] },
        labels: { role: 'state', description: deepClusteringChannels.labels.description, shape: ['n'] },
      },
    }),
    init: (draws) => {
      const seed = options.key ?? draws
      const encoder = initialLayers(widths, foldIn(seed, 1))
      const decoder = initialLayers([...widths].reverse(), foldIn(seed, 2))
      if (pretrain <= 0) return startClustering(encoder, decoder, 0, foldIn(seed, 3))
      return {
        phase: 'pretrain',
        iter: 0,
        encoder,
        decoder,
        centres: null,
        optimiser: optimiser.init({ encoder, decoder }),
        target: null,
        codes: encode(encoder) as Tensor,
        assignments: null,
        labels: null,
        previous: null,
        reconstruction: item(rebuild({ encoder, decoder })),
        clustering: 0,
        changed: 1,
        settled: false,
      }
    },
    step: (s, ctx) => {
      const iter = s.iter + 1
      if (s.phase === 'pretrain') {
        const params = { encoder: [...s.encoder], decoder: [...s.decoder] }
        const { grad } = valueAndGrad<typeof params>((p) => rebuild(p))(params)
        const move = optimiser.update(grad, s.optimiser as unknown[], params)
        const next = applyUpdates(params, move.updates) as typeof params
        if (iter >= pretrain) return startClustering(next.encoder, next.decoder, iter, options.key ?? ctx.key)
        return {
          ...s,
          iter,
          encoder: next.encoder,
          decoder: next.decoder,
          optimiser: move.state,
          codes: encode(next.encoder) as Tensor,
          reconstruction: item(rebuild(next)),
        }
      }
      // Recompute the target now and then, and see how many rows have moved since the last one.
      let { target: aim, previous, changed } = s
      const since = s.iter - pretrain
      if (since > 0 && since % interval === 0) {
        aim = target(s.assignments as Tensor)
        changed = item(mean(where(notEqual(s.labels as Tensor, previous as Tensor), 1, 0)))
        previous = s.labels
        if (changed <= tol) return { ...s, iter, target: aim, previous, changed, settled: true }
      }
      const params = trainable(s, s.centres as Tensor)
      const goal = aim as Tensor
      const { grad } = valueAndGrad<Trainable>((p) => {
        const fit = divergence(goal, studentT(encode(p.encoder), p.centres, 1))
        return p.decoder === undefined ? fit : add(fit, mul(rebuild({ encoder: p.encoder, decoder: p.decoder }), gamma))
      })(params)
      const move = optimiser.update(grad, s.optimiser as unknown[], params)
      const next = applyUpdates(params, move.updates) as Trainable
      const codes = encode(next.encoder) as Tensor
      const assignments = studentT(codes, next.centres, 1) as Tensor
      const decoder = next.decoder ?? s.decoder
      return {
        phase: 'cluster',
        iter,
        encoder: next.encoder,
        decoder,
        centres: next.centres,
        optimiser: move.state,
        target: aim,
        codes,
        assignments,
        labels: argmaxLabels(assignments),
        previous,
        reconstruction: item(rebuild({ encoder: next.encoder, decoder })),
        clustering: item(divergence(goal, assignments)),
        changed,
        settled: false,
      }
    },
    done: (s) =>
      divergedIfNotFinite(s.reconstruction + s.clustering) ??
      (s.settled
        ? 'converged'
        : s.phase === 'cluster' && s.iter >= Math.max(pretrain, 0) + steps
          ? 'completed'
          : undefined),
    reason: (_s, _t, status) =>
      status === 'converged'
        ? 'the assignments stopped changing between targets'
        : status === 'completed'
          ? 'the clustering steps ran out'
          : 'the errors are not finite',
    observe: (s): ObservationOf<DeepClusteringChannels> => {
      const state = (value: Tensor) => ({ role: 'state' as const, value, shape: [...value.shape] })
      return {
        metrics: {
          reconstruction: s.reconstruction,
          ...(s.phase === 'cluster' ? { clustering: s.clustering, changed: s.changed } : {}),
        },
        tensors: {
          codes: state(s.codes),
          ...(s.phase === 'cluster'
            ? {
                centres: { role: 'param' as const, value: s.centres as Tensor, shape: [k, widths.at(-1) as number] },
                assignments: state(s.assignments as Tensor),
                target: state(s.target as Tensor),
                labels: state(s.labels as Tensor),
              }
            : {}),
        },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as DeepClusteringState,
  }
}

/** The KL divergence of assignments from a target, averaged over the rows. */
function divergence(goal: Tensor, q: Value): Value {
  return mean(sum(mul(goal, sub(log(maximum(goal, 1e-300)), log(q))), 1))
}

/** Hyperparameters of {@link deepEmbeddedClustering}. */
export interface DeepClusteringHyper {
  readonly nClusters: number
  readonly encoder: readonly number[]
  readonly pretrain: number
  readonly steps: number
  readonly updateInterval: number
  readonly power: number
  readonly balance: boolean
  readonly gamma: number
  readonly learningRate: number
  readonly tol: number
  /** The randomness of the initial weights and of k-means. */
  readonly seed: number
}

/** The fitted parameters of {@link deepEmbeddedClustering}. */
export type DeepClusteringParams = {
  /** The encoder's weight matrices, layer by layer. */
  readonly weights: number[][][]
  readonly biases: number[][]
  /** The centres among the codes `[k, e]`. */
  readonly centres: number[][]
  readonly labels: number[]
  readonly reconstruction: number
  readonly clustering: number
}

/** The answers of a deep embedded clustering: the codes and soft assignments beside the labels. */
export type DeepClusteringAnswers = ClustererAnswers & {
  readonly proba: Tensor
  readonly transformed: Tensor
}

/** The verbs of a fitted {@link deepEmbeddedClustering}. */
export interface DeepClusteringVerbs {
  /** The most probable cluster of each row. */
  readonly predict: (x: TensorLike) => Tensor
  /** The soft assignments `[m, k]`. */
  readonly predictProba: (x: TensorLike) => Tensor
  /** The codes of new rows `[m, e]`. */
  readonly transform: (x: TensorLike) => Tensor
}

/** The fit channels of {@link deepEmbeddedClustering}. */
export interface DeepClusteringFitChannels {
  readonly 'solver/reconstruction': RealSteps
  readonly 'solver/clustering': RealSteps
  readonly 'solver/changed': RealSteps
  readonly 'solver/codes': TensorSteps
  readonly 'solver/centres': TensorSteps
  readonly 'solver/assignments': TensorSteps
  readonly 'solver/target': TensorSteps
  readonly 'solver/labels': TensorSteps<'int32'>
}

/** The predict channels of {@link deepEmbeddedClustering}. */
export interface DeepClusteringPredictChannels {
  readonly 'query/codes': Tensor<'float64'>
  readonly 'query/assignments': Tensor<'float64'>
}

const FIT: ChannelTable<DeepClusteringFitChannels> = {
  'solver/reconstruction': deepClusteringChannels.reconstruction,
  'solver/clustering': deepClusteringChannels.clustering,
  'solver/changed': deepClusteringChannels.changed,
  'solver/codes': deepClusteringChannels.codes,
  'solver/centres': deepClusteringChannels.centres,
  'solver/assignments': deepClusteringChannels.assignments,
  'solver/target': deepClusteringChannels.target,
  'solver/labels': deepClusteringChannels.labels,
}

const PREDICT: ChannelTable<DeepClusteringPredictChannels> = {
  'query/codes': onceChannel('the code of each query', valueTypes.float64(['queries', 'dimensions'])),
  'query/assignments': onceChannel('the soft assignments of each query', valueTypes.float64(['queries', 'clusters'])),
}

const layersOf = (p: DeepClusteringParams): DenseLayer[] =>
  p.weights.map((w, l) => ({
    w: asTensor(w, 'float64') as Tensor,
    b: asTensor(p.biases[l] ?? [], 'float64') as Tensor,
  }))

const deepChain =
  (p: DeepClusteringParams): Chain<DeepClusteringAnswers, DeepClusteringPredictChannels> =>
  (x, step) => {
    const d = p.weights[0]?.length ?? 0
    const rows = step('design', () => rowsTensor(matrixView(x, 'deepEmbeddedClustering.predict', { nFeatures: d })))
    const codes = step('query/codes', () => forward(layersOf(p), rows()) as Tensor<'float64'>)
    // A run stopped while still pretraining has no centres yet: no assignments, and every row in cluster 0.
    const soft = step('query/assignments', () =>
      p.centres.length === 0
        ? (zeros([codes().shape[0] as number, 0]) as Tensor<'float64'>)
        : (studentTAssignments(codes(), p.centres) as Tensor<'float64'>),
    )
    const predicted = step('predicted', () =>
      p.centres.length === 0
        ? (zeros([codes().shape[0] as number]) as Tensor)
        : (cast(argmaxLabels(soft()), 'float64') as Tensor),
    )
    return {
      answers: { predicted, proba: step('proba', () => soft()), transformed: step('transformed', () => codes()) },
      channels: { 'query/codes': codes, 'query/assignments': soft },
    }
  }

/** The estimator {@link deepEmbeddedClustering}. */
export type DeepClusteringEstimator = ObservableClusterer<
  DeepClusteringHyper,
  DeepClusteringState,
  DeepClusteringParams,
  DeepClusteringVerbs,
  DeepClusteringFitChannels,
  DeepClusteringPredictChannels,
  DeepClusteringAnswers
>

/**
 * Deep embedded clustering on the iterative base ({@link deepEmbeddedClusteringAlgorithm}): learns a code for the rows
 * in which the clusters are tight, and clusters there. New rows are encoded and assigned to the learned centres;
 * `transform` gives their codes. The codes, assignments and target of every step are channels.
 *
 * @index estimator Deep embedded clustering: a learned code with self-sharpening clusters.
 * @example
 * ```ts
 * import { deepEmbeddedClustering } from 'omai-engine/cluster'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0, 0], [0.1, 0.2], [0.2, 0.1], [4, 4], [4.1, 4.2], [4.2, 4.1]]
 * const fitted = deepEmbeddedClustering.with({ nClusters: 2, pretrain: 50, steps: 30 }).fit({ x })
 * const [a, b] = toFlat(fitted.predict([[0, 0.1], [4.1, 4]]))
 * a !== b // => true
 * ```
 */
export const deepEmbeddedClustering: DeepClusteringEstimator = observable<
  DeepClusteringHyper,
  DeepClusteringState,
  DeepClusteringParams,
  DeepClusteringVerbs,
  never,
  DeepClusteringAnswers,
  DeepClusteringFitChannels,
  DeepClusteringPredictChannels
>({
  name: 'cluster/deep-embedded-clustering',
  kind: 'clusterer',
  defaults: {
    nClusters: 3,
    encoder: [32, 2],
    pretrain: 300,
    steps: 200,
    updateInterval: 10,
    power: 2,
    balance: true,
    gamma: 0,
    learningRate: 0.01,
    tol: 0.001,
    seed: 0,
  },
  hyperSpace: (h) =>
    dict({
      nClusters: clusterCount(h.nClusters),
      power: real(1, Math.max(4, h.power), { default: h.power, label: 'sharpening of the target' }),
      gamma: real(0, Math.max(10, h.gamma), { default: h.gamma, label: 'weight of the reconstruction' }),
    }),
  algorithm: (data, h) =>
    deepEmbeddedClusteringAlgorithm(data.x, {
      nClusters: h.nClusters,
      encoder: h.encoder,
      pretrain: h.pretrain,
      steps: h.steps,
      updateInterval: h.updateInterval,
      power: h.power,
      balance: h.balance,
      gamma: h.gamma,
      learningRate: h.learningRate,
      tol: h.tol,
      key: keyOf(h.seed),
    }),
  maxSteps: (h) => h.pretrain + h.steps + 1,
  params: (s): DeepClusteringParams => ({
    weights: s.encoder.map((l) => toArray(l.w) as number[][]),
    biases: s.encoder.map((l) => toFlat(l.b)),
    centres: s.centres === null ? [] : (toArray(s.centres) as number[][]),
    labels: s.labels === null ? [] : toFlat(s.labels),
    reconstruction: s.reconstruction,
    clustering: s.clustering,
  }),
  channels: { fit: FIT, predict: PREDICT },
  chain: deepChain,
  verbs: (_p, _h, chain) => ({
    predict: (x) => chain(x).answers.predicted(),
    predictProba: (x) => chain(x).answers.proba(),
    transform: (x) => chain(x).answers.transformed(),
  }),
})
