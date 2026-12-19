/**
 * The Dirichlet process mixture of Gaussians, sampled by collapsed Gibbs (Neal 2000, algorithm 3): the number of
 * clusters is not set in advance. The weights and the clusters' means and covariances are integrated out under a normal
 * inverse-Wishart prior, so that a sweep only moves each row to a cluster: an existing one in proportion to its size
 * times the Student t predictive of its rows, or a new one in proportion to `alpha` times that of the prior.
 */

import { OmaiError } from '../base/index.ts'
import { type Chain, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import type { LearnData } from '../estimator/estimator.ts'
import { labelTensor } from '../estimator/labels.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { cholesky, solveTriangular } from '../numerics/linalg/index.ts'
import { lgamma } from '../numerics/special/index.ts'
import { categorical, foldIn, type Key, permutation } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  argmax,
  argsort,
  asTensor,
  bincount,
  cumsum,
  diag,
  diagonal,
  div,
  item,
  log,
  log1p,
  logsumexp,
  matmul,
  max,
  mean,
  min,
  mul,
  reshape,
  sliceAxis,
  softmax,
  split,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toArray,
  toFlat,
  transpose,
  unstack,
  variance,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type RealSteps,
  scalar,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { MIXTURE_PREDICT, type MixturePredictChannels } from './channels.ts'
import type { MixtureAnswers } from './estimators.ts'

/** A normal inverse-Wishart prior on a cluster's mean and covariance. */
export interface NormalInverseWishart {
  /** The prior mean of a cluster's mean `[d]`. */
  readonly mean: Tensor
  /** How many rows that guess is worth. */
  readonly kappa: number
  /** The degrees of freedom of the inverse Wishart, above `d - 1`. */
  readonly dof: number
  /** Its scale `[d, d]`: the expected covariance is `scale / (dof - d - 1)`. */
  readonly scale: Tensor
}

/**
 * A weak prior scaled to some rows: clusters centred anywhere the data are, each expected to spread over a share
 * `spread` of the variance of every feature.
 *
 * @param x - Rows `[n, d]`.
 * @param options - `spread` (default 0.1), `kappa` (default 0.1) and `dof` (default `d + 2`).
 * @returns The prior.
 * @example
 * ```ts
 * import { dpMixturePrior } from 'omai-engine/mixture'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(dpMixturePrior([[0], [2]], { spread: 0.5 }).scale) // => [[0.5]]
 * ```
 */
export function dpMixturePrior(
  x: TensorLike,
  options: { readonly spread?: number; readonly kappa?: number; readonly dof?: number } = {},
): NormalInverseWishart {
  const rows = asTensor(x, 'float64')
  const d = rows.shape[1] ?? 1
  const spread = options.spread ?? 0.1
  const kappa = options.kappa ?? 0.1
  const dof = options.dof ?? d + 2
  if (!(spread > 0 && kappa > 0 && dof > d - 1))
    throw new OmaiError('value', 'dpMixturePrior: spread and kappa must be positive and dof above d - 1')
  const each = variance(rows, 0) as Tensor
  // A constant feature has no variance of its own to take a share of.
  const scale = diag(add(mul(each, spread * Math.max(dof - d - 1, 1)), 1e-12) as Tensor)
  return { mean: mean(rows, 0) as Tensor, kappa, dof, scale }
}

/** The Student t predictive of a cluster. */
interface Predictive {
  readonly loc: Tensor
  readonly chol: Tensor
  /** The log of its normalising constant. */
  readonly logNorm: number
  readonly df: number
}

/** A cluster as its sufficient statistics, with rows measured from the prior mean. */
interface Cluster {
  readonly n: number
  readonly sum: Tensor
  readonly outer: Tensor
  readonly predictive: Predictive
}

const logGamma = (a: number): number => item(lgamma(a) as Tensor)

/** The posterior's scale matrix `Psi_n` and mean `m_n` (from the prior mean). */
function posterior(n: number, total: Tensor, outer: Tensor, prior: NormalInverseWishart) {
  const kappa = prior.kappa + n
  const at = div(total, kappa) as Tensor
  const d = at.shape[0] ?? 1
  const psi = sub(add(prior.scale, outer), mul(matmul(reshape(at, [d, 1]), reshape(at, [1, d])), kappa)) as Tensor
  return { kappa, dof: prior.dof + n, at, psi }
}

function cluster(n: number, total: Tensor, outer: Tensor, prior: NormalInverseWishart): Cluster {
  const { kappa, dof, at, psi } = posterior(n, total, outer, prior)
  const d = at.shape[0] ?? 1
  const df = dof - d + 1
  const chol = cholesky(mul(psi, (kappa + 1) / (kappa * df)), { symmetrise: true }) as Tensor
  const logNorm =
    logGamma((df + d) / 2) -
    logGamma(df / 2) -
    (d / 2) * Math.log(df * Math.PI) -
    item(sum(log(diagonal(chol))) as Tensor)
  return { n, sum: total, outer, predictive: { loc: at, chol, logNorm, df } }
}

/** A cluster with a row (measured from the prior mean) added (`sign` 1) or taken away (-1). */
function moved(c: Cluster, row: Tensor, sign: 1 | -1, prior: NormalInverseWishart): Cluster {
  const d = row.shape[0] ?? 1
  const square_ = matmul(reshape(row, [d, 1]), reshape(row, [1, d])) as Tensor
  return cluster(c.n + sign, add(c.sum, mul(row, sign)) as Tensor, add(c.outer, mul(square_, sign)) as Tensor, prior)
}

const empty = (prior: NormalInverseWishart): Cluster => {
  const d = prior.mean.shape[0] ?? 1
  return cluster(0, zeros([d]), zeros([d, d]), prior)
}

/** The log predictive density of one row under each of several clusters `[k]`. */
function underEach(row: Tensor, clusters: readonly Cluster[]): Tensor {
  const d = row.shape[0] ?? 1
  const k = clusters.length
  const locs = stack(clusters.map((c) => c.predictive.loc)) as Tensor
  const chols = stack(clusters.map((c) => c.predictive.chol)) as Tensor
  const df = asTensor(
    clusters.map((c) => c.predictive.df),
    'float64',
  )
  const z = solveTriangular(chols, reshape(sub(row, locs), [k, d, 1]), { lower: true })
  const quad = sum(square(z), [1, 2])
  const logNorm = asTensor(
    clusters.map((c) => c.predictive.logNorm),
    'float64',
  )
  return sub(logNorm, mul(mul(add(df, d), 0.5), log1p(div(quad, df)))) as Tensor
}

/** The log predictive density of many rows (measured from the prior mean) under one cluster `[m]`. */
function underOne(rows: Tensor, p: Predictive): Tensor {
  const d = rows.shape[1] ?? 1
  const z = solveTriangular(p.chol, transpose(sub(rows, p.loc)), { lower: true })
  const quad = sum(square(z), 0)
  return sub(p.logNorm, mul(log1p(div(quad, p.df)), (p.df + d) / 2)) as Tensor
}

/** The clusters of a partition of the rows (measured from the prior mean), in the order of the labels. */
function clustersOf(rows: Tensor, labels: readonly number[], prior: NormalInverseWishart): Cluster[] {
  if (labels.length === 0) return []
  const named = asTensor(labels, 'int32')
  const k = item(max(named) as Tensor) + 1
  const counts = bincount(named, k)
  const sizes = toArray(counts) as number[]
  if (item(min(named) as Tensor) < 0 || sizes.some((size) => size === 0))
    throw new OmaiError('value', 'dpMixture: labels must run from 0 with no gap')
  // The rows of each cluster side by side, each in the order it came.
  const sorted = take(rows, argsort(named), 0) as Tensor
  const cuts = toArray(sliceAxis(cumsum(counts), 0, 0, k - 1)) as number[]
  return split(sorted, cuts).map((own, j) =>
    cluster(
      sizes[j] as number,
      sum(own, 0) as Tensor,
      matmul(transpose(own as Tensor), own as Tensor) as Tensor,
      prior,
    ),
  )
}

/** The log determinant of a symmetric positive-definite matrix. */
const logDeterminant = (a: Tensor): number =>
  2 * item(sum(log(diagonal(cholesky(a, { symmetrise: true }) as Tensor))) as Tensor)

/**
 * The log of the joint density of rows and a partition of them into clusters: the Chinese restaurant process's
 * probability of the partition times each cluster's marginal likelihood.
 *
 * @param x - Rows `[n, d]`.
 * @param labels - The cluster of each row, numbered from 0 with no gap.
 * @param prior - The prior of a cluster.
 * @param alpha - The concentration of the process.
 * @returns `log p(x, labels)`.
 * @index function Log joint of rows and a partition under a Dirichlet process mixture.
 * @example
 * ```ts
 * import { dpMixtureLogJoint, dpMixturePrior } from 'omai-engine/mixture'
 * const x = [[0], [0.1], [5], [5.1]]
 * const prior = dpMixturePrior(x)
 * dpMixtureLogJoint(x, [0, 0, 1, 1], prior, 1) > dpMixtureLogJoint(x, [0, 0, 0, 0], prior, 1) // => true
 * ```
 */
export function dpMixtureLogJoint(
  x: TensorLike,
  labels: readonly number[],
  prior: NormalInverseWishart,
  alpha: number,
): number {
  const rows = sub(asTensor(x, 'float64'), prior.mean) as Tensor
  return logJointOf(clustersOf(rows, labels, prior), prior, alpha)
}

function logJointOf(clusters: readonly Cluster[], prior: NormalInverseWishart, alpha: number): number {
  const d = prior.mean.shape[0] ?? 1
  const n = clusters.reduce((a, c) => a + c.n, 0)
  const prior0 = (prior.dof / 2) * logDeterminant(prior.scale)
  return clusters.reduce(
    (total, c) => {
      const post = posterior(c.n, c.sum, c.outer, prior)
      let gammas = 0
      for (let j = 0; j < d; j++) gammas += logGamma((post.dof - j) / 2) - logGamma((prior.dof - j) / 2)
      return (
        total +
        Math.log(alpha) +
        logGamma(c.n) -
        ((c.n * d) / 2) * Math.log(Math.PI) +
        gammas +
        prior0 -
        (post.dof / 2) * logDeterminant(post.psi) +
        (d / 2) * Math.log(prior.kappa / post.kappa)
      )
    },
    logGamma(alpha) - logGamma(alpha + n),
  )
}

const samplerSchema = channels({
  metrics: {
    'dp/clusters': { description: 'the number of clusters after the sweep' },
    'dp/logJoint': {
      description: 'log joint of the rows and the partition',
      direction: 'higher',
      quantity: 'objective',
    },
  },
  tensors: { 'dp/labels': { role: 'output', description: 'the cluster of each row', shape: ['rows'] } },
})

/** A state of the sampler: a partition of the rows. */
export interface DpMixtureState {
  /** The cluster of each row, numbered from 0. */
  readonly labels: readonly number[]
  /** `log p(x, labels)`. */
  readonly logJoint: number
  /** The number of clusters after each sweep so far, the starting partition first. */
  readonly counts: readonly number[]
  /** The most probable partition visited, and its log joint. */
  readonly best: { readonly labels: readonly number[]; readonly logJoint: number }
}

/** Draw a cluster for a row from those there are and a new one; the row's own statistics are not among them. */
function draw(row: Tensor, clusters: readonly Cluster[], fresh: Cluster, alpha: number, key: Key): number {
  const weights = asTensor([...clusters.map((c) => Math.log(c.n)), Math.log(alpha)], 'float64')
  const logits = add(weights, underEach(row, [...clusters, fresh])) as Tensor
  return item(categorical(key, logits, [], { logits: true }) as Tensor)
}

/**
 * Collapsed Gibbs sampling of a Dirichlet process mixture of Gaussians: a step is one sweep over the rows in a random
 * order. It starts from a partition made by seating the rows one at a time. It logs `dp/clusters`, `dp/logJoint` and
 * `dp/labels`.
 *
 * @param x - Rows `[n, d]`.
 * @param options - `alpha`, the concentration (default 1), and the `prior` (default `dpMixturePrior(x)`).
 * @returns The algorithm.
 * @index algorithm Collapsed Gibbs sampler of a Dirichlet process Gaussian mixture.
 * @example
 * ```ts
 * import { dpMixtureAlgorithm } from 'omai-engine/mixture'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [0.1], [0.2], [9], [9.1], [9.2]]
 * const run = runAlgorithm(dpMixtureAlgorithm(x), { maxSteps: 20 })
 * run.state.best.labels // => [0, 0, 0, 1, 1, 1]
 * ```
 */
export function dpMixtureAlgorithm(
  x: TensorLike,
  options: { readonly alpha?: number; readonly prior?: NormalInverseWishart } = {},
): Algorithm<DpMixtureState> {
  const data = asTensor(x, 'float64')
  const n = data.shape[0] ?? 0
  if (data.shape.length !== 2 || n < 1) throw new OmaiError('shape', 'dpMixtureAlgorithm: rows must be [n, d]')
  const alpha = options.alpha ?? 1
  if (!(alpha > 0)) throw new OmaiError('value', `dpMixtureAlgorithm: alpha must be positive, got ${alpha}`)
  const prior = options.prior ?? dpMixturePrior(data)
  const centred = sub(data, prior.mean) as Tensor
  const rows = unstack(centred, 0) as Tensor[]
  const fresh = empty(prior)
  /** The partition with its clusters numbered in the order their first rows come. */
  const numbered = (labels: readonly number[]): number[] => {
    const names = new Map<number, number>()
    return labels.map((l) => {
      if (!names.has(l)) names.set(l, names.size)
      return names.get(l) as number
    })
  }
  const state = (labels: readonly number[], before?: DpMixtureState): DpMixtureState => {
    const own = numbered(labels)
    const clusters = clustersOf(centred, own, prior)
    const logJoint = logJointOf(clusters, prior, alpha)
    const best = before !== undefined && before.best.logJoint >= logJoint ? before.best : { labels: own, logJoint }
    return { labels: own, logJoint, counts: [...(before?.counts ?? []), clusters.length], best }
  }
  return {
    name: 'dirichlet-process-gibbs',
    schema: samplerSchema,
    config: { alpha, rows: n },
    init: (key) => {
      const clusters: Cluster[] = []
      const labels = rows.map((row, i) => {
        const k = draw(row, clusters, fresh, alpha, foldIn(key, i))
        clusters[k] = moved(clusters[k] ?? fresh, row, 1, prior)
        return k
      })
      return state(labels)
    },
    step: (s, ctx) => {
      const labels = [...s.labels]
      const clusters = clustersOf(centred, labels, prior)
      const order = toFlat(permutation(foldIn(ctx.key, 0), n))
      for (const i of order) {
        const row = rows[i] as Tensor
        const from = labels[i] as number
        const home = clusters[from] as Cluster
        const left = home.n === 1 ? undefined : moved(home, row, -1, prior)
        if (left === undefined) {
          clusters.splice(from, 1)
          for (let j = 0; j < n; j++) if ((labels[j] as number) > from) labels[j] = (labels[j] as number) - 1
        } else clusters[from] = left
        const to = draw(row, clusters, fresh, alpha, foldIn(ctx.key, i + 1))
        labels[i] = to
        // Back where it was: the cluster is as it was, with nothing to work out again.
        if (left !== undefined && to === from) clusters[from] = home
        else clusters[to] = moved(clusters[to] ?? fresh, row, 1, prior)
      }
      const next = state(labels, s)
      if (ctx.wants('dp/clusters')) ctx.log('dp/clusters', next.counts.at(-1) as number)
      if (ctx.wants('dp/logJoint')) ctx.log('dp/logJoint', next.logJoint)
      if (ctx.wants('dp/labels')) ctx.log('dp/labels', asTensor([...next.labels], 'int32'))
      return next
    },
  }
}

/** What a fit of the Dirichlet process mixture can report sweep by sweep. */
export interface DpMixtureFitChannels {
  /** The number of clusters after the sweep. */
  readonly 'dp/clusters': RealSteps
  /** `log p(x, labels)` of the partition after the sweep. */
  readonly 'dp/logJoint': RealSteps
  /** The cluster of each row after the sweep `[rows]`. */
  readonly 'dp/labels': TensorSteps<'int32'>
}

/** The fit channels of {@link dirichletProcessMixture}. */
export const DP_MIXTURE_FIT: ChannelTable<DpMixtureFitChannels> = {
  'dp/clusters': stepChannels.real('the number of clusters after the sweep'),
  'dp/logJoint': stepChannels.real('log joint of the rows and the partition', 'higher'),
  'dp/labels': stepChannels.int32('the cluster of each row', 'rows'),
}

/** The hyperparameters of {@link dirichletProcessMixture}. */
export interface DpMixtureHyper {
  /** The concentration of the Dirichlet process: larger expects more clusters (default 0.5). */
  readonly alpha: number
  /** Gibbs sweeps over the rows (default 100). */
  readonly sweeps: number
  /** The share of each feature's variance that a cluster is expected to spread over (default 0.1). */
  readonly spread: number
  /** How many rows the prior mean of a cluster is worth (default 0.1). */
  readonly kappa: number
}

/** The defaults of {@link dirichletProcessMixture}. */
export const DP_MIXTURE_DEFAULTS: DpMixtureHyper = { alpha: 0.5, sweeps: 100, spread: 0.1, kappa: 0.1 }

/** A fitted Dirichlet process mixture as data: the most probable partition visited, by what each cluster adds up to. */
export type DpMixtureParams = {
  readonly alpha: number
  readonly prior: { readonly mean: number[]; readonly kappa: number; readonly dof: number; readonly scale: number[][] }
  /** The rows in each cluster, and the sums and outer products of its rows from the prior mean. */
  readonly sizes: number[]
  readonly sums: number[][]
  readonly outers: number[][][]
  readonly labels: number[]
  /** The share of the second half of the sweeps with `k` clusters, for `k = 0, 1, ...`. */
  readonly clusterShares: number[]
}

/** What a fitted Dirichlet process mixture does. */
export interface DpMixtureVerbs {
  /** The cluster of the fitted partition that each row is most probably of `[m]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The probabilities of each row's cluster `[m, k + 1]`, the last column a cluster not yet seen. */
  readonly predictProba: (x: TensorLike) => Tensor
  /** The log predictive density of each row `[m]`. */
  readonly scoreSamples: (x: TensorLike) => Tensor
  /** The mean log predictive density of the rows. */
  readonly score: (data: LearnData) => number
  /** The cluster of each fitted row. */
  readonly labels: readonly number[]
  readonly nClusters: number
  /** The share of the rows in each cluster `[k]`. */
  readonly weights: Tensor
  /** The posterior mean of each cluster `[k, d]`. */
  readonly means: Tensor
  /** The posterior expected covariance of each cluster `[k, d, d]`. */
  readonly covariances: Tensor
  /** The posterior probability of `k` clusters, `k = 0, 1, ...`, as the share of the later sweeps. */
  readonly clusterShares: readonly number[]
}

const nested = (t: Tensor): number[][] => toArray(t) as number[][]

/** The prior and the clusters of fitted parameters. */
function restore(p: DpMixtureParams): { prior: NormalInverseWishart; clusters: Cluster[] } {
  const prior = {
    mean: asTensor(p.prior.mean, 'float64') as Tensor,
    kappa: p.prior.kappa,
    dof: p.prior.dof,
    scale: asTensor(p.prior.scale, 'float64') as Tensor,
  }
  const clusters = p.sizes.map((n, k) =>
    cluster(
      n,
      asTensor(p.sums[k] as number[], 'float64') as Tensor,
      asTensor(p.outers[k] as number[][], 'float64') as Tensor,
      prior,
    ),
  )
  return { prior, clusters }
}

function chainOf(p: DpMixtureParams): Chain<MixtureAnswers, MixturePredictChannels> {
  const { prior, clusters } = restore(p)
  const total = p.labels.length + p.alpha
  const all = [...clusters, empty(prior)]
  const sizes = [...p.sizes, p.alpha]
  return (x, step) => {
    const joint = step('logJoint', () => {
      const rows = sub(asTensor(x, 'float64'), prior.mean) as Tensor
      const columns = all.map(
        (c, k) => add(underOne(rows, c.predictive), Math.log((sizes[k] as number) / total)) as Tensor,
      )
      return stack(columns, 1) as Tensor<'float64'>
    })
    const logDensity = step('logDensity', () => logsumexp(joint(), 1) as Tensor)
    return {
      answers: {
        predicted: step('predicted', () => labelTensor(argmax(sliceAxis(joint(), 1, 0, clusters.length), 1)) as Tensor),
        proba: step('proba', () => softmax(joint(), 1) as Tensor),
        logDensity,
      },
      channels: { 'query/logJoint': joint },
    }
  }
}

/** {@link dirichletProcessMixture} with typed observables. */
export type DpMixtureEstimator = ObservableEstimator<
  DpMixtureHyper,
  DpMixtureState,
  DpMixtureParams,
  DpMixtureVerbs,
  string,
  MixtureAnswers,
  DpMixtureFitChannels,
  MixturePredictChannels
>

const priorOf = (x: TensorLike, h: DpMixtureHyper): NormalInverseWishart =>
  dpMixturePrior(x, { spread: h.spread, kappa: h.kappa })

/**
 * A mixture of Gaussians whose number of clusters is inferred: the Dirichlet process mixture, sampled by collapsed
 * Gibbs. `fit` returns the most probable partition visited (`labels`, `nClusters`, `means`, `covariances`), and the
 * share of the later sweeps at each number of clusters (`clusterShares`), which tends to sit a little above the truth:
 * the process gives small extra clusters some probability (Miller and Harrison 2013).
 *
 * @param hyper - Changes to {@link DP_MIXTURE_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Dirichlet process Gaussian mixture by collapsed Gibbs; clusters inferred.
 * @example
 * ```ts
 * import { dirichletProcessMixture } from 'omai-engine/mixture'
 * const x = [[0], [0.1], [0.2], [9], [9.1], [9.2]]
 * const fitted = dirichletProcessMixture({ sweeps: 20 }).fit({ x })
 * fitted.nClusters // => 2
 * ```
 */
export const dirichletProcessMixture: EstimatorFactory<DpMixtureEstimator> = estimatorFactory(
  observable<
    DpMixtureHyper,
    DpMixtureState,
    DpMixtureParams,
    DpMixtureVerbs,
    string,
    MixtureAnswers,
    DpMixtureFitChannels,
    MixturePredictChannels
  >({
    name: 'mixture/dirichlet-process',
    kind: 'clusterer',
    channels: { fit: DP_MIXTURE_FIT, predict: MIXTURE_PREDICT },
    defaults: DP_MIXTURE_DEFAULTS,
    hyperSpace: (h) =>
      dict({
        alpha: real(1e-3, 100, { log: true, default: h.alpha, label: 'concentration' }),
        sweeps: int(1, 10_000, { default: h.sweeps, label: 'sweeps' }),
        spread: real(1e-3, 10, { log: true, default: h.spread, label: 'cluster spread' }),
        kappa: real(1e-3, 100, { log: true, default: h.kappa, label: 'mean strength' }),
      }),
    algorithm: (data, h) => dpMixtureAlgorithm(data.x, { alpha: h.alpha, prior: priorOf(data.x, h) }),
    maxSteps: (h) => h.sweeps,
    contract: () => ({
      'dp/logJoint': scalar({
        description: 'log joint of the rows and the partition',
        quantity: 'objective',
        direction: 'higher',
      }),
    }),
    params: (s, data, h) => {
      const prior = priorOf(data.x, h)
      const centred = sub(asTensor(data.x, 'float64'), prior.mean) as Tensor
      const clusters = clustersOf(centred, s.best.labels, prior)
      const later = s.counts.slice(Math.floor(s.counts.length / 2))
      const most = later.reduce((a, b) => Math.max(a, b), 0)
      return {
        alpha: h.alpha,
        prior: {
          mean: Array.from(toFlat(prior.mean)),
          kappa: prior.kappa,
          dof: prior.dof,
          scale: nested(prior.scale),
        },
        sizes: clusters.map((c) => c.n),
        sums: clusters.map((c) => Array.from(toFlat(c.sum))),
        outers: clusters.map((c) => nested(c.outer)),
        labels: [...s.best.labels],
        clusterShares: toArray(div(bincount(asTensor(later, 'int32'), most + 1), later.length)) as number[],
      }
    },
    chain: (p) => chainOf(p),
    verbs: (p, _h, chain) => {
      const { prior, clusters } = restore(p)
      const d = p.prior.mean.length
      const posts = clusters.map((c) => posterior(c.n, c.sum, c.outer, prior))
      const scoreSamples = (x: TensorLike): Tensor => chain(x).answers.logDensity()
      return {
        predict: (x: TensorLike): Tensor => chain(x).answers.predicted(),
        predictProba: (x: TensorLike): Tensor => chain(x).answers.proba(),
        scoreSamples,
        score: (data: LearnData): number => item(mean(scoreSamples(data.x)) as Tensor),
        labels: p.labels,
        nClusters: p.sizes.length,
        weights: div(asTensor(p.sizes, 'float64'), p.labels.length) as Tensor,
        means: stack(posts.map((q) => add(q.at, prior.mean) as Tensor)) as Tensor,
        covariances: stack(posts.map((q) => div(q.psi, Math.max(q.dof - d - 1, 1)) as Tensor)) as Tensor,
        clusterShares: p.clusterShares,
      }
    },
  }),
  { alpha: 'number', sweeps: 'number', spread: 'number', kappa: 'number' },
)
