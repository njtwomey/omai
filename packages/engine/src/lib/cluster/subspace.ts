/**
 * Sparse subspace clustering (Elhamifar and Vidal 2013): points lying near a few lines or planes through the data are
 * each written as a sparse combination of the others, which picks points of the same subspace, and spectral clustering
 * of the graph of those coefficients finds the subspaces. The coefficients are found jointly by ADMM, one iteration per
 * step, so they can be watched becoming sparse.
 */

import { OmaiError } from '../base/index.ts'
import { type ClustererAnswers, matrixView, observable } from '../learn/index.ts'
import { cholesky, choSolve } from '../numerics/linalg/index.ts'
import { proxL1 } from '../optim/index.ts'
import { type Key, key as keyOf, split, uniform } from '../random/index.ts'
import { bool, dict, int, real } from '../space/index.ts'
import {
  add,
  asTensor,
  eye,
  fromStorage,
  matmul,
  mul,
  ones,
  sub,
  swapaxes,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { nearestChain, predictVerbs } from './_chains.ts'
import { clusterCount } from './_support.ts'
import {
  type NearestPredictChannels,
  nearestPredict,
  type ReferenceClusterer,
  SUBSPACE_FIT,
  type SubspaceFitChannels,
} from './channels.ts'
import { initialCentres, lloydAlgorithm } from './kmeans.ts'
import { spectralClusteringEmbedding } from './spectral.ts'

/** Options of {@link sparseSubspaceAlgorithm}. */
export interface SparseSubspaceOptions {
  /** The fidelity `lambda = alpha / mu`, where `mu` is the least of the rows' largest inner products (default 20). */
  readonly alpha?: number
  /** The fidelity itself, in place of `alpha`. */
  readonly lambda?: number
  /** Coefficients of each row sum to one, for subspaces that miss the origin (default false). */
  readonly affine?: boolean
  /** Scale every row to unit length first (default true). */
  readonly normalise?: boolean
  /** The ADMM penalty (default `alpha`). */
  readonly rho?: number
  /** The largest residual that ends the run (default 2e-4). */
  readonly tol?: number
}

/** The state of {@link sparseSubspaceAlgorithm}; the matrices are `[n, n]`, flat, a column per row represented. */
export interface SubspaceClusteringState {
  readonly a: number[]
  /** The sparse coefficients, `c[j n + i]` the weight of row j in representing row i. */
  readonly c: number[]
  readonly dual: number[]
  readonly affineDual: number[]
  /** `||C||_1 + lambda / 2 ||X - C' X||^2`. */
  readonly objective: number
  /** The largest `|A - C|` (and `|sum of a column - 1|` when affine). */
  readonly primalResidual: number
  /** The largest change of `A` in the step. */
  readonly dualResidual: number
  /** Coefficients that are not zero. */
  readonly nonzeros: number
  /** The seed of the k-means on the embedding. */
  readonly seed: number
}

/** What {@link sparseSubspaceAlgorithm} writes. */
export interface SparseSubspaceChannels {
  readonly objective: RealSteps
  readonly primalResidual: RealSteps
  readonly dualResidual: RealSteps
  readonly nonzeros: CountSteps
  readonly coefficients: TensorSteps<'float64'>
}

/**
 * The channels of {@link sparseSubspaceAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { sparseSubspaceChannels } from 'omai-engine/cluster'
 * Object.keys(sparseSubspaceChannels)[0] // => 'objective'
 * ```
 */
export const sparseSubspaceChannels: ChannelTable<SparseSubspaceChannels> = {
  objective: stepChannels.real(
    'the l1 norm of the coefficients plus the weighted squared reconstruction error',
    'lower',
  ),
  primalResidual: stepChannels.real('how far the two copies of the coefficients are apart', 'lower'),
  dualResidual: stepChannels.real('the largest change of a coefficient in this step', 'lower'),
  nonzeros: stepChannels.integer('coefficients that are not zero', 'lower'),
  coefficients: stepChannels.float64('the weight of each row (row) in representing each row (column)', 'n', 'n'),
}

/** The data as a `[n, d]` tensor, each row scaled to unit length when asked. */
function prepared(x: TensorLike, normalise: boolean): { readonly n: number; readonly d: number; readonly y: Tensor } {
  const m = matrixView(x, 'sparseSubspaceClustering', { minSamples: 3 })
  const data = Float64Array.from(m.data)
  if (normalise)
    for (let i = 0; i < m.n; i++) {
      let sq = 0
      for (let j = 0; j < m.d; j++) sq += (data[i * m.d + j] as number) ** 2
      const scale = sq > 0 ? 1 / Math.sqrt(sq) : 1
      for (let j = 0; j < m.d; j++) data[i * m.d + j] = (data[i * m.d + j] as number) * scale
    }
  return { n: m.n, d: m.d, y: fromStorage(data, [m.n, m.d], 'float64') }
}

/**
 * The joint sparse coding of sparse subspace clustering as a traced {@link Algorithm} (ADMM): it minimises
 * `||C||_1 + lambda / 2 ||X - C' X||^2` with no row representing itself, and with each row's coefficients summing to
 * one when `affine`.
 *
 * @param x - Rows `[n, d]`.
 * @param options - The fidelity, the affine constraint, the scaling and the stopping rule.
 * @returns The algorithm.
 * @index algorithm Sparse self-representation of points by ADMM.
 * @example
 * ```ts
 * import { sparseSubspaceAlgorithm } from 'omai-engine/cluster'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // Two points on each of two lines through the origin.
 * const x = [[1, 0], [2, 0], [0, 1], [0, 3]]
 * const c = runAlgorithm(sparseSubspaceAlgorithm(x, { lambda: 20 }), { maxSteps: 500 }).state.c
 * [c[1 * 4 + 0] > 0.9, Math.abs(c[2 * 4 + 0]) < 1e-3] // => [true, true]
 * ```
 */
export function sparseSubspaceAlgorithm(
  x: TensorLike,
  options: SparseSubspaceOptions = {},
): Algorithm<SubspaceClusteringState, keyof SparseSubspaceChannels> {
  const who = 'sparseSubspaceClustering'
  const { n, d, y } = prepared(x, options.normalise ?? true)
  const affine = options.affine ?? false
  const tol = options.tol ?? 2e-4
  const alpha = options.alpha ?? 20
  const gram = matmul(y, swapaxes(y, 0, 1)) as Value
  let lambda = options.lambda
  if (lambda === undefined) {
    const g = toFlat(gram)
    let mu = Number.POSITIVE_INFINITY
    for (let i = 0; i < n; i++) {
      let most = 0
      for (let j = 0; j < n; j++) if (j !== i) most = Math.max(most, Math.abs(g[i * n + j] as number))
      mu = Math.min(mu, most)
    }
    if (!(mu > 0))
      throw new OmaiError('value', `${who}: a row is orthogonal to all the others, so give lambda rather than alpha`)
    lambda = alpha / mu
  }
  const rho = options.rho ?? alpha
  if (!(lambda > 0 && rho > 0)) throw new OmaiError('value', `${who}: lambda and rho must be positive`)
  const fidelity = lambda
  const square = (values: ArrayLike<number>): Tensor => fromStorage(Float64Array.from(values), [n, n], 'float64')
  const unit = asTensor(ones([n, n]))
  const system = add(add(mul(gram, fidelity), mul(eye(n), rho)), affine ? mul(unit, rho) : mul(unit, 0))
  // Rows so large that their products overflow cannot be factorised: such a run ends at once, as diverged.
  const factor = toFlat(system).every(Number.isFinite) ? cholesky(system) : undefined
  const zeros = (): number[] => new Array<number>(n * n).fill(0)
  const identity = toFlat(eye(n))

  const objective = (c: readonly number[]): number => {
    const rebuilt = toFlat(matmul(swapaxes(square(c), 0, 1), y))
    const data = toFlat(y)
    let sq = 0
    for (let i = 0; i < n * d; i++) sq += ((data[i] as number) - (rebuilt[i] as number)) ** 2
    let l1 = 0
    for (const v of c) l1 += Math.abs(v)
    return l1 + (fidelity / 2) * sq
  }

  return {
    name: 'sparse-subspace',
    config: { n, d, lambda, rho, affine, tol },
    schema: channels({
      metrics: {
        objective: {
          description: sparseSubspaceChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        primalResidual: {
          description: sparseSubspaceChannels.primalResidual.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
        dualResidual: {
          description: sparseSubspaceChannels.dualResidual.description,
          direction: 'lower',
          quantity: 'change',
        },
        nonzeros: { description: sparseSubspaceChannels.nonzeros.description, direction: 'lower' },
      },
      tensors: {
        coefficients: {
          role: 'state',
          description: sparseSubspaceChannels.coefficients.description,
          shape: ['n', 'n'],
        },
      },
    }),
    init: (draws) => ({
      a: zeros(),
      c: zeros(),
      dual: zeros(),
      affineDual: new Array<number>(n).fill(0),
      objective: factor === undefined ? Number.POSITIVE_INFINITY : objective(zeros()),
      primalResidual: Number.POSITIVE_INFINITY,
      dualResidual: Number.POSITIVE_INFINITY,
      nonzeros: 0,
      seed: Math.floor((toFlat(uniform(draws, [1]))[0] as number) * 2 ** 31),
    }),
    step: (s) => {
      // A: the least-squares half. C: soft thresholding with a zero diagonal. Then the dual steps.
      let rhs = sub(add(mul(gram, fidelity), mul(square(s.c), rho)), square(s.dual))
      if (affine) {
        const shift = square(Array.from({ length: n * n }, (_, p) => rho - (s.affineDual[p % n] as number)))
        rhs = add(rhs, shift)
      }
      const a = choSolve(factor as Value, rhs)
      const shrunk = toFlat(proxL1(add(a, mul(square(s.dual), 1 / rho)), 1 / rho))
      const c = Array.from(shrunk, (v, p) => ((identity[p] as number) === 1 ? 0 : v))
      const av = toFlat(a)
      const dual = Array.from(s.dual, (v, p) => v + rho * ((av[p] as number) - (c[p] as number)))
      let primal = 0
      let change = 0
      for (let p = 0; p < n * n; p++) {
        primal = Math.max(primal, Math.abs((av[p] as number) - (c[p] as number)))
        change = Math.max(change, Math.abs((av[p] as number) - (s.a[p] as number)))
      }
      const affineDual = [...s.affineDual]
      if (affine)
        for (let j = 0; j < n; j++) {
          let total = 0
          for (let i = 0; i < n; i++) total += av[i * n + j] as number
          affineDual[j] = (affineDual[j] as number) + rho * (total - 1)
          primal = Math.max(primal, Math.abs(total - 1))
        }
      let nonzeros = 0
      for (const v of c) if (v !== 0) nonzeros++
      return {
        a: Array.from(av),
        c,
        dual,
        affineDual,
        objective: objective(c),
        primalResidual: primal,
        dualResidual: change,
        nonzeros,
        seed: s.seed,
      }
    },
    done: (s) =>
      divergedIfNotFinite(s.objective) ?? (s.primalResidual <= tol && s.dualResidual <= tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? `the residuals fell to ${Math.max(s.primalResidual, s.dualResidual).toExponential(1)}`
        : undefined,
    observe: (s): ObservationOf<SparseSubspaceChannels> => ({
      metrics: {
        objective: s.objective,
        nonzeros: s.nonzeros,
        ...(Number.isFinite(s.primalResidual)
          ? { primalResidual: s.primalResidual, dualResidual: s.dualResidual }
          : {}),
      },
      tensors: { coefficients: { role: 'state', value: s.c, shape: [n, n] } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as SubspaceClusteringState,
  }
}

/** The affinity of the coefficient graph: each column scaled by its largest magnitude, then `|C| + |C'|`. */
function affinityOf(c: readonly number[], n: number): number[] {
  const scaled = new Array<number>(n * n).fill(0)
  for (let i = 0; i < n; i++) {
    let most = 0
    for (let j = 0; j < n; j++) most = Math.max(most, Math.abs(c[j * n + i] as number))
    if (most > 0) for (let j = 0; j < n; j++) scaled[j * n + i] = Math.abs(c[j * n + i] as number) / most
  }
  return scaled.map((v, p) => v + (scaled[(p % n) * n + Math.floor(p / n)] as number))
}

/** Spectral clustering of an affinity: the best of ten k-means runs on its embedding. */
function partition(affinity: number[], n: number, k: number, draws: Key): number[] {
  // Before the first step the graph has no edges: everything is one cluster.
  if (affinity.every((v) => v === 0)) return new Array<number>(n).fill(0)
  // A row with no edge yet would divide by a zero degree; a vanishing weight to all keeps the embedding finite.
  const isolated = Array.from({ length: n }, (_, i) => affinity.slice(i * n, (i + 1) * n).every((v) => v === 0))
  const joined = affinity.map((v, p) => (isolated[Math.floor(p / n)] || isolated[p % n] ? v + 1e-10 : v))
  const { rows } = spectralClusteringEmbedding(joined, { nClusters: k, affinity: 'precomputed' })
  let best: { inertia: number; labels: number[] } | undefined
  for (const start of split(draws, 10)) {
    const run = runAlgorithm(lloydAlgorithm(rows, initialCentres(rows, k, 'k-means++', start)), { maxSteps: 100 })
    if (best === undefined || run.state.inertia < best.inertia) best = run.state
  }
  return (best as { labels: number[] }).labels
}

/** Hyperparameters of {@link sparseSubspaceClustering}. */
export interface SparseSubspaceHyper {
  readonly nClusters: number
  readonly alpha: number
  readonly affine: boolean
  readonly normalise: boolean
  readonly tol: number
  readonly maxIter: number
}

/** A fitted sparse subspace clustering. */
export type SparseSubspaceParams = {
  readonly labels: number[]
  /** `[n, n]`: row i holds the weights that write row i from the others. */
  readonly coefficients: number[][]
  /** The graph that is clustered, `[n, n]`. */
  readonly affinity: number[][]
  /** The training rows: a new row takes its nearest row's label. */
  readonly data: number[][]
}

/** The verbs of a fitted sparse subspace clustering. */
export interface SparseSubspaceVerbs {
  readonly predict: (x: TensorLike) => Tensor
}

/**
 * Sparse subspace clustering (Elhamifar and Vidal 2013) on the iterative base: one ADMM iteration per step, then
 * spectral clustering of `|C| + |C'|`. It separates points by the subspace they lie in, including subspaces that cross,
 * where distances between points say nothing. There is no out-of-sample extension: `predict` gives a new row the label
 * of its nearest training row.
 *
 * @index estimator Sparse subspace clustering of points near lines and planes.
 * @example
 * ```ts
 * import { sparseSubspaceClustering } from 'omai-engine/cluster'
 * // Three points on each of two lines that cross at the origin.
 * const x = [[1, 0], [2, 0], [-1, 0], [0, 1], [0, 3], [0, -2]]
 * const f = sparseSubspaceClustering.with({ nClusters: 2 }).fit({ x })
 * new Set(f.params.labels.slice(0, 3)).size // => 1
 * f.params.labels[0] !== f.params.labels[3] // => true
 * ```
 */
export const sparseSubspaceClustering: ReferenceClusterer<
  SparseSubspaceHyper,
  SubspaceClusteringState,
  SparseSubspaceParams,
  SparseSubspaceVerbs,
  SubspaceFitChannels
> = observable<
  SparseSubspaceHyper,
  SubspaceClusteringState,
  SparseSubspaceParams,
  SparseSubspaceVerbs,
  never,
  ClustererAnswers,
  SubspaceFitChannels,
  NearestPredictChannels
>({
  name: 'cluster/sparse-subspace',
  kind: 'clusterer',
  defaults: { nClusters: 2, alpha: 20, affine: false, normalise: true, tol: 2e-4, maxIter: 300 },
  hyperSpace: (h) =>
    dict({
      nClusters: clusterCount(h.nClusters),
      alpha: real(1.01, 1000, { log: true, default: h.alpha, label: 'fidelity' }),
      affine: bool({ default: h.affine }),
      maxIter: int(1, 10_000, { default: h.maxIter, label: 'iterations' }),
    }),
  algorithm: (data, h) =>
    sparseSubspaceAlgorithm(data.x, { alpha: h.alpha, affine: h.affine, normalise: h.normalise, tol: h.tol }),
  maxSteps: (h) => h.maxIter,
  params: (s, data, h) => {
    const m = matrixView(data.x, 'sparseSubspaceClustering')
    const n = m.n
    const affinity = affinityOf(s.c, n)
    const rowsOfSquare = (values: (i: number, j: number) => number): number[][] =>
      Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => values(i, j)))
    return {
      labels: partition(affinity, n, h.nClusters, keyOf(s.seed)),
      coefficients: rowsOfSquare((i, j) => s.c[j * n + i] as number),
      affinity: rowsOfSquare((i, j) => affinity[i * n + j] as number),
      data: Array.from({ length: n }, (_, i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d))),
    }
  },
  channels: { fit: SUBSPACE_FIT, predict: nearestPredict('training row') },
  chain: (p) => nearestChain(p.data, p.labels, Number.POSITIVE_INFINITY, 'euclidean', p.data[0]?.length ?? 0),
  verbs: (_p, _h, chain) => predictVerbs(chain),
})
