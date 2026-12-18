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
  abs,
  add,
  all,
  div,
  equal,
  eye,
  greater,
  isfinite,
  item,
  logicalOr,
  matmul,
  max,
  min,
  mul,
  notEqual,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  toArray,
  toFlat,
  where,
  zeros,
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
import { clusterCount, rowsTensor } from './_support.ts'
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

/** The state of {@link sparseSubspaceAlgorithm}; the matrices are `[n, n]`, a column per row represented. */
export interface SubspaceClusteringState {
  readonly a: Tensor
  /** The sparse coefficients, `c[j, i]` the weight of row j in representing row i. */
  readonly c: Tensor
  readonly dual: Tensor
  /** `[n]`: the multipliers of the columns summing to one. */
  readonly affineDual: Tensor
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
  const rows = rowsTensor(m)
  if (!normalise) return { n: m.n, d: m.d, y: rows }
  const squares = sum(square(rows), 1)
  const scale = where(greater(squares, 0), div(1, sqrt(squares)), 1)
  return { n: m.n, d: m.d, y: mul(rows, reshape(scale, [m.n, 1])) as Tensor }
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
 * import { toFlat } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // Two points on each of two lines through the origin.
 * const x = [[1, 0], [2, 0], [0, 1], [0, 3]]
 * const c = toFlat(runAlgorithm(sparseSubspaceAlgorithm(x, { lambda: 20 }), { maxSteps: 500 }).state.c)
 * // The first row is written from the second, on its own line, and not from the third.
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
  const gram = matmul(y, swapaxes(y, 0, 1))
  const diagonal = equal(eye(n), 1)
  let lambda = options.lambda
  if (lambda === undefined) {
    const mu = item(min(max(where(diagonal, 0, abs(gram)), 1)))
    if (!(mu > 0))
      throw new OmaiError('value', `${who}: a row is orthogonal to all the others, so give lambda rather than alpha`)
    lambda = alpha / mu
  }
  const rho = options.rho ?? alpha
  if (!(lambda > 0 && rho > 0)) throw new OmaiError('value', `${who}: lambda and rho must be positive`)
  const fidelity = lambda
  const system = add(add(mul(gram, fidelity), mul(eye(n), rho)), affine ? rho : 0)
  // Rows so large that their products overflow cannot be factorised: such a run ends at once, as diverged.
  const factor = item(all(isfinite(system))) ? cholesky(system) : undefined
  const square2d = (): Tensor => zeros([n, n])

  const objective = (c: Tensor): number => {
    const rebuilt = matmul(swapaxes(c, 0, 1), y)
    return item(sum(abs(c))) + (fidelity / 2) * item(sum(square(sub(y, rebuilt))))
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
      a: square2d(),
      c: square2d(),
      dual: square2d(),
      affineDual: zeros([n]),
      objective: factor === undefined ? Number.POSITIVE_INFINITY : objective(square2d()),
      primalResidual: Number.POSITIVE_INFINITY,
      dualResidual: Number.POSITIVE_INFINITY,
      nonzeros: 0,
      seed: Math.floor(item(uniform(draws, [1])) * 2 ** 31),
    }),
    step: (s) => {
      // A: the least-squares half. C: soft thresholding with a zero diagonal. Then the dual steps.
      let rhs = sub(add(mul(gram, fidelity), mul(s.c, rho)), s.dual)
      // The vector broadcasts along the last axis, so column j is shifted by its own multiplier.
      if (affine) rhs = add(rhs, sub(rho, s.affineDual))
      const a = choSolve(factor as Tensor, rhs) as Tensor
      const c = where(diagonal, 0, proxL1(add(a, mul(s.dual, 1 / rho)), 1 / rho)) as Tensor
      const gap = sub(a, c)
      const dual = add(s.dual, mul(gap, rho)) as Tensor
      let primal = item(max(abs(gap)))
      let affineDual = s.affineDual
      if (affine) {
        const excess = sub(sum(a, 0), 1)
        affineDual = add(s.affineDual, mul(excess, rho)) as Tensor
        primal = Math.max(primal, item(max(abs(excess))))
      }
      return {
        a,
        c,
        dual,
        affineDual,
        objective: objective(c),
        primalResidual: primal,
        dualResidual: item(max(abs(sub(a, s.a)))),
        nonzeros: item(sum(where(notEqual(c, 0), 1, 0))),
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
function affinityOf(c: Tensor): Tensor {
  const magnitude = abs(c)
  const largest = max(magnitude, 0)
  const scaled = div(magnitude, where(greater(largest, 0), largest, 1))
  return add(scaled, swapaxes(scaled, 0, 1)) as Tensor
}

/** Spectral clustering of an affinity: the best of ten k-means runs on its embedding. */
function partition(affinity: Tensor, n: number, k: number, draws: Key): number[] {
  // Before the first step the graph has no edges: everything is one cluster.
  if (item(max(affinity)) === 0) return toFlat(zeros([n], { dtype: 'int32' }))
  // A row with no edge yet would divide by a zero degree; a vanishing weight to all keeps the embedding finite.
  const isolated = equal(max(affinity, 1), 0)
  const either = logicalOr(reshape(isolated, [n, 1]), reshape(isolated, [1, n]))
  const joined = where(either, add(affinity, 1e-10), affinity)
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
    const affinity = affinityOf(s.c)
    return {
      labels: partition(affinity, m.n, h.nClusters, keyOf(s.seed)),
      // Fitted parameters are plain JSON, so the matrices are written out here.
      coefficients: toArray(swapaxes(s.c, 0, 1)) as number[][],
      affinity: toArray(affinity) as number[][],
      data: toArray(rowsTensor(m)) as number[][],
    }
  },
  channels: { fit: SUBSPACE_FIT, predict: nearestPredict('training row') },
  chain: (p) => nearestChain(p.data, p.labels, Number.POSITIVE_INFINITY, 'euclidean', p.data[0]?.length ?? 0),
  verbs: (_p, _h, chain) => predictVerbs(chain),
})
