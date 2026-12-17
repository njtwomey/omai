/**
 * Robust principal component analysis by principal component pursuit (Candès, Li, Ma and Wright 2011): a data matrix M
 * is split into a low-rank part L and a sparse part S by minimising the nuclear norm of L plus lambda times the
 * entrywise one-norm of S under M = L + S. A background that barely changes and a foreground of a few large entries
 * (a video's static scene and the people crossing it) come apart where ordinary PCA smears the foreground into every
 * component. The solver is an augmented Lagrangian method with a singular-value threshold step for L and a soft
 * threshold step for S, as a traced algorithm (one pass per step) and as an estimator.
 */

import { OmaiError } from '../base/index.ts'
import { matrixView, observable } from '../learn/index.ts'
import { linalg } from '../numerics/index.ts'
import { proxL1 } from '../optim/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  abs,
  add,
  div,
  expandDims,
  fromStorage,
  item,
  matmul,
  max,
  mul,
  norm,
  notEqual,
  relu,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from '../trace/index.ts'
import { contributionsOf } from './_chains.ts'
import {
  CONTRIBUTION_PREDICT,
  type ContributionPredictChannels,
  type ObservableTransformer,
  ROBUST_PCA_FIT,
  type RobustPcaAnswers,
  type RobustPcaFitChannels,
} from './channels.ts'

/** The two solvers: Candès' fixed penalty (ADMM) and the inexact augmented Lagrange multiplier method of Lin et al., which grows it. */
export type RobustPcaSolver = 'admm' | 'alm'

/** Options of {@link robustPcaAlgorithm}. */
export interface RobustPcaOptions {
  /** The weight of the sparse part (default 1 over the square root of the larger side, the value of the exact-recovery theorem). */
  readonly lambda?: number
  /** Stop when the residual of M - L - S falls below this fraction of the norm of M (default 1e-7), */
  readonly tol?: number
  /** and the penalty times the change of S falls below this fraction of it (default 100 times `tol`). */
  readonly dualTol?: number
  /** Balance the fixed penalty of `'admm'`: double it when the residual is over ten times the dual residual, halve it in the opposite case (default false). */
  readonly adaptiveRho?: boolean
  /** The solver (default `'alm'`). */
  readonly solver?: RobustPcaSolver
  /** The first penalty (default 1.25 over the largest singular value for `'alm'`, rows times columns over four times the one-norm for `'admm'`). */
  readonly mu?: number
  /** The growth of the penalty per step for `'alm'`, taken on the steps where the dual residual is within `dualTol` (default 1.5). */
  readonly rho?: number
}

/** The state of principal component pursuit after some steps. */
export interface RobustPcaState {
  /** The low-rank part. */
  readonly low: Tensor
  /** The sparse part. */
  readonly sparse: Tensor
  /** The Lagrange multiplier of M = L + S. */
  readonly dual: Tensor
  /** The penalty of the augmented Lagrangian. */
  readonly mu: number
  /** The rank of the low-rank part: the singular values left after the threshold. */
  readonly rank: number
  /** The nuclear norm of the low-rank part. */
  readonly nuclear: number
  /** The norm of M - L - S over the norm of M. */
  readonly residual: number
  /** The dual residual: the penalty times the norm of the change of S, over the norm of M. */
  readonly change: number
  /** The fraction of entries of the sparse part that are not zero. */
  readonly nonzero: number
  /** The objective: nuclear norm of L plus lambda times the one-norm of S. */
  readonly objective: number
  readonly iteration: number
}

/** What {@link robustPcaAlgorithm} writes. */
export interface RobustPcaChannels {
  readonly residual: RealSteps
  readonly change: RealSteps
  readonly rank: RealSteps
  readonly nonzero: RealSteps
  readonly objective: RealSteps
  readonly mu: RealSteps
  readonly low: TensorSteps<'float64'>
  readonly sparse: TensorSteps<'float64'>
}

/**
 * The channels of {@link robustPcaAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { robustPcaChannels } from 'omai-engine/decomposition'
 * Object.keys(robustPcaChannels).length // => 8
 * ```
 */
export const robustPcaChannels: ChannelTable<RobustPcaChannels> = {
  residual: stepChannels.real('the norm of M - L - S over the norm of M'),
  change: stepChannels.real('the penalty times the norm of the change of S, over the norm of M'),
  rank: stepChannels.real('the rank of the low-rank part'),
  nonzero: stepChannels.real('the fraction of entries of the sparse part that are not zero'),
  objective: stepChannels.real('the nuclear norm of L plus lambda times the one-norm of S', 'lower'),
  mu: stepChannels.real('the penalty of the augmented Lagrangian'),
  low: stepChannels.float64('the low-rank part', 'n', 'd'),
  sparse: stepChannels.float64('the sparse part', 'n', 'd'),
}

const schema = channels({
  metrics: {
    residual: { description: robustPcaChannels.residual.description, direction: 'lower', quantity: 'residual' },
    change: { description: robustPcaChannels.change.description, quantity: 'change' },
    rank: { description: robustPcaChannels.rank.description },
    nonzero: { description: robustPcaChannels.nonzero.description },
    objective: {
      description: robustPcaChannels.objective.description,
      direction: 'lower',
      quantity: 'objective',
    },
    mu: { description: robustPcaChannels.mu.description },
  },
  tensors: {
    low: { role: 'state', description: robustPcaChannels.low.description, shape: ['n', 'd'] },
    sparse: { role: 'state', description: robustPcaChannels.sparse.description, shape: ['n', 'd'] },
  },
})

/** Singular-value thresholding: the proximal point of t times the nuclear norm, with the rank left and the nuclear norm. */
function singularValueThreshold(x: Tensor, t: number): { low: Tensor; rank: number; nuclear: number } {
  const { u, s, vh } = linalg.svd(x)
  const kept = relu(sub(s, t)) as Tensor
  const low = matmul(mul(u, expandDims(kept, -2)), vh) as Tensor
  return { low, rank: Array.from(toFlat(kept)).filter((v) => v > 0).length, nuclear: item(sum(kept)) }
}

function matrixOf(x: TensorLike, who: string): Tensor {
  const m = matrixView(x, who, { minSamples: 1 })
  return fromStorage(m.data, [m.n, m.d], 'float64')
}

const frobenius = (t: Tensor): number => item(norm(t))

/**
 * Principal component pursuit as a traced {@link Algorithm}: each step thresholds the singular values of M - S + Y / mu
 * for the low-rank part, soft-thresholds M - L + Y / mu for the sparse part, adds the residual to the multiplier Y and
 * (for `'alm'`) grows the penalty mu once S has all but stopped moving, the rule of Lin, Chen and Ma's inexact ALM.
 * The run ends when both the residual of M - L - S and the dual residual mu ||S - S_before|| are small against the norm
 * of M: the residual alone can vanish at a feasible point that is not the minimiser.
 *
 * @param x - The data matrix M, `[n, d]`.
 * @param options - `lambda`, `tol`, `dualTol`, `solver`, `mu`, `rho` and `adaptiveRho`.
 * @returns The algorithm; the state holds both parts, the rank and the sparsity, which the tape records per step.
 * @throws OmaiError with code `value` for a non-positive `lambda`, `tol` or `mu`.
 * @example
 * ```ts
 * import { robustPcaAlgorithm } from 'omai-engine/decomposition'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[1, 2, 3], [2, 4, 6], [3, 6, 9], [4, 8, 12]]
 * runAlgorithm(robustPcaAlgorithm(x), { maxSteps: 200 }).state.rank // => 1
 * ```
 */
export function robustPcaAlgorithm(
  x: TensorLike,
  options: RobustPcaOptions = {},
): Algorithm<RobustPcaState, keyof RobustPcaChannels> {
  const m = matrixOf(x, 'robustPca')
  const [rows, cols] = m.shape as [number, number]
  const lambda = options.lambda ?? 1 / Math.sqrt(Math.max(rows, cols))
  const tol = options.tol ?? 1e-7
  const solver = options.solver ?? 'alm'
  const rho = options.rho ?? 1.5
  const dualTol = options.dualTol ?? 100 * tol
  const adaptive = solver === 'admm' && (options.adaptiveRho ?? false)
  if (!(lambda > 0)) throw new OmaiError('value', `robustPca: lambda must be positive, got ${lambda}`)
  if (!(tol > 0)) throw new OmaiError('value', `robustPca: tol must be positive, got ${tol}`)
  const scale = frobenius(m)
  const spectral = item(max(linalg.svdvals(m)))
  const peak = item(max(abs(m)))
  const oneNorm = item(sum(abs(m)))
  const mu0 = options.mu ?? (solver === 'alm' ? 1.25 / spectral : (rows * cols) / (4 * oneNorm))
  if (!(mu0 > 0) && scale > 0) throw new OmaiError('value', `robustPca: mu must be positive, got ${mu0}`)
  const muCap = mu0 * 1e7
  return {
    name: 'robust-pca',
    config: { lambda, tol, dualTol, solver, rho, mu: mu0, adaptiveRho: adaptive },
    schema,
    init: () => ({
      low: zeros([rows, cols]) as Tensor,
      sparse: zeros([rows, cols]) as Tensor,
      dual: (solver === 'alm' && scale > 0 ? div(m, Math.max(spectral, peak / lambda)) : zeros([rows, cols])) as Tensor,
      mu: mu0,
      rank: 0,
      nuclear: 0,
      residual: scale > 0 ? 1 : 0,
      change: scale > 0 ? 1 : 0,
      nonzero: 0,
      objective: 0,
      iteration: 0,
    }),
    step: (s) => {
      if (scale === 0) return { ...s, residual: 0, change: 0, iteration: s.iteration + 1 }
      const inverse = 1 / s.mu
      const { low, rank, nuclear } = singularValueThreshold(
        add(sub(m, s.sparse), mul(s.dual, inverse)) as Tensor,
        inverse,
      )
      const sparse = proxL1(add(sub(m, low), mul(s.dual, inverse)), lambda * inverse) as Tensor
      const gap = sub(sub(m, low), sparse) as Tensor
      const dual = add(s.dual, mul(gap, s.mu)) as Tensor
      const residual = frobenius(gap) / scale
      const change = (s.mu * frobenius(sub(sparse, s.sparse) as Tensor)) / scale
      let mu = s.mu
      if (solver === 'alm' && change <= dualTol) mu = Math.min(rho * s.mu, muCap)
      else if (adaptive && residual > 10 * change) mu = 2 * s.mu
      else if (adaptive && change > 10 * residual) mu = s.mu / 2
      return {
        low,
        sparse,
        dual,
        mu,
        rank,
        nuclear,
        residual,
        change,
        nonzero: item(sum(notEqual(sparse, 0))) / (rows * cols),
        objective: nuclear + lambda * item(sum(abs(sparse))),
        iteration: s.iteration + 1,
      }
    },
    done: (s) =>
      s.residual <= tol && s.change <= dualTol ? 'converged' : Number.isFinite(s.residual) ? undefined : 'diverged',
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the residual and the change of the sparse part are within tolerance', s.residual, tol)
        : undefined,
    observe: (s): ObservationOf<RobustPcaChannels> => ({
      metrics: {
        residual: s.residual,
        change: s.change,
        rank: s.rank,
        nonzero: s.nonzero,
        objective: s.objective,
        mu: s.mu,
      },
      tensors: { low: { role: 'state', value: s.low }, sparse: { role: 'state', value: s.sparse } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as RobustPcaState,
  }
}

/** The hyperparameters of {@link robustPca}. */
export interface RobustPcaHyper {
  /** The weight of the sparse part (`null`: 1 over the square root of the larger side). */
  readonly lambda: number | null
  /** The relative residual at which the fit stops. */
  readonly tol: number
  /** The most steps of a fit. */
  readonly maxIter: number
  /** `'alm'` grows the penalty and converges in tens of steps; `'admm'` keeps Candès' fixed penalty. */
  readonly solver: RobustPcaSolver
}

/** The fitted parameters of {@link robustPca}: the two parts of the training matrix and how the fit ended. */
export type RobustPcaParams = {
  readonly low: number[][]
  readonly sparse: number[][]
  /** The right singular vectors of the low-rank part, `[rank, d]`: the row space new rows are projected on. */
  readonly components: number[][]
  readonly rank: number
  readonly lambda: number
  readonly iterations: number
  readonly converged: boolean
  readonly residual: number
}

/** The verbs of a fitted principal component pursuit. */
export interface RobustPcaVerbs {
  /** The coordinates of rows in the row space of the low-rank part, `[m, rank]`. */
  readonly transform: (x: TensorLike) => Tensor
  /** The rows back from their coordinates: the low-rank reconstruction. */
  readonly inverseTransform: (z: TensorLike) => Tensor
  /** The projection of rows on the row space of the low-rank part, without the sparse part they carried. */
  readonly lowRank: (x: TensorLike) => Tensor
  /** What a row has beyond its projection: the part the low-rank rows cannot explain, the plain difference. */
  readonly sparsePart: (x: TensorLike) => Tensor
  readonly nFeaturesIn: number
  readonly featureNamesOut: (input?: readonly string[]) => string[]
}

/** The axes of the low-rank part `[rank, features]`. */
function subspaceOf(p: RobustPcaParams): Tensor {
  return (p.components.length === 0 ? zeros([0, p.low[0]?.length ?? 0]) : tensor(p.components)) as Tensor
}

function paramsOf(s: RobustPcaState, h: RobustPcaHyper, rows: number, cols: number): RobustPcaParams {
  const lambda = h.lambda ?? 1 / Math.sqrt(Math.max(rows, cols))
  const components = s.rank === 0 ? [] : (toArray(linalg.svd(s.low).vh) as number[][]).slice(0, s.rank)
  return {
    low: toArray(s.low) as number[][],
    sparse: toArray(s.sparse) as number[][],
    components,
    rank: s.rank,
    lambda,
    iterations: s.iteration,
    converged: s.residual <= h.tol && s.change <= 100 * h.tol,
    residual: s.residual,
  }
}

/**
 * Robust PCA by principal component pursuit on the iterative base (Candès et al. 2011): the training matrix is split
 * into a low-rank part and a sparse part, which the fitted parameters hold with the rank, the iterations and whether
 * the residual fell below `tol`. The pursuit is transductive: the parts belong to the training rows. For new rows the
 * verbs project on the row space of the low-rank part. A session shows the rank settling and the sparse part
 * filling in step by step.
 *
 * @index estimator Robust PCA: low-rank plus sparse split of a matrix by principal component pursuit.
 * @example
 * ```ts
 * import { robustPca } from 'omai-engine/decomposition'
 * const x = [[1, 2, 3], [2, 4, 6], [3, 6, 9], [4, 8, 12]]
 * robustPca.with({ solver: 'alm' }).fit({ x }).params.rank // => 1
 * ```
 */
export const robustPca: ObservableTransformer<
  RobustPcaHyper,
  RobustPcaState,
  RobustPcaParams,
  RobustPcaVerbs,
  RobustPcaFitChannels,
  ContributionPredictChannels,
  RobustPcaAnswers
> = observable<
  RobustPcaHyper,
  RobustPcaState,
  RobustPcaParams,
  RobustPcaVerbs,
  never,
  RobustPcaAnswers,
  RobustPcaFitChannels,
  ContributionPredictChannels
>({
  name: 'decomposition/robust-pca',
  kind: 'transformer',
  defaults: { lambda: null, tol: 1e-7, maxIter: 500, solver: 'alm' },
  hyperSpace: (h) =>
    dict({
      ...(h.lambda === null ? {} : { lambda: real(1e-3, 10, { default: h.lambda, log: true, label: 'lambda' }) }),
      tol: real(1e-10, 1e-3, { default: h.tol, log: true, label: 'tolerance' }),
      maxIter: int(1, 5000, { default: h.maxIter, label: 'most steps' }),
      solver: choice(['alm', 'admm'] as const, { default: h.solver, label: 'solver' }),
    }),
  algorithm: (data, h) =>
    robustPcaAlgorithm(data.x, {
      ...(h.lambda === null ? {} : { lambda: h.lambda }),
      tol: h.tol,
      solver: h.solver,
    }),
  maxSteps: (h) => h.maxIter,
  params: (s, data, h) => {
    const m = matrixView(data.x, 'robustPca')
    return paramsOf(s, h, m.n, m.d)
  },
  channels: { fit: ROBUST_PCA_FIT, predict: CONTRIBUTION_PREDICT },
  chain: (p) => {
    const d = p.low[0]?.length ?? 0
    const vt = subspaceOf(p)
    return (x, step) => {
      const rows = step('design', () => matrixOf(x, 'robustPca') as Tensor)
      const transformed = step('transformed', () => matmul(rows(), swapaxes(vt, 0, 1)) as Tensor)
      const lowRank = step('lowRank', () => matmul(transformed(), vt) as Tensor)
      return {
        answers: { transformed, lowRank, sparsePart: step('sparsePart', () => sub(rows(), lowRank()) as Tensor) },
        channels: {
          // The projection checks the width of the rows, which the broadcast below would let through.
          'query/contributions': step('query/contributions', () => {
            transformed()
            return contributionsOf(rows(), p.components, d)
          }),
        },
      }
    }
  },
  verbs: (p, _h, chain) => {
    const d = p.low[0]?.length ?? 0
    const vt = subspaceOf(p)
    return {
      transform: (x) => chain(x).answers.transformed(),
      inverseTransform: (z) => matmul(z, vt) as Tensor,
      lowRank: (x) => chain(x).answers.lowRank(),
      sparsePart: (x) => chain(x).answers.sparsePart(),
      nFeaturesIn: d,
      featureNamesOut: () => p.components.map((_, i) => `robustpca${i}`),
    }
  },
})
