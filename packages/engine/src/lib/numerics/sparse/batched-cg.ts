/**
 * Conjugate gradients on a block of right-hand sides at once, which also returns the Lanczos tridiagonal matrix each
 * column's iteration implies (modified batched conjugate gradients, Gardner et al. 2018), and stochastic Lanczos
 * quadrature that turns those tridiagonals into a log-determinant estimate. One pass of matrix products against the
 * block then gives the solves and the log-determinant of a symmetric positive-definite operator that is only available
 * through its product, which is how Gaussian-process marginal likelihoods are computed without a Cholesky factor.
 */

import { maxOf, OmaiError } from '../../base/index.ts'
import {
  add,
  asTensor,
  div,
  fromStorage,
  greater,
  item,
  log,
  matmul,
  maximum,
  mul,
  sliceAxis,
  sqrt,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../../trace/index.ts'
import { type TraceOptions, tracingOf } from '../_trace.ts'
import { eigh } from '../linalg/eigh.ts'

/** The matrix as its product with a block of columns: a function `[n, t] -> [n, t]`, or a dense matrix. */
export type BlockOperator = TensorLike | ((block: Tensor) => Tensor)

/** Options of {@link batchedCg}. */
export interface BatchedCgOptions {
  /** A column stops when its residual norm is below this fraction of its right-hand side's norm (default 1e-6). */
  readonly rtol?: number
  /** The most iterations (default the size of the system, capped at 1000). */
  readonly maxIterations?: number
  /** The preconditioner: a function that applies the inverse of an approximation of the matrix to a block (default none). */
  readonly preconditioner?: (block: Tensor) => Tensor
}

/** The tridiagonal matrix of the Lanczos process of one column, from the coefficients of conjugate gradients. */
export interface LanczosTridiagonal {
  readonly diagonal: number[]
  readonly offDiagonal: number[]
}

/** The result of {@link batchedCg}. */
export interface BatchedCgResult {
  /** The solutions, `[n, t]`. */
  readonly x: Tensor
  /** The iterations run (the most any column needed). */
  readonly iterations: number
  /** Whether every column reached the tolerance. */
  readonly converged: boolean
  /** The final residual norm of each column. */
  readonly residualNorms: number[]
  /** The Lanczos tridiagonal of each column, over the iterations it was active. */
  readonly lanczos: LanczosTridiagonal[]
  /** The squared norm of each right-hand side under the preconditioner, b' M^-1 b: the weight of the column in the quadrature. */
  readonly startNorms: number[]
}

const columnSums = (a: Value): Tensor => sum(a, 0) as Tensor

/** The state of {@link batchedCgAlgorithm}. */
export interface BatchedCgState {
  readonly x: Tensor
  readonly r: Tensor
  readonly d: Tensor
  /** r' M^-1 r of each column. */
  readonly rz: Tensor
  /** 1 for a column still iterating, 0 for one that has reached its tolerance. */
  readonly active: Tensor
  /** The step length of each column at each iteration (0 for a frozen column). */
  readonly alphaLog: readonly (readonly number[])[]
  /** The direction coefficient of each column at each iteration. */
  readonly betaLog: readonly (readonly number[])[]
  readonly startNorms: readonly number[]
  /** The largest residual norm over its column's tolerance. */
  readonly residual: number
  readonly iteration: number
}

/** What {@link batchedCgAlgorithm} writes. */
export interface BatchedCgChannels {
  readonly residual: RealSteps
  readonly active: CountSteps
  readonly x: TensorSteps<'float64'>
}

/**
 * The channels of {@link batchedCgAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { batchedCgChannels } from 'omai-engine/numerics/sparse'
 * Object.keys(batchedCgChannels) // => ['residual', 'active', 'x']
 * ```
 */
export const batchedCgChannels: ChannelTable<BatchedCgChannels> = {
  residual: stepChannels.real("the largest residual norm of a column over that column's tolerance"),
  active: stepChannels.integer('the number of columns that have not reached their tolerance'),
  x: stepChannels.float64('the current solutions', 'n', 't'),
}

const schema = channels({
  metrics: {
    residual: { description: batchedCgChannels.residual.description, direction: 'lower', quantity: 'residual' },
    active: { description: batchedCgChannels.active.description },
  },
  tensors: {
    x: { role: 'state', description: batchedCgChannels.x.description, shape: ['n', 't'] },
  },
})

/**
 * Preconditioned conjugate gradients on every column of a block of right-hand sides together, one product of the matrix
 * with the whole block per iteration, as a traced algorithm (one iteration per step). The Lanczos tridiagonal of each
 * column is recorded from the step lengths and direction coefficients (the diagonal is 1 / alpha_j + beta_(j-1) /
 * alpha_(j-1), the off-diagonal sqrt(beta_j) / alpha_j). A column that has converged is frozen while the others go on.
 *
 * @param a - A symmetric positive-definite matrix, or a function applying it to a block `[n, t]`.
 * @param b - Right-hand sides `[n, t]`.
 * @param options - Tolerance and preconditioner (the iteration cap is the run's `maxSteps`).
 * @returns The algorithm.
 * @throws OmaiError with code `shape` when `b` is not a matrix or the operator's size does not match.
 * @example
 * ```ts
 * import { batchedCgAlgorithm } from 'omai-engine/numerics/sparse'
 * batchedCgAlgorithm([[4, 1], [1, 3]], [[1], [2]]).name // => 'batched-cg'
 * ```
 */
export function batchedCgAlgorithm(
  a: BlockOperator,
  b: TensorLike,
  options: Pick<BatchedCgOptions, 'rtol' | 'preconditioner'> = {},
): Algorithm<BatchedCgState, keyof BatchedCgChannels> {
  const rhs = asTensor(b) as Tensor
  if (rhs.shape.length !== 2) throw new OmaiError('shape', `batchedCg: b must be [n, t], got [${rhs.shape.join(', ')}]`)
  const [n, t] = rhs.shape as [number, number]
  const apply: (block: Tensor) => Tensor =
    typeof a === 'function'
      ? a
      : (() => {
          const m = asTensor(a) as Tensor
          if (m.shape.length !== 2 || m.shape[0] !== n || m.shape[1] !== n)
            throw new OmaiError('shape', `batchedCg: the matrix must be [${n}, ${n}], got [${m.shape.join(', ')}]`)
          return (block: Tensor): Tensor => matmul(m, block) as Tensor
        })()
  const precondition = options.preconditioner ?? ((r: Tensor): Tensor => r)
  const rtol = options.rtol ?? 1e-6
  const target = mul(sqrt(columnSums(mul(rhs, rhs))), rtol) as Tensor
  const targetValues = toFlat(target)
  const worst = (r: Tensor): number => {
    const norms = toFlat(sqrt(columnSums(mul(r, r))))
    return maxOf(Array.from(norms, (v, c) => (v === 0 ? 0 : v / Math.max(targetValues[c] as number, 1e-300))))
  }
  const stillActive = (r: Tensor): Tensor => greater(sqrt(columnSums(mul(r, r))), target) as Tensor
  return {
    name: 'batched-cg',
    config: { rtol, size: [n, t] },
    schema,
    init: () => {
      const z = precondition(rhs)
      const rz = columnSums(mul(rhs, z))
      return {
        x: zeros([n, t]) as Tensor,
        r: rhs,
        d: z,
        rz,
        active: stillActive(rhs),
        alphaLog: [],
        betaLog: [],
        startNorms: Array.from(toFlat(rz)),
        residual: worst(rhs),
        iteration: 0,
      }
    },
    step: (s) => {
      const ad = apply(s.d)
      const curvature = columnSums(mul(s.d, ad))
      const step = where(s.active, div(s.rz, maximum(curvature, 1e-300)), 0) as Tensor
      const x = add(s.x, mul(s.d, step)) as Tensor
      const r = sub(s.r, mul(ad, step)) as Tensor
      const z = precondition(r)
      const next = columnSums(mul(r, z))
      const beta = where(s.active, div(next, maximum(s.rz, 1e-300)), 0) as Tensor
      return {
        x,
        r,
        d: add(z, mul(s.d, beta)) as Tensor,
        rz: next,
        active: mul(stillActive(r), s.active) as Tensor,
        alphaLog: [...s.alphaLog, Array.from(toFlat(step))],
        betaLog: [...s.betaLog, Array.from(toFlat(beta))],
        startNorms: s.startNorms,
        residual: worst(r),
        iteration: s.iteration + 1,
      }
    },
    done: (s) =>
      Number.isFinite(s.residual) ? (toFlat(s.active).some((v) => v !== 0) ? undefined : 'converged') : 'diverged',
    reason: (_s, _t, status) => (status === 'diverged' ? 'a residual norm is not finite' : undefined),
    observe: (s): ObservationOf<BatchedCgChannels> => ({
      metrics: { residual: s.residual, active: Array.from(toFlat(s.active)).reduce((acc, v) => acc + v, 0) },
      tensors: { x: { role: 'state', value: s.x } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as BatchedCgState,
  }
}

/**
 * Preconditioned conjugate gradients on every column of a block of right-hand sides together (see
 * {@link batchedCgAlgorithm}), run to the tolerance, returning the solutions and the Lanczos tridiagonal matrix of each column.
 *
 * @param a - A symmetric positive-definite matrix, or a function applying it to a block `[n, t]`.
 * @param b - Right-hand sides `[n, t]`.
 * @param options - Tolerance, iteration cap and preconditioner.
 *   With `tracer` and `policy` (or a `parent` run) the run is recorded.
 * @returns The solutions, the iteration count, the residuals, the tridiagonal of each column and the weights.
 * @throws OmaiError with code `shape` when `b` is not a matrix or the operator's size does not match.
 * @index function Block conjugate gradients returning each column's Lanczos tridiagonal.
 * @example
 * ```ts
 * import { batchedCg } from 'omai-engine/numerics/sparse'
 * import { toArray } from 'omai-engine/tensor'
 * const r = batchedCg([[4, 1], [1, 3]], [[1, 0], [2, 1]], { rtol: 1e-12 })
 * toArray(r.x).map((row) => row.map((v) => Math.round(v * 1e10) / 1e10)) // => [[0.0909090909, -0.0909090909], [0.6363636364, 0.3636363636]]
 * ```
 */
export function batchedCg(
  a: BlockOperator,
  b: TensorLike,
  options: BatchedCgOptions & TraceOptions = {},
): BatchedCgResult {
  const algorithm = batchedCgAlgorithm(a, b, {
    ...(options.rtol === undefined ? {} : { rtol: options.rtol }),
    ...(options.preconditioner === undefined ? {} : { preconditioner: options.preconditioner }),
  })
  const rhs = asTensor(b) as Tensor
  const [n, t] = rhs.shape as [number, number]
  const run = { ...tracingOf(options), maxSteps: options.maxIterations ?? Math.min(n, 1000) }
  const s = runAlgorithm(algorithm, run).state
  const columns = Array.from({ length: t }, (_, c) => c)
  const lanczos = columns.map((c) => {
    const used = s.alphaLog.map(
      (row, j) => [row[c] as number, (s.betaLog[j] as readonly number[])[c] as number] as const,
    )
    const live = used.filter(([alpha]) => alpha > 0)
    return tridiagonalOf(
      live.map(([alpha]) => alpha),
      live.map(([, beta]) => beta),
    )
  })
  return {
    x: s.x,
    iterations: s.iteration,
    converged: s.residual <= 1,
    residualNorms: Array.from(toFlat(sqrt(columnSums(mul(s.r, s.r))))),
    lanczos,
    startNorms: [...s.startNorms],
  }
}

/** The Lanczos tridiagonal from the step lengths alpha_j and direction coefficients beta_j of conjugate gradients. */
function tridiagonalOf(alpha: readonly number[], beta: readonly number[]): LanczosTridiagonal {
  const diagonal = alpha.map((a, j) => 1 / a + (j > 0 ? (beta[j - 1] as number) / (alpha[j - 1] as number) : 0))
  const offDiagonal = alpha.slice(0, -1).map((a, j) => Math.sqrt(beta[j] as number) / a)
  return { diagonal, offDiagonal }
}

/**
 * Stochastic Lanczos quadrature of a log-determinant from the tridiagonal matrices that `batchedCg` returns for probe
 * vectors (Ubaru, Chen and Saad 2017): for each probe the quadrature e1' log(T) e1 times the probe's squared norm
 * under the preconditioner estimates z' log(M^-1/2 A M^-1/2) z, and the mean over probes estimates the trace of the log,
 * which is log|A| - log|M|.
 *
 * @param lanczos - The tridiagonal of each probe's column.
 * @param weights - The squared norm of each probe (`startNorms` of the run).
 * @returns The estimate of the trace of the logarithm and the standard error of the mean over the probes.
 * @throws OmaiError with code `value` when no probes are given or the lengths differ.
 * @index function Log-determinant by stochastic Lanczos quadrature.
 * @example
 * ```ts
 * import { slqLogdet } from 'omai-engine/numerics/sparse'
 * // The 1 x 1 matrix [e] has a one-step tridiagonal and log(e) = 1.
 * slqLogdet([{ diagonal: [Math.E], offDiagonal: [] }], [1]).estimate // => 1
 * ```
 */
export function slqLogdet(
  lanczos: readonly LanczosTridiagonal[],
  weights: readonly number[],
): { readonly estimate: number; readonly standardError: number } {
  if (lanczos.length === 0 || lanczos.length !== weights.length)
    throw new OmaiError(
      'value',
      `slqLogdet: needs one weight per probe, got ${lanczos.length} tridiagonals and ${weights.length} weights`,
    )
  const values = lanczos.map((tri, c) => {
    const m = tri.diagonal.length
    if (m === 0) return 0
    const entries = new Float64Array(m * m)
    for (let i = 0; i < m; i++) {
      entries[i * m + i] = tri.diagonal[i] as number
      if (i + 1 < m) {
        entries[i * m + i + 1] = tri.offDiagonal[i] as number
        entries[(i + 1) * m + i] = tri.offDiagonal[i] as number
      }
    }
    const { eigenvalues, eigenvectors } = eigh(fromStorage(entries, [m, m], 'float64'))
    const first = sliceAxis(eigenvectors, 0, 0, 1)
    return (item(sum(mul(mul(first, first), log(eigenvalues)))) as number) * (weights[c] as number)
  })
  const p = values.length
  const mean = values.reduce((acc, v) => acc + v, 0) / p
  const variance = values.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, p - 1)
  return { estimate: mean, standardError: Math.sqrt(variance / p) }
}
