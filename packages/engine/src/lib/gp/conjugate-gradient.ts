/**
 * Iterative Gaussian-process inference: the log marginal likelihood and its gradient from conjugate gradients and
 * stochastic Lanczos quadrature instead of a Cholesky factorisation (the blackbox matrix-matrix multiplication scheme of
 * Gardner et al. 2018). The solve K^-1 y and the solves against random probe vectors run as one block of conjugate gradients
 * whose iterations also yield the Lanczos tridiagonal matrices that estimate log|K|, and a pivoted-Cholesky
 * preconditioner makes the iteration short and corrects the log-determinant. The cost is a few matrix products rather
 * than a cube; the value and the gradient are unbiased estimates with a standard error that falls as the probes increase.
 */

import { grad } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { asRows, type Kernel, theta as thetaOf, withTheta } from '../kernels/index.ts'
import { cholesky, choleskyLogdet, choSolve, pivotedCholesky } from '../numerics/linalg/index.ts'
import { batchedCg, slqLogdet } from '../numerics/sparse/index.ts'
import { type Key, normal, split } from '../random/index.ts'
import {
  add,
  asTensor,
  concat,
  div,
  expandDims,
  eye,
  item,
  matmul,
  mul,
  reshape,
  sliceAxis,
  sqrt,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'

/** The preconditioner of {@link gpConjugateGradient}: none, the inverse diagonal, or a pivoted Cholesky factor of a given rank. */
export type CgPreconditioner = 'none' | 'jacobi' | { readonly pivotedCholesky: number }

/** Options of {@link gpConjugateGradient}. */
export interface GpConjugateGradientOptions {
  /** The noise variance added to the diagonal of the kernel matrix (default 1e-6; must be positive). */
  readonly alpha?: number
  /** The preconditioner (default a pivoted Cholesky factor of rank 5). */
  readonly preconditioner?: CgPreconditioner
  /** Relative residual tolerance of the conjugate gradients (default 1e-6). */
  readonly rtol?: number
  /** The most conjugate-gradient iterations (default the number of points, at most 1000). */
  readonly maxIterations?: number
  /** The number of probe vectors for the log-determinant and the trace term of the gradient (default 16). */
  readonly probes?: number
  /** The random key of the probes (default key 0). */
  readonly key?: Key
  /** A theta (log-parameterised hyperparameters) to evaluate at instead of the kernel's own. */
  readonly theta?: TensorLike
}

/** The result of {@link gpConjugateGradient}. */
export interface GpConjugateGradient {
  /** The vector K^-1 y, `[n]`. */
  readonly solution: Tensor
  /** The conjugate-gradient iterations (the most any column needed). */
  readonly iterations: number
  /** The iterations each column needed: the solve for `y` first, then each probe. */
  readonly columnIterations: number[]
  /** Whether every column reached the tolerance. */
  readonly converged: boolean
  /** The estimate of log|K|, and its standard error over the probes. */
  readonly logdet: number
  readonly logdetStandardError: number
  /** The log marginal likelihood estimate. */
  readonly logMarginalLikelihood: number
  /** Its gradient in the log-parameterised hyperparameters, `[p]` (the stochastic estimate of the trace term). */
  readonly gradient: Tensor
}

interface Preconditioning {
  readonly apply: (block: Tensor) => Tensor
  readonly logdet: number
  /** Draws `[n, t]` whose columns have covariance P, from standard normal draws. */
  readonly sample: (k: Key, t: number) => Tensor
}

function preconditioning(
  kernel: Kernel,
  rows: Value,
  n: number,
  noise: number,
  choice: CgPreconditioner,
): Preconditioning {
  const standard = (k: Key, t: number): Tensor => normal(k, [n, t]) as Tensor
  if (choice === 'none') return { apply: (b) => b, logdet: 0, sample: standard }
  if (choice === 'jacobi') {
    const d = add(reshape(kernel.diag(rows), [-1]), noise) as Tensor
    const root = sqrt(d)
    return {
      apply: (b) => div(b, expandDims(d, 1)) as Tensor,
      logdet: sumLog(d),
      sample: (k, t) => mul(standard(k, t), expandDims(root, 1)) as Tensor,
    }
  }
  const rank = Math.max(0, Math.floor(choice.pivotedCholesky))
  const { factor } = pivotedCholesky(
    {
      n,
      diagonal: kernel.diag(rows),
      column: (j) => reshape(kernel.k(rows, sliceAxis(rows, 0, j, j + 1)), [-1]),
    },
    { rank },
  )
  const r = factor.shape[1] ?? 0
  if (r === 0) {
    return {
      apply: (b) => div(b, noise) as Tensor,
      logdet: n * Math.log(noise),
      sample: (k, t) => mul(standard(k, t), Math.sqrt(noise)) as Tensor,
    }
  }
  // P = L L' + noise I; by the Woodbury identity P^-1 b = (b - L (noise I + L'L)^-1 L' b) / noise, and by the matrix
  // determinant lemma log|P| = (n - r) log(noise) + log|noise I + L'L|.
  const inner = cholesky(add(matmul(swapaxes(factor, 0, 1), factor), mul(eye(r), noise)))
  const logdetInner = item(choleskyLogdet(inner)) as number
  return {
    apply: (b) => div(sub(b, matmul(factor, choSolve(inner, matmul(swapaxes(factor, 0, 1), b)))), noise) as Tensor,
    logdet: (n - r) * Math.log(noise) + logdetInner,
    sample: (k, t) => {
      const [k1, k2] = split(k, 2) as [Key, Key]
      return add(matmul(factor, normal(k1, [r, t])), mul(standard(k2, t), Math.sqrt(noise))) as Tensor
    },
  }
}

function sumLog(d: Tensor): number {
  return Array.from(toFlat(d)).reduce((acc, v) => acc + Math.log(v), 0)
}

/**
 * The log marginal likelihood of Gaussian-process regression and its gradient by preconditioned conjugate gradients and
 * stochastic Lanczos quadrature. The right-hand side y and the probe vectors (drawn with the covariance of the
 * preconditioner) are solved together as one block; the Lanczos tridiagonal matrices of the probe columns estimate
 * log|K| (plus the preconditioner's own log-determinant), and the gradient's trace term tr(K^-1 dK) is the mean of
 * (K^-1 z)' dK (P^-1 z) over the probes. With a preconditioner as large as the matrix the solve takes one step and the
 * log-determinant is exact; with none, the estimate is the plain stochastic one and is biased on ill-conditioned kernel matrices.
 *
 * @param kernel - The kernel.
 * @param x - Inputs `[n, d]`.
 * @param y - Observations `[n]`.
 * @param options - Noise, preconditioner, tolerance, iterations, probes, key and a theta to evaluate at.
 * @returns The solution, iterations, log-determinant, log marginal likelihood and gradient.
 * @throws OmaiError with code `shape` when y is not `[n]`, `value` for a noise that is not positive or no probes.
 * @index function GP log marginal likelihood and gradient by conjugate gradients and Lanczos quadrature.
 * @reference J. R. Gardner, G. Pleiss, K. Q. Weinberger, D. Bindel and A. G. Wilson, GPyTorch: blackbox matrix-matrix Gaussian process inference with GPU acceleration (2018).
 * @example
 * ```ts
 * import { gpConjugateGradient } from 'omai-engine/gp'
 * import { rbfKernel } from 'omai-engine/kernels'
 * const x = [[0], [1], [2], [3]]
 * const r = gpConjugateGradient(rbfKernel({ lengthScale: 1 }), x, [0, 1, 0, -1], { alpha: 0.1, preconditioner: { pivotedCholesky: 4 } })
 * [r.converged, r.iterations] // => [true, 1]
 * ```
 */
export function gpConjugateGradient(
  kernel: Kernel,
  x: TensorLike,
  y: TensorLike,
  options: GpConjugateGradientOptions = {},
): GpConjugateGradient {
  const { rows } = asRows(x, 'gpConjugateGradient')
  const target = reshape(asTensor(y), [-1]) as Tensor
  const n = rows.shape[0] ?? 0
  if (asTensor(y).shape.length !== 1 || target.shape[0] !== n)
    throw new OmaiError('shape', `gpConjugateGradient: y must be [${n}], got [${asTensor(y).shape.join(', ')}]`)
  const noise = options.alpha ?? 1e-6
  if (!(noise > 0)) throw new OmaiError('value', `gpConjugateGradient: alpha must be positive, got ${noise}`)
  const probes = options.probes ?? 16
  if (!(probes >= 1)) throw new OmaiError('value', `gpConjugateGradient: probes must be at least 1, got ${probes}`)
  const at = options.theta === undefined ? kernel : withTheta(kernel, options.theta)
  const gram = add(at.k(rows), mul(eye(n), noise)) as Tensor
  const pre = preconditioning(at, rows, n, noise, options.preconditioner ?? { pivotedCholesky: 5 })
  const z = pre.sample(resolveKey(options, 'gpConjugateGradient'), probes)
  const block = concat([expandDims(target, 1), z], 1) as Tensor
  const run = batchedCg(gram, block, {
    rtol: options.rtol ?? 1e-6,
    maxIterations: options.maxIterations ?? Math.min(n, 1000),
    preconditioner: pre.apply,
  })
  const solution = reshape(sliceAxis(run.x, 1, 0, 1), [n]) as Tensor
  const solved = sliceAxis(run.x, 1, 1, probes + 1) as Tensor
  const slq = slqLogdet(run.lanczos.slice(1), run.startNorms.slice(1))
  const logdet = slq.estimate + pre.logdet
  const fit = item(sum(mul(target, solution))) as number
  const value = -0.5 * fit - 0.5 * logdet - 0.5 * n * Math.log(2 * Math.PI)
  // d/dtheta of the value is 1/2 (a' dK a - tr(K^-1 dK)); the trace is the mean of (K^-1 z)' dK (P^-1 z), so the gradient
  // is that of <W, K(theta)> with W held fixed.
  const preZ = pre.apply(z)
  const weight = mul(
    sub(matmul(expandDims(solution, 1), expandDims(solution, 0)), div(matmul(solved, swapaxes(preZ, 0, 1)), probes)),
    0.5,
  ) as Tensor
  const t = thetaOf(kernel)
  const p = t.shape[0] ?? 0
  const gradient: Tensor =
    p === 0
      ? (asTensor([]) as Tensor)
      : (grad((v: Value) => sum(mul(weight, withTheta(kernel, v).k(rows))))(
          options.theta === undefined ? t : (asTensor(options.theta) as Tensor),
        ) as Tensor)
  return {
    solution,
    iterations: run.iterations,
    columnIterations: run.lanczos.map((t) => t.diagonal.length),
    converged: run.converged,
    logdet,
    logdetStandardError: slq.standardError,
    logMarginalLikelihood: value,
    gradient,
  }
}
