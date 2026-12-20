/**
 * Sparse approximation and recovery, writing a signal as a combination of few atoms of a dictionary: matching pursuit
 * and orthogonal matching pursuit, CoSaMP and iterative hard thresholding for compressed sensing, basis pursuit by
 * ADMM, and the lasso and basis pursuit denoising by coordinate descent (as scikit-learn's `Lasso`), the iterative ones
 * as traced algorithms.
 */

import { argmaxOf, argTopKOf, type Json, OmaiError, penaltyOf } from '../base/index.ts'
import { cholesky, choSolve, daxpy, ddot, dgemv, dnrm2, lstsq } from '../numerics/linalg/index.ts'
import {
  arange,
  asTensor,
  concat,
  fromStorage,
  neg,
  ones,
  primalOf,
  sliceAxis,
  sub,
  type Tensor,
  type TensorLike,
  toFlat,
  toVector,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  type RunStatus,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from '../trace/index.ts'
import { rethrowUnless } from './_catch.ts'
import { type DenseMatrix, flatOf } from './_vector.ts'
import { admmAlgorithm } from './admm.ts'
import { linprog } from './linear-programming.ts'

function matrix(a: TensorLike, name: string): DenseMatrix {
  const t = primalOf(asTensor(a)) as Tensor
  if (t.shape.length !== 2) throw new OmaiError('shape', `${name}: the dictionary must be a matrix`)
  return { data: Float64Array.from(t.data), rows: t.shape[0] ?? 0, cols: t.shape[1] ?? 0 }
}

const vector = (y: TensorLike): Float64Array => flatOf(asTensor(y))
const column = (d: DenseMatrix, j: number): Float64Array =>
  Float64Array.from({ length: d.rows }, (_, i) => d.data[i * d.cols + j] ?? 0)
const columns = (d: DenseMatrix, idx: readonly number[]): Tensor => {
  const out = new Float64Array(d.rows * idx.length)
  for (let i = 0; i < d.rows; i++)
    for (const [k, j] of idx.entries()) out[i * idx.length + k] = d.data[i * d.cols + j] ?? 0
  return fromStorage(out, [d.rows, idx.length], 'float64')
}
const correlations = (d: DenseMatrix, r: Float64Array): Float64Array => dgemv(d.data, d.rows, d.cols, r, true)

/** Least squares on a support: argmin |D_S c - y|, as dense coefficients of length `cols`. */
function supportLeastSquares(d: DenseMatrix, y: Float64Array, support: readonly number[]): Float64Array {
  const x = new Float64Array(d.cols)
  if (support.length === 0) return x
  const c = toFlat(primalOf(lstsq(columns(d, support), fromStorage(Float64Array.from(y), [y.length], 'float64'))))
  for (const [k, j] of support.entries()) x[j] = c[k] ?? 0
  return x
}

/**
 * Up to this many indices are chosen by one pass that keeps the best so far (`argTopKOf`, O(n k)); more by sorting all of
 * them (O(n log n)), which costs less once k is large.
 */
const TOP_BY_PASS = 32

/** The indices of the `k` largest |v| (ties to the smaller index). */
function topK(v: ArrayLike<number>, k: number): number[] {
  if (k <= TOP_BY_PASS) {
    const magnitudes = new Float64Array(v.length)
    let nan = false
    for (let i = 0; i < v.length; i++) {
      const a = Math.abs(v[i] ?? 0)
      magnitudes[i] = a
      if (Number.isNaN(a)) nan = true
    }
    // argTopKOf has the order of the sort below (larger first, ties to the smaller index) for every number; a NaN compares
    // equal to everything in that sort, an order of its own that the sort keeps deciding.
    if (!nan) return argTopKOf(magnitudes, Math.max(0, k))
  }
  return toFlat(arange(v.length))
    .sort((a, b) => Math.abs(v[b] ?? 0) - Math.abs(v[a] ?? 0) || a - b)
    .slice(0, Math.max(0, k))
}

/** Result of a pursuit. */
export interface SparseResult {
  /** The coefficients `[k]` (one per atom). */
  readonly coef: Tensor
  /** The selected atoms, in selection order. */
  readonly support: readonly number[]
  readonly residualNorm: number
  readonly iterations: number
  readonly status: RunStatus
  readonly converged: boolean
  /** The residual norm after each iteration. */
  readonly history: readonly number[]
}

/** State of the greedy pursuits. */
export interface PursuitState {
  readonly x: Float64Array
  readonly residual: Float64Array
  readonly support: readonly number[]
  readonly residualNorm: number
  readonly history: readonly number[]
  readonly stop?: { readonly status: 'converged' | 'completed' | 'failed'; readonly message: string }
}

/** What {@link matchingPursuitAlgorithm}, {@link orthogonalMatchingPursuitAlgorithm}, {@link cosampAlgorithm} and {@link iterativeHardThresholdingAlgorithm} write. */
export interface PursuitChannels {
  readonly residualNorm: RealSteps
  readonly supportSize: CountSteps
  readonly x: TensorSteps<'float64'>
  readonly select: CountSteps
}

/**
 * The channels of {@link matchingPursuitAlgorithm}, {@link orthogonalMatchingPursuitAlgorithm}, {@link cosampAlgorithm} and {@link iterativeHardThresholdingAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { pursuitChannels } from 'omai-engine/optim'
 * Object.keys(pursuitChannels) // => ['residualNorm', 'supportSize', 'x', 'select']
 * ```
 */
export const pursuitChannels: ChannelTable<PursuitChannels> = {
  residualNorm: stepChannels.real('norm of the residual y - D x', 'lower'),
  supportSize: stepChannels.integer('number of selected atoms'),
  x: stepChannels.float64('coefficients', 'k'),
  select: stepChannels.integer('the atom selected in this iteration'),
}

const PURSUIT_SCHEMA = channels({
  metrics: {
    residualNorm: { description: pursuitChannels.residualNorm.description, direction: 'lower', quantity: 'residual' },
    supportSize: { description: pursuitChannels.supportSize.description },
    select: { description: pursuitChannels.select.description },
  },
  tensors: { x: { role: 'param', description: pursuitChannels.x.description, shape: ['k'] } },
})

const observePursuit = (s: PursuitState): ObservationOf<PursuitChannels> => ({
  metrics: {
    residualNorm: s.residualNorm,
    supportSize: s.support.length,
    // No atom is selected before the first iteration.
    ...(s.support.length > 0 ? { select: s.support.at(-1) ?? -1 } : {}),
  },
  tensors: { x: { role: 'param' as const, value: s.x } },
})

const initial = (d: DenseMatrix, y: Float64Array): PursuitState => {
  const n = dnrm2(y)
  return { x: new Float64Array(d.cols), residual: Float64Array.from(y), support: [], residualNorm: n, history: [n] }
}

function finish(
  algorithm: Algorithm<PursuitState>,
  run: Partial<Omit<RunOptions, 'maxSteps'>>,
  maxSteps: number,
): SparseResult {
  const result = runAlgorithm(algorithm, { ...run, maxSteps })
  const s = result.state
  return {
    coef: fromStorage(Float64Array.from(s.x), [s.x.length], 'float64'),
    support: s.support,
    residualNorm: s.residualNorm,
    iterations: result.steps,
    status: result.status,
    converged: result.status === 'converged',
    history: s.history,
  }
}

/** Options of the greedy pursuits. */
export interface PursuitOptions extends Partial<Omit<RunOptions, 'maxSteps' | 'start'>> {
  /** The number of atoms to select (default max(floor(k / 10), 1), sklearn's default for OMP). */
  readonly nNonzeroCoefs?: number
  /** Stop once the squared residual norm falls to this (sklearn's tol; overrides nNonzeroCoefs). */
  readonly tol?: number
  readonly maxIterations?: number
}

/**
 * Matching pursuit (Mallat and Zhang 1993) as a traced algorithm: pick the atom most correlated with the residual and
 * subtract its projection; atoms may be picked again.
 *
 * @param dictionary - The dictionary `[m, k]`, atoms as columns.
 * @param y - The signal `[m]`.
 * @param options - Stopping rule (atoms or squared residual).
 * @returns The algorithm.
 * @concept sparse-approximation
 * @index algorithm Matching pursuit.
 * @example
 * ```ts
 * import { matchingPursuitAlgorithm } from 'omai-engine/optim'
 * matchingPursuitAlgorithm([[1, 0], [0, 1]], [1, 2]).name // => 'matchingPursuit'
 * ```
 */
export function matchingPursuitAlgorithm(
  dictionary: TensorLike,
  y: TensorLike,
  options: PursuitOptions = {},
): Algorithm<PursuitState, keyof PursuitChannels> {
  const d = matrix(dictionary, 'matchingPursuit')
  const yv = vector(y)
  const norms = Float64Array.from({ length: d.cols }, (_, j) => ddot(column(d, j), column(d, j)))
  const tol = options.tol
  return {
    name: 'matchingPursuit',
    config: { tol: tol ?? null } as Json,
    schema: PURSUIT_SCHEMA,
    init: () => initial(d, yv),
    step: (s) => {
      const c = correlations(d, s.residual)
      const j = argmaxOf(Float64Array.from(c, (v, i) => Math.abs(v) / Math.sqrt(Math.max(norms[i] ?? 0, 1e-300))))
      const coef = (c[j] ?? 0) / Math.max(norms[j] ?? 0, 1e-300)
      const x = Float64Array.from(s.x)
      x[j] = (x[j] ?? 0) + coef
      const residual = daxpy(-coef, column(d, j), s.residual)
      const rn = dnrm2(residual)
      const support = s.support.includes(j) ? s.support : [...s.support, j]
      const stop =
        tol !== undefined && rn * rn <= tol
          ? ({ status: 'converged', message: 'residual below tolerance' } as const)
          : options.nNonzeroCoefs !== undefined && support.length >= options.nNonzeroCoefs
            ? ({ status: 'converged', message: 'requested number of atoms selected' } as const)
            : undefined
      return { x, residual, support, residualNorm: rn, history: [...s.history, rn], ...(stop ? { stop } : {}) }
    },
    done: (s) => divergedIfNotFinite(s.residualNorm) ?? s.stop?.status,
    reason: (s) => s.stop?.message,
    observe: observePursuit,
  }
}

/**
 * Approximate y by a sparse combination of atoms by matching pursuit.
 *
 * @param dictionary - The dictionary `[m, k]`.
 * @param y - The signal.
 * @param options - Squared-residual tolerance, iteration cap (default 10 k) and run options.
 * @returns The coefficients, support and residual history.
 * @concept sparse-approximation
 * @example
 * ```ts
 * import { matchingPursuit } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(matchingPursuit([[1, 0], [0, 1]], [1, 2], { tol: 1e-20 }).coef) // => [1, 2]
 * ```
 */
export function matchingPursuit(dictionary: TensorLike, y: TensorLike, options: PursuitOptions = {}): SparseResult {
  const { nNonzeroCoefs: _n, tol: _t, maxIterations, ...run } = options
  const d = matrix(dictionary, 'matchingPursuit')
  return finish(matchingPursuitAlgorithm(dictionary, y, options), run, maxIterations ?? 10 * d.cols)
}

/**
 * Orthogonal matching pursuit (Pati et al. 1993; sklearn's Cholesky OMP) as a traced algorithm: pick the atom most
 * correlated with the residual, then refit all selected atoms by least squares (a Cholesky solve of their
 * Gram matrix). Stops after `nNonzeroCoefs` atoms or once the squared residual falls to `tol`.
 *
 * @param dictionary - The dictionary `[m, k]`, atoms as columns.
 * @param y - The signal `[m]`.
 * @param options - Number of atoms or squared-residual tolerance.
 * @returns The algorithm.
 * @concept sparse-approximation
 * @index algorithm Orthogonal matching pursuit.
 * @example
 * ```ts
 * import { orthogonalMatchingPursuitAlgorithm } from 'omai-engine/optim'
 * orthogonalMatchingPursuitAlgorithm([[1, 0], [0, 1]], [1, 2]).name // => 'orthogonalMatchingPursuit'
 * ```
 */
export function orthogonalMatchingPursuitAlgorithm(
  dictionary: TensorLike,
  y: TensorLike,
  options: PursuitOptions = {},
): Algorithm<PursuitState, keyof PursuitChannels> {
  const d = matrix(dictionary, 'orthogonalMatchingPursuit')
  const yv = vector(y)
  const tol = options.tol
  const maxFeatures = tol !== undefined ? d.cols : (options.nNonzeroCoefs ?? Math.max(Math.floor(d.cols / 10), 1))
  const alpha = correlations(d, yv)
  const eps = 2.220446049250313e-16
  // The atoms as contiguous rows, so a Gram entry is a dot product of two views and not of two fresh copies.
  const atoms = Float64Array.from(
    { length: d.cols * d.rows },
    (_, q) => d.data[(q % d.rows) * d.cols + Math.floor(q / d.rows)] ?? 0,
  )
  const atom = (j: number): Float64Array => atoms.subarray(j * d.rows, (j + 1) * d.rows)
  const yy = ddot(yv, yv)
  // An early exit is convergence only when nothing is left to explain; with a residual left, the atoms are dependent
  // (a repeated column) and the run ends short of what was asked, on its own: `completed` with the reason, the least-squares
  // fit on the atoms selected so far being a usable answer (the end-status rule, docs/structure.md section 3).
  const early = (s: PursuitState, message: string): PursuitState => ({
    ...s,
    stop: { status: s.residualNorm ** 2 <= eps * yy ? 'converged' : 'completed', message },
  })
  return {
    name: 'orthogonalMatchingPursuit',
    config: { nNonzeroCoefs: maxFeatures, tol: tol ?? null } as Json,
    schema: PURSUIT_SCHEMA,
    init: () => {
      const s = initial(d, yv)
      if (tol !== undefined && s.residualNorm ** 2 <= tol)
        return { ...s, stop: { status: 'converged', message: 'residual below tolerance' } }
      return s
    },
    step: (s) => {
      const c = correlations(d, s.residual)
      const lam = argmaxOf(Float64Array.from(c, Math.abs))
      // An atom is negligible when its cosine with the signal is: relative to |y| and |atom|, so the data's scale is free.
      if (s.support.includes(lam) || (alpha[lam] ?? 0) ** 2 <= eps * yy * ddot(atom(lam), atom(lam)))
        return early(s, 'ended early: atom already selected (linear dependence)')
      const support = [...s.support, lam]
      const ds = columns(d, support)
      const gram = new Float64Array(support.length * support.length)
      for (const [a, i] of support.entries())
        for (let b = 0; b <= a; b++) {
          const g = ddot(atom(i), atom(support[b] ?? 0))
          gram[a * support.length + b] = g
          gram[b * support.length + a] = g
        }
      let coefs: number[]
      try {
        const l = cholesky(fromStorage(gram, [support.length, support.length], 'float64'))
        coefs = toFlat(
          primalOf(
            choSolve(
              l,
              fromStorage(
                Float64Array.from(support, (j) => alpha[j] ?? 0),
                [support.length],
                'float64',
              ),
            ),
          ),
        )
      } catch (error) {
        rethrowUnless(error, 'value', 'singular')
        return early(s, 'ended early: selected atoms are linearly dependent')
      }
      if (coefs.some((v) => !Number.isFinite(v))) return early(s, 'ended early: selected atoms are linearly dependent')
      const x = new Float64Array(d.cols)
      for (const [k, j] of support.entries()) x[j] = coefs[k] ?? 0
      const fitted = dgemv(ds.data as Float64Array, d.rows, support.length, Float64Array.from(coefs))
      const residual = daxpy(-1, fitted, yv)
      const rn = dnrm2(residual)
      const stop =
        tol !== undefined && rn * rn <= tol
          ? ({ status: 'converged', message: 'residual below tolerance' } as const)
          : support.length >= maxFeatures
            ? ({ status: 'converged', message: 'requested number of atoms selected' } as const)
            : undefined
      return { x, residual, support, residualNorm: rn, history: [...s.history, rn], ...(stop ? { stop } : {}) }
    },
    done: (s) => divergedIfNotFinite(s.residualNorm) ?? s.stop?.status,
    reason: (s) => s.stop?.message,
    observe: observePursuit,
  }
}

/**
 * Sparse approximation by orthogonal matching pursuit (sklearn.linear_model.OrthogonalMatchingPursuit without an
 * intercept).
 *
 * @param dictionary - The dictionary `[m, k]`.
 * @param y - The signal.
 * @param options - Number of atoms (default max(floor(k / 10), 1)) or squared-residual tolerance, and run options.
 * @returns The coefficients, support and residual history.
 * @concept sparse-approximation
 * @example
 * ```ts
 * import { orthogonalMatchingPursuit } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(orthogonalMatchingPursuit([[1, 0, 1], [0, 1, 1]], [2, 0], { nNonzeroCoefs: 1 }).coef) // => [2, 0, 0]
 * ```
 */
export function orthogonalMatchingPursuit(
  dictionary: TensorLike,
  y: TensorLike,
  options: PursuitOptions = {},
): SparseResult {
  const { nNonzeroCoefs: _n, tol: _t, maxIterations, ...run } = options
  const d = matrix(dictionary, 'orthogonalMatchingPursuit')
  return finish(orthogonalMatchingPursuitAlgorithm(dictionary, y, options), run, maxIterations ?? d.cols + 1)
}

/** Options of {@link cosamp} and {@link iterativeHardThresholding}. */
export interface SparseRecoveryOptions extends Partial<Omit<RunOptions, 'maxSteps' | 'start'>> {
  /** Stop once the residual norm falls to this, or once it stops changing (default 1e-10 relative to |y|). */
  readonly tol?: number
  readonly maxIterations?: number
}

/**
 * CoSaMP (Needell and Tropp 2009) as a traced algorithm: merge the 2s atoms most correlated with the residual into the
 * current support, solve least squares on the merged set, and keep its s largest coefficients.
 *
 * @param dictionary - The measurement matrix `[m, k]`.
 * @param y - The measurements.
 * @param sparsity - The target sparsity s.
 * @param options - Tolerance.
 * @returns The algorithm.
 * @concept compressed-sensing
 * @index algorithm CoSaMP sparse recovery.
 * @example
 * ```ts
 * import { cosampAlgorithm } from 'omai-engine/optim'
 * cosampAlgorithm([[1, 0], [0, 1]], [1, 0], 1).name // => 'cosamp'
 * ```
 */
export function cosampAlgorithm(
  dictionary: TensorLike,
  y: TensorLike,
  sparsity: number,
  options: SparseRecoveryOptions = {},
): Algorithm<PursuitState, keyof PursuitChannels> {
  const d = matrix(dictionary, 'cosamp')
  const yv = vector(y)
  const tol = (options.tol ?? 1e-10) * Math.max(dnrm2(yv), 1e-300)
  return {
    name: 'cosamp',
    config: { sparsity, tol } as Json,
    schema: PURSUIT_SCHEMA,
    init: () => initial(d, yv),
    step: (s) => {
      const proxy = correlations(d, s.residual)
      const omega = topK(proxy, 2 * sparsity)
      const current = Array.from(s.x.keys()).filter((j) => (s.x[j] ?? 0) !== 0)
      const merged = [...new Set([...omega, ...current])].sort((a, b) => a - b)
      const b = supportLeastSquares(d, yv, merged)
      const keep = topK(b, sparsity).sort((p, q) => p - q)
      const x = new Float64Array(d.cols)
      for (const j of keep) x[j] = b[j] ?? 0
      const residual = daxpy(-1, dgemv(d.data, d.rows, d.cols, x), yv)
      const rn = dnrm2(residual)
      const stalled = Math.abs(rn - s.residualNorm) <= 1e-14 * Math.max(1, s.residualNorm)
      const stop =
        rn <= tol
          ? ({ status: 'converged', message: 'residual below tolerance' } as const)
          : stalled
            ? ({ status: 'converged', message: 'residual stopped decreasing' } as const)
            : undefined
      return { x, residual, support: keep, residualNorm: rn, history: [...s.history, rn], ...(stop ? { stop } : {}) }
    },
    done: (s) => divergedIfNotFinite(s.residualNorm) ?? s.stop?.status,
    reason: (s) => s.stop?.message,
    observe: observePursuit,
  }
}

/**
 * Recover an s-sparse vector from measurements y = D x by CoSaMP.
 *
 * @param dictionary - The measurement matrix `[m, k]`.
 * @param y - The measurements.
 * @param sparsity - The sparsity s.
 * @param options - Tolerance, iteration cap (default 100) and run options.
 * @returns The coefficients and residual history.
 * @concept compressed-sensing
 * @example
 * ```ts
 * import { cosamp } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(cosamp([[1, 0, 1], [0, 1, 1]], [0, 3], 1).coef).map((v) => Math.round(v * 1e8) / 1e8) // => [0, 3, 0]
 * ```
 */
export function cosamp(
  dictionary: TensorLike,
  y: TensorLike,
  sparsity: number,
  options: SparseRecoveryOptions = {},
): SparseResult {
  const { tol: _t, maxIterations, ...run } = options
  return finish(cosampAlgorithm(dictionary, y, sparsity, options), run, maxIterations ?? 100)
}

/** Options of {@link iterativeHardThresholding}. */
export interface IhtOptions extends SparseRecoveryOptions {
  /** Normalised IHT (Blumensath and Davies 2010, the default) or a fixed step. */
  readonly normalized?: boolean
  /** The fixed step mu (default 1; |D|_2 < 1 is required for the plain method). */
  readonly stepSize?: number
}

/**
 * Iterative hard thresholding as a traced algorithm: x+ = H_s(x + mu D^T (y - D x)), with the normalised step of
 * Blumensath and Davies (2010) (mu = |g_S|^2 / |D_S g_S|^2 on the current support, halved when the support changes and
 * the step is too long), which needs no scaling of D.
 *
 * @param dictionary - The measurement matrix `[m, k]`.
 * @param y - The measurements.
 * @param sparsity - The sparsity s.
 * @param options - Normalisation, step and tolerance.
 * @returns The algorithm.
 * @concept compressed-sensing
 * @index algorithm Iterative hard thresholding.
 * @example
 * ```ts
 * import { iterativeHardThresholdingAlgorithm } from 'omai-engine/optim'
 * iterativeHardThresholdingAlgorithm([[1, 0], [0, 1]], [1, 0], 1).name // => 'iht'
 * ```
 */
export function iterativeHardThresholdingAlgorithm(
  dictionary: TensorLike,
  y: TensorLike,
  sparsity: number,
  options: IhtOptions = {},
): Algorithm<PursuitState, keyof PursuitChannels> {
  const d = matrix(dictionary, 'iterativeHardThresholding')
  const yv = vector(y)
  const normalized = options.normalized ?? true
  const tol = (options.tol ?? 1e-10) * Math.max(dnrm2(yv), 1e-300)
  const apply = (x: Float64Array): Float64Array => dgemv(d.data, d.rows, d.cols, x)
  const threshold = (v: Float64Array): { x: Float64Array; support: number[] } => {
    const support = topK(v, sparsity).sort((a, b) => a - b)
    const x = new Float64Array(v.length)
    for (const j of support) x[j] = v[j] ?? 0
    return { x, support }
  }
  return {
    name: 'iht',
    config: { sparsity, normalized, tol } as Json,
    schema: PURSUIT_SCHEMA,
    init: () => initial(d, yv),
    step: (s) => {
      const g = correlations(d, s.residual)
      let mu = options.stepSize ?? 1
      let next = threshold(daxpy(mu, g, s.x))
      if (normalized) {
        const support = s.support.length > 0 ? s.support : topK(g, sparsity)
        const gs = new Float64Array(d.cols)
        for (const j of support) gs[j] = g[j] ?? 0
        const dg = apply(gs)
        mu = ddot(gs, gs) / Math.max(ddot(dg, dg), 1e-300)
        next = threshold(daxpy(mu, g, s.x))
        const changed = next.support.join(',') !== [...support].sort((a, b) => a - b).join(',')
        for (let tries = 0; changed && tries < 60; tries++) {
          const dx = daxpy(-1, s.x, next.x)
          const ddx = apply(dx)
          const omega = (1 - 0.01) * (ddot(dx, dx) / Math.max(ddot(ddx, ddx), 1e-300))
          if (mu <= omega) break
          mu /= 2
          next = threshold(daxpy(mu, g, s.x))
        }
      }
      const residual = daxpy(-1, apply(next.x), yv)
      const rn = dnrm2(residual)
      const stalled = Math.abs(rn - s.residualNorm) <= 1e-15 * Math.max(1, s.residualNorm)
      const stop =
        rn <= tol
          ? ({ status: 'converged', message: 'residual below tolerance' } as const)
          : stalled
            ? ({ status: 'converged', message: 'residual stopped decreasing' } as const)
            : undefined
      return {
        x: next.x,
        residual,
        support: next.support,
        residualNorm: rn,
        history: [...s.history, rn],
        ...(stop ? { stop } : {}),
      }
    },
    done: (s) => divergedIfNotFinite(s.residualNorm) ?? s.stop?.status,
    reason: (s) => s.stop?.message,
    observe: observePursuit,
  }
}

/**
 * Recover an s-sparse vector by (normalised) iterative hard thresholding.
 *
 * @param dictionary - The measurement matrix `[m, k]`.
 * @param y - The measurements.
 * @param sparsity - The sparsity s.
 * @param options - Normalisation, step, tolerance, iteration cap (default 1000) and run options.
 * @returns The coefficients and residual history.
 * @concept compressed-sensing
 * @example
 * ```ts
 * import { iterativeHardThresholding } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(iterativeHardThresholding([[1, 0, 1], [0, 1, 1]], [0, 3], 1).coef).map((v) => Math.round(v * 1e8) / 1e8) // => [0, 3, 0]
 * ```
 */
export function iterativeHardThresholding(
  dictionary: TensorLike,
  y: TensorLike,
  sparsity: number,
  options: IhtOptions = {},
): SparseResult {
  const { tol: _t, maxIterations, normalized: _n, stepSize: _s, ...run } = options
  return finish(iterativeHardThresholdingAlgorithm(dictionary, y, sparsity, options), run, maxIterations ?? 1000)
}

/** Result of {@link basisPursuit} and {@link basisPursuitDenoising}. */
export interface L1Result {
  readonly coef: Tensor
  readonly objective: number
  readonly iterations: number
  readonly converged: boolean
  /** How the run ended in the one vocabulary: `converged`, or `completed` when the iteration cap was reached. */
  readonly status: RunStatus
  /** How the run ended, in words: the stopping test met, or what was still above its tolerance at the cap. */
  readonly message: string
}

/** Options of {@link basisPursuit}. */
export interface BasisPursuitOptions extends Partial<Omit<RunOptions, 'maxSteps' | 'start'>> {
  /**
   * `'admm'` (the default): ADMM, cheap per iteration, slow to reach a vertex on a coherent dictionary. `'linprog'`:
   * the linear program min 1^T (u + v) subject to D (u - v) = y, u, v >= 0 by {@link linprog}, an exact basic solution
   * (at most m non-zeros).
   */
  readonly method?: 'admm' | 'linprog'
  /** The ADMM penalty (default 1). */
  readonly rho?: number
  /** The ADMM tolerances (default 1e-10). */
  readonly tol?: number
  /** The iteration cap (default 20000 for ADMM, the linear program's own otherwise). */
  readonly maxIterations?: number
}

/**
 * Basis pursuit min |x|_1 subject to D x = y (Chen, Donoho and Saunders 1998). By ADMM (the default): the x-update
 * projects onto {D x = y} (a cached factor of D D^T), the z-update soft-thresholds; the result is that projection of
 * the last z, feasible but only as sparse as the run got. On a coherent dictionary (an overcomplete DCT of a generic
 * signal) ADMM can stop at the cap far from a vertex: `converged` is then false and `message` names the residuals
 * still above tolerance. `method: 'linprog'` solves the linear program instead, exactly, at a vertex.
 *
 * @param dictionary - The matrix `[m, k]`, m < k, of full row rank.
 * @param y - The measurements.
 * @param options - The method; for ADMM the penalty, tolerances and iteration cap; run options.
 * @returns The minimum-L1 solution.
 * @concept compressed-sensing
 * @example
 * ```ts
 * import { basisPursuit } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(basisPursuit([[1, 1, 2]], [2]).coef).map((v) => Math.round(v * 1e6) / 1e6) // => [0, 0, 1]
 * toArray(basisPursuit([[1, 1, 2]], [2], { method: 'linprog' }).coef) // => [0, 0, 1]
 * ```
 */
export function basisPursuit(dictionary: TensorLike, y: TensorLike, options: BasisPursuitOptions = {}): L1Result {
  const { method, rho, tol, maxIterations, ...run } = options
  if (method === 'linprog') return basisPursuitByLinprog(dictionary, y, maxIterations, run)
  const d = matrix(dictionary, 'basisPursuit')
  const yv = vector(y)
  const ddt = new Float64Array(d.rows * d.rows)
  for (let i = 0; i < d.rows; i++)
    for (let j = 0; j < d.rows; j++) {
      let s = 0
      for (let k = 0; k < d.cols; k++) s += (d.data[i * d.cols + k] ?? 0) * (d.data[j * d.cols + k] ?? 0)
      ddt[i * d.rows + j] = s
    }
  const l = cholesky(fromStorage(ddt, [d.rows, d.rows], 'float64'))
  const project = (v: Float64Array): Float64Array => {
    const r = daxpy(-1, yv, dgemv(d.data, d.rows, d.cols, v))
    const w = flatOf(choSolve(l, fromStorage(r, [r.length], 'float64')))
    return daxpy(-1, dgemv(d.data, d.rows, d.cols, w, true), v)
  }
  const soft = (v: Float64Array, t: number): Float64Array =>
    Float64Array.from(v, (e) => Math.sign(e) * Math.max(Math.abs(e) - t, 0))
  const alg = admmAlgorithm(
    {
      xUpdate: (z, u) => project(daxpy(-1, u, z)),
      zUpdate: (ax, u, r) => soft(daxpy(1, u, ax), 1 / r),
      objective: (_x, z) => z.reduce((a, b) => a + Math.abs(b), 0),
    },
    {
      x0: new Float64Array(d.cols),
      rho: rho ?? 1,
      absTol: tol ?? 1e-10,
      relTol: tol ?? 1e-10,
    },
  )
  const cap = maxIterations ?? 20000
  const result = runAlgorithm(alg, { ...run, maxSteps: cap })
  const s = result.state
  const x = project(s.z)
  const residuals = `primal residual ${s.primalResidual.toExponential(2)} (tolerance ${s.epsPrimal.toExponential(2)}), dual residual ${s.dualResidual.toExponential(2)} (tolerance ${s.epsDual.toExponential(2)})`
  return {
    coef: fromStorage(x, [x.length], 'float64'),
    objective: x.reduce((a, b) => a + Math.abs(b), 0),
    iterations: result.steps,
    converged: result.status === 'converged',
    status: result.status,
    message:
      result.status === 'converged'
        ? `ADMM converged: ${residuals}`
        : result.status === 'completed'
          ? `ADMM did not converge in ${cap} iterations: ${residuals}; try method 'linprog'`
          : `ADMM stopped (${result.status}): ${residuals}`,
  }
}

/** Basis pursuit as the linear program min 1^T (u + v) subject to D (u - v) = y, u, v >= 0. */
function basisPursuitByLinprog(
  dictionary: TensorLike,
  y: TensorLike,
  maxIterations: number | undefined,
  run: Partial<Omit<RunOptions, 'maxSteps' | 'start'>>,
): L1Result {
  const d = primalOf(asTensor(dictionary)) as Tensor
  if (d.shape.length !== 2) throw new OmaiError('shape', 'basisPursuit: the dictionary must be a matrix')
  const k = d.shape[1] ?? 0
  const r = linprog(
    { c: ones([2 * k]), aEq: concat([d, neg(d)], -1), bEq: y },
    { ...run, ...(maxIterations === undefined ? {} : { maxIterations }) },
  )
  const x = sub(sliceAxis(r.x, 0, 0, k), sliceAxis(r.x, 0, k, 2 * k)) as Tensor
  return {
    coef: x,
    objective: toFlat(x).reduce((a, b) => a + Math.abs(b), 0),
    iterations: r.iterations,
    converged: r.converged,
    status: r.runStatus,
    message: `linear program: ${r.message}`,
  }
}

/** Options of {@link lassoCoordinateDescent}. */
export interface LassoCoordinateDescentOptions extends Partial<Omit<RunOptions, 'maxSteps' | 'start'>> {
  /** sklearn's tol: stop once the duality gap falls to tol |y|^2 (checked when the largest update is small). */
  readonly tol?: number
  readonly maxIterations?: number
  /** A starting point, a vector (warm start; migration, D-009: was `ArrayLike<number>`). */
  readonly x0?: TensorLike
  /** The L2 weight of the elastic net (default 0, the lasso). */
  readonly l2?: number
  /** Constrain the coefficients to be non-negative (sklearn's `positive=True`; default false). */
  readonly positive?: boolean
  /**
   * A positive weight per coordinate on both penalty terms, as glmnet's `penalty.factor`: the penalty is
   * `lambda sum_j f_j |x_j| + (l2 / 2) sum_j f_j x_j^2`. Default all 1. A coordinate that is not penalised (factor 0) is
   * for the caller to project out first; the factors must be finite and positive here.
   */
  readonly penaltyFactor?: TensorLike
}

/** The positive finite per-coordinate penalty factors of a coordinate descent, or undefined when there are none. */
function penaltyFactors(given: TensorLike | undefined, k: number, who: string): Float64Array | undefined {
  if (given === undefined) return undefined
  const f = Float64Array.from(toVector(given, who))
  if (f.length !== k) throw new OmaiError('shape', `${who}: ${f.length} penalty factors for ${k} coordinates`)
  if (f.some((v) => !(v > 0) || !Number.isFinite(v)))
    throw new OmaiError('value', `${who}: penalty factors must be positive and finite`)
  return f
}

/** The weighted L1 norm and weighted sum of squares `sum_j f_j |x_j|` and `sum_j f_j x_j^2` (f = 1 when absent). */
function weightedNorms(x: Float64Array, f: Float64Array | undefined): { readonly l1: number; readonly sq: number } {
  let l1 = 0
  let sq = 0
  for (let j = 0; j < x.length; j++) {
    const v = x[j] ?? 0
    const w = f?.[j] ?? 1
    l1 += w * Math.abs(v)
    sq += w * v * v
  }
  return { l1, sq }
}

/** State of {@link lassoCoordinateDescentAlgorithm}. */
export interface LassoCoordinateDescentState {
  readonly x: Float64Array
  readonly residual: Float64Array
  readonly gap: number
  readonly maxUpdate: number
  readonly objective: number
}

/** What {@link lassoCoordinateDescentAlgorithm} and {@link lassoCoordinateDescentGramAlgorithm} write. */
export interface LassoCoordinateDescentChannels {
  readonly objective: RealSteps
  readonly gap: RealSteps
  readonly maxUpdate: RealSteps
  readonly x: TensorSteps<'float64'>
}

/**
 * The channels of {@link lassoCoordinateDescentAlgorithm} and {@link lassoCoordinateDescentGramAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lassoCoordinateDescentChannels } from 'omai-engine/optim'
 * Object.keys(lassoCoordinateDescentChannels) // => ['objective', 'gap', 'maxUpdate', 'x']
 * ```
 */
export const lassoCoordinateDescentChannels: ChannelTable<LassoCoordinateDescentChannels> = {
  objective: stepChannels.real('lasso objective', 'lower'),
  gap: stepChannels.real('duality gap'),
  maxUpdate: stepChannels.real('largest coordinate change in the sweep'),
  x: stepChannels.float64('coefficients', 'k'),
}

/**
 * Cyclic coordinate descent for the lasso (and elastic net) min |D x - y|^2 / 2 + lambda |x|_1 + (l2 / 2) |x|^2, as
 * sklearn's `enet_coordinate_descent`: exact coordinate minimisation by soft thresholding, the duality gap as the
 * stopping test. Records the objective, the gap and the largest update of each sweep.
 *
 * @param dictionary - The design `[m, k]`.
 * @param y - The response.
 * @param lambda - The L1 weight.
 * @param options - Tolerance, warm start, L2 weight and non-negativity.
 * @returns The algorithm.
 * @concept lasso
 * @index algorithm Coordinate descent for the lasso and elastic net.
 * @example
 * ```ts
 * import { lassoCoordinateDescentAlgorithm } from 'omai-engine/optim'
 * lassoCoordinateDescentAlgorithm([[1, 0], [0, 1]], [1, 0], 0.1).name // => 'lassoCd'
 * ```
 */
export function lassoCoordinateDescentAlgorithm(
  dictionary: TensorLike,
  y: TensorLike,
  lambda: number,
  options: LassoCoordinateDescentOptions = {},
): Algorithm<LassoCoordinateDescentState, keyof LassoCoordinateDescentChannels> {
  const d = matrix(dictionary, 'lassoCoordinateDescent')
  const yv = vector(y)
  const l2 = options.l2 ?? 0
  const positive = options.positive ?? false
  const factor = penaltyFactors(options.penaltyFactor, d.cols, 'lassoCoordinateDescent')
  const tol = (options.tol ?? 1e-4) * ddot(yv, yv)
  // The squared column norms in one pass over the rows, each summed in row order (as ddot of the column with itself).
  const norms = new Float64Array(d.cols)
  for (let i = 0; i < d.rows; i++)
    for (let j = 0; j < d.cols; j++) {
      const v = d.data[i * d.cols + j] ?? 0
      norms[j] = (norms[j] ?? 0) + v * v
    }
  const objective = (x: Float64Array, r: Float64Array): number => {
    const { l1, sq } = weightedNorms(x, factor)
    return ddot(r, r) / 2 + penaltyOf(lambda, l1) + penaltyOf(l2 / 2, sq)
  }
  const dualityGap = (x: Float64Array, r: Float64Array): number => {
    // sklearn's gap for the elastic net (in the scaling |r|^2 / 2 + lambda |x|_1 + l2 |x|^2 / 2).
    const corr = correlations(d, r)
    let dualNorm = 0
    for (let j = 0; j < d.cols; j++) {
      const w = factor?.[j] ?? 1
      const v = ((corr[j] ?? 0) - penaltyOf(l2 * w, x[j] ?? 0)) / w
      dualNorm = Math.max(dualNorm, positive ? v : Math.abs(v))
    }
    const rNorm2 = ddot(r, r)
    const { l1, sq: wNorm2 } = weightedNorms(x, factor)
    let constant = 1
    let gap: number
    if (dualNorm > lambda) {
      constant = lambda / dualNorm
      gap = 0.5 * rNorm2 * (1 + constant * constant)
    } else gap = rNorm2
    gap += penaltyOf(lambda, l1) - constant * ddot(r, yv) + penaltyOf(0.5 * l2 * (1 + constant * constant), wNorm2)
    return gap
  }
  return {
    name: 'lassoCd',
    config: { lambda, l2, tol, positive } as Json,
    schema: channels({
      metrics: {
        objective: {
          description: lassoCoordinateDescentChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        gap: { description: lassoCoordinateDescentChannels.gap.description, direction: 'lower', quantity: 'gap' },
        maxUpdate: { description: lassoCoordinateDescentChannels.maxUpdate.description, quantity: 'change' },
      },
      tensors: { x: { role: 'param', description: lassoCoordinateDescentChannels.x.description, shape: ['k'] } },
    }),
    init: () => {
      const x = Float64Array.from(options.x0 === undefined ? new Float64Array(d.cols) : toVector(options.x0, 'lasso'))
      const r = daxpy(-1, dgemv(d.data, d.rows, d.cols, x), yv)
      return { x, residual: r, gap: Infinity, maxUpdate: Infinity, objective: objective(x, r) }
    },
    step: (s) => {
      const x = Float64Array.from(s.x)
      const r = Float64Array.from(s.residual)
      let maxUpdate = 0
      let maxW = 0
      for (let j = 0; j < d.cols; j++) {
        const nj = norms[j] ?? 0
        if (nj === 0) continue
        const old = x[j] ?? 0
        let rho = 0
        for (let i = 0; i < d.rows; i++) rho += (d.data[i * d.cols + j] ?? 0) * (r[i] ?? 0)
        rho += nj * old
        const fj = factor?.[j] ?? 1
        const next = positive
          ? Math.max(rho - lambda * fj, 0) / (nj + l2 * fj)
          : (Math.sign(rho) * Math.max(Math.abs(rho) - lambda * fj, 0)) / (nj + l2 * fj)
        if (next !== old) {
          for (let i = 0; i < d.rows; i++) r[i] = (r[i] ?? 0) - (d.data[i * d.cols + j] ?? 0) * (next - old)
          x[j] = next
        }
        maxUpdate = Math.max(maxUpdate, Math.abs(next - old))
        maxW = Math.max(maxW, Math.abs(next))
      }
      const small = maxW === 0 || maxUpdate / maxW < (options.tol ?? 1e-4)
      const gap = small ? dualityGap(x, r) : Infinity
      return { x, residual: r, gap, maxUpdate, objective: objective(x, r) }
    },
    // The start is not judged: an infinite penalty charges a non-zero warm start an infinite objective, which the first
    // sweep removes.
    done: (s, t) => (t > 0 ? divergedIfNotFinite(s.objective) : undefined) ?? (s.gap <= tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged' ? toleranceStop('duality gap below tolerance', s.gap, tol) : undefined,
    observe: (s): ObservationOf<LassoCoordinateDescentChannels> => ({
      metrics: { objective: s.objective, gap: s.gap, maxUpdate: s.maxUpdate },
      tensors: { x: { role: 'param', value: s.x } },
    }),
  }
}

/** State of {@link lassoCoordinateDescentGramAlgorithm}: the coefficients and Q x, kept up to date coordinate by coordinate. */
export interface LassoCoordinateDescentGramState {
  readonly x: Float64Array
  readonly qx: Float64Array
  readonly gap: number
  readonly maxUpdate: number
  readonly objective: number
}

/**
 * Cyclic coordinate descent for the lasso and elastic net on the Gram form, as sklearn's
 * `enet_coordinate_descent_gram`: given Q = D^T D, q = D^T y and |y|^2, min |D x - y|^2 / 2 + lambda |x|_1 +
 * (l2 / 2) |x|^2 is solved without the design, each coordinate update costing O(k) (O(m) in the residual form of
 * {@link lassoCoordinateDescentAlgorithm}). It is what scikit-learn's paths use when there are more samples than
 * features: Q is formed once for every penalty. The duality gap, from Q x, is the stopping test.
 *
 * @param gram - Q = D^T D `[k, k]`.
 * @param xty - q = D^T y `[k]`.
 * @param yty - |y|^2.
 * @param lambda - The L1 weight.
 * @param options - Tolerance (relative to |y|^2, default 1e-4), warm start, L2 weight and non-negativity.
 * @returns The algorithm.
 * @throws OmaiError with code `shape` unless Q is square and q matches it.
 * @concept lasso
 * @example
 * ```ts
 * import { lassoCoordinateDescentGramAlgorithm } from 'omai-engine/optim'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // D the identity and y = [3, 0.5]: Q = I, q = y, |y|^2 = 9.25; lambda = 1 soft-thresholds y.
 * const alg = lassoCoordinateDescentGramAlgorithm([[1, 0], [0, 1]], [3, 0.5], 9.25, 1)
 * Array.from(runAlgorithm(alg, { maxSteps: 10 }).state.x) // => [2, 0]
 * ```
 */
export function lassoCoordinateDescentGramAlgorithm(
  gram: TensorLike,
  xty: TensorLike,
  yty: number,
  lambda: number,
  options: LassoCoordinateDescentOptions = {},
): Algorithm<LassoCoordinateDescentGramState, keyof LassoCoordinateDescentChannels> {
  const q = matrix(gram, 'lassoCoordinateDescentGram')
  const b = vector(xty)
  const k = q.rows
  if (q.cols !== k || b.length !== k)
    throw new OmaiError('shape', 'lassoCoordinateDescentGram: Q must be square and q of its size')
  const l2 = options.l2 ?? 0
  const positive = options.positive ?? false
  const factor = penaltyFactors(options.penaltyFactor, k, 'lassoCoordinateDescentGram')
  const tol = (options.tol ?? 1e-4) * yty
  // |r|^2 = |y|^2 - 2 x^T q + x^T Q x, from the kept Q x.
  const residual2 = (x: Float64Array, qx: Float64Array): number => yty - 2 * ddot(x, b) + ddot(x, qx)
  const objective = (x: Float64Array, qx: Float64Array): number => {
    const { l1, sq } = weightedNorms(x, factor)
    return residual2(x, qx) / 2 + penaltyOf(lambda, l1) + penaltyOf(l2 / 2, sq)
  }
  const dualityGap = (x: Float64Array, qx: Float64Array): number => {
    // As the residual form, with D^T r = q - Q x and r^T y = |y|^2 - x^T q.
    let dualNorm = 0
    for (let j = 0; j < k; j++) {
      const w = factor?.[j] ?? 1
      const v = ((b[j] ?? 0) - (qx[j] ?? 0) - penaltyOf(l2 * w, x[j] ?? 0)) / w
      dualNorm = Math.max(dualNorm, positive ? v : Math.abs(v))
    }
    const rNorm2 = residual2(x, qx)
    let constant = 1
    let gap: number
    if (dualNorm > lambda) {
      constant = lambda / dualNorm
      gap = 0.5 * rNorm2 * (1 + constant * constant)
    } else gap = rNorm2
    const { l1, sq } = weightedNorms(x, factor)
    gap += penaltyOf(lambda, l1) - constant * (yty - ddot(x, b)) + penaltyOf(0.5 * l2 * (1 + constant * constant), sq)
    return gap
  }
  return {
    name: 'lassoCdGram',
    config: { lambda, l2, tol, positive } as Json,
    schema: channels({
      metrics: {
        objective: {
          description: lassoCoordinateDescentChannels.objective.description,
          direction: 'lower',
          quantity: 'objective',
        },
        gap: { description: lassoCoordinateDescentChannels.gap.description, direction: 'lower', quantity: 'gap' },
        maxUpdate: { description: lassoCoordinateDescentChannels.maxUpdate.description, quantity: 'change' },
      },
      tensors: { x: { role: 'param', description: lassoCoordinateDescentChannels.x.description, shape: ['k'] } },
    }),
    init: () => {
      const x = Float64Array.from(options.x0 === undefined ? new Float64Array(k) : toVector(options.x0, 'lasso'))
      const qx = dgemv(q.data, k, k, x)
      return { x, qx, gap: Infinity, maxUpdate: Infinity, objective: objective(x, qx) }
    },
    step: (s) => {
      const x = Float64Array.from(s.x)
      const qx = Float64Array.from(s.qx)
      let maxUpdate = 0
      let maxW = 0
      for (let j = 0; j < k; j++) {
        const qjj = q.data[j * k + j] ?? 0
        if (qjj === 0) continue
        const old = x[j] ?? 0
        // Take coordinate j out of Q x, update it, put it back (scikit-learn's order of operations).
        if (old !== 0) for (let i = 0; i < k; i++) qx[i] = (qx[i] ?? 0) - old * (q.data[j * k + i] ?? 0)
        const rho = (b[j] ?? 0) - (qx[j] ?? 0)
        const fj = factor?.[j] ?? 1
        const next = positive
          ? Math.max(rho - lambda * fj, 0) / (qjj + l2 * fj)
          : (Math.sign(rho) * Math.max(Math.abs(rho) - lambda * fj, 0)) / (qjj + l2 * fj)
        if (next !== 0) for (let i = 0; i < k; i++) qx[i] = (qx[i] ?? 0) + next * (q.data[j * k + i] ?? 0)
        x[j] = next
        maxUpdate = Math.max(maxUpdate, Math.abs(next - old))
        maxW = Math.max(maxW, Math.abs(next))
      }
      const small = maxW === 0 || maxUpdate / maxW < (options.tol ?? 1e-4)
      const gap = small ? dualityGap(x, qx) : Infinity
      return { x, qx, gap, maxUpdate, objective: objective(x, qx) }
    },
    // The start is not judged: an infinite penalty charges a non-zero warm start an infinite objective, which the first
    // sweep removes.
    done: (s, t) => (t > 0 ? divergedIfNotFinite(s.objective) : undefined) ?? (s.gap <= tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged' ? toleranceStop('duality gap below tolerance', s.gap, tol) : undefined,
    observe: (s): ObservationOf<LassoCoordinateDescentChannels> => ({
      metrics: { objective: s.objective, gap: s.gap, maxUpdate: s.maxUpdate },
      tensors: { x: { role: 'param', value: s.x } },
    }),
  }
}

/**
 * The lasso by coordinate descent (sklearn.linear_model.Lasso with alpha = lambda / m and no intercept).
 *
 * @param dictionary - The design `[m, k]`.
 * @param y - The response.
 * @param lambda - The L1 weight.
 * @param options - Tolerance (default 1e-4, as sklearn), warm start, L2 weight, iteration cap (default 1000).
 * @returns The coefficients.
 * @concept lasso
 * @example
 * ```ts
 * import { lassoCoordinateDescent } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(lassoCoordinateDescent([[1, 0], [0, 1]], [3, 0.5], 1).coef) // => [2, 0]
 * ```
 */
export function lassoCoordinateDescent(
  dictionary: TensorLike,
  y: TensorLike,
  lambda: number,
  options: LassoCoordinateDescentOptions = {},
): L1Result {
  const { tol: _t, x0: _x, l2: _l, positive: _p, maxIterations, ...run } = options
  const result = runAlgorithm(lassoCoordinateDescentAlgorithm(dictionary, y, lambda, options), {
    ...run,
    maxSteps: maxIterations ?? 1000,
  })
  const s = result.state
  return {
    coef: fromStorage(Float64Array.from(s.x), [s.x.length], 'float64'),
    objective: s.objective,
    iterations: result.steps,
    converged: result.status === 'converged',
    status: result.status,
    message:
      result.status === 'converged'
        ? `coordinate descent converged: duality gap ${s.gap.toExponential(2)}`
        : `coordinate descent ${result.status === 'completed' ? 'reached the iteration cap' : `stopped (${result.status})`} with duality gap ${s.gap.toExponential(2)}`,
  }
}

/**
 * Basis pursuit denoising min |D x - y|^2 / 2 + lambda |x|_1 (the lasso of signal processing), by coordinate descent.
 *
 * @param dictionary - The dictionary `[m, k]`.
 * @param y - The signal.
 * @param lambda - The L1 weight.
 * @param options - As {@link lassoCoordinateDescent} (tolerance default 1e-10 here).
 * @returns The coefficients.
 * @concept compressed-sensing
 * @example
 * ```ts
 * import { basisPursuitDenoising } from 'omai-engine/optim'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(basisPursuitDenoising([[1, 0], [0, 1]], [3, -0.5], 1).coef) // => [2, 0]
 * ```
 */
export function basisPursuitDenoising(
  dictionary: TensorLike,
  y: TensorLike,
  lambda: number,
  options: LassoCoordinateDescentOptions = {},
): L1Result {
  return lassoCoordinateDescent(dictionary, y, lambda, { tol: 1e-10, ...options })
}
