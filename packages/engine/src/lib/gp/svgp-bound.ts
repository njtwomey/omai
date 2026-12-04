/**
 * The evidence lower bound of the stochastic variational Gaussian process (Hensman, Fusi and Lawrence 2013; Hensman,
 * Matthews and Ghahramani 2015) as a differentiable function, and what is read from it: the marginals of the latent
 * function at any inputs under q(u) = N(m, S) over the values at the inducing inputs, in the whitened parameterisation
 * u = L v (Murray and Adams 2010; Salimbeni and Deisenroth 2017) or the plain one; the bound on a minibatch scaled by
 * N / B; the closed-form optimal q(u) for a Gaussian likelihood (Titsias 2009), which is the reference the stochastic fit
 * is checked against. Everything is tensors and differentiable in the inducing inputs, the kernel's hyperparameters, the
 * likelihood's parameters and the two parameters of q.
 */

import { OmaiError } from '../base/index.ts'
import type { Kernel } from '../kernels/index.ts'
import { asRows } from '../kernels/index.ts'
import { cholesky, choleskyLogdet, choSolve, inv, solveTriangular } from '../numerics/linalg/index.ts'
import type { QuadratureRule } from '../numerics/quadrature/index.ts'
import {
  abs,
  add,
  diagonal,
  div,
  eye,
  log,
  matmul,
  maximum,
  mul,
  promoteFloat,
  reshape,
  sliceAxis,
  square,
  sub,
  sum,
  type TensorLike,
  toFlat,
  transpose,
  tril,
  type Value,
} from '../tensor/index.ts'
import {
  expectedLogLik,
  type SvgpLikelihood,
  type SvgpLikelihoodParams,
  svgpLikelihoods,
  svgpQuadrature,
} from './svgp-likelihood.ts'

/**
 * The variational distribution over the inducing values: the mean `[m]`, the covariance `[m, m]` and, when the caller has
 * it from a factor, its log determinant (otherwise it is computed from a Cholesky factor of the covariance). In the
 * whitened parameterisation these describe v with u = L v; in the plain one, u itself.
 */
export interface SvgpVariational {
  readonly mean: Value
  readonly covariance: Value
  readonly logdet?: Value
}

/**
 * q from a mean and a lower-triangular factor of its covariance: S = L L^T and log det S = 2 sum log |L_ii|, with the
 * entries above the diagonal ignored.
 *
 * @param mean - The mean `[m]`.
 * @param factor - The factor `[m, m]` (its lower triangle is read).
 * @returns The variational distribution.
 * @concept sparse-gaussian-processes
 * @example
 * ```ts
 * import { sqrtVariational } from 'omai-engine/gp'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(sqrtVariational(tensor([0, 0]), tensor([[2, 0], [1, 1]])).covariance) // => [[4, 2], [2, 2]]
 * ```
 */
export function sqrtVariational(mean: Value, factor: Value): SvgpVariational {
  const L = tril(factor)
  return {
    mean,
    covariance: matmul(L, transpose(L)),
    logdet: mul(sum(log(abs(diagonal(L)))), 2),
  }
}

/** What the bound is a function of, beside the data and q. */
export interface SvgpProblem {
  /** The kernel, with its hyperparameters (traced when they are differentiated). */
  readonly kernel: Kernel
  readonly likelihood: SvgpLikelihood
  /** The likelihood's parameters (unconstrained). */
  readonly likelihoodParams: SvgpLikelihoodParams
  /** The inducing inputs `[m, d]`. */
  readonly z: Value
  /** Whether q is over the whitened values v, u = L v (default true). */
  readonly whiten: boolean
  /** Added to the diagonal of the inducing kernel matrix, relative to its mean diagonal. */
  readonly jitter: number
  /** The Gauss-Hermite rule of the likelihoods without a closed form. */
  readonly rule: QuadratureRule
}

/** The pieces of the bound. */
export interface SvgpTerms {
  /** The bound: `expectedLogLik - kl`. */
  readonly elbo: Value
  /** The expected log likelihood, summed over the points and multiplied by `scale` (N / B on a minibatch). */
  readonly expectedLogLik: Value
  /** KL(q(u) || p(u)). */
  readonly kl: Value
}

/** The marginals of the latent function at inputs, with the factor of the inducing kernel matrix. */
export interface SvgpMarginals {
  readonly mean: Value
  readonly variance: Value
}

/**
 * The lower Cholesky factor L of the inducing kernel matrix, `K_mm + jitter * mean(diag K_mm) I = L L^T`: the matrix that
 * whitens the inducing values (u = L v), differentiable in the inducing inputs and the hyperparameters.
 *
 * @param kernel - The kernel.
 * @param z - The inducing inputs `[m, d]`.
 * @param jitter - Relative to the mean diagonal (default 1e-6).
 * @returns The factor `[m, m]`.
 * @concept sparse-gaussian-processes
 * @example
 * ```ts
 * import { svgpInducingFactor } from 'omai-engine/gp'
 * import { rbfKernel } from 'omai-engine/kernels'
 * import { toFlat } from 'omai-engine/tensor'
 * Math.round(toFlat(svgpInducingFactor(rbfKernel(), [[0], [5]], 0))[0] * 1e6) / 1e6 // => 1
 * ```
 */
export function svgpInducingFactor(kernel: Kernel, z: TensorLike, jitter = 1e-6): Value {
  const zv = asRows(z, 'svgpInducingFactor').rows
  const m = zv.shape[0] ?? 0
  const Kmm = kernel.k(zv)
  return cholesky(add(Kmm, mul(eye(m), mul(sum(diagonal(Kmm)), jitter / m))))
}

const inducingFactor = (problem: SvgpProblem): Value => svgpInducingFactor(problem.kernel, problem.z, problem.jitter)

function marginalsWith(problem: SvgpProblem, L: Value, q: SvgpVariational, x: Value): SvgpMarginals {
  const m = problem.z.shape[0] ?? 0
  const Kmx = problem.kernel.k(problem.z, x)
  const A = problem.whiten ? solveTriangular(L, Kmx, { lower: true }) : choSolve(L, Kmx)
  const mean = reshape(matmul(transpose(A), reshape(q.mean, [m, 1])), [-1])
  const explained = problem.whiten ? sum(square(A), 0) : sum(mul(A, Kmx), 0)
  const spread = sum(mul(A, matmul(q.covariance, A)), 0)
  return { mean, variance: maximum(add(sub(problem.kernel.diag(x), explained), spread), 1e-12) }
}

/**
 * The mean and variance of the latent function f(x) at the rows of x under q: `a^T m` and
 * `k(x, x) - a^T K_mm a + a^T S a` with `a = K_mm^-1 k_m(x)` (whitened: `a = L^-1 k_m(x)` and the middle term is `a^T a`).
 *
 * @param problem - The kernel, likelihood, inducing inputs and whitening.
 * @param q - The variational distribution.
 * @param x - The inputs `[b, d]`.
 * @returns The mean and variance `[b]`, differentiable.
 * @concept sparse-gaussian-processes
 * @example
 * ```ts
 * import { svgpLikelihoods, svgpMarginals, svgpQuadrature } from 'omai-engine/gp'
 * import { rbfKernel } from 'omai-engine/kernels'
 * import { eye, tensor, toFlat, zeros } from 'omai-engine/tensor'
 * const lik = svgpLikelihoods.make({ kind: 'gaussian' })
 * const problem = { kernel: rbfKernel(), likelihood: lik, likelihoodParams: lik.initial(), z: tensor([[0], [1]]),
 *   whiten: true, jitter: 1e-9, rule: svgpQuadrature(5) }
 * // q equal to the prior (m = 0, S = I whitened): the marginal is the prior's, mean 0 and variance k(x, x) = 1.
 * const r = svgpMarginals(problem, { mean: zeros([2]), covariance: eye(2) }, tensor([[0.5]]))
 * [toFlat(r.mean)[0], Math.round(toFlat(r.variance)[0] * 1e6) / 1e6] // => [0, 1]
 * ```
 */
export function svgpMarginals(problem: SvgpProblem, q: SvgpVariational, x: TensorLike): SvgpMarginals {
  return marginalsWith(problem, inducingFactor(problem), q, asRows(x, 'svgpMarginals').rows)
}

/**
 * The bound on a batch: `scale * sum_i E_q(f_i)[log p(y_i | f_i)] - KL(q(u) || p(u))`, with the expectation closed form for
 * a Gaussian likelihood and Gauss-Hermite quadrature over the marginal of each point otherwise. With `scale = N / B`
 * for a batch of B of the N points, the bound is an unbiased estimate of the bound on all of them. The KL is
 * `1/2 (tr S + m^T m - M - log det S)` whitened, and
 * `1/2 (tr(K^-1 S) + m^T K^-1 m - M + log det K - log det S)` with the plain parameterisation.
 *
 * @param problem - The kernel, likelihood, inducing inputs and whitening.
 * @param q - The variational distribution.
 * @param x - The inputs of the batch `[b, d]`.
 * @param y - The observations of the batch `[b]`.
 * @param scale - N / B (default 1: the batch is everything).
 * @returns The bound, its expected-log-likelihood part and the KL, differentiable in everything.
 * @concept sparse-gaussian-processes
 * @reference J. Hensman, N. Fusi and N. D. Lawrence, Gaussian processes for big data (UAI 2013).
 * @example
 * ```ts
 * import { svgpLikelihoods, svgpQuadrature, svgpTerms } from 'omai-engine/gp'
 * import { rbfKernel } from 'omai-engine/kernels'
 * import { eye, tensor, toFlat, zeros } from 'omai-engine/tensor'
 * const lik = svgpLikelihoods.make({ kind: 'gaussian' })
 * const problem = { kernel: rbfKernel(), likelihood: lik, likelihoodParams: lik.initial(), z: tensor([[0], [1]]),
 *   whiten: true, jitter: 1e-9, rule: svgpQuadrature(5) }
 * // q equal to the prior has no KL.
 * const t = svgpTerms(problem, { mean: zeros([2]), covariance: eye(2) }, tensor([[0.5]]), tensor([0.3]))
 * Math.abs(toFlat(t.kl)[0]) < 1e-12 // => true
 * ```
 */
export function svgpTerms(
  problem: SvgpProblem,
  q: SvgpVariational,
  x: TensorLike,
  y: TensorLike,
  scale = 1,
): SvgpTerms {
  const xv = asRows(x, 'svgpTerms').rows
  const yv = promoteFloat(y)[0] as Value
  const b = xv.shape[0] ?? 0
  if (yv.shape.length !== 1 || yv.shape[0] !== b)
    throw new OmaiError('shape', `svgpTerms: y must be [${b}], got [${yv.shape.join(', ')}]`)
  const L = inducingFactor(problem)
  const m = problem.z.shape[0] ?? 0
  const { mean, variance } = marginalsWith(problem, L, q, xv)
  const ell = mul(
    sum(expectedLogLik(problem.likelihood, yv, mean, variance, problem.likelihoodParams, problem.rule)),
    scale,
  )
  const logdetS = q.logdet ?? choleskyLogdet(cholesky(q.covariance))
  const column = reshape(q.mean, [m, 1])
  const trace = sum(diagonal(problem.whiten ? q.covariance : choSolve(L, q.covariance)))
  const quad = problem.whiten ? sum(square(q.mean)) : sum(square(solveTriangular(L, column, { lower: true })))
  const prior = problem.whiten ? 0 : choleskyLogdet(L)
  const kl = mul(sub(add(add(trace, quad), prior), add(logdetS, m)), 0.5)
  return { elbo: sub(ell, kl), expectedLogLik: ell, kl }
}

/**
 * The bound on all the points, as a number, summed over chunks of rows so that its memory is that of a chunk: the
 * expected log likelihoods add up and the KL is taken once.
 *
 * @param problem - The kernel, likelihood, inducing inputs and whitening.
 * @param q - The variational distribution.
 * @param x - All the inputs `[n, d]`.
 * @param y - All the observations `[n]`.
 * @param chunk - Rows per chunk (default 2048).
 * @returns The bound.
 * @concept sparse-gaussian-processes
 * @example
 * ```ts
 * import { svgpFullBound, svgpLikelihoods, svgpQuadrature } from 'omai-engine/gp'
 * import { rbfKernel } from 'omai-engine/kernels'
 * import { eye, tensor, zeros } from 'omai-engine/tensor'
 * const lik = svgpLikelihoods.make({ kind: 'gaussian' })
 * const problem = { kernel: rbfKernel(), likelihood: lik, likelihoodParams: lik.initial(), z: tensor([[0], [1]]),
 *   whiten: true, jitter: 1e-9, rule: svgpQuadrature(5) }
 * const q = { mean: zeros([2]), covariance: eye(2) }
 * const x = tensor([[0.1], [0.4], [0.9]])
 * const y = tensor([0, 1, 0])
 * Math.abs(svgpFullBound(problem, q, x, y, 2) - svgpFullBound(problem, q, x, y, 3)) < 1e-12 // => true
 * ```
 */
export function svgpFullBound(
  problem: SvgpProblem,
  q: SvgpVariational,
  x: TensorLike,
  y: TensorLike,
  chunk = 2048,
): number {
  const xv = asRows(x, 'svgpFullBound').rows
  const yv = promoteFloat(y)[0] as Value
  const n = xv.shape[0] ?? 0
  let ell = 0
  let kl = 0
  for (let start = 0; start < n || start === 0; start += chunk) {
    const stop = Math.min(n, start + chunk)
    const t = svgpTerms(problem, q, sliceAxis(xv, 0, start, stop), sliceAxis(yv, 0, start, stop))
    ell += toFlat(t.expectedLogLik)[0] as number
    kl = toFlat(t.kl)[0] as number
  }
  return ell - kl
}

/** Options of {@link svgpElbo}. */
export interface SvgpElboOptions {
  /** The kernel. */
  readonly kernel: Kernel
  /** The likelihood (default `svgpLikelihoods.make({ kind: 'gaussian' })`). */
  readonly likelihood?: SvgpLikelihood
  /** The likelihood's parameters, unconstrained (default its starting values). */
  readonly likelihoodParams?: SvgpLikelihoodParams
  /** Inputs `[b, d]`. */
  readonly x: TensorLike
  /** Observations `[b]`. */
  readonly y: TensorLike
  /** Inducing inputs `[m, d]`. */
  readonly z: TensorLike
  /** The mean of q `[m]`. */
  readonly mean: TensorLike
  /** A lower factor of the covariance of q `[m, m]`; give this or `covariance`. */
  readonly factor?: TensorLike
  /** The covariance of q `[m, m]`. */
  readonly covariance?: TensorLike
  /** Whether q is over the whitened values (default true). */
  readonly whiten?: boolean
  /** Relative jitter of the inducing kernel matrix (default 1e-6). */
  readonly jitter?: number
  /** Gauss-Hermite nodes (default 20). */
  readonly points?: number
  /** N / B for a batch of B of N points (default 1). */
  readonly scale?: number
}

/** The numbers of {@link svgpElbo}. */
export interface SvgpElboValue {
  readonly elbo: number
  readonly expectedLogLik: number
  readonly kl: number
}

/**
 * The bound at given parameters as numbers, from tensors or arrays: the entry point for reading the bound, checking it
 * against references and comparing minibatches. See {@link svgpTerms} for what it is.
 *
 * @param options - The kernel, data, inducing inputs and q, with the likelihood and the batch scale.
 * @returns The bound, its expected-log-likelihood part and the KL.
 * @throws OmaiError `value` when neither or both of `factor` and `covariance` are given.
 * @concept sparse-gaussian-processes
 * @index function The evidence lower bound of a variational Gaussian process at given parameters.
 * @example
 * ```ts
 * import { svgpElbo } from 'omai-engine/gp'
 * import { rbfKernel } from 'omai-engine/kernels'
 * const x = [[0], [1], [2]]
 * // q equal to the prior leaves only the expected log likelihood: the bound is the expected log likelihood.
 * const r = svgpElbo({ kernel: rbfKernel(), x, y: [0, 1, 0], z: x, mean: [0, 0, 0], factor: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] })
 * Math.abs(r.kl) < 1e-12 // => true
 * ```
 */
export function svgpElbo(options: SvgpElboOptions): SvgpElboValue {
  const lik = options.likelihood ?? svgpLikelihoods.make({ kind: 'gaussian' })
  const given = (options.factor === undefined ? 0 : 1) + (options.covariance === undefined ? 0 : 1)
  if (given !== 1) throw new OmaiError('value', 'svgpElbo: give exactly one of factor and covariance')
  const mean = promoteFloat(options.mean)[0] as Value
  const q: SvgpVariational =
    options.factor !== undefined
      ? sqrtVariational(mean, promoteFloat(options.factor)[0] as Value)
      : { mean, covariance: promoteFloat(options.covariance as TensorLike)[0] as Value }
  const problem: SvgpProblem = {
    kernel: options.kernel,
    likelihood: lik,
    likelihoodParams: options.likelihoodParams ?? lik.initial(),
    z: asRows(options.z, 'svgpElbo').rows,
    whiten: options.whiten ?? true,
    jitter: options.jitter ?? 1e-6,
    rule: svgpQuadrature(options.points ?? 20),
  }
  const t = svgpTerms(problem, q, options.x, options.y, options.scale ?? 1)
  return {
    elbo: toFlat(t.elbo)[0] as number,
    expectedLogLik: toFlat(t.expectedLogLik)[0] as number,
    kl: toFlat(t.kl)[0] as number,
  }
}

/** Options of {@link svgpOptimalQ}. */
export interface SvgpOptimalOptions {
  readonly whiten?: boolean
  readonly jitter?: number
}

/**
 * The optimal q(u) of the bound for a Gaussian likelihood with noise variance `noise` (Titsias 2009), in closed form:
 * whitened, `S = (I + A A^T / noise)^-1` and `m = S A y / noise` with `A = L^-1 K_mn`; for the plain
 * parameterisation the same distribution mapped through `u = L v`. At this q the bound is the variational free energy
 * of the sparse GP (`sparseBound('vfe', ...)`), and with Z = X the exact log marginal likelihood.
 *
 * @param kernel - The kernel.
 * @param x - Inputs `[n, d]`.
 * @param y - Observations `[n]`.
 * @param z - Inducing inputs `[m, d]`.
 * @param noise - The noise variance of the Gaussian likelihood.
 * @param options - Whitening (default true) and relative jitter (default 1e-6).
 * @returns The mean and covariance of q.
 * @concept sparse-gaussian-processes
 * @reference M. Titsias, Variational learning of inducing variables in sparse Gaussian processes (AISTATS 2009).
 * @example
 * ```ts
 * import { svgpOptimalQ } from 'omai-engine/gp'
 * import { rbfKernel } from 'omai-engine/kernels'
 * const x = [[0], [1], [2]]
 * svgpOptimalQ(rbfKernel(), x, [0, 1, 0], x, 0.1).covariance.shape // => [3, 3]
 * ```
 */
export function svgpOptimalQ(
  kernel: Kernel,
  x: TensorLike,
  y: TensorLike,
  z: TensorLike,
  noise: number,
  options: SvgpOptimalOptions = {},
): SvgpVariational {
  const whiten = options.whiten ?? true
  const zv = asRows(z, 'svgpOptimalQ').rows
  const m = zv.shape[0] ?? 0
  const L = svgpInducingFactor(kernel, zv, options.jitter ?? 1e-6)
  const A = solveTriangular(L, kernel.k(zv, asRows(x, 'svgpOptimalQ').rows), { lower: true })
  const P = add(eye(m), div(matmul(A, transpose(A)), noise))
  const S = inv(P, { assume: 'spd' })
  const yv = reshape(promoteFloat(y)[0] as Value, [-1, 1])
  const mean = reshape(div(matmul(S, matmul(A, yv)), noise), [m])
  if (whiten) return { mean, covariance: S }
  return {
    mean: reshape(matmul(L, reshape(mean, [m, 1])), [m]),
    covariance: matmul(matmul(L, S), transpose(L)),
  }
}
