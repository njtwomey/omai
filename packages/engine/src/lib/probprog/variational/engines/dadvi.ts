/**
 * Deterministic ADVI (DADVI, Giordano, Ingram and Broderick 2024): the Gaussian variational family on the unconstrained scale (mean-field
 * or full-rank) fitted to a program's posterior by maximising a sample-average approximation of the ELBO, in which the base noise of the
 * reparameterised draws is drawn once and then held fixed. The objective is an ordinary smooth deterministic function of the variational
 * parameters, so a quasi-Newton method (L-BFGS) converges to a tight optimum with no stochastic-gradient noise and no step size to
 * tune. What the approximation costs is a finite-S bias (the optimum of the sample average is a little too good for its own draws), which
 * is reported with a standard error of the objective and an estimate of the bias from fresh draws. The objective, the fit, the posterior
 * and the one-call `dadvi` are here; the linear-response correction of the covariance is in `linear-response.ts` and the steppable
 * method in `methods/svi-deterministic-method.ts`.
 */

import { OmaiError } from '../../../base/index.ts'
import { multivariateNormal, normal } from '../../../dists/index.ts'
import { cholesky, inv } from '../../../numerics/linalg/index.ts'
import { lbfgs } from '../../../optim/index.ts'
import { foldIn, type Key, normal as normalDraws } from '../../../random/index.ts'
import {
  add,
  arange,
  cast,
  concat,
  diag,
  equal,
  exp,
  fromStorage,
  full,
  item,
  log,
  matmul,
  mean,
  mul,
  neg,
  nonzero,
  primalOf,
  reshape,
  scatterAdd,
  sliceAxis,
  square,
  stack,
  std,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  transpose,
  tri,
  type Value,
  where,
} from '../../../tensor/index.ts'
import {
  constrainDraws,
  findInitialParams,
  type InitStrategy,
  initToMedian,
  potentialEnergy,
  type UnconstrainedModel,
} from '../../density.ts'
import { type EngineRunOptions, runTracing } from '../../engines/engine.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import type { Model } from '../../primitives.ts'

/** The Gaussian family of the fit on the unconstrained vector: independent coordinates, or a full covariance by its Cholesky factor. */
export type DadviFamily = 'meanField' | 'fullRank'

/**
 * Base noise for the sample-average objective: S draws of a standard normal vector of dimension D, `[S, D]`. With `matchMoments` the
 * draws are centred and whitened so that their sample mean is exactly 0 and their sample covariance exactly the identity (it needs S > D):
 * then the objective is exact for any log density that is a quadratic (a Gaussian target), because only those two moments enter it, and a
 * smoother estimate of the objective for the others.
 *
 * @param key - The key.
 * @param draws - S.
 * @param dim - D.
 * @param matchMoments - Whether to centre and whiten the draws (default false).
 * @returns The draws.
 * @throws OmaiError with code `value` for S not above D when matching moments.
 * @concept variational-inference
 * @example
 * ```ts
 * import { baseDraws } from 'omai-engine/probprog/variational'
 * import { key } from 'omai-engine/random'
 * import { matmul, toArray, transpose } from 'omai-engine/tensor'
 * const e = baseDraws(key(0), 8, 2, true)
 * toArray(matmul(transpose(e), e)).map((r) => r.map((v) => Math.round(v * 1e9) / 1e9)) // => [[8, 0], [0, 8]]
 * ```
 */
export function baseDraws(key: Key, draws: number, dim: number, matchMoments = false): Tensor {
  const e = normalDraws(key, [draws, dim])
  if (!matchMoments) return e
  if (!(draws > dim))
    throw new OmaiError('value', `baseDraws: matching moments needs more draws (${draws}) than dimensions (${dim})`)
  const centred = sub(e, mean(e, 0)) as Tensor
  const covariance = mul(matmul(transpose(centred), centred), 1 / draws) as Tensor
  return primalOf(matmul(centred, transpose(inv(cholesky(covariance)))))
}

/** Options of {@link dadviProblem}. */
export interface DadviProblemOptions {
  /** The family (default `meanField`). */
  readonly family?: DadviFamily
  /** The number S of base draws held fixed (default 30). */
  readonly draws?: number
  /** The key of the base draws (needed unless `eps` is given). */
  readonly key?: Key
  /** Centre and whiten the base draws (default false). */
  readonly matchMoments?: boolean
  /** The base noise `[S, D]` itself, in place of draws from `key` (to rebuild the objective of an earlier fit). */
  readonly eps?: Tensor
}

/**
 * The sample-average ELBO of a Gaussian family as a function of its flat parameter vector eta: the mean `[D]` and then, for the mean-field
 * family, the log standard deviations `[D]`, or, for the full-rank family, the lower-triangular Cholesky factor packed row by row
 * (`D (D + 1) / 2` numbers, the diagonal on the log scale).
 */
export interface DadviProblem {
  readonly um: UnconstrainedModel
  readonly family: DadviFamily
  readonly dim: number
  /** The number of base draws. */
  readonly draws: number
  /** The base noise, `[S, D]`. */
  readonly eps: Tensor
  /** The length of eta. */
  readonly size: number
  /** Minus the sample-average ELBO at eta: what the optimiser lowers. Differentiable. */
  neg(eta: Value): Value
  /** The ELBO term of each draw, log p(z_s) + log|J| + the entropy of the Gaussian, `[S]`: their mean is the objective. */
  terms(eta: TensorLike): Tensor
  /** The mean and the scale of the Gaussian at eta: the standard deviations `[D]` (mean-field) or the Cholesky factor `[D, D]` (full-rank). */
  split(eta: TensorLike): { readonly mean: Tensor; readonly scale: Tensor }
  /** The covariance `[D, D]` of the Gaussian at eta. */
  covariance(eta: TensorLike): Tensor
  /** The parameter vector of the Gaussian with a given mean and a diagonal scale (default 0.1 on every coordinate). */
  start(mean: TensorLike, scale?: number): Tensor
  /** The parameter vector of a Gaussian with a given mean and standard deviations `[D]` (mean-field) or Cholesky factor `[D, D]` (full-rank). */
  pack(mean: TensorLike, scale: TensorLike): Tensor
}

/**
 * The sample-average ELBO of a program's posterior for a Gaussian family on the unconstrained scale, with the base noise of its S draws
 * held fixed: F(eta) = (1/S) sum_s [log p(mu + L e_s) + log|J|] + H(q), with H the entropy of the Gaussian. It is the objective of
 * deterministic ADVI, and an estimate of the ELBO.
 *
 * @param um - The unconstrained model of the program.
 * @param options - The family, the number of draws, their key and whether to match their moments.
 * @returns The problem.
 * @throws OmaiError with code `value` for fewer than 2 draws.
 * @concept variational-inference
 * @reference R. Giordano, M. Ingram and T. Broderick, Black box variational inference with a deterministic objective: faster, more accurate, and even more black box (JMLR 25, 2024, arXiv:2304.05527).
 * @example
 * ```ts
 * import { dadviProblem, observe, potentialEnergy, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { item, tensor } from 'omai-engine/tensor'
 * const um = potentialEnergy(() => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }, undefined)
 * const p = dadviProblem(um, { key: key(0), draws: 20, matchMoments: true })
 * // At the posterior N(1, 1/2) the sample-average ELBO of moment-matched draws is the log evidence log N(2; 0, 2) = -2.2655.
 * Math.abs(-item(p.neg(p.pack(tensor([1]), tensor([Math.SQRT1_2])))) + 2.2655) < 1e-3 // => true
 * ```
 */
export function dadviProblem(um: UnconstrainedModel, options: DadviProblemOptions): DadviProblem {
  const family = options.family ?? 'meanField'
  const draws = options.eps === undefined ? (options.draws ?? 30) : (options.eps.shape[0] ?? 0)
  if (!(Number.isInteger(draws) && draws >= 2))
    throw new OmaiError('value', 'dadviProblem: draws must be an integer of at least 2')
  const D = um.dim
  if (options.eps === undefined && options.key === undefined)
    throw new OmaiError('value', 'dadviProblem: it needs a key or the base noise')
  const eps = options.eps ?? baseDraws(options.key as Key, draws, D, options.matchMoments === true)
  // The packed lower triangle of the Cholesky factor: its rows and columns, the flat index in the D x D matrix and the diagonal entries.
  const [rows, cols] = nonzero(tri(D, D)) as [Tensor<'int32'>, Tensor<'int32'>]
  const place = cast(add(mul(rows, D), cols), 'int32')
  const onDiagonal = equal(rows, cols)
  const size = family === 'meanField' ? 2 * D : D + (D * (D + 1)) / 2
  const factor = (packed: Value): Value =>
    reshape(scatterAdd([D * D], place, where(onDiagonal, exp(packed), packed), 0), [D, D])
  const constant = 0.5 * D * (1 + Math.log(2 * Math.PI))
  const entropy = (packed: Value): Value =>
    add(sum(family === 'meanField' ? packed : where(onDiagonal, packed, 0)), constant)
  const rowsOf = (eta: Value): Value => {
    const m = sliceAxis(eta, 0, 0, D)
    const rest = sliceAxis(eta, 0, D, size)
    return add(m, family === 'meanField' ? mul(eps, exp(rest)) : matmul(eps, transpose(factor(rest))))
  }
  const termsOf = (eta: Value): Value => {
    const z = rowsOf(eta)
    const h = entropy(sliceAxis(eta, 0, D, size))
    return stack(toFlat(arange(draws)).map((s) => add(um.fn(reshape(sliceAxis(z, 0, s, s + 1), [D])), h)))
  }
  const split = (eta: TensorLike): { readonly mean: Tensor; readonly scale: Tensor } => {
    const e = primalOf(eta as Value) as Tensor
    const rest = sliceAxis(e, 0, D, size)
    return {
      mean: primalOf(sliceAxis(e, 0, 0, D)),
      scale: primalOf(family === 'meanField' ? exp(rest) : factor(rest)),
    }
  }
  const covariance = (eta: TensorLike): Tensor => {
    const { scale } = split(eta)
    return primalOf(family === 'meanField' ? diag(square(scale)) : matmul(scale, transpose(scale)))
  }
  const pack = (m: TensorLike, scale: TensorLike): Tensor => {
    if (family === 'meanField') return primalOf(concat([m as Tensor, log(scale) as Tensor]))
    const lower = take(reshape(scale, [-1]), place, 0)
    return primalOf(concat([m as Tensor, where(onDiagonal, log(where(onDiagonal, lower, 1)), lower) as Tensor]))
  }
  return {
    um,
    family,
    dim: D,
    draws,
    eps,
    size,
    neg: (eta) => neg(mean(termsOf(eta))),
    terms: (eta) => primalOf(termsOf(eta as Value)),
    split,
    covariance,
    pack,
    start: (m, scale = 0.1) => pack(m, family === 'meanField' ? full([D], scale) : mul(diag(full([D], 1)), scale)),
  }
}

/** What a fit of deterministic ADVI is. */
export interface DadviFit {
  readonly family: DadviFamily
  /** The dimension of the unconstrained vector. */
  readonly dim: number
  /** The number S of base draws the objective was made from. */
  readonly draws: number
  /** The base noise `[S, D]` (kept so that the linear-response correction differentiates the same objective). */
  readonly eps: Tensor
  /** The parameter vector at the solution. */
  readonly eta: Tensor
  /** The mean of the Gaussian, `[D]`. */
  readonly mean: Tensor
  /** The standard deviations `[D]` (mean-field) or the Cholesky factor `[D, D]` (full-rank). */
  readonly scale: Tensor
  /** The sample-average ELBO at the solution: the objective the optimiser reached. */
  readonly objective: number
  /** The standard error of that objective from the spread of the S terms, sd / sqrt(S). */
  readonly standardError: number
  /**
   * The ELBO of the same Gaussian on fresh draws, an unbiased estimate of the true ELBO (a lower bound on the log evidence in
   * expectation), with its standard error; NaN with no fresh draws.
   */
  readonly fresh: { readonly value: number; readonly standardError: number; readonly draws: number }
  /**
   * The finite-S optimism of the objective: `objective - fresh.value`, how much the fixed draws flatter their own optimum (positive
   * for a small S, going to zero as S grows), with its standard error.
   */
  readonly bias: { readonly value: number; readonly standardError: number }
  /** The infinity norm of the gradient at the solution, the iterations taken and whether the optimiser met its tolerance. */
  readonly gradNorm: number
  readonly iterations: number
  readonly converged: boolean
}

/**
 * The fit record of a parameter vector eta: the objective, its standard error and, from `checkDraws` fresh draws, the estimate of the
 * finite-S bias.
 *
 * @param problem - The problem.
 * @param eta - The solution.
 * @param run - What the optimiser reached: the gradient norm, the iterations and whether it converged.
 * @param fresh - The number of fresh draws for the bias (0: none) and their key.
 * @returns The fit.
 * @concept variational-inference
 * @example
 * ```ts
 * import { dadviFit, dadviProblem, observe, potentialEnergy, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { tensor } from 'omai-engine/tensor'
 * const um = potentialEnergy(() => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }, undefined)
 * const p = dadviProblem(um, { key: key(0), draws: 20 })
 * dadviFit(p, p.pack(tensor([1]), tensor([0.7])), { gradNorm: 0, iterations: 0, converged: true }, { draws: 0, key: key(1) }).draws // => 20
 * ```
 */
export function dadviFit(
  problem: DadviProblem,
  eta: TensorLike,
  run: { readonly gradNorm: number; readonly iterations: number; readonly converged: boolean },
  fresh: { readonly draws: number; readonly key: Key },
): DadviFit {
  const t = problem.terms(eta)
  const objective = item(mean(t))
  const standardError = problem.draws > 1 ? item(std(t)) / Math.sqrt(problem.draws) : Number.NaN
  const { mean: m, scale } = problem.split(eta)
  let freshFit = { value: Number.NaN, standardError: Number.NaN, draws: 0 }
  if (fresh.draws >= 2) {
    const other = dadviProblem(problem.um, { family: problem.family, draws: fresh.draws, key: fresh.key })
    const f = other.terms(eta)
    freshFit = { value: item(mean(f)), standardError: item(std(f)) / Math.sqrt(fresh.draws), draws: fresh.draws }
  }
  return {
    family: problem.family,
    dim: problem.dim,
    draws: problem.draws,
    eps: problem.eps,
    eta: primalOf(eta as Value),
    mean: m,
    scale,
    objective,
    standardError,
    fresh: freshFit,
    bias: {
      value: objective - freshFit.value,
      standardError: Math.hypot(standardError, freshFit.standardError),
    },
    ...run,
  }
}

/**
 * The Gaussian posterior of a fit on the unconstrained scale, pushed through each site's support: the guide's own covariance (the
 * diagonal of the mean-field family, L L^T of the full-rank one) or a covariance given (the linear-response one). Draws and the log density
 * are those of the normal on the unconstrained vector, with the Jacobian of each site's transform; marginals of real sites are
 * normals. The evidence reported is the ELBO of the Gaussian on fresh draws, a lower bound on the log evidence in expectation, and
 * the diagnostics carry the objective, its standard error and the bias.
 *
 * @param um - The unconstrained model.
 * @param fit - The fit.
 * @param covariance - A covariance `[D, D]` to use in place of the fit's own (default: the fit's).
 * @returns The posterior.
 * @concept variational-inference
 * @example
 * ```ts
 * import { dadvi, dadviPosterior, observe, potentialEnergy, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const fit = dadvi(model, { key: key(0), draws: 60, matchMoments: true })
 * Math.abs(item(dadviPosterior(potentialEnergy(model, undefined), fit).mean('m')) - 1) < 1e-6 // => true
 * ```
 */
export function dadviPosterior(um: UnconstrainedModel, fit: DadviFit, covariance?: TensorLike): Posterior {
  const cov =
    covariance === undefined
      ? fit.family === 'meanField'
        ? diag(square(fit.scale))
        : matmul(fit.scale, transpose(fit.scale))
      : (covariance as Tensor)
  const q = multivariateNormal(fit.mean, { covariance: cov })
  const m = toFlat(fit.mean)
  const c = toFlat(primalOf(cov as Value))
  const marginals: Record<string, ReturnType<typeof normal>> = {}
  for (const l of um.layout) {
    if (l.support.kind !== 'real') continue
    const idx = toFlat(add(arange(l.size), l.offset))
    marginals[l.name] = normal(
      reshape(
        fromStorage(
          Float64Array.from(idx, (i) => m[i] ?? 0),
          [l.size],
          'float64',
        ),
        l.shape,
      ),
      reshape(
        fromStorage(
          Float64Array.from(idx, (i) => Math.sqrt(c[i * um.dim + i] ?? Number.NaN)),
          [l.size],
          'float64',
        ),
        l.shape,
      ),
    )
  }
  return definePosterior({
    form: 'variational',
    engine: 'dadvi',
    sites: [...um.layout.map((l) => l.name), ...um.enumerated],
    status: fit.converged ? 'converged' : 'completed',
    marginals,
    ...(Number.isFinite(fit.fresh.value)
      ? {
          logEvidence: {
            value: fit.fresh.value,
            standardError: fit.fresh.standardError,
            method: `ELBO of the fitted Gaussian on ${fit.fresh.draws} fresh draws (a lower bound on the log evidence in expectation)`,
          },
        }
      : {}),
    diagnostics: {
      family: fit.family,
      draws: fit.draws,
      objective: fit.objective,
      objectiveStandardError: fit.standardError,
      freshElbo: Number.isFinite(fit.fresh.value) ? fit.fresh.value : null,
      bias: Number.isFinite(fit.bias.value) ? fit.bias.value : null,
      gradNorm: fit.gradNorm,
      iterations: fit.iterations,
      covariance: covariance === undefined ? 'the Gaussian family' : 'linear response',
    },
    sampler: (key: Key, n: number) => constrainDraws(um, Float64Array.from(toFlat(primalOf(q.sample(key, [n]))))),
  })
}

/** Options of {@link dadvi}. */
export interface DadviOptions extends Pick<EngineRunOptions, 'tracer' | 'policy' | 'parent'> {
  /** The family (default `meanField`). */
  readonly family?: DadviFamily
  /** The number S of base draws held fixed (default 30). */
  readonly draws?: number
  /** The key of the base draws, of the starting point and of the check. */
  readonly key: Key
  /** Centre and whiten the base draws (default false; needs S above the dimension). */
  readonly matchMoments?: boolean
  /** The initial standard deviation of the Gaussian (default 0.1). */
  readonly initScale?: number
  /** Where the mean starts (default the median of the prior). */
  readonly strategy?: InitStrategy
  /** L-BFGS iterations at most (default 500) and the infinity norm of the gradient to stop at (default 1e-8). */
  readonly maxIterations?: number
  readonly gradTol?: number
  /** Fresh draws for the bias of the objective (default 200; 0: none). */
  readonly checkDraws?: number
}

/**
 * Deterministic ADVI of a program: L-BFGS on the sample-average ELBO of a Gaussian family on the unconstrained scale, from the median
 * of the prior, and the fit record with the objective, its standard error and the finite-S bias.
 *
 * @param model - The program (closed over its data).
 * @param options - The family, S, the key and the optimiser's limits.
 * @returns The fit.
 * @throws OmaiError with code `value` when no starting point with a finite log density is found.
 * @concept variational-inference
 * @reference R. Giordano, M. Ingram and T. Broderick, Black box variational inference with a deterministic objective: faster, more accurate, and even more black box (JMLR 25, 2024, arXiv:2304.05527).
 * @index function Deterministic ADVI: L-BFGS on a fixed-draw ELBO of a Gaussian guide.
 * @example
 * ```ts
 * import { dadvi, observe, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * // With moment-matched draws the objective of a Gaussian target is exact: mean 1, sd sqrt(1/2).
 * const fit = dadvi(model, { key: key(0), draws: 60, matchMoments: true })
 * [Math.abs(item(fit.mean) - 1) < 1e-6, Math.abs(item(fit.scale) - Math.SQRT1_2) < 1e-6] // => [true, true]
 * ```
 */
export function dadvi(model: Model, options: DadviOptions): DadviFit {
  const um = potentialEnergy(model, undefined)
  const problem = dadviProblem(um, {
    key: foldIn(options.key, 0xdad),
    ...(options.family === undefined ? {} : { family: options.family }),
    ...(options.draws === undefined ? {} : { draws: options.draws }),
    ...(options.matchMoments === undefined ? {} : { matchMoments: options.matchMoments }),
  })
  const start = findInitialParams(um, model, undefined, {
    key: foldIn(options.key, 1),
    strategy: options.strategy ?? initToMedian(),
  })
  if (!start.valid) throw new OmaiError('value', 'dadvi: no starting point with a finite log density and gradient')
  const eta0 = problem.start(fromStorage(start.unconstrained, [um.dim], 'float64'), options.initScale ?? 0.1)
  const r = lbfgs((e: Value) => problem.neg(e), eta0, {
    ...runTracing(options),
    maxIterations: options.maxIterations ?? 500,
    gradTol: options.gradTol ?? 1e-8,
    ftol: 0,
  })
  return dadviFit(
    problem,
    r.x as Value,
    { gradNorm: r.gradNorm, iterations: r.steps, converged: r.converged },
    { draws: options.checkDraws ?? 200, key: foldIn(options.key, 2) },
  )
}
