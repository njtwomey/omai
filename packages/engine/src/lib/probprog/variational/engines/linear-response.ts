/**
 * Linear-response covariances for a Gaussian variational fit (LRVB, Giordano, Broderick and Jordan 2018; its deterministic-ADVI form,
 * Giordano, Ingram and Broderick 2024). Mean-field variational Bayes recovers posterior means well and under-states the variances and
 * ignores the covariances. The posterior covariance is the derivative of the posterior mean with respect to a linear tilt of the log
 * density, and the derivative of the variational mean with respect to the same tilt is available from the optimum alone: the fitted
 * parameters solve grad F = 0 for the sample-average ELBO F, a tilt t'z adds t to the gradient with respect to the mean, so by the
 * implicit function theorem d mu / d t = (-H)^-1 restricted to the mean block, with H the Hessian of F at the fit over all the variational
 * parameters (scales included). The linear-response covariance of the unconstrained vector is therefore the mean-by-mean block of the
 * inverse of minus the Hessian of the objective. It is exact for a Gaussian target, whatever the correlation, where the mean-field
 * variances are 1 / P_ii for the precision P.
 */

import { hessian, valueAndGrad } from '../../../autodiff/index.ts'
import { OmaiError } from '../../../base/index.ts'
import { cholesky, eigvalsh, inv } from '../../../numerics/linalg/index.ts'
import type { Key } from '../../../random/index.ts'
import {
  abs,
  add,
  concat,
  diagonal,
  div,
  item,
  max,
  min,
  mul,
  primalOf,
  reshape,
  sliceAxis,
  sqrt,
  sub,
  type Tensor,
  type TensorLike,
  transpose,
  type Value,
} from '../../../tensor/index.ts'
import { potentialEnergy, type UnconstrainedModel } from '../../density.ts'
import type { Model } from '../../primitives.ts'
import { type DadviFit, type DadviProblem, dadviProblem } from './dadvi.ts'

/** What {@link linearResponseCovariance} returns: the corrected covariance and how it differs from the family's own. */
export interface LinearResponse {
  /** The linear-response covariance of the unconstrained vector, `[D, D]`, symmetric. */
  readonly covariance: Tensor
  /** Its standard deviations `[D]`. */
  readonly sd: Tensor
  /** The covariance and standard deviations of the fitted Gaussian itself (diagonal for the mean-field family). */
  readonly guideCovariance: Tensor
  readonly guideSd: Tensor
  /** `sd / guideSd` per coordinate: above 1 the fit was too narrow. */
  readonly sdRatio: Tensor
  /** The largest `|sdRatio - 1|`: how much the correction moves any standard deviation. */
  readonly maxChange: number
  /** The condition number of the Hessian of the objective, and the infinity norm of the objective's gradient at the fit (zero at an optimum). */
  readonly conditionNumber: number
  readonly gradNorm: number
  /** One sentence on what the correction did. */
  readonly interpretation: string
}

/**
 * The linear-response covariance of a Gaussian fit of a program: the mean block of the inverse of minus the Hessian of the sample-average
 * ELBO over all the variational parameters, taken at the fit with the fit's own base draws. For a Gaussian target it equals the exact
 * covariance (to the accuracy of the optimum) for the mean-field family and the full-rank family alike; for a model with correlated
 * latents it repairs the mean-field variances and gives the covariances the mean-field family does not have.
 *
 * @param model - The program the fit was made on (closed over its data).
 * @param fit - A fit of {@link dadvi}, or of {@link gaussianFitOf}.
 * @returns The corrected covariance, its standard deviations and the diagnostic of the correction.
 * @throws OmaiError with code `value` when minus the Hessian is not positive definite (the fit is not at a maximum of its objective).
 * @concept variational-inference
 * @reference R. Giordano, T. Broderick and M. I. Jordan, Covariances, robustness and variational Bayes (JMLR 19, 2018, arXiv:1709.02536); R. Giordano, M. Ingram and T. Broderick, Black box variational inference with a deterministic objective (JMLR 25, 2024, arXiv:2304.05527).
 * @index function Linear-response covariance correction of a Gaussian variational fit, exact for a Gaussian target.
 * @example
 * ```ts
 * import { dadvi, linearResponseCovariance } from 'omai-engine/probprog'
 * import { multivariateNormal } from 'omai-engine/dists'
 * import { sample } from 'omai-engine/probprog'
 * import { key } from 'omai-engine/random'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // A correlated Gaussian: the mean-field sd is sqrt(1 - 0.8^2) = 0.6, the linear-response sd is the exact 1.
 * const model = () => { sample('x', multivariateNormal(tensor([0, 0]), { covariance: tensor([[1, 0.8], [0.8, 1]]) })) }
 * const fit = dadvi(model, { key: key(0), draws: 40, matchMoments: true, gradTol: 1e-10 })
 * const lr = linearResponseCovariance(model, fit)
 * [toArray(lr.guideSd).map((v) => Math.round(v * 1e4) / 1e4), toArray(lr.sd).map((v) => Math.round(v * 1e4) / 1e4)] // => [[0.6, 0.6], [1, 1]]
 * ```
 */
export function linearResponseCovariance(model: Model, fit: DadviFit): LinearResponse {
  return linearResponseOf(dadviProblem(potentialEnergy(model, undefined), problemOptions(fit)), fit)
}

const problemOptions = (fit: DadviFit): { readonly family: DadviFit['family']; readonly eps: Tensor } => ({
  family: fit.family,
  eps: fit.eps,
})

/**
 * The same as {@link linearResponseCovariance} for a problem already built (its objective is differentiated, so the problem must carry the
 * base draws of the fit).
 *
 * @param problem - The problem of the fit.
 * @param fit - The fit.
 * @returns The correction.
 * @throws OmaiError with code `value` when minus the Hessian is not positive definite.
 * @concept variational-inference
 * @example
 * ```ts
 * import { dadvi, dadviProblem, linearResponseOf, potentialEnergy, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * // One latent: the mean-field family is exact, so the correction changes nothing.
 * const model = () => { sample('x', normal(0, 2)) }
 * const fit = dadvi(model, { key: key(0), draws: 30, matchMoments: true, gradTol: 1e-11 })
 * const lr = linearResponseOf(dadviProblem(potentialEnergy(model, undefined), { eps: fit.eps }), fit)
 * Math.abs(item(lr.sd) - 2) < 1e-6 // => true
 * ```
 */
export function linearResponseOf(problem: DadviProblem, fit: DadviFit): LinearResponse {
  const D = fit.dim
  const eta = fit.eta
  const H = primalOf(hessian((e: Value) => problem.neg(e))(eta)) as Tensor
  const symmetric = mul(add(H, transpose(H)), 0.5) as Tensor
  try {
    cholesky(symmetric)
  } catch {
    throw new OmaiError(
      'value',
      'linearResponseCovariance: minus the Hessian of the objective is not positive definite, so the fit is not at a maximum of its objective',
      { gradNorm: fit.gradNorm },
    )
  }
  const inverse = inv(symmetric) as Tensor
  const block = sliceAxis(sliceAxis(inverse, 0, 0, D), 1, 0, D)
  const covariance = primalOf(mul(add(block, transpose(block)), 0.5)) as Tensor
  const sd = primalOf(sqrt(diagonal(covariance))) as Tensor
  const guideCovariance = problem.covariance(eta)
  const guideSd = primalOf(sqrt(diagonal(guideCovariance))) as Tensor
  const sdRatio = primalOf(div(sd, guideSd)) as Tensor
  const maxChange = item(max(abs(sub(sdRatio, 1))))
  const eig = eigvalsh(symmetric)
  const gradNorm = item(max(abs(primalOf(valueAndGrad((e: Value) => problem.neg(e))(eta).grad as Value))))
  return {
    covariance,
    sd,
    guideCovariance,
    guideSd,
    sdRatio,
    maxChange,
    conditionNumber: item(max(eig)) / item(min(eig)),
    gradNorm,
    interpretation: `the linear-response standard deviations are ${item(min(sdRatio)).toFixed(3)} to ${item(max(sdRatio)).toFixed(3)} times the fitted Gaussian's`,
  }
}

/**
 * A fit record for the parameters of a mean-field or full-rank Gaussian guide fitted by `svi` (or any other way): the mean and scale of
 * its `autoNormal` (`<site>_auto_loc`, `<site>_auto_scale`) or `autoMultivariateNormal` (`auto_loc`, `auto_scale_tril`) parameters on the
 * unconstrained scale are packed into the parameter vector of a sample-average objective with fresh base draws, so that
 * {@link linearResponseCovariance} can correct the fit. The objective is the one the draws define, not the one the fit optimised, so the
 * gradient norm the correction reports says how far the fit is from a maximum of it (a few hundredths for a stochastic fit).
 *
 * @param model - The program.
 * @param params - The guide's parameters by name, as `svi` returns them (constrained: the scales are positive).
 * @param options - The guide (`autoNormal` default, or `autoMultivariateNormal`), the key and the number of draws (default 200).
 * @returns The fit.
 * @throws OmaiError with code `value` for a guide with other parameters.
 * @concept variational-inference
 * @example
 * ```ts
 * import { autoNormal, gaussianFitOf, observe, sample, svi } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { item } from 'omai-engine/tensor'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * const r = svi(model, undefined, { key: key(0), numSteps: 20, guide: autoNormal(model) })
 * gaussianFitOf(model, r.params, { key: key(1), draws: 10 }).dim // => 1
 * ```
 */
export function gaussianFitOf(
  model: Model,
  params: Readonly<Record<string, TensorLike>>,
  options: {
    readonly guide?: 'autoNormal' | 'autoMultivariateNormal'
    readonly key: Key
    readonly draws?: number
    readonly matchMoments?: boolean
  },
): DadviFit {
  const um: UnconstrainedModel = potentialEnergy(model, undefined)
  const guide = options.guide ?? 'autoNormal'
  const problem = dadviProblem(um, {
    key: options.key,
    draws: options.draws ?? 200,
    family: guide === 'autoNormal' ? 'meanField' : 'fullRank',
    ...(options.matchMoments === undefined ? {} : { matchMoments: options.matchMoments }),
  })
  const pick = (name: string): TensorLike => {
    const v = params[name]
    if (v === undefined) throw new OmaiError('value', `gaussianFitOf: the parameter '${name}' of ${guide} is missing`)
    return v
  }
  const eta =
    guide === 'autoNormal'
      ? problem.pack(
          concat(um.layout.map((l) => reshape(pick(`${l.name}_auto_loc`), [l.size]) as Tensor)),
          concat(um.layout.map((l) => reshape(pick(`${l.name}_auto_scale`), [l.size]) as Tensor)),
        )
      : problem.pack(pick('auto_loc'), pick('auto_scale_tril'))
  const f = valueAndGrad((e: Value) => problem.neg(e))(eta)
  return {
    family: problem.family,
    dim: um.dim,
    draws: problem.draws,
    eps: problem.eps,
    eta,
    mean: problem.split(eta).mean,
    scale: problem.split(eta).scale,
    objective: -item(f.value),
    standardError: Number.NaN,
    fresh: { value: Number.NaN, standardError: Number.NaN, draws: 0 },
    bias: { value: Number.NaN, standardError: Number.NaN },
    gradNorm: item(max(abs(primalOf(f.grad as Value)))),
    iterations: 0,
    converged: false,
  }
}
