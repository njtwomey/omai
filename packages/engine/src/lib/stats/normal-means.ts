/**
 * The posterior of a normal mean under a prior: observations y_i = theta_i + noise with theta_i from a Gaussian, Laplace,
 * horseshoe or spike-and-slab prior, the four priors whose shrinkage profiles a sparse-signal chapter compares. The
 * Gaussian and spike-and-slab posteriors are closed forms, the Laplace one is written with the normal log-cdf, and the
 * horseshoe is integrated over its local scale on a grid. `jamesStein` (in `shrinkage`) is the Gaussian prior with its
 * variance estimated from the data.
 */

import { OmaiError } from '../base/index.ts'
import { logNdtr } from '../numerics/special/index.ts'
import {
  abs,
  add,
  argmin,
  asTensor,
  concat,
  fromStorage,
  greater,
  item,
  maximum,
  minimum,
  mul,
  reshape,
  sign,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  unique,
  where,
  zeros,
} from '../tensor/index.ts'
import { sample } from './_util.ts'

/** The prior of {@link normalMeansPosterior}. */
export type NormalMeansPrior =
  | { readonly kind: 'gaussian'; readonly tau: number }
  | { readonly kind: 'laplace'; readonly scale: number }
  | { readonly kind: 'horseshoe'; readonly tau: number; readonly grid?: number }
  | { readonly kind: 'spikeSlab'; readonly inclusion: number; readonly slab: number }

/** The posterior of each mean. */
export interface NormalMeansPosterior {
  /** The posterior mean of each theta_i. */
  readonly mean: Tensor
  /** The posterior variance of each theta_i. */
  readonly variance: Tensor
  /** The posterior probability that theta_i is not in the spike (`spikeSlab` only). */
  readonly inclusion?: Tensor
}

const logNdtrOf = (x: number): number => item(logNdtr(x))
const logNormalPdf = (x: number): number => -0.5 * x * x - 0.5 * Math.log(2 * Math.PI)

/** The posterior mean and variance of theta given y under a Laplace prior of scale b (density exp(-|theta| / b) / 2b). */
function laplacePosterior(y: number, scale: number, sigma: number): { mean: number; variance: number } {
  // The posterior is two truncated normals joined at 0, N(a+, s^2) on theta > 0 and N(a-, s^2) on theta < 0.
  const aPlus = y - (sigma * sigma) / scale
  const aMinus = y + (sigma * sigma) / scale
  const logPlus = -y / scale + (sigma * sigma) / (2 * scale * scale) + logNdtrOf(aPlus / sigma)
  const logMinus = y / scale + (sigma * sigma) / (2 * scale * scale) + logNdtrOf(-aMinus / sigma)
  // Mean and second moment of a normal truncated to one side, from the hazard phi / Phi.
  const hazardPlus = Math.exp(logNormalPdf(aPlus / sigma) - logNdtrOf(aPlus / sigma))
  const hazardMinus = Math.exp(logNormalPdf(aMinus / sigma) - logNdtrOf(-aMinus / sigma))
  const meanPlus = aPlus + sigma * hazardPlus
  const meanMinus = aMinus - sigma * hazardMinus
  const secondPlus = sigma * sigma + aPlus * meanPlus
  const secondMinus = sigma * sigma + aMinus * meanMinus
  const top = Math.max(logPlus, logMinus)
  const wPlus = Math.exp(logPlus - top)
  const wMinus = Math.exp(logMinus - top)
  const total = wPlus + wMinus
  const mean = (wPlus * meanPlus + wMinus * meanMinus) / total
  const second = (wPlus * secondPlus + wMinus * secondMinus) / total
  return { mean, variance: Math.max(second - mean * mean, 0) }
}

/** The posterior mean and variance under the horseshoe, by quadrature over u = log lambda. */
function horseshoePosterior(y: number, tau: number, sigma: number, grid: number): { mean: number; variance: number } {
  const lo = -25
  const hi = 25
  const step = (hi - lo) / (grid - 1)
  let top = Number.NEGATIVE_INFINITY
  const logWeight: number[] = []
  const meanAt: number[] = []
  const varianceAt: number[] = []
  for (let k = 0; k < grid; k++) {
    const u = lo + k * step
    const lambda2 = Math.exp(2 * u)
    const v = sigma * sigma + tau * tau * lambda2
    // The half-Cauchy density of lambda in u = log lambda, and the marginal likelihood N(y; 0, sigma^2 + tau^2 lambda^2).
    const logPrior = Math.log(2 / Math.PI) + u - Math.log1p(lambda2)
    const logLik = -0.5 * Math.log(2 * Math.PI * v) - (y * y) / (2 * v)
    const w = logPrior + logLik
    logWeight.push(w)
    top = Math.max(top, w)
    const keep = (tau * tau * lambda2) / v
    meanAt.push(y * keep)
    varianceAt.push(sigma * sigma * keep)
  }
  let total = 0
  let mean = 0
  let second = 0
  for (let k = 0; k < grid; k++) {
    const w = Math.exp((logWeight[k] ?? 0) - top)
    total += w
    mean += w * (meanAt[k] ?? 0)
    second += w * ((varianceAt[k] ?? 0) + (meanAt[k] ?? 0) ** 2)
  }
  mean /= total
  second /= total
  return { mean, variance: Math.max(second - mean * mean, 0) }
}

/**
 * The posterior of each of a vector of normal means under a prior: the mean (the Bayes estimate under squared error),
 * the variance and, for the spike-and-slab prior, the probability that the mean is not exactly zero. Plotting the
 * posterior mean against the observation gives the shrinkage profile of the prior: linear for the Gaussian, a soft
 * threshold for the Laplace, and a curve that is flat near 0 and leaves large observations alone for the horseshoe
 * and the spike-and-slab.
 *
 * @param y - The observations, one per mean.
 * @param prior - `{ kind: 'gaussian', tau }` (theta ~ N(0, tau^2)), `{ kind: 'laplace', scale }` (density
 * `exp(-|theta| / scale) / (2 scale)`), `{ kind: 'horseshoe', tau, grid? }` (theta ~ N(0, tau^2 lambda^2), lambda
 * half-Cauchy, integrated on `grid` points of log lambda, default 500, over log lambda from -25 to 25) or `{ kind: 'spikeSlab', inclusion, slab }`
 * (theta = 0 with probability 1 - inclusion, else N(0, slab^2)).
 * @param noise - The standard deviation of the observation noise (default 1).
 * @returns The posterior mean and variance of each theta, and the inclusion probability for the spike and slab.
 * @throws OmaiError `value` for a non-positive scale, noise or grid below 3, or an inclusion outside (0, 1).
 * @reference C. Carvalho, N. Polson and J. Scott, The horseshoe estimator for sparse signals, Biometrika 97 (2010);
 * T. Park and G. Casella, The Bayesian lasso, JASA 103 (2008).
 * @index function Posterior of a vector of normal means under a prior.
 * @example
 * ```ts
 * import { normalMeansPosterior } from 'omai-engine/stats'
 * const g = normalMeansPosterior([2], { kind: 'gaussian', tau: 1 })
 * g.mean.data[0] // => 1
 * const s = normalMeansPosterior([0, 6], { kind: 'spikeSlab', inclusion: 0.2, slab: 3 })
 * (s.inclusion?.data[1] ?? 0) > 0.99 // => true
 * ```
 */
export function normalMeansPosterior(y: TensorLike, prior: NormalMeansPrior, noise = 1): NormalMeansPosterior {
  const ys = sample('normalMeansPosterior', y, 1)
  if (!(noise > 0) || !Number.isFinite(noise))
    throw new OmaiError('value', `normalMeansPosterior: noise must be positive, got ${noise}`)
  const m = ys.length
  const mean = new Float64Array(m)
  const variance = new Float64Array(m)
  const inclusion = prior.kind === 'spikeSlab' ? new Float64Array(m) : undefined
  const sigma2 = noise * noise
  const positive = (v: number, what: string): void => {
    if (!(v > 0) || !Number.isFinite(v))
      throw new OmaiError('value', `normalMeansPosterior: ${what} must be positive, got ${v}`)
  }
  switch (prior.kind) {
    case 'gaussian': {
      positive(prior.tau, 'tau')
      const t2 = prior.tau * prior.tau
      ys.forEach((v, i) => {
        mean[i] = (v * t2) / (t2 + sigma2)
        variance[i] = (t2 * sigma2) / (t2 + sigma2)
      })
      break
    }
    case 'laplace': {
      positive(prior.scale, 'scale')
      ys.forEach((v, i) => {
        const p = laplacePosterior(v, prior.scale, noise)
        mean[i] = p.mean
        variance[i] = p.variance
      })
      break
    }
    case 'horseshoe': {
      positive(prior.tau, 'tau')
      const grid = prior.grid ?? 500
      if (!(grid >= 3)) throw new OmaiError('value', `normalMeansPosterior: grid must be at least 3, got ${grid}`)
      ys.forEach((v, i) => {
        const p = horseshoePosterior(v, prior.tau, noise, grid)
        mean[i] = p.mean
        variance[i] = p.variance
      })
      break
    }
    case 'spikeSlab': {
      positive(prior.slab, 'slab')
      if (!(prior.inclusion > 0 && prior.inclusion < 1))
        throw new OmaiError('value', `normalMeansPosterior: inclusion must be in (0, 1), got ${prior.inclusion}`)
      const s2 = prior.slab * prior.slab
      ys.forEach((v, i) => {
        // Bayes' rule between N(0, sigma^2) (spike) and N(0, sigma^2 + slab^2) (slab) for the marginal of y.
        const logSlab = Math.log(prior.inclusion) - 0.5 * Math.log(sigma2 + s2) - (v * v) / (2 * (sigma2 + s2))
        const logSpike = Math.log(1 - prior.inclusion) - 0.5 * Math.log(sigma2) - (v * v) / (2 * sigma2)
        const p = 1 / (1 + Math.exp(logSpike - logSlab))
        const slabMean = (v * s2) / (s2 + sigma2)
        const slabVar = (s2 * sigma2) / (s2 + sigma2)
        mean[i] = p * slabMean
        variance[i] = p * (slabVar + slabMean * slabMean) - mean[i] ** 2
        if (inclusion !== undefined) inclusion[i] = p
      })
      break
    }
  }
  const out = (v: Float64Array): Tensor => fromStorage(v, [m], 'float64')
  return { mean: out(mean), variance: out(variance), ...(inclusion === undefined ? {} : { inclusion: out(inclusion) }) }
}

/** What {@link sureSoftThreshold} returns. */
export interface SureSoftThreshold {
  /** The threshold of least estimated risk. */
  readonly lambda: number
  /** Stein's unbiased estimate of the risk at each threshold tried `[g]`. */
  readonly risk: Tensor
  /** The thresholds tried `[g]`. */
  readonly lambdas: Tensor
  /** The observations soft-thresholded at `lambda` `[n]`. */
  readonly mean: Tensor
}

/**
 * Stein's unbiased risk estimate (Stein 1981) of any estimator of a normal mean that is weakly differentiable:
 * `-n sigma^2 + ||fit - y||^2 + 2 sigma^2 div`, whose expectation is the expected squared error of `fit`, without
 * knowing the mean.
 *
 * @param y - The observations `[n]`, each normal about its mean with variance `sigma2`.
 * @param fit - The estimate of the means `[n]`.
 * @param divergence - The sum of `d fit_i / d y_i` (for a linear smoother, the trace of its hat matrix).
 * @param sigma2 - The noise variance.
 * @returns The estimated total squared error.
 * @index function Stein's unbiased estimate of an estimator's squared error.
 * @example
 * ```ts
 * import { sure } from 'omai-engine/stats'
 * // Keeping the observations as they are has risk n sigma^2.
 * sure([1, 2, 3], [1, 2, 3], 3, 0.5) // => 1.5
 * ```
 */
export function sure(y: TensorLike, fit: TensorLike, divergence: number, sigma2: number): number {
  const [a, b] = [asTensor(y, 'float64') as Tensor, asTensor(fit, 'float64') as Tensor]
  const n = a.shape[0] ?? 0
  if (b.shape[0] !== n || !(sigma2 >= 0)) throw new OmaiError('shape', 'sure: one estimate per observation')
  const error = sub(b, a)
  return item(sum(mul(error, error))) - n * sigma2 + 2 * sigma2 * divergence
}

/**
 * The soft threshold that SURE prefers (the SureShrink rule of Donoho and Johnstone 1995): the risk estimate
 * `-n sigma^2 + sum min(y_i^2, lambda^2) + 2 sigma^2 #{|y_i| > lambda}` at each threshold, and the best of them. Its
 * minimum is at 0 or at one of the `|y_i|`, which are the thresholds tried by default.
 *
 * @param y - The observations `[n]`.
 * @param sigma - The noise standard deviation (default 1).
 * @param lambdas - The thresholds to try (default 0 and every `|y_i|`).
 * @returns The chosen threshold, the whole risk curve and the thresholded observations.
 * @index function The soft threshold of least unbiased risk estimate.
 * @example
 * ```ts
 * import { sureSoftThreshold } from 'omai-engine/stats'
 * // Two large signals among small noise: a threshold just above the noise.
 * sureSoftThreshold([0.1, -0.3, 0.2, 6, -0.1, 0.3, -5, 0.2]).lambda // => 0.3
 * ```
 */
export function sureSoftThreshold(y: TensorLike, sigma = 1, lambdas?: TensorLike): SureSoftThreshold {
  const values = asTensor(y, 'float64') as Tensor
  const n = values.shape[0] ?? 0
  if (n === 0 || !(sigma > 0)) throw new OmaiError('value', 'sureSoftThreshold: needs observations and sigma > 0')
  const sizes = abs(values) as Tensor
  const tried = (
    lambdas === undefined ? unique(concat([zeros([1]), sizes], 0) as Tensor).values : asTensor(lambdas, 'float64')
  ) as Tensor
  const g = tried.shape[0] ?? 0
  const edge = reshape(tried, [g, 1])
  const kept = minimum(mul(values, values), mul(edge, edge))
  const above = where(greater(sizes, edge) as Tensor, 1, 0)
  const risk = add(sum(add(kept, mul(above, 2 * sigma * sigma)), 1), -n * sigma * sigma) as Tensor
  const lambda = item(take(tried, argmin(risk, 0) as Tensor<'int32'>, 0))
  const mean = mul(sign(values), maximum(sub(sizes, lambda), 0)) as Tensor
  return { lambda, risk, lambdas: tried, mean }
}
