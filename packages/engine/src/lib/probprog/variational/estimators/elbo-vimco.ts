/**
 * VIMCO (Mnih and Rezende 2016, arXiv 1602.06725): the multi-sample score-function estimator of the importance-weighted
 * bound, the discrete counterpart of `importanceWeightedElbo`. The importance-weighted bound of K draws is
 * L = log (1/K sum_k w_k) with w_k = p(x, z_k) / q(z_k). Its gradient with respect to a guide parameter has a pathwise part
 * for the reparameterised sites and, for a site with no reparameterised sampler (a discrete one), a score-function part whose
 * learning signal is L itself, a noisy number. VIMCO subtracts from each draw's signal a baseline that does not depend on that
 * draw: the bound recomputed with the draw's weight replaced by the geometric mean of the other K - 1 weights. The other
 * draws supply the baseline, so there is nothing to learn and no bias, and the baseline follows the signal draw by draw.
 * The estimator needs K of two or more and reduces, with one particle's worth of weights per draw, to a score-function ELBO
 * estimator with a leave-one-out baseline.
 */

import { OmaiError } from '../../../base/index.ts'
import { foldIn } from '../../../random/index.ts'
import {
  add,
  broadcastTo,
  div,
  equal,
  eye,
  item,
  logsumexp,
  max,
  mean,
  mul,
  neg,
  primalOf,
  softmax,
  square,
  stack,
  stopGradient,
  sub,
  sum,
  type Value,
  where,
} from '../../../tensor/index.ts'
import { type ElboEstimate, type ElboEstimator, particle, scoreTerms } from './elbo.ts'

const num = (v: Value): number => item(primalOf(v))

/** The baseline of the score term of each draw. */
export type VimcoBaseline = 'vimco' | 'none'

/** Options of {@link vimcoElbo}. */
export interface VimcoOptions {
  /** The number of draws K of the bound (default 5; the leave-one-out baseline needs at least 2). */
  readonly numParticles?: number
  /**
   * The baseline of each draw's score term: `vimco` (default), the bound with that draw's weight replaced by the geometric
   * mean of the others', or `none`, the plain multi-sample score-function estimator, whose variance the baseline removes.
   */
  readonly baseline?: VimcoBaseline
}

/**
 * The leave-one-out baselines of the importance-weighted bound for given log weights: for each draw k, the bound
 * log (1/K (sum_{j != k} w_j + exp(mean_{j != k} log w_j))) in which draw k's weight is replaced by the geometric mean of the
 * others'. It does not depend on draw k, which is why subtracting it from k's learning signal adds no bias.
 *
 * @param logWeights - The log weights `[K]` (K at least 2).
 * @returns The baselines `[K]`, on the same scale as the bound.
 * @concept variational-inference
 * @example
 * ```ts
 * import { vimcoBaselines } from 'omai-engine/probprog'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // Two equal weights: the baseline of each is the other's weight, whatever it is.
 * toArray(vimcoBaselines(tensor([1, 3]))) // => [3, 1]
 * ```
 */
export function vimcoBaselines(logWeights: Value): Value {
  const k = logWeights.shape[0] ?? 0
  if (logWeights.shape.length !== 1 || k < 2)
    throw new OmaiError('shape', 'vimcoBaselines: the log weights are a vector of at least two')
  const lw = stopGradient(logWeights)
  // Row k holds every log weight but the k-th (-Infinity on the diagonal): the log of the sum of the others' weights.
  const others = where(equal(eye(k), 1), Number.NEGATIVE_INFINITY, lw)
  const sumOthers = logsumexp(others, 1)
  const geometric = div(sub(sum(lw), lw), k - 1)
  const withGeometric = logsumexp(stack([sumOthers, geometric]), 0)
  return sub(withGeometric, Math.log(k))
}

/**
 * VIMCO (Mnih and Rezende 2016): the importance-weighted bound of K particles, log (1/K sum_k w_k), with the gradient
 * for guide sites that have no reparameterised sampler (discrete ones, a gamma without implicit gradients) formed by the
 * score function with a leave-one-out baseline per particle. The surrogate is the bound, differentiated through the weights
 * (the pathwise part, and the direct dependence of log q on its parameters), plus, for each particle k, the stopped learning
 * signal L - baseline_k times the log density of that particle's non-reparameterised sites; the baseline
 * ({@link vimcoBaselines}) is the bound with particle k's weight replaced by the geometric mean of the others', so it is
 * independent of particle k and the gradient stays unbiased. Reparameterised sites keep their pathwise gradient. The value
 * reported is the K-sample bound, a lower bound on the log evidence that rises towards it with K, and not the ELBO of the
 * fitted guide.
 *
 * Where the guide has a discrete site per element of a plate, the signal is that of the whole joint, so the variance grows
 * with the plate; `traceGraphElbo` credits each element only with its own costs. VIMCO is the estimator for a bound tighter
 * than the ELBO on a guide with discrete sites.
 *
 * @param options - Particles K and the baseline.
 * @returns The estimator (stateless); its diagnostics carry the effective sample size of the weights, the largest normalised
 *   weight and the mean learning signal.
 * @throws OmaiError with code `value` for fewer than two particles with the `vimco` baseline.
 * @concept variational-inference
 * @reference A. Mnih and D. Rezende, Variational inference for Monte Carlo objectives (ICML 2016, arXiv 1602.06725).
 * @index estimator VIMCO: multi-sample importance-weighted bound with leave-one-out score-function baselines for discrete sites.
 * @example
 * ```ts
 * import { vimcoElbo } from 'omai-engine/probprog'
 * vimcoElbo({ numParticles: 4 }).name // => 'vimcoElbo'
 * ```
 */
export function vimcoElbo(options: VimcoOptions = {}): ElboEstimator<null> {
  const k = options.numParticles ?? 5
  const baseline = options.baseline ?? 'vimco'
  if (!(Number.isInteger(k) && k >= 1)) throw new OmaiError('value', 'vimcoElbo: numParticles must be positive')
  if (baseline === 'vimco' && k < 2)
    throw new OmaiError('value', 'vimcoElbo: the leave-one-out baseline needs numParticles of at least 2')
  return {
    name: 'vimcoElbo',
    init: () => null,
    estimate: (key, model, guide, data, params): ElboEstimate<null> => {
      const particles = Array.from({ length: k }, (_, i) => particle(foldIn(key, i), model, guide, data, params))
      const logw = stack(particles.map((p) => sub(p.logP, p.logQ)))
      // The log density of each particle's draws at the sites that have no reparameterised sampler (their score).
      const score = stack(particles.map((p) => scoreTerms(p, 1)))
      const bound = sub(logsumexp(logw), Math.log(k))
      const fixed = stopGradient(bound)
      const signal = baseline === 'vimco' ? sub(fixed, vimcoBaselines(logw)) : broadcastTo(fixed, [k])
      const surrogate = add(bound, sum(mul(stopGradient(signal), score)))
      const weights = softmax(stopGradient(logw))
      return {
        loss: neg(surrogate),
        elbo: num(bound),
        state: null,
        diagnostics: {
          ess: 1 / num(sum(square(weights))),
          maxWeight: num(max(weights)),
          signal: num(mean(signal)),
        },
      }
    },
  }
}
