/**
 * Estimators for objectives other than the ELBO that still take their draws from the guide and differentiate through them
 * (the guide's sites must be reparameterised): the chi upper bound CUBO (Dieng et al. 2017), the general f-divergence
 * objective (Wan, Li and Hovakimyan 2020) with a table of generators, and the tail-adaptive weighting of the importance
 * weights (Wang, Liu and Liu 2018). All of them are functions of the K log importance weights w_k = log p(z_k, x) - log q(z_k)
 * of K draws, formed with log-sum-exp or with weights normalised by their mean so that nothing overflows. The forward-KL
 * (wake-phi) estimator, which does not differentiate through the draws, is in `elbo-forward-kl.ts`.
 */

import { maxOf, OmaiError } from '../../../base/index.ts'
import { foldIn, type Key } from '../../../random/index.ts'
import { importanceEss, paretoSmoothedWeights } from '../../../sampling/index.ts'
import {
  abs,
  add,
  arange,
  cast,
  div,
  exp,
  expandDims,
  greaterEqual,
  item,
  log,
  logsumexp,
  max,
  mean,
  mul,
  neg,
  ones,
  pow,
  primalOf,
  sqrt,
  square,
  stack,
  stopGradient,
  sub,
  sum,
  type TensorLike,
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import type { Model } from '../../primitives.ts'
import { type ElboEstimate, type ElboEstimator, particle } from './elbo.ts'

const num = (v: Value): number => item(primalOf(v))

const positiveInteger = (who: string, name: string, n: number, least: number): void => {
  if (!(Number.isInteger(n) && n >= least))
    throw new OmaiError('value', `${who}: ${name} must be an integer of at least ${least}`)
}

/**
 * The log importance weights log p(z_k, x) - log q(z_k) of K reparameterised draws of the guide, stacked `[K]`, differentiable
 * in the guide's parameters through the draws and the density.
 *
 * @param key - The key; draw `k` is made from `foldIn(key, k)`.
 * @param model - The model.
 * @param guide - The guide.
 * @param data - The data.
 * @param params - Parameter values by name.
 * @param k - The number of draws.
 * @param who - The estimator, for the message.
 * @returns The log weights.
 * @throws OmaiError with code `value` when a guide site has no reparameterised sampler.
 * @concept variational-inference
 * @example
 * ```ts
 * import { autoNormal, observe, pathwiseLogWeights, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * pathwiseLogWeights(key(0), model, autoNormal(model), undefined, { m_auto_loc: 1, m_auto_scale: Math.SQRT1_2 }, 4, 'x').shape // => [4]
 * ```
 */
export function pathwiseLogWeights<D>(
  key: Key,
  model: Model<D>,
  guide: Model<D>,
  data: D,
  params: Readonly<Record<string, TensorLike>>,
  k: number,
  who: string,
): Value {
  return stack(
    toFlat(arange(k)).map((i) => {
      const p = particle(foldIn(key, i), model, guide, data, params)
      for (const s of p.guideTrace.sites.values())
        if (s.type === 'sample' && !s.isObserved && !s.fn.hasRsample)
          throw new OmaiError('value', `${who}: guide site ${s.name} has no reparameterised sampler`, { site: s.name })
      return sub(p.logP, p.logQ)
    }),
  )
}

/** Options of {@link cuboElbo}. */
export interface CuboOptions {
  /** The order n of the bound (default 2; must exceed 1: n = 1 is the log evidence itself, whatever the guide). */
  readonly order?: number
  /** Particles K (default 16). */
  readonly numParticles?: number
  /**
   * The weight of the past in the reference the step is scaled by (default 0.9; 0: no scaling, the plain self-normalised
   * gradient of the log). The step is the gradient of the CUBO estimate times exp(m - c), m the batch's log mean weight
   * (1/K) sum_k exp(n w_k) and c an exponential average of m over the steps so far.
   */
  readonly centreDecay?: number
}

/**
 * The state of {@link cuboElbo}: the running reference of the step's scale, and the smoothed estimates that
 * {@link cuboRanOff} compares (the CUBO, an upper bound, and the ELBO, a lower bound, of the same draws).
 */
export interface CuboState {
  /** The exponential average of the batches' log mean weight m (unset before the first estimate). */
  readonly centre?: number
  /** The estimates made so far. */
  readonly steps: number
  /** The smoothed CUBO estimate. */
  readonly upper?: number
  /** The smoothed ELBO estimate (the mean of the log weights). */
  readonly lower?: number
  /** The largest smoothed ELBO estimate after the first `SANDWICH_AFTER` estimates. */
  readonly best?: number
}

/** The weight of the past in the smoothed estimates the sandwich test compares (about 50 steps). */
const SANDWICH_SMOOTHING = 0.98
/** The estimates before the smoothed ELBO counts as the run's best lower bound. */
const SANDWICH_AFTER = 50
/** How far, in nats, the smoothed upper bound may fall below the best smoothed lower bound before the run has run off. */
const SANDWICH_MARGIN = 0.5
/** The largest log of the step's scale exp(m - c), a guard against overflow. */
const SCALE_CAP = 30

/**
 * The chi upper bound, CUBO (Dieng, Tran, Ranganath, Paisley and Blei 2017, "Variational inference via chi upper bound
 * minimization", CHIVI): CUBO_n(q) = (1/n) log E_q[(p(z, x) / q(z))^n], which lies above log p(x) for every guide q and every
 * n > 1 (Jensen), equals it exactly when q is the posterior, and is the order-n member of the Renyi family with alpha = 1 - n.
 * The estimate from K draws is (1/n) (logsumexp(n w) - log K) with w_k the log weights, the stable form of the same sum: the
 * log of an average is biased low (Jensen again), so a K-sample estimate can dip below log p(x) at a bad guide, and tightens
 * as K grows. The gradient of the estimate is the self-normalised one (the weights w^n / sum w^n), a consistent estimate of
 * the gradient of the bound, where the paper's gradient of E[w^n] is unbiased but overflows. Minimising it is mass-covering:
 * the fit is wider than the ELBO's.
 *
 * The step scales with the weights: the gradient of the estimate is multiplied by exp(m - c), m the batch's log mean weight and
 * c a running average of it (`centreDecay`), which is the gradient of the mean of the weights E[w^n] divided by a constant that
 * moves slowly, so its direction is that of the unbiased gradient. A batch's own normalisation, which every K-sample estimate of
 * the log has, makes a guide that narrows towards one draw look better at every step (its weights are all alike, and the estimate
 * falls without limit, below the log evidence it bounds); held over the steps, a narrowing guide's falling weights shrink its
 * steps instead. On the normal-mean model over five seeds this turns the runs that ran away (a learning rate of 0.05: two of
 * five; four particles: five of five) into fits within Monte Carlo error of the posterior.
 *
 * What is reported is the negative of the estimate, `elbo = -CUBO`, so that larger is better and the loop's checks (the
 * stopping rule, the blow-up test) read it as for every other estimator; `svi/loss` is the CUBO estimate. The diagnostics carry
 * `cubo`, the ELBO estimate of the same draws (`elbo`, the mean of the log weights), the effective sample size of the weights
 * w^n and the largest normalised weight. The state keeps the smoothed upper and lower estimates for {@link cuboRanOff}.
 *
 * @param options - The order, the number of particles and the decay of the step's reference.
 * @returns The estimator.
 * @throws OmaiError with code `value` for an order of 1 or less, fewer than 2 particles or a decay outside [0, 1), or, at an
 *   estimate, a guide site without a reparameterised sampler.
 * @concept variational-inference
 * @reference A. B. Dieng, D. Tran, R. Ranganath, J. Paisley and D. M. Blei, Variational inference via chi upper bound minimization (NeurIPS 2017, arXiv:1611.00328).
 * @index function CUBO, the chi upper bound on the log evidence, in the stable log-sum-exp form.
 * @example
 * ```ts
 * import { cuboElbo } from 'omai-engine/probprog'
 * cuboElbo({ order: 2, numParticles: 8 }).name // => 'cuboElbo'
 * ```
 */
export function cuboElbo(options: CuboOptions = {}): ElboEstimator<CuboState> {
  const n = options.order ?? 2
  const k = options.numParticles ?? 16
  const decay = options.centreDecay ?? 0.9
  if (!(n > 1))
    throw new OmaiError('value', 'cuboElbo: the order must exceed 1 (order 1 is the evidence for any guide)')
  positiveInteger('cuboElbo', 'numParticles', k, 2)
  if (!(decay >= 0 && decay < 1)) throw new OmaiError('value', 'cuboElbo: centreDecay must be in [0, 1)')
  const smoothed = (past: number | undefined, now: number): number =>
    past === undefined ? now : SANDWICH_SMOOTHING * past + (1 - SANDWICH_SMOOTHING) * now
  return {
    name: 'cuboElbo',
    init: () => ({ steps: 0 }),
    estimate: (key, model, guide, data, params, state): ElboEstimate<CuboState> => {
      const w = pathwiseLogWeights(key, model, guide, data, params, k, 'cuboElbo')
      const nw = mul(w, n)
      const logMean = sub(logsumexp(nw), Math.log(k))
      const cubo = div(logMean, n)
      const batch = num(logMean)
      const centre = state.centre === undefined || decay === 0 ? batch : state.centre
      const scale = Math.exp(Math.min(batch - centre, SCALE_CAP))
      const normalised = toFlat(primalOf(exp(sub(nw, logsumexp(nw)))))
      const lowerNow = num(mean(w))
      const upper = smoothed(state.upper, num(cubo))
      const lower = smoothed(state.lower, lowerNow)
      const steps = state.steps + 1
      const best = steps > SANDWICH_AFTER ? Math.max(state.best ?? lower, lower) : undefined
      return {
        loss: scale === 1 ? cubo : mul(cubo, scale),
        elbo: -num(cubo),
        state: {
          centre: state.centre === undefined || decay === 0 ? batch : decay * state.centre + (1 - decay) * batch,
          steps,
          upper,
          lower,
          ...(best === undefined ? {} : { best }),
        },
        diagnostics: {
          cubo: num(cubo),
          elbo: lowerNow,
          ess: importanceEss(primalOf(nw)),
          maxWeight: maxOf(normalised),
        },
      }
    },
  }
}

/**
 * Whether a CUBO fit has run off, read from the state of {@link cuboElbo}: the smoothed CUBO estimate, an upper bound on the
 * log evidence, has fallen more than half a nat below the best smoothed ELBO estimate of the run, a lower bound. The two
 * bounds cannot cross, so the K-sample estimate of the CUBO, biased low, is no longer to be trusted: the guide has narrowed
 * below the posterior, where the bound itself is infinite. The effective sample size of the weights does not see this (a
 * guide narrowed onto a point has equal weights); the sandwich does.
 *
 * @param state - The estimator's state (anything else reads as not run off).
 * @returns The reason the run ran off, or `undefined`.
 * @concept variational-inference
 * @example
 * ```ts
 * import { cuboRanOff } from 'omai-engine/probprog'
 * [cuboRanOff({ steps: 100, upper: -9, lower: -9.5, best: -8 }) !== undefined, cuboRanOff({ steps: 100, upper: -7.9, best: -8 })] // => [true, undefined]
 * ```
 */
export function cuboRanOff(state: unknown): string | undefined {
  if (typeof state !== 'object' || state === null) return undefined
  const { upper, best } = state as CuboState
  if (typeof upper !== 'number' || typeof best !== 'number' || !(upper < best - SANDWICH_MARGIN)) return undefined
  return `the smoothed CUBO estimate (${upper.toFixed(2)}), an upper bound on the log evidence, fell below the best smoothed ELBO estimate of the run (${best.toFixed(2)}), a lower bound: the guide narrowed below the posterior, where the bound is infinite and its estimate falls without limit`
}

/** A generator of an f-divergence D_f(pi || q) = E_q[f(pi / q)]: convex, f(1) = 0. */
export interface FGenerator {
  /** The name in {@link fDivergences}. */
  readonly name: string
  /** What divergence it is, and which way round. */
  readonly summary: string
  /** f at the density ratios u > 0 (a tensor of any shape). */
  readonly f: (u: Value, alpha: number) => Value
}

const uLogU = (u: Value): Value => mul(u, log(u))

/**
 * The generators of the f-divergence objective, by name: `reverseKl` (f = -log u, KL(q || pi): the ELBO), `forwardKl`
 * (f = u log u, KL(pi || q)), `hellinger` ((sqrt u - 1)^2), `chiSquare` ((u - 1)^2, Pearson), `jensenShannon`, `totalVariation`
 * (|u - 1| / 2, not smooth) and `alpha` (the Amari family, (u^a - a u - (1 - a)) / (a (a - 1)), a = `alpha` not 0 or 1; a tends
 * to 0 to the reverse KL and to 1 to the forward KL, a = 1/2 is four times the squared Hellinger distance, a = 2 is half the chi-square).
 * Each is convex with f(1) = 0, so the divergence is zero exactly at the posterior.
 *
 * @concept variational-inference
 * @reference N. Wan, D. Li and N. Hovakimyan, f-divergence variational inference (NeurIPS 2020, arXiv:2009.13093).
 * @index table The f-divergence generators (reverse and forward KL, Hellinger, chi-square, Jensen-Shannon, alpha) for f-VI.
 * @example
 * ```ts
 * import { fDivergences } from 'omai-engine/probprog/variational'
 * import { item, tensor } from 'omai-engine/tensor'
 * Object.keys(fDivergences).length // => 7
 * item(fDivergences['chiSquare']?.f(tensor(3), 0) ?? 0) // => 4
 * ```
 */
export const fDivergences: Readonly<Record<string, FGenerator>> = {
  reverseKl: { name: 'reverseKl', summary: 'KL(q || pi): the ELBO, mode-seeking', f: (u) => neg(log(u)) },
  forwardKl: { name: 'forwardKl', summary: 'KL(pi || q): moment matching, mass-covering', f: uLogU },
  hellinger: { name: 'hellinger', summary: 'squared Hellinger distance', f: (u) => square(sub(sqrt(u), 1)) },
  chiSquare: { name: 'chiSquare', summary: 'Pearson chi-square (the second-order CUBO)', f: (u) => square(sub(u, 1)) },
  jensenShannon: {
    name: 'jensenShannon',
    summary: 'Jensen-Shannon divergence',
    f: (u) => mul(sub(uLogU(u), mul(add(u, 1), log(mul(add(u, 1), 0.5)))), 0.5),
  },
  totalVariation: {
    name: 'totalVariation',
    summary: 'total variation distance (not smooth)',
    f: (u) => mul(abs(sub(u, 1)), 0.5),
  },
  alpha: {
    name: 'alpha',
    summary: 'the Amari alpha-divergence (alpha not 0 or 1)',
    f: (u, a) => div(sub(sub(pow(u, a), mul(u, a)), 1 - a), a * (a - 1)),
  },
}

/** Options of {@link fDivergenceElbo}. */
export interface FDivergenceOptions {
  /** A key of {@link fDivergences} (default `reverseKl`). */
  readonly generator?: string
  /** The order of the `alpha` generator (default 0.5; not 0 or 1). */
  readonly alpha?: number
  /** Particles K (default 8). */
  readonly numParticles?: number
  /**
   * The weight of the past in the centre of the ratios (default 0.9; 0: each estimate centres by its own batch). With a positive decay the
   * centre is an exponential average of the batches' log mean weights, held over the steps: with the batch's own it is a fixed point
   * for a guide that has collapsed to a point (all ratios are one), with the average it is not.
   */
  readonly centreDecay?: number
}

/**
 * The f-divergence objective (Wan, Li and Hovakimyan 2020, f-VI): from the K draws of the guide with log weights w_k, the
 * weights are normalised by their mean, u_k = exp(w_k - c) with c = log mean exp(w) held constant (or averaged over the steps, `centreDecay`), which are the
 * density ratios pi(z_k) / q(z_k) of the posterior to the guide estimated by self-normalised importance sampling, and the loss
 * is (1/K) sum_k f(u_k) for the generator f of a divergence (`fDivergences`). By Jensen the objective is smallest, f(1) = 0, when
 * the ratios are 1, that is when q is the posterior, for any strictly convex f, so every generator fits the same
 * target and differs in how it trades mass-covering against mode-seeking. The gradient is the pathwise one through the draws.
 * The generator `reverseKl` (f = -log u) gives, at a fixed key, exactly the gradient of {@link traceElbo} with the same
 * particles; `forwardKl` gives a pathwise estimate of the gradient of KL(pi || q) that `forwardKlElbo` estimates by the score
 * route. The self-normalisation (the constant c is taken from the batch) makes the estimate biased by O(1/K).
 *
 * What is reported is minus the estimated divergence (zero for an exact guide, below it otherwise, so larger is better): not a
 * bound on the log evidence. The diagnostics carry the divergence, the plain ELBO estimate (the mean of the log weights), the
 * importance estimate of the log evidence and the effective sample size.
 *
 * @param options - The generator, its alpha and the number of particles.
 * @returns The estimator (stateless).
 * @throws OmaiError with code `value` for an unknown generator, an `alpha` of 0 or 1 for the alpha generator, fewer than 2
 *   particles, or, at an estimate, a guide site without a reparameterised sampler.
 * @concept variational-inference
 * @reference N. Wan, D. Li and N. Hovakimyan, f-divergence variational inference (NeurIPS 2020, arXiv:2009.13093).
 * @index function f-divergence objective on self-normalised importance ratios with a table of generators.
 * @example
 * ```ts
 * import { fDivergenceElbo } from 'omai-engine/probprog'
 * fDivergenceElbo({ generator: 'hellinger' }).name // => 'fDivergenceElbo'
 * ```
 */
export function fDivergenceElbo(
  options: FDivergenceOptions = {},
): ElboEstimator<{ readonly centre: number | undefined }> {
  const name = options.generator ?? 'reverseKl'
  const generator = fDivergences[name]
  if (generator === undefined)
    throw new OmaiError(
      'value',
      `fDivergenceElbo: no generator '${name}' (known: ${Object.keys(fDivergences).join(', ')})`,
    )
  const alpha = options.alpha ?? 0.5
  if (name === 'alpha' && (alpha === 0 || alpha === 1))
    throw new OmaiError('value', 'fDivergenceElbo: alpha 0 and 1 are the reverse and forward KL; use those generators')
  const k = options.numParticles ?? 8
  const decay = options.centreDecay ?? 0.9
  positiveInteger('fDivergenceElbo', 'numParticles', k, 2)
  if (!(decay >= 0 && decay < 1)) throw new OmaiError('value', 'fDivergenceElbo: centreDecay must be in [0, 1)')
  return {
    name: 'fDivergenceElbo',
    init: () => ({ centre: undefined }),
    estimate: (key, model, guide, data, params, state): ElboEstimate<{ readonly centre: number | undefined }> => {
      const w = pathwiseLogWeights(key, model, guide, data, params, k, 'fDivergenceElbo')
      const batch = num(sub(logsumexp(stopGradient(w)), Math.log(k)))
      // The centre: the batch's own log mean weight, or an exponential average of it over the steps so far (a collapsed guide then no
      // longer makes every ratio one, which is what a batch's own normalisation does).
      const centre = state.centre === undefined || decay === 0 ? batch : state.centre
      const u = exp(sub(w, centre))
      const divergence = mean(generator.f(u, alpha))
      return {
        loss: divergence,
        elbo: -num(divergence),
        state: {
          centre: decay === 0 || state.centre === undefined ? batch : decay * state.centre + (1 - decay) * batch,
        },
        diagnostics: {
          divergence: num(divergence),
          elbo: num(mean(w)),
          logEvidence: batch,
          ess: importanceEss(primalOf(w)),
        },
      }
    },
  }
}

/** The Pareto-smoothed log weights, or none when the tail is constant (equal weights: the guide is exact, there is nothing to smooth). */
function smooth(logWeights: Value): { readonly logWeights: Value | undefined; readonly paretoK: number } {
  try {
    return paretoSmoothedWeights(logWeights)
  } catch {
    return { logWeights: undefined, paretoK: Number.NaN }
  }
}

/** Options of {@link tailAdaptiveElbo}. */
export interface TailAdaptiveOptions {
  /** `pareto` (default): the Pareto-smoothed importance weights to a tail-limited power (needs 25 particles); `rank`: the complementary empirical CDF of the importance weights to the power `beta`, the paper's. */
  readonly weights?: 'rank' | 'pareto'
  /** The exponent of the `rank` weights (default -1, the paper's; negative). */
  readonly beta?: number
  /** The power of the `pareto` weights before the tail limits it (default 0.5; 1 is the importance-weighted gradient, 0 the ELBO's). */
  readonly power?: number
  /** Particles K (default 32). */
  readonly numParticles?: number
}

/**
 * The tail-adaptive f-divergence gradient (Wang, Liu and Liu 2018, "Variational inference with tail-adaptive f-divergence"):
 * the mass-covering alpha-divergence gradient weights each particle's pathwise gradient by w^a, and heavy-tailed importance
 * weights make that variance infinite for the a that cover the posterior. The tail-adaptive form replaces the weight by one that
 * follows the tail of the weights themselves: the `rank` weights rho_k = c_k^beta, where c_k is the fraction of the K weights at
 * least as large as w_k, normalised to mean one, which behave as w^(-beta / xi) for a tail index xi and so have finite moments
 * whatever the tail; or the Pareto-smoothed weights of PSIS (Vehtari et al. 2024) with the largest ones replaced by the fitted
 * generalised Pareto quantiles. The surrogate loss is -(1/K) sum_k rho_k w_k with rho held constant, so the gradient is
 * sum_k rho_k times the pathwise gradient of w_k: rho_k = 1 for all k is the ELBO's, rho_k proportional to w_k the importance-weighted
 * bound's. The diagnostics carry the Pareto k-hat of the weights (NaN below 25 particles), the effective sample size of the weights
 * rho, and the plain ELBO estimate that is reported, whose value is not the quantity the fit lowers (declared a `surrogate`). The default `pareto` weighting is the
 * importance-weighted gradient with the Pareto-smoothed weights to a tail-limited power (`power` of 0.5 at most, and at most 0.45 / k-hat), which
 * recovers a Gaussian posterior (the conjugate normal: mean 0.99 and sd 0.708 against 1 and 0.707) where the power 1, the pathwise
 * importance-weighted gradient, fits a guide that is far too wide (audit gap 10). The `rank` weighting is the paper's: its weights ignore the
 * size of the importance weights, so on a posterior the guide can match it has a fixed point that is not the posterior and depends on K (the
 * conjugate normal, 64 particles: mean 0.23, sd 0.65), and it is kept for the comparison and for heavy-tailed targets.
 *
 * @param options - The weighting, `beta` and the number of particles.
 * @returns The estimator (stateless).
 * @throws OmaiError with code `value` for a non-negative `beta`, fewer than 2 particles (25 for `pareto`), or, at an estimate, a
 *   guide site without a reparameterised sampler.
 * @concept variational-inference
 * @reference D. Wang, H. Liu and Q. Liu, Variational inference with tail-adaptive f-divergence (NeurIPS 2018, arXiv:1810.11943).
 * @index function Tail-adaptive f-divergence gradient: importance weights adapted to their own tail (rank or Pareto-smoothed).
 * @example
 * ```ts
 * import { tailAdaptiveElbo } from 'omai-engine/probprog'
 * tailAdaptiveElbo({ weights: 'rank' }).name // => 'tailAdaptiveElbo'
 * ```
 */
export function tailAdaptiveElbo(options: TailAdaptiveOptions = {}): ElboEstimator<null> {
  const mode = options.weights ?? 'pareto'
  const beta = options.beta ?? -1
  const k = options.numParticles ?? 32
  if (!(beta < 0)) throw new OmaiError('value', 'tailAdaptiveElbo: beta must be negative')
  positiveInteger('tailAdaptiveElbo', 'numParticles', k, mode === 'pareto' ? 25 : 2)
  return {
    name: 'tailAdaptiveElbo',
    init: () => null,
    estimate: (key, model, guide, data, params): ElboEstimate<null> => {
      const w = pathwiseLogWeights(key, model, guide, data, params, k, 'tailAdaptiveElbo')
      const stopped = primalOf(w)
      // rank: c_k = the share of weights at least as large as w_k, from a K x K comparison of the log weights.
      const share = mean(cast(greaterEqual(expandDims(stopped, 0), expandDims(stopped, 1)), 'float64'), 1)
      const smoothed = k >= 25 ? smooth(stopped) : { logWeights: undefined, paretoK: Number.NaN }
      const khat = smoothed.paretoK
      // pareto: the smoothed weights to a power that keeps the second moment of the weighted gradient finite for the tail found:
      // a weight with tail index k has finite moments below order 1 / k, so the power is at most 0.45 / k (half of it, with margin).
      const power =
        Number.isFinite(khat) && khat > 0 ? Math.min(options.power ?? 0.5, 0.45 / khat) : (options.power ?? 0.5)
      const rho =
        mode === 'rank'
          ? pow(share, beta)
          : smoothed.logWeights === undefined
            ? ones([k])
            : exp(mul(smoothed.logWeights, power))
      const weights = div(rho, mean(rho))
      const loss = neg(mean(mul(weights, w)))
      const normalised = div(weights, sum(weights))
      return {
        loss,
        elbo: num(mean(w)),
        state: null,
        diagnostics: {
          khat,
          power: mode === 'pareto' ? power : Number.NaN,
          ess: 1 / num(sum(square(normalised))),
          maxWeight: num(max(normalised)),
          logEvidence: num(sub(logsumexp(stopped), Math.log(k))),
        },
      }
    },
  }
}
