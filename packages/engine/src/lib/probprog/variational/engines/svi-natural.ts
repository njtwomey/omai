/**
 * Natural-gradient stochastic variational inference. For an exponential-family guide the natural gradient of the ELBO in
 * the natural parameters is its ordinary gradient in the mean parameters (Hoffman et al. 2013), so a step of size one on a
 * conjugate model is the coordinate-ascent (CAVI) update, and a Robbins-Monro rate turns it into stochastic variational
 * inference on minibatches. Two algorithms: `conjugateNaturalGradientAlgorithm`, for programs whose latent sites are
 * conjugate priors of their observations (the library's `exponentialFamily` and conjugate pairs give the natural parameters
 * and the update), and `gaussianNaturalGradientAlgorithm`, for any model with a Gaussian guide (mean-field or full-rank) on
 * the unconstrained scale, where the gradients are those of any ELBO estimator and only the update is natural.
 */

import { valueAndGrad } from '../../../autodiff/index.ts'
import { allFinite, type Json, OmaiError } from '../../../base/index.ts'
import { type Distribution, exponentialFamily } from '../../../dists/index.ts'
import { cholesky, inv } from '../../../numerics/linalg/index.ts'
import { foldIn, permutation } from '../../../random/index.ts'
import {
  add,
  asTensor,
  concat,
  div,
  greater,
  item,
  matmul,
  minimum,
  mul,
  primalOf,
  reshape,
  sliceAxis,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  transpose,
  type Value,
  where,
} from '../../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  toleranceStop,
} from '../../../trace/index.ts'
import { unexpanded } from '../../_expand.ts'
import { analyse, type ProgramAnalysis } from '../../analysis.ts'
import { logJoint } from '../../density.ts'
import { conjugateData } from '../../engines/conjugate.ts'
import type { Model } from '../../primitives.ts'
import { type ElboEstimator, traceElbo } from '../estimators/elbo.ts'
import { type AutoGuide, autoMultivariateNormal, autoNormal } from '../guides/guides.ts'
import { fieldKeys, fromRecord, fromSites, type GuideParams, sitesOf, toRecord } from '../params/guide-params.ts'
import { asConstrained, type GuideSpec, type Leaf, type SiteParams } from '../params/spec.ts'
import { blowsUp, look, type Monitor, startMonitor } from './_monitor.ts'
import { guideSpecOf, initialParams } from './svi.ts'

/** The step size of a natural-gradient step at step `t`: `rate0 (t + delay)^-forgetting` (Robbins-Monro for `forgetting` in (0.5, 1]). */
export interface NaturalRate {
  /** The size of the first step (default 1: the CAVI update on a conjugate model). */
  readonly rate0?: number
  /** Added to the step count before the power (default 1). */
  readonly delay?: number
  /** The exponent (default 0.7; 0 is a constant rate). */
  readonly forgetting?: number
}

/**
 * The natural-gradient rate at a step: `rate0 (t + delay)^-forgetting`, 1 at the first step with the defaults.
 *
 * @param rate - The schedule.
 * @param t - The step (from 0).
 * @returns The rate.
 * @concept variational-inference
 * @example
 * ```ts
 * import { naturalRate } from 'omai-engine/probprog'
 * [naturalRate({}, 0), naturalRate({ forgetting: 1 }, 3)] // => [1, 0.25]
 * ```
 */
export function naturalRate(rate: NaturalRate, t: number): number {
  return (rate.rate0 ?? 1) * (t + (rate.delay ?? 1)) ** -(rate.forgetting ?? 0.7)
}

// --- Conjugate-exponential models: natural-gradient steps are convex combinations of natural parameters -----------------------

/** The state of {@link conjugateNaturalGradientAlgorithm}. */
export interface ConjugateNaturalState {
  /** The natural parameters of each conjugate site's guide, by site. */
  readonly natural: Readonly<Record<string, readonly Value[]>>
  readonly rate: number
  /** The length of the natural gradient (the gap between the minibatch's target and the current parameters). */
  readonly naturalGradNorm: number
  /** A Monte Carlo estimate of the ELBO of the guide. */
  readonly elbo: number
}

/** Options of {@link conjugateNaturalGradientAlgorithm}. */
export interface ConjugateNaturalOptions extends NaturalRate {
  /** Observations per step (default all of them: each step is then batch CAVI). */
  readonly batchSize?: number
  /** Draws of the guide per ELBO estimate (default 8). */
  readonly elboDraws?: number
  /** Stop `converged` when the natural gradient's length falls below this (default 0: off). */
  readonly tol?: number
}

interface ConjugateParts {
  readonly analysis: ProgramAnalysis
  readonly priors: Readonly<Record<string, Distribution>>
}

const stackedNatural = (d: Distribution): readonly Value[] => exponentialFamily(unexpanded(d)).natural

/** What {@link conjugateNaturalGradientAlgorithm} writes. */
export interface ConjugateNaturalGradientChannels {
  readonly elbo: RealSteps
  readonly naturalGradNorm: RealSteps
  readonly rate: RealSteps
}

/**
 * The channels of {@link conjugateNaturalGradientAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { conjugateNaturalGradientChannels } from 'omai-engine/probprog/variational/engines'
 * Object.keys(conjugateNaturalGradientChannels) // => ['elbo', 'naturalGradNorm', 'rate']
 * ```
 */
export const conjugateNaturalGradientChannels: ChannelTable<ConjugateNaturalGradientChannels> = {
  elbo: stepChannels.real('Monte Carlo estimate of the evidence lower bound', 'higher'),
  naturalGradNorm: stepChannels.real('length of the natural gradient: the gap to the minibatch target', 'lower'),
  rate: stepChannels.real('the step size of the natural-gradient step'),
}

/**
 * Natural-gradient SVI on a conjugate-exponential program (Hoffman, Blei, Wang and Paisley 2013): each latent site is a
 * conjugate prior of its observations, its guide is that prior's family in natural parameters, and a step moves them
 * towards `prior + (N / B) sum_{minibatch} T(x)` by the rate: `lambda <- (1 - rho) lambda + rho (eta_prior + N/B stats)`.
 * With the whole data and rate one this is the CAVI update, the exact posterior; with a minibatch and a Robbins-Monro
 * rate it is stochastic variational inference. The natural parameters come from `exponentialFamily` and the conjugate
 * update from the library's conjugate pairs (the sufficient statistics of the minibatch are the difference between the
 * posterior's and the prior's natural parameters); the record has the natural gradient's length and an ELBO estimate.
 *
 * @param model - The program.
 * @param data - Its data.
 * @param options - Minibatch size, the rate schedule, ELBO draws and tolerance.
 * @returns The algorithm.
 * @throws OmaiError with code `value` when the program is not fully conjugate.
 * @concept variational-inference
 * @index algorithm Natural-gradient SVI on conjugate models: minibatch conjugate updates with a Robbins-Monro rate.
 * @example
 * ```ts
 * import { conjugateNaturalGradientAlgorithm, observe, plate, sample } from 'omai-engine/probprog'
 * import { gamma, poisson } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const r = sample('r', gamma(1, 1)); plate('n', 3, () => observe('k', poisson(r), [1, 4, 2])) }
 * runAlgorithm(conjugateNaturalGradientAlgorithm(model, undefined), { seed: 0, maxSteps: 1 }).steps // => 1
 * ```
 */
export function conjugateNaturalGradientAlgorithm<D = void>(
  model: Model<D>,
  data: D,
  options: ConjugateNaturalOptions = {},
): Algorithm<ConjugateNaturalState, keyof ConjugateNaturalGradientChannels> {
  const tol = options.tol ?? 0
  const draws = options.elboDraws ?? 8
  let parts: ConjugateParts | undefined
  const partsOf = (): ConjugateParts => {
    if (parts !== undefined) return parts
    const analysis = analyse(model, data)
    if (!analysis.fullyConjugate)
      throw new OmaiError('value', 'conjugateNaturalGradientAlgorithm: the program is not fully conjugate')
    const priors: Record<string, Distribution> = {}
    for (const c of analysis.conjugate) {
      const s = analysis.prototype.sites.get(c.prior)
      if (s?.type === 'sample') priors[c.prior] = s.fn
    }
    parts = { analysis, priors }
    return parts
  }
  const marginalsOf = (natural: Readonly<Record<string, readonly Value[]>>): Record<string, Distribution> => {
    const { priors } = partsOf()
    const out: Record<string, Distribution> = {}
    for (const [site, eta] of Object.entries(natural))
      out[site] = exponentialFamily(unexpanded(priors[site] as Distribution)).fromNatural(eta)
    return out
  }
  const elboOf = (natural: Readonly<Record<string, readonly Value[]>>, key: ReturnType<typeof foldIn>): number => {
    const q = marginalsOf(natural)
    let total = 0
    for (let i = 0; i < draws; i++) {
      const values: Record<string, Value> = {}
      let logQ = 0
      let j = 0
      for (const [site, d] of Object.entries(q)) {
        const z = primalOf(d.sample(foldIn(key, i * 64 + j++), []))
        values[site] = z
        logQ += toFlat(primalOf(d.logProb(z))).reduce((a, b) => a + b, 0)
      }
      total += (toFlat(primalOf(logJoint(model, data, values).logJoint))[0] ?? 0) - logQ
    }
    return total / draws
  }
  return {
    name: 'svi-conjugate-natural',
    config: {
      batchSize: options.batchSize ?? null,
      rate0: options.rate0 ?? 1,
      delay: options.delay ?? 1,
      forgetting: options.forgetting ?? 0.7,
    } as Json,
    schema: channels({
      metrics: {
        elbo: {
          description: conjugateNaturalGradientChannels.elbo.description,
          direction: 'higher',
          quantity: 'objective',
        },
        naturalGradNorm: {
          description: conjugateNaturalGradientChannels.naturalGradNorm.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
        rate: { description: conjugateNaturalGradientChannels.rate.description, quantity: 'step' },
      },
    }),
    init: (key) => {
      const { priors } = partsOf()
      const natural = Object.fromEntries(Object.entries(priors).map(([site, d]) => [site, stackedNatural(d)]))
      return { natural, rate: Number.NaN, naturalGradNorm: Number.NaN, elbo: elboOf(natural, foldIn(key, 99)) }
    },
    step: (s, ctx) => {
      const { analysis, priors } = partsOf()
      const rho = naturalRate(options, ctx.t)
      const next: Record<string, readonly Value[]> = {}
      let norm2 = 0
      analysis.conjugate.forEach((c, ci) => {
        const prior = priors[c.prior] as Distribution
        const { data: rows, fixed } = conjugateData(analysis.prototype, c)
        const n = rows.shape[0] ?? 0
        const B = Math.min(options.batchSize ?? n, n)
        const batch = B >= n ? rows : take(rows, sliceAxis(permutation(foldIn(ctx.key, ci), n), 0, 0, B))
        const post = c.pair.posterior(prior, batch, fixed)
        const eta0 = stackedNatural(prior)
        const etaB = stackedNatural(post)
        const current = s.natural[c.prior] as readonly Value[]
        const scale = n / B
        next[c.prior] = eta0.map((e0, i) => {
          const target = add(e0, mul(sub(etaB[i] as Value, e0), scale))
          const lam = current[i] as Value
          const step = primalOf(sub(target, lam)).data
          for (let k = 0; k < step.length; k++) {
            const x = step[k] ?? 0
            norm2 += x * x
          }
          return primalOf(add(mul(lam, 1 - rho), mul(target, rho)))
        })
      })
      const norm = Math.sqrt(norm2)
      return { natural: next, rate: rho, naturalGradNorm: norm, elbo: elboOf(next, foldIn(ctx.key, 98)) }
    },
    done: (s) => {
      // Before the first step the rate is not a number, and there is nothing to judge. The state is judged by the natural
      // gradient: the ELBO is only an estimate, not finite when a draw lands on a pole of a sparse prior's density.
      if (!Number.isNaN(s.rate) && !Number.isFinite(s.naturalGradNorm)) return 'diverged'
      return tol > 0 && Number.isFinite(s.naturalGradNorm) && s.naturalGradNorm <= tol ? 'converged' : undefined
    },
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the length of the natural gradient fell to the tolerance', s.naturalGradNorm, tol)
        : 'the natural gradient is not finite',
    observe: (s): ObservationOf<ConjugateNaturalGradientChannels> => ({
      metrics: Number.isNaN(s.rate) ? {} : { elbo: s.elbo, naturalGradNorm: s.naturalGradNorm, rate: s.rate },
    }),
  }
}

/**
 * The guide distribution of each conjugate site at a state of {@link conjugateNaturalGradientAlgorithm}: the prior's family
 * with the state's natural parameters.
 *
 * @param model - The program.
 * @param data - Its data.
 * @param state - A state.
 * @returns The marginal of each site.
 * @throws OmaiError with code `value` when the program is not fully conjugate.
 * @concept variational-inference
 * @example
 * ```ts
 * import { conjugateNaturalGradientAlgorithm, conjugateNaturalMarginals, observe, plate, sample } from 'omai-engine/probprog'
 * import { gamma, poisson } from 'omai-engine/dists'
 * import { item } from 'omai-engine/tensor'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const r = sample('r', gamma(1, 1)); plate('n', 3, () => observe('k', poisson(r), [1, 4, 2])) }
 * const run = runAlgorithm(conjugateNaturalGradientAlgorithm(model, undefined), { seed: 0, maxSteps: 1 })
 * // One full-batch step of rate one is the exact posterior, Gamma(1 + 7, 1 + 3), of mean 2.
 * item(conjugateNaturalMarginals(model, undefined, run.state)['r']?.mean() as never) // => 2
 * ```
 */
export function conjugateNaturalMarginals<D = void>(
  model: Model<D>,
  data: D,
  state: ConjugateNaturalState,
): Record<string, Distribution> {
  const a = analyse(model, data)
  if (!a.fullyConjugate) throw new OmaiError('value', 'conjugateNaturalMarginals: the program is not fully conjugate')
  const out: Record<string, Distribution> = {}
  for (const c of a.conjugate) {
    const s = a.prototype.sites.get(c.prior)
    if (s?.type === 'sample')
      out[c.prior] = exponentialFamily(unexpanded(s.fn)).fromNatural(state.natural[c.prior] as readonly Value[])
  }
  return out
}

// --- Gaussian guides: the natural-gradient step in the mean parameters ---------------------------------------------------------

/** The result of a Gaussian natural-gradient step. */
export interface GaussianStep {
  readonly loc: Tensor
  /** The new scales (diagonal guide) or the covariance matrix (full-rank guide, `[D, D]`). */
  readonly scale: Tensor
  /** The length of the natural gradient (the gradient in the mean parameters). */
  readonly naturalGradNorm: number
}

/**
 * One natural-gradient step of a diagonal Gaussian guide, from the gradient of the ELBO in the location and the scale. For
 * q = N(mu, sigma^2) the natural gradient in the natural parameters (mu / sigma^2, -1 / (2 sigma^2)) is the ordinary gradient
 * in the mean parameters (mu, mu^2 + sigma^2): the precision becomes `1 / sigma^2 - 2 rho dL/d(sigma^2)` and the
 * precision-weighted mean moves by `rho` times the gradient in the first mean parameter. The rate is cut, per coordinate, so
 * that the precision at least keeps a tenth of its value. With rate one and exact gradients of a conjugate model, the result
 * is the exact posterior.
 *
 * @param loc - The locations.
 * @param scale - The scales.
 * @param gradLoc - The gradient of the ELBO in the locations.
 * @param gradScale - The gradient of the ELBO in the scales.
 * @param rate - The step size.
 * @param floor - The share of the precision that a step keeps at least (default 0.05).
 * @returns The new locations and scales and the natural gradient's length.
 * @concept variational-inference
 * @example
 * ```ts
 * import { naturalStepDiagonal } from 'omai-engine/probprog'
 * import { toFlat } from 'omai-engine/tensor'
 * // E[f'] = -a (mu - c), E[f''] = -a for a conjugate normal factor with a = 4, c = 0.5: the first step lands on N(c, 1 / a).
 * const mu = 0.1, sigma = 0.8, a = 4, c = 0.5
 * const gMu = -a * (mu - c)
 * const gSigma = 2 * sigma * (0.5 * -a + 0.5 / (sigma * sigma))
 * const r = naturalStepDiagonal([mu], [sigma], [gMu], [gSigma], 1)
 * toFlat(r.loc).concat(toFlat(r.scale)).map((v) => Math.round(v * 1e9) / 1e9) // => [0.5, 0.5]
 * ```
 */
export function naturalStepDiagonal(
  loc: TensorLike,
  scale: TensorLike,
  gradLoc: TensorLike,
  gradScale: TensorLike,
  rate: number,
  floor = 0.05,
): GaussianStep {
  const mu = asTensor(loc)
  const sigma = asTensor(scale)
  const P = div(1, mul(sigma, sigma))
  // dL / d(sigma^2) and the gradient in the first mean parameter.
  const g2 = div(asTensor(gradScale), mul(sigma, 2))
  const g1 = sub(asTensor(gradLoc), mul(mul(mu, 2), g2))
  const norm2 = sum(add(mul(g1, g1), mul(g2, g2)))
  const rho = where(greater(g2, 0), minimum(div(mul(P, 1 - floor), mul(g2, 2)), rate), rate)
  const P2 = sub(P, mul(mul(rho, 2), g2))
  return {
    loc: primalOf(div(add(mul(mu, P), mul(rho, g1)), P2)),
    scale: primalOf(div(1, sqrt(P2))),
    naturalGradNorm: Math.sqrt(item(norm2)),
  }
}

/**
 * One natural-gradient step of a full-rank Gaussian guide, from the gradient of the ELBO in the mean and in the covariance
 * matrix: the precision becomes `Sigma^-1 - 2 rho S` for S the gradient in the covariance, and the precision-weighted mean
 * moves by `rho (g_mu - 2 S mu)`. The rate is halved until the new precision is positive definite.
 *
 * @param loc - The mean.
 * @param covariance - The covariance, `[D, D]`.
 * @param gradLoc - The gradient of the ELBO in the mean.
 * @param gradCovariance - The gradient of the ELBO in the covariance (symmetric), `[D, D]`.
 * @param rate - The step size.
 * @returns The new mean and covariance and the natural gradient's length.
 * @concept variational-inference
 * @example
 * ```ts
 * import { naturalStepFullRank } from 'omai-engine/probprog'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * // E[f'] = -A (mu - c), E[f''] = -A: the first step of rate one lands on N(c, A^-1) for the Gaussian factor with precision A.
 * const A = [[2, 0.5], [0.5, 1]], c = [1, -1], mu = [0, 0], Sigma = [[1, 0], [0, 1]]
 * const gMu = [-(A[0][0] * (mu[0] - c[0]) + A[0][1] * (mu[1] - c[1])), -(A[1][0] * (mu[0] - c[0]) + A[1][1] * (mu[1] - c[1]))]
 * // dL/dSigma = (-A + Sigma^-1) / 2
 * const gS = tensor([[(-2 + 1) / 2, -0.25], [-0.25, (-1 + 1) / 2]])
 * const r = naturalStepFullRank(tensor(mu), tensor(Sigma), tensor(gMu), gS, 1)
 * toFlat(r.loc).map((v) => Math.round(v * 1e9) / 1e9) // => [1, -1]
 * ```
 */
export function naturalStepFullRank(
  loc: Tensor,
  covariance: Tensor,
  gradLoc: Tensor,
  gradCovariance: Tensor,
  rate: number,
): GaussianStep {
  const S = mul(add(gradCovariance, transpose(gradCovariance)), 0.5)
  const P = primalOf(inv(covariance))
  const g1 = sub(gradLoc, mul(matmul(S, loc), 2))
  const lam1 = matmul(P, loc)
  let rho = rate
  for (let k = 0; k < 40; k++) {
    const P2 = sub(P, mul(S, 2 * rho))
    try {
      cholesky(P2)
    } catch {
      rho /= 2
      continue
    }
    const cov2 = primalOf(inv(P2))
    const sym = primalOf(mul(add(cov2, transpose(cov2)), 0.5))
    const mean2 = primalOf(matmul(sym, add(lam1, mul(g1, rho))))
    const norm = Math.sqrt(item(sum(square(concat([reshape(g1, [-1]), reshape(S, [-1])])))))
    return { loc: mean2, scale: sym, naturalGradNorm: norm }
  }
  return { loc, scale: covariance, naturalGradNorm: 0 }
}

/** The family of Gaussian guide a natural-gradient run fits. */
export type GaussianFamily = 'meanField' | 'fullRank'

/** The state of {@link gaussianNaturalGradientAlgorithm}: the guide's parameters on the constrained scale. */
export interface GaussianNaturalState {
  /** The guide's parameters on the constrained scale, typed per site (`toRecord` gives them by name). */
  readonly params: GuideParams<'constrained'>
  readonly elboState: unknown
  readonly elbo: number
  /** An exponential moving average of the ELBO with weight 0.1 on a new estimate (the tape's `svi/smoothed`). */
  readonly smoothed: number
  readonly previous: number
  /** The step size of the last step: the scheduled rate, halved as often as the line search had to (0: the step was refused). */
  readonly rate: number
  readonly naturalGradNorm: number
  /** Steps taken. */
  readonly tick: number
  /** Steps whose natural step the line search cut or refused. */
  readonly cut: number
  /** What the driver watches of the objective (see `sviSignals`, which reads it the same way for `svi`). */
  readonly monitor: Monitor
  /** The parameters at the last healthy estimate, which a diverged run is rolled back to (null before the first). */
  readonly good: GuideParams<'constrained'> | null
  /** Why the run diverged, or null. */
  readonly failure: string | null
  /** The stopping rule has fired. */
  readonly stopped: boolean
}

/**
 * {@link gaussianNaturalGradientAlgorithm}'s algorithm, with the codec of its state: `to` writes the parameters as the string-keyed
 * records they have always been and `from` binds them to the guide's spec again (which exists once `init` has run). A method that
 * makes the run resumable gives the codec to `restorable`; the algorithm itself has no `serialise`.
 */
export type GaussianNaturalAlgorithm = Algorithm<GaussianNaturalState> & {
  readonly codec: {
    readonly to: (state: GaussianNaturalState) => Json
    readonly from: (json: Json) => GaussianNaturalState
  }
}

/** A state as it is stored: the parameters (and those of the rollback) by name. */
type WireNatural = Omit<GaussianNaturalState, 'params' | 'good'> & {
  readonly params: Readonly<Record<string, Value>>
  readonly good: Readonly<Record<string, Value>> | null
}

/** Options of {@link gaussianNaturalGradientAlgorithm}. */
export interface GaussianNaturalOptions extends NaturalRate {
  /** The Gaussian guide: a normal per site (`meanField`, default) or one over the flat latent vector (`fullRank`). */
  readonly family?: GaussianFamily
  /** The ELBO estimator whose gradient is preconditioned (default `traceElbo`; the guide must be reparameterised). */
  readonly elbo?: ElboEstimator
  /**
   * Stop `converged` when the moving average of the ELBO changes by less than this relative amount between two checks,
   * `patience` checks in a row and not before `minSteps` (default 0: off).
   */
  readonly tol?: number
  /** The quiet checks in a row that stop a run when `tol > 0` (default 3). */
  readonly patience?: number
  /** No stop by `tol` before this many steps (default 100). */
  readonly minSteps?: number
  /** The time scale of the moving average and the spacing of its checks, in steps (default 50). */
  readonly window?: number
  /** How far below the recent median an estimate may fall, in units of the objective's scale, before the run is diverged (default 100). */
  readonly blowUp?: number
  /**
   * The line search that keeps the step from diverging: the step is made only if the ELBO at the new parameters, on the same
   * draws, is not below the ELBO now, and its size is halved up to this many times until it is; when it never is, the
   * parameters stay (default 8; 0 takes the step as scheduled).
   */
  readonly lineSearch?: number
  /** Initial guide parameters (constrained), over the guide's own starting values. */
  readonly initParams?: Readonly<Record<string, Tensor>>
  /** The initial scale of the guide (default 0.5: a small scale makes the first steps' curvature estimates noisy). */
  readonly initScale?: number
  /** The share of the precision a diagonal step keeps at least (default 0.05). */
  readonly floor?: number
}

/** A natural-gradient step: the new parameters and the length of the natural gradient. */
interface NaturalCandidate {
  readonly params: GuideParams<'constrained'>
  readonly norm: number
}

// The numbers are only looked at, at every step, so they are read from the storage.
const finiteTree = (tree: Readonly<Record<string, Value>>): boolean =>
  Object.values(tree).every((v) => allFinite(primalOf(v).data))

const finiteParams = (params: GuideParams): boolean => params.tensors.every((v) => allFinite(primalOf(v).data))

/**
 * Natural-gradient SVI with a Gaussian guide on the unconstrained scale, for any differentiable model. Each step takes the
 * gradient of an ELBO estimator in the guide's location and scale (or covariance) and moves the natural parameters along it by
 * {@link naturalStepDiagonal} or {@link naturalStepFullRank}: the update is the ordinary gradient step in the mean
 * parameters, so it is invariant to the parametrisation and, on a conjugate Gaussian model, converges in far fewer steps than
 * the same gradient in the guide's own parameters. The guide is `autoNormal` or `autoMultivariateNormal`, so its posterior reads as
 * theirs. Records the ELBO, the natural gradient's length and the rate.
 *
 * A step of size one is the exact update only where the model is conjugate to the guide: elsewhere the curvature it reads is
 * that of one draw and the step can overshoot, which without a check grew the scales to 1e16 on gamma-Poisson and Poisson
 * regression. The step is therefore a line search on the sampled objective: it is made when the ELBO on the same draws does not
 * fall, and its size is halved (`lineSearch` times at most) until it does not; when no size works the parameters stay and the
 * recorded rate is zero. The run ends `diverged` on the same signals as {@link sviAlgorithm}.
 *
 * @param model - The model.
 * @param data - Its data.
 * @param options - The family, estimator, rate schedule, line search and stopping rule.
 * @returns The algorithm; the guide is `family === 'fullRank' ? autoMultivariateNormal(model) : autoNormal(model)`.
 * @concept variational-inference
 * @index algorithm Natural-gradient SVI with a mean-field or full-rank Gaussian guide: the step in the mean parameters.
 * @example
 * ```ts
 * import { gaussianNaturalGradientAlgorithm, observe, sample } from 'omai-engine/probprog'
 * import { normal } from 'omai-engine/dists'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = () => { const m = sample('m', normal(0, 1)); observe('y', normal(m, 1), 2) }
 * runAlgorithm(gaussianNaturalGradientAlgorithm(model, undefined), { seed: 0, maxSteps: 3 }).steps // => 3
 * ```
 */
export function gaussianNaturalGradientAlgorithm<D = void>(
  model: Model<D>,
  data: D,
  options: GaussianNaturalOptions = {},
): GaussianNaturalAlgorithm {
  const family = options.family ?? 'meanField'
  const estimator = options.elbo ?? traceElbo()
  const tol = options.tol ?? 0
  const rules = { tol, patience: options.patience ?? 3, minSteps: options.minSteps ?? 100 }
  const window = options.window ?? 50
  const blowUp = options.blowUp ?? 100
  const lineSearch = options.lineSearch ?? 8
  const guideOptions = { initScale: options.initScale ?? 0.5 }
  const guide: AutoGuide<D> =
    family === 'fullRank' ? autoMultivariateNormal(model, guideOptions) : autoNormal(model, guideOptions)
  /** What the guide's parameters are, declared when a run starts. */
  let spec: GuideSpec | undefined
  /** A run that diverged: rolled back to the last healthy parameters, with the reason. */
  const failed = (s: GaussianNaturalState, reason: string): GaussianNaturalState => ({
    ...s,
    params: s.good ?? s.params,
    failure: reason,
  })
  return {
    name: 'svi-natural',
    config: {
      family,
      elbo: estimator.name,
      rate0: options.rate0 ?? 1,
      delay: options.delay ?? 5,
      forgetting: options.forgetting ?? 0.7,
      tol,
    } as Json,
    schema: channels({
      metrics: {
        elbo: { description: 'estimated evidence lower bound', direction: 'higher', quantity: 'objective' },
        naturalGradNorm: {
          description: 'length of the natural gradient (the gradient in the mean parameters)',
          direction: 'lower',
          quantity: 'stationarity',
        },
        rate: { description: 'the step size of the natural-gradient step', quantity: 'step' },
      },
    }),
    init: (key) => {
      const init = initialParams(key, model, guide, data)
      const declared = guideSpecOf(guide, data, init)
      spec = declared
      const start: Record<string, TensorLike> = {}
      for (const [k, v] of Object.entries(init.values)) start[k] = options.initParams?.[k] ?? v
      return {
        params: fromRecord('constrained', declared, start),
        elboState: estimator.init(),
        elbo: Number.NaN,
        smoothed: Number.NaN,
        previous: Number.NaN,
        rate: Number.NaN,
        naturalGradNorm: Number.NaN,
        tick: 0,
        cut: 0,
        monitor: startMonitor(window),
        good: null,
        failure: null,
        stopped: false,
      }
    },
    step: (s, ctx) => {
      const scheduled = naturalRate({ delay: 5, ...options }, ctx.t)
      let est: { readonly elbo: number; readonly state: unknown } = { elbo: Number.NaN, state: s.elboState }
      let candidate: (rate: number) => NaturalCandidate
      try {
        const declared = s.params.spec
        if (family === 'fullRank') {
          const site = sitesOf(s.params, 'fullRank')[0]
          if (site === undefined) throw new OmaiError('value', 'svi-natural: the guide has no full-rank parameters')
          const keys = fieldKeys(declared, site.site)
          const L = site.scaleTril
          const cov = primalOf(matmul(L, transpose(L)))
          const rest = toRecord(s.params)
          const { grad } = valueAndGrad((p: Record<string, Value>) => {
            const r = estimator.estimate(
              ctx.key,
              model,
              guide,
              data,
              {
                ...rest,
                [keys['loc'] as string]: p['loc'] as Value,
                [keys['scaleTril'] as string]: cholesky(p['cov'] as Value),
              },
              s.elboState,
            )
            est = r
            return r.loss
          })({ loc: site.loc, cov })
          const g = grad as Record<string, Value>
          const D = site.loc.shape[0] ?? 0
          candidate = (rate) => {
            const step = naturalStepFullRank(
              site.loc,
              cov,
              mul(g['loc'] as Value, -1) as Tensor,
              mul(g['cov'] as Value, -1) as Tensor,
              rate,
            )
            const moved: SiteParams<Leaf<'constrained'>> = {
              ...site,
              loc: asConstrained(primalOf(reshape(step.loc, [D]))),
              scaleTril: asConstrained(primalOf(cholesky(reshape(step.scale, [D, D])))),
            }
            return {
              params: fromSites(
                'constrained',
                declared,
                s.params.sites.map((x) => (x === site ? moved : x)),
              ),
              norm: step.naturalGradNorm,
            }
          }
          if (!finiteTree(g)) return failed(s, 'the gradient is not finite')
        } else {
          const { grad } = valueAndGrad((p: Record<string, Value>) => {
            const r = estimator.estimate(ctx.key, model, guide, data, p, s.elboState)
            est = r
            return r.loss
          })(toRecord(s.params))
          const g = grad as Record<string, Value>
          candidate = (rate) => {
            const grads = fromRecord('gradient', declared, g)
            let norm2 = 0
            const sites = s.params.sites.map((site, i): SiteParams<Leaf<'constrained'>> => {
              const own = grads.sites[i]
              if (site.family !== 'meanField' || own?.family !== 'meanField') return site
              const step = naturalStepDiagonal(
                primalOf(site.loc),
                primalOf(site.scale),
                primalOf(mul(own.loc, -1)),
                primalOf(mul(own.scale, -1)),
                rate,
                options.floor ?? 0.05,
              )
              norm2 += step.naturalGradNorm ** 2
              return {
                ...site,
                loc: asConstrained(primalOf(reshape(step.loc, [...site.loc.shape]))),
                scale: asConstrained(primalOf(reshape(step.scale, [...site.loc.shape]))),
              }
            })
            return { params: fromSites('constrained', declared, sites), norm: Math.sqrt(norm2) }
          }
          if (!finiteTree(g)) return failed(s, 'the gradient is not finite')
        }
      } catch (e) {
        // A run that has never had a healthy estimate has a model or a guide that does not work: an error, not a divergence.
        if (s.monitor.count === 0) throw e
        return failed(
          s,
          `the ELBO could not be evaluated: ${(e instanceof Error ? e.message : String(e)).split('\n')[0]}`,
        )
      }
      if (!Number.isFinite(est.elbo)) return failed(s, 'the ELBO is not finite')
      if (blowsUp(s.monitor, est.elbo, blowUp))
        return failed(s, `the ELBO fell to ${est.elbo}, far below its recent median`)
      const looked = look(s.monitor, est.elbo, rules)
      // The step, cut until the ELBO on the same draws does not fall; refused when no size of it works.
      const atNew = (params: GuideParams<'constrained'>): number => {
        try {
          return estimator.estimate(ctx.key, model, guide, data, toRecord(params), s.elboState).elbo
        } catch {
          return Number.NaN
        }
      }
      let rate = scheduled
      let step = candidate(rate)
      if (lineSearch > 0) {
        const slack = 1e-12 * Math.max(1, Math.abs(est.elbo))
        let k = 0
        while (!(finiteParams(step.params) && atNew(step.params) >= est.elbo - slack) && k < lineSearch) {
          rate /= 2
          step = candidate(rate)
          k += 1
        }
        if (!(finiteParams(step.params) && atNew(step.params) >= est.elbo - slack)) {
          step = { params: s.params, norm: step.norm }
          rate = 0
        }
      } else if (!finiteParams(step.params)) return failed(s, 'the natural step is not finite')
      return {
        params: step.params,
        elboState: est.state,
        elbo: est.elbo,
        smoothed: Number.isNaN(s.smoothed) ? est.elbo : 0.9 * s.smoothed + 0.1 * est.elbo,
        previous: s.smoothed,
        rate,
        naturalGradNorm: step.norm,
        tick: s.tick + 1,
        cut: rate < scheduled ? s.cut + 1 : s.cut,
        monitor: looked.monitor,
        good: s.params,
        failure: null,
        stopped: looked.stop,
      }
    },
    done: (s) => {
      if (s.failure !== null) return 'diverged'
      if (Number.isNaN(s.elbo)) return undefined
      if (!Number.isFinite(s.elbo)) return 'diverged'
      return s.stopped ? 'converged' : undefined
    },
    reason: (s, _t, status) => {
      if (status === 'converged')
        return `the moving average of the ELBO stayed within ${tol} for ${rules.patience} checks in a row`
      return s.failure ?? 'the ELBO is not finite'
    },
    observe: (s): ObservationOf<ConjugateNaturalGradientChannels> => ({
      metrics: Number.isNaN(s.elbo) ? {} : { elbo: s.elbo, naturalGradNorm: s.naturalGradNorm, rate: s.rate },
    }),
    codec: {
      to: (s) =>
        stateToJson({
          ...s,
          params: toRecord(s.params),
          good: s.good === null ? null : toRecord(s.good),
        } satisfies WireNatural),
      from: (j) => {
        if (spec === undefined)
          throw new OmaiError(
            'value',
            'svi-natural: a state cannot be restored before the algorithm has started a run (it has no guide spec yet)',
          )
        const w = stateFromJson(j) as WireNatural
        return {
          ...w,
          params: fromRecord('constrained', spec, w.params),
          good: w.good === null ? null : fromRecord('constrained', spec, w.good),
        }
      },
    },
  }
}
