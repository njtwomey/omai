/**
 * The stochastic variational Gaussian process (Hensman, Fusi and Lawrence 2013; Hensman, Matthews and Ghahramani 2015),
 * as an `Algorithm` and as an estimator on the iterative base. The model is a GP prior on the latent function and a
 * likelihood from `svgpLikelihoods` (Gaussian, Bernoulli, Poisson, Student-t, ordinal); the posterior is q(u) = N(m, S)
 * over the function's values at M inducing inputs, whitened by default. Each step draws a minibatch, scales its bound by
 * N / B and moves the parameters: Adam (or any optimiser of the `optimisers` slot) on the inducing inputs, the kernel's
 * hyperparameters, the likelihood's parameters and the Cholesky factor of S, or, as an option, natural-gradient steps on
 * (m, S) (Salimbeni, Eleftheriadis and Hensman 2018) with the optimiser on the rest. The tape holds the bound, its
 * expected-log-likelihood and KL parts, the hyperparameters, the likelihood's parameters and the inducing inputs.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import type { PosteriorGrid } from '../exposition/index.ts'
import { hyperparameters, type Kernel, rbfKernel, scaleKernel, theta as thetaOf, withTheta } from '../kernels/index.ts'
import {
  type Chain,
  type LearnData,
  matrixView,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
  targetVector,
} from '../learn/index.ts'
import { cholesky } from '../numerics/linalg/index.ts'
import { gaussHermite, type QuadratureRule } from '../numerics/quadrature/index.ts'
import { applyUpdates, globalNorm, optimisers, schedules } from '../optim/index.ts'
import { naturalStepFullRank } from '../probprog/variational/engines/svi-natural.ts'
import { foldIn, subsample } from '../random/index.ts'
import { bool, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  div,
  eye,
  fromStorage,
  item,
  matmul,
  mean,
  mul,
  primalOf,
  reshape,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
  tril,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  derived,
  type ObservationOf,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  steps,
  type TensorSteps,
  type TraceSchema,
  tensor as tensorSource,
  toleranceStop,
  withContract,
} from '../trace/index.ts'
import { posteriorOverFirstFeature } from './_grid.ts'
import { SVGP_FIT, SVGP_PREDICT, type SvgpFitChannels, type SvgpPredictChannels } from './channels.ts'
import {
  type SvgpProblem,
  type SvgpTerms,
  type SvgpVariational,
  sqrtVariational,
  svgpFullBound,
  svgpInducingFactor,
  svgpMarginals,
  svgpTerms,
} from './svgp-bound.ts'
import {
  observationMoments,
  type SvgpLikelihood,
  type SvgpLikelihoodParams,
  svgpLikelihoodConfig,
  svgpLikelihoods,
} from './svgp-likelihood.ts'

/** The hyperparameters of {@link svgp}. */
export interface SvgpHyper {
  readonly kernel: Kernel
  /** The likelihood: a configuration of `svgpLikelihoods` (`{ kind: 'bernoulli', link: 'logit' }`). */
  readonly likelihood: SpaceValue
  /** The number of inducing points (a random subset of the training inputs to start), or the starting points themselves. */
  readonly inducing: number | readonly (readonly number[])[]
  /** Whether q is over the whitened values v, u = L v (default true; the plain parameterisation otherwise). */
  readonly whiten: boolean
  /** The minibatch size; 0, or at least the number of points, uses all of them at every step. */
  readonly batch: number
  /** The optimiser of the inducing inputs, hyperparameters and (without natural gradients) q: a configuration of `optimisers`. */
  readonly optimiser: SpaceValue
  /** The peak learning rate of the optimiser. */
  readonly learningRate: number
  /** The schedule of the learning rate over steps: a configuration of `schedules`. */
  readonly schedule: SpaceValue
  /** Natural-gradient steps on (m, S) in place of the optimiser (Salimbeni, Eleftheriadis and Hensman 2018). */
  readonly natural: boolean
  /** The step size of the natural-gradient step (1 is the exact optimum for a Gaussian likelihood on all the data). */
  readonly naturalRate: number
  /** Whether the kernel's hyperparameters are fitted. */
  readonly optimiseKernel: boolean
  /** Whether the inducing inputs move. */
  readonly optimiseInducing: boolean
  /** Whether the likelihood's parameters (noise variance, scale, cut points) are fitted. */
  readonly optimiseLikelihood: boolean
  /** Added to the diagonal of the inducing kernel matrix, relative to its mean diagonal. */
  readonly jitter: number
  /** Gauss-Hermite nodes for the likelihoods without a closed form. */
  readonly points: number
  /** Standardise the targets first (Gaussian likelihood only), as the sparse estimator does. */
  readonly normalizeY: boolean
  /** The step budget of a fit. */
  readonly maxIter: number
  /** Stop `converged` when the smoothed bound changes by less than this relative amount between steps (0: never). */
  readonly tol: number
}

/** The paths of the variational Gaussian process: the bound and its parts, what is fitted and the derived `model/posterior`. */
export type SvgpPath =
  | 'svgp/elbo'
  | 'svgp/expectedLogLik'
  | 'svgp/kl'
  | 'svgp/hyper'
  | 'svgp/likelihood'
  | 'svgp/inducing'
  | 'model/posterior'

/**
 * The state of {@link svgpAlgorithm}: the parameters (the kernel's theta, the inducing inputs, the likelihood's
 * unconstrained parameters, the mean and the lower factor of the covariance of q), the optimiser's state and the figures of
 * the last step (the bound on the step's batch at the parameters the step began with, and its two parts).
 */
export interface SvgpState {
  readonly theta: Tensor
  readonly z: Tensor
  readonly lik: Readonly<Record<string, Tensor>>
  readonly m: Tensor
  readonly L: Tensor
  readonly opt: unknown
  readonly elbo: number
  readonly expectedLogLik: number
  readonly kl: number
  readonly gradNorm: number
  readonly smoothed: number
  readonly previous: number
}

/** The fitted parameters of {@link svgp}: plain JSON. */
export type SvgpParams = {
  /** The kernel's log-parameterised hyperparameters. */
  readonly theta: number[]
  /** The inducing inputs `[m][d]`. */
  readonly z: number[][]
  /** The mean of q `[m]`. */
  readonly m: number[]
  /** The lower factor of the covariance of q `[m][m]`. */
  readonly factor: number[][]
  /** The likelihood's parameters, unconstrained, flat by name. */
  readonly likelihood: Record<string, number[]>
  readonly yMean: number
  readonly yStd: number
  /** The bound on all the training points at these parameters (in the standardised units when `normalizeY` is set). */
  readonly elbo: number
}

/** The mean and variance of a latent function or an observation at some inputs. */
export interface SvgpMoments {
  readonly mean: Tensor
  readonly variance: Tensor
}

/** What a fitted variational Gaussian process offers. */
export interface SvgpVerbs {
  /** The mean of a new observation `[m]` (the latent mean for the Gaussian and Student-t likelihoods, P(y = 1) for Bernoulli). */
  readonly predict: (x: TensorLike) => Tensor
  /** The posterior mean and standard deviation `[m]` of the latent function. */
  readonly predictWithStd: (x: TensorLike) => { readonly mean: Tensor; readonly std: Tensor }
  /** The posterior mean and variance of the latent function. */
  readonly latent: (x: TensorLike) => SvgpMoments
  /** The mean and variance of a new observation. */
  readonly observation: (x: TensorLike) => SvgpMoments
  /** The bound on a dataset at the fitted parameters (all of its points at once). */
  readonly bound: (data: LearnData) => number
  readonly kernel: Kernel
  readonly likelihood: SvgpLikelihood
  readonly nFeaturesIn: number
}

const WHO = 'svgp'

interface Prepared {
  readonly n: number
  readonly d: number
  readonly x: Tensor
  /** The targets, standardised when asked. */
  readonly y: Tensor
  readonly yMean: number
  readonly yStd: number
}

function prepare(
  data: LearnData,
  h: SvgpHyper,
  likelihood: SvgpLikelihood,
  stats?: { readonly yMean: number; readonly yStd: number },
): Prepared {
  const mat = matrixView(data.x, WHO)
  const raw = targetVector(data.y ?? [], WHO, mat.n)
  likelihood.check(raw)
  const y = fromStorage(raw, [mat.n], 'float64')
  if (h.normalizeY && likelihood.name !== 'gaussian')
    throw new OmaiError('value', `${WHO}: normalizeY needs the gaussian likelihood, not ${likelihood.name}`)
  const yMean = stats?.yMean ?? (h.normalizeY ? item(mean(y)) : 0)
  const spread = stats?.yStd ?? (h.normalizeY ? Math.sqrt(item(mean(square(sub(y, yMean))))) : 1)
  const yStd = spread > 0 ? spread : 1
  return {
    n: mat.n,
    d: mat.d,
    x: fromStorage(mat.data, [mat.n, mat.d], 'float64'),
    y: h.normalizeY ? (div(sub(y, yMean), yStd) as Tensor) : y,
    yMean,
    yStd,
  }
}

/** The pieces a bound is a function of, from parameters. */
interface Pieces {
  readonly theta: Value
  readonly z: Value
  readonly lik: SvgpLikelihoodParams
}

function problemOf(
  h: SvgpHyper,
  likelihood: SvgpLikelihood,
  rule: QuadratureRule,
  p0: number,
  pieces: Pieces,
): SvgpProblem {
  return {
    kernel: p0 === 0 ? h.kernel : withTheta(h.kernel, pieces.theta),
    likelihood,
    likelihoodParams: pieces.lik,
    z: pieces.z,
    whiten: h.whiten,
    jitter: h.jitter,
    rule,
  }
}

const likelihoodOf = (h: SvgpHyper): SvgpLikelihood =>
  svgpLikelihoods.make(completeOption(svgpLikelihoods, h.likelihood))

/** The natural-unit hyperparameters of a kernel, flat. */
const naturalHyper = (kernel: Kernel, theta: Tensor, p0: number): number[] =>
  hyperparameters(p0 === 0 ? kernel : withTheta(kernel, theta)).flatMap((hp) => [...hp.value])

/** What {@link svgpAlgorithm} writes. */
export interface SvgpChannels {
  readonly gradNorm: RealSteps
  readonly lengthScale: RealSteps
  readonly noiseVariance: RealSteps
  readonly 'svgp/elbo': RealSteps
  readonly 'svgp/expectedLogLik': RealSteps
  readonly 'svgp/kl': RealSteps
  readonly 'svgp/hyper': TensorSteps<'float64'>
  readonly 'svgp/likelihood': TensorSteps<'float64'>
  readonly 'svgp/inducing': TensorSteps<'float64'>
}

/**
 * The channels of {@link svgpAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { svgpChannels } from 'omai-engine/gp'
 * Object.keys(svgpChannels).length // => 9
 * ```
 */
export const svgpChannels: ChannelTable<SvgpChannels> = {
  gradNorm: stepChannels.real(
    'the norm of the gradient of the minibatch bound in the parameters the optimiser moves',
    'lower',
  ),
  lengthScale: stepChannels.real('the first length scale of the kernel, in natural units'),
  noiseVariance: stepChannels.real('the noise variance of the Gaussian likelihood'),
  'svgp/elbo': stepChannels.real("the bound on the step's batch (scaled to all the points)", 'higher'),
  'svgp/expectedLogLik': stepChannels.real('the expected log likelihood part of the bound (scaled to all the points)'),
  'svgp/kl': stepChannels.real('KL(q(u) || p(u))', 'lower'),
  'svgp/hyper': stepChannels.float64('the kernel hyperparameters in natural units', 'hyperparameters'),
  'svgp/likelihood': stepChannels.float64("the likelihood's parameters in natural units", 'parameters'),
  'svgp/inducing': stepChannels.float64('the inducing inputs [m, d]', 'inducing', 'features'),
}

/** What a step of the variational GP logs: the bound of its batch and the two parts, and what is being fitted. */
const SVGP_LOGS = {
  'svgp/elbo': scalar({
    description: svgpChannels['svgp/elbo'].description,
    direction: 'higher',
    quantity: 'evidence',
  }),
  'svgp/expectedLogLik': scalar({
    description: svgpChannels['svgp/expectedLogLik'].description,
  }),
  'svgp/kl': scalar({ description: svgpChannels['svgp/kl'].description, direction: 'lower' }),
  'svgp/hyper': tensorSource({
    role: 'param',
    description: svgpChannels['svgp/hyper'].description,
    shape: ['hyperparameters'],
  }),
  'svgp/likelihood': tensorSource({
    role: 'param',
    description: svgpChannels['svgp/likelihood'].description,
    shape: ['parameters'],
  }),
  'svgp/inducing': tensorSource({
    role: 'param',
    description: svgpChannels['svgp/inducing'].description,
    shape: ['inducing', 'features'],
  }),
}

/**
 * The stochastic variational Gaussian process as an algorithm over data: one step draws a minibatch (without replacement,
 * from the step's key), forms the bound with the expected log likelihood scaled by N / B and moves the parameters.
 * Without `natural` the optimiser (Adam by default) updates the inducing inputs, the hyperparameters, the likelihood's
 * parameters and the mean and Cholesky factor of q together from one gradient. With `natural` the mean and covariance of
 * q take a natural-gradient step `S^-1 <- S^-1 - 2 rho dL/dS`, `m <- S (S^-1 m + rho (dL/dm - 2 dL/dS m))` at the step's
 * batch, and then the optimiser takes its step on the rest at the new q. The state holds the parameters as tensors, so
 * it serialises; the tape's figures are the bound and its parts on the step's batch at the parameters the step began
 * with. It stops `diverged` when the bound is not finite and, with `tol`, `converged` when its smoothed value settles.
 *
 * @param data - The inputs `x` `[n, d]` and the targets `y` `[n]`.
 * @param options - The hyperparameters of {@link SvgpHyper}, the rest at their defaults.
 * @returns The algorithm (run it with `runAlgorithm` and a step budget).
 * @throws OmaiError `value` for observations the likelihood cannot have, `normalizeY` with a non-Gaussian likelihood.
 * @concept sparse-gaussian-processes
 * @index algorithm Stochastic variational Gaussian process: minibatch bound, Adam or natural-gradient steps on q.
 * @reference J. Hensman, N. Fusi and N. D. Lawrence, Gaussian processes for big data (UAI 2013); H. Salimbeni, S.
 * Eleftheriadis and J. Hensman, Natural gradients in practice (MLSP 2018).
 * @example
 * ```ts
 * import { svgpAlgorithm } from 'omai-engine/gp'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [2], [3]]
 * const alg = svgpAlgorithm({ x, y: [0, 1, 1, 0] }, { inducing: 3, batch: 2 })
 * runAlgorithm(alg, { seed: 0, maxSteps: 3 }).steps // => 3
 * ```
 */
export function svgpAlgorithm(
  data: LearnData,
  options: Partial<SvgpHyper> = {},
): Algorithm<SvgpState, keyof SvgpChannels> {
  // The steps name the estimator's paths, one of which only an estimator reads: here they are left open.
  const run: Algorithm<SvgpState> & { readonly schema: TraceSchema } = svgpSteps(data, { ...svgpDefaults, ...options })
  // The estimator declares what a step logs by its contract; the algorithm run on its own declares it in its schema.
  return { ...run, schema: withContract(run.schema, defineContract(SVGP_LOGS)) }
}

/** The steps of {@link svgpAlgorithm}, with the schema of what is read off the state. */
function svgpSteps(data: LearnData, h: SvgpHyper): Algorithm<SvgpState, SvgpPath> & { readonly schema: TraceSchema } {
  const likelihood = likelihoodOf(h)
  const p = prepare(data, h, likelihood)
  const rule = gaussHermite(h.points)
  const p0 = thetaOf(h.kernel).shape[0] ?? 0
  const likNames = Object.keys(likelihood.initial())
  const schedule = schedules.make(completeOption(schedules, h.schedule))(h.learningRate)
  const optimiser = optimisers.make(completeOption(optimisers, h.optimiser))(schedule)
  const stochastic = h.batch > 0 && h.batch < p.n
  const scale = stochastic ? p.n / h.batch : 1
  const fitTheta = h.optimiseKernel && p0 > 0
  const fitLik = h.optimiseLikelihood && likNames.length > 0

  const hyperTree = (s: SvgpState): Record<string, unknown> => ({
    ...(fitTheta ? { theta: s.theta } : {}),
    ...(h.optimiseInducing ? { z: s.z } : {}),
    ...(fitLik ? { lik: s.lik } : {}),
  })
  const trainable = (s: SvgpState): Record<string, unknown> => ({
    ...hyperTree(s),
    ...(h.natural ? {} : { m: s.m, L: s.L }),
  })
  const piecesOf = (s: SvgpState, tree: Record<string, unknown>): Pieces => ({
    theta: (tree['theta'] as Value | undefined) ?? s.theta,
    z: (tree['z'] as Value | undefined) ?? s.z,
    lik: (tree['lik'] as SvgpLikelihoodParams | undefined) ?? s.lik,
  })
  const hasTrainable = (s: SvgpState): boolean => Object.keys(trainable(s)).length > 0

  const termsAt = (pieces: Pieces, q: SvgpVariational, xb: Tensor, yb: Tensor): SvgpTerms =>
    svgpTerms(problemOf(h, likelihood, rule, p0, pieces), q, xb, yb, scale)

  return {
    name: 'svgp',
    config: {
      likelihood: likelihood.name,
      inducing: typeof h.inducing === 'number' ? Math.min(h.inducing, p.n) : h.inducing.length,
      whiten: h.whiten,
      batch: stochastic ? h.batch : null,
      optimiser: optimiser.name,
      learningRate: h.learningRate,
      natural: h.natural,
      naturalRate: h.natural ? h.naturalRate : null,
    } as Json,
    schema: channels({
      metrics: {
        gradNorm: {
          description: svgpChannels.gradNorm.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
        ...(hyperparameters(h.kernel).some((hp) => hp.name.endsWith('lengthScale'))
          ? { lengthScale: { description: svgpChannels.lengthScale.description } }
          : {}),
        ...(likelihood.natural(likelihood.initial())['variance'] === undefined
          ? {}
          : { noiseVariance: { description: svgpChannels.noiseVariance.description } }),
      },
    }),
    init: (key) => {
      const m = typeof h.inducing === 'number' ? Math.min(Math.max(1, Math.round(h.inducing)), p.n) : h.inducing.length
      const z =
        typeof h.inducing === 'number'
          ? (take(p.x, subsample(foldIn(key, 1), p.n, m)) as Tensor)
          : (tensor(h.inducing as number[][]) as Tensor)
      const theta = thetaOf(h.kernel)
      const L = h.whiten ? eye(m) : svgpInducingFactor(h.kernel, z, h.jitter)
      const state: SvgpState = {
        theta,
        z,
        lik: likelihood.initial(),
        m: zeros([m]),
        L: primalOf(L) as Tensor,
        opt: null,
        elbo: Number.NaN,
        expectedLogLik: Number.NaN,
        kl: Number.NaN,
        gradNorm: Number.NaN,
        smoothed: Number.NaN,
        previous: Number.NaN,
      }
      return hasTrainable(state) ? { ...state, opt: optimiser.init(trainable(state)) } : state
    },
    step: (s, ctx) => {
      const idx = stochastic ? subsample(ctx.key, p.n, h.batch) : undefined
      const xb = idx === undefined ? p.x : (take(p.x, idx) as Tensor)
      const yb = idx === undefined ? p.y : (take(p.y, idx) as Tensor)
      // The bound on this batch at the parameters the step began with: what the tape shows.
      const began: { terms?: SvgpTerms } = {}
      let next: SvgpState = s
      let gradNorm = Number.NaN
      if (h.natural) {
        // The natural-gradient step of q at the batch, from the gradient of the bound in (m, S).
        const S = primalOf(matmul(tril(s.L), transpose(tril(s.L)))) as Tensor
        const g = valueAndGrad((q: { m: Value; S: Value }) => {
          const terms = termsAt(piecesOf(s, {}), { mean: q.m, covariance: q.S }, xb, yb)
          began.terms ??= terms
          return terms.elbo
        })({ m: s.m, S })
        const stepAt = (rate: number) => naturalStepFullRank(s.m, S, g.grad.m as Tensor, g.grad.S as Tensor, rate)
        let step = stepAt(h.naturalRate)
        // A likelihood that is not Gaussian need not be log-concave, so a step can overshoot and the run diverge: halve
        // the rate until the bound on this batch does not fall.
        if (likelihood.name !== 'gaussian') {
          const before = item(primalOf((began.terms as unknown as SvgpTerms).elbo))
          const boundAt = (): number =>
            item(primalOf(termsAt(piecesOf(s, {}), { mean: step.loc, covariance: step.scale }, xb, yb).elbo))
          let rate = h.naturalRate
          for (let k = 0; k < 30 && !(boundAt() >= before - 1e-9 * Math.abs(before)); k++) {
            rate /= 2
            step = stepAt(rate)
          }
        }
        next = { ...s, m: step.loc, L: primalOf(cholesky(step.scale)) as Tensor }
        gradNorm = step.naturalGradNorm
      }
      const tree = trainable(next)
      if (Object.keys(tree).length > 0) {
        const g = valueAndGrad((t: Record<string, unknown>) => {
          const q = h.natural ? sqrtVariational(next.m, next.L) : sqrtVariational(t['m'] as Value, t['L'] as Value)
          const terms = termsAt(piecesOf(next, t), q, xb, yb)
          began.terms ??= terms
          return mul(terms.elbo, -1)
        })(tree)
        const { updates, state } = optimiser.update(g.grad, next.opt, tree)
        const moved = applyUpdates(tree, updates) as Record<string, unknown>
        gradNorm = item(globalNorm(g.grad))
        next = {
          ...next,
          theta: primalOf((moved['theta'] as Value | undefined) ?? next.theta) as Tensor,
          z: primalOf((moved['z'] as Value | undefined) ?? next.z) as Tensor,
          lik: fitLik
            ? (Object.fromEntries(
                Object.entries(moved['lik'] as Record<string, Value>).map(([k, v]) => [k, primalOf(v)]),
              ) as Record<string, Tensor>)
            : next.lik,
          m: primalOf((moved['m'] as Value | undefined) ?? next.m) as Tensor,
          L: primalOf((moved['L'] as Value | undefined) ?? next.L) as Tensor,
          opt: state,
        }
      }
      const terms = began.terms as SvgpTerms
      const elbo = item(primalOf(terms.elbo))
      const smoothed = Number.isNaN(s.smoothed) ? elbo : 0.9 * s.smoothed + 0.1 * elbo
      if (ctx.wants('svgp/elbo')) ctx.log('svgp/elbo', elbo)
      if (ctx.wants('svgp/expectedLogLik')) ctx.log('svgp/expectedLogLik', item(primalOf(terms.expectedLogLik)))
      if (ctx.wants('svgp/kl')) ctx.log('svgp/kl', item(primalOf(terms.kl)))
      if (ctx.wants('svgp/hyper')) ctx.log('svgp/hyper', naturalHyper(h.kernel, s.theta, p0))
      if (ctx.wants('svgp/likelihood')) ctx.log('svgp/likelihood', Object.values(likelihood.natural(s.lik)).flat())
      if (ctx.wants('svgp/inducing')) ctx.log('svgp/inducing', s.z)
      return {
        ...next,
        elbo,
        expectedLogLik: item(primalOf(terms.expectedLogLik)),
        kl: item(primalOf(terms.kl)),
        gradNorm,
        smoothed,
        previous: s.smoothed,
      }
    },
    done: (s, t) => {
      // The state before the first step has no bound yet; after a step, a bound that is not a number is a lost run.
      if (t === 0) return undefined
      if (!Number.isFinite(s.elbo)) return 'diverged'
      if (
        h.tol > 0 &&
        Number.isFinite(s.previous) &&
        Math.abs(s.smoothed - s.previous) <= h.tol * Math.max(1, Math.abs(s.smoothed))
      )
        return 'converged'
      return undefined
    },
    reason: (s, _t, status) => {
      if (status === 'diverged') return 'the bound is not finite'
      return status === 'converged'
        ? toleranceStop(
            'change of the smoothed bound below tolerance',
            Math.abs(s.smoothed - s.previous),
            h.tol * Math.max(1, Math.abs(s.smoothed)),
          )
        : undefined
    },
    observe: (s): ObservationOf<SvgpChannels> => {
      const hyper = hyperparameters(p0 === 0 ? h.kernel : withTheta(h.kernel, s.theta)).find((hp) =>
        hp.name.endsWith('lengthScale'),
      )
      const noise = likelihood.natural(s.lik)['variance']?.[0]
      return {
        metrics: {
          ...(Number.isNaN(s.gradNorm) ? {} : { gradNorm: s.gradNorm }),
          ...(hyper === undefined ? {} : { lengthScale: hyper.value[0] as number }),
          ...(noise === undefined ? {} : { noiseVariance: noise }),
        },
      }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as SvgpState,
  }
}

/** The defaults of {@link svgp}: a scaled RBF kernel, the Gaussian likelihood, ten whitened inducing points, Adam. */
export const svgpDefaults: SvgpHyper = {
  kernel: scaleKernel(rbfKernel(), 1),
  likelihood: svgpLikelihoodConfig({ kind: 'gaussian' }),
  inducing: 10,
  whiten: true,
  batch: 100,
  optimiser: completeOption(optimisers, { kind: 'adam' }),
  learningRate: 0.01,
  schedule: completeOption(schedules, { kind: 'constant' }),
  natural: false,
  naturalRate: 0.1,
  optimiseKernel: true,
  optimiseInducing: true,
  optimiseLikelihood: true,
  jitter: 1e-6,
  points: 20,
  normalizeY: false,
  maxIter: 2000,
  tol: 0,
}

const rowsOf = (x: TensorLike, d: number): Tensor => {
  const mat = matrixView(x, WHO, { nFeatures: d })
  return fromStorage(mat.data, [mat.n, mat.d], 'float64')
}

/** The fitted parameters of a state. */
function paramsOf(s: SvgpState, p: Prepared): SvgpParams {
  return {
    theta: Array.from(toFlat(s.theta)),
    z: toArray(s.z) as number[][],
    m: Array.from(toFlat(s.m)),
    factor: toArray(tril(s.L)) as number[][],
    likelihood: Object.fromEntries(Object.entries(s.lik).map(([k, v]) => [k, Array.from(toFlat(v))])),
    yMean: p.yMean,
    yStd: p.yStd,
    elbo: s.elbo,
  }
}

/** The problem and the variational distribution of fitted parameters. */
function fittedProblem(
  params: SvgpParams,
  h: SvgpHyper,
): { readonly problem: SvgpProblem; readonly q: SvgpVariational; readonly d: number } {
  const likelihood = likelihoodOf(h)
  const p0 = thetaOf(h.kernel).shape[0] ?? 0
  const z = tensor(params.z)
  const lik = Object.fromEntries(
    Object.entries(likelihood.initial()).map(([k, v]) => [
      k,
      reshape(tensor(params.likelihood[k] as number[]), v.shape),
    ]),
  )
  return {
    problem: {
      kernel: p0 === 0 ? h.kernel : withTheta(h.kernel, tensor(params.theta)),
      likelihood,
      likelihoodParams: lik,
      z,
      whiten: h.whiten,
      jitter: h.jitter,
      rule: gaussHermite(h.points),
    },
    q: sqrtVariational(tensor(params.m), tensor(params.factor)),
    d: z.shape[1] ?? 0,
  }
}

/** The moments of the latent function and of a new observation at any rows of a fitted model. */
function fittedMoments(params: SvgpParams, h: SvgpHyper) {
  const { problem, q, d } = fittedProblem(params, h)
  const { likelihood, likelihoodParams: lik, rule } = problem
  const marginals = (x: TensorLike): ReturnType<typeof svgpMarginals> => svgpMarginals(problem, q, rowsOf(x, d))
  const latent = (r: ReturnType<typeof svgpMarginals>): SvgpMoments => ({
    mean: primalOf(add(mul(r.mean, params.yStd), params.yMean)) as Tensor,
    variance: primalOf(mul(r.variance, params.yStd ** 2)) as Tensor,
  })
  const observation = (r: ReturnType<typeof svgpMarginals>): SvgpMoments => {
    const o = observationMoments(likelihood, r.mean, r.variance, lik, rule)
    return {
      mean: primalOf(add(mul(o.mean, params.yStd), params.yMean)) as Tensor,
      variance: primalOf(mul(o.variance, params.yStd ** 2)) as Tensor,
    }
  }
  return { problem, q, d, marginals, latent, observation }
}

/** A prediction as steps: the marginals of the latent function, then the mean of a new observation. */
function svgpChain(params: SvgpParams, h: SvgpHyper): Chain<RegressorAnswers, SvgpPredictChannels> {
  const { problem, d, marginals, latent, observation } = fittedMoments(params, h)
  return (x, step) => {
    const at = step('marginals', () => marginals(x))
    const moments = step('latent', () => latent(at()))
    return {
      answers: { predicted: step('predicted', () => observation(at()).mean as Tensor<'float64'>) },
      channels: {
        'query/kernel': step('kernel', () => primalOf(problem.kernel.k(rowsOf(x, d), problem.z)) as Tensor<'float64'>),
        'query/score': step('score', () => moments().mean as Tensor<'float64'>),
        'query/variance': step('variance', () => moments().variance as Tensor<'float64'>),
      },
    }
  }
}

function verbsOf(
  params: SvgpParams,
  h: SvgpHyper,
  chain: (x: TensorLike) => PredictChain<RegressorAnswers, SvgpPredictChannels> = (x) =>
    svgpChain(params, h)(x, steps()),
): SvgpVerbs {
  const { problem, q, d, marginals, observation } = fittedMoments(params, h)
  const { kernel, likelihood } = problem
  const latent = (x: TensorLike): SvgpMoments => {
    const c = chain(x)
    return { mean: c.channels['query/score'](), variance: c.channels['query/variance']() }
  }
  return {
    predict: (x) => chain(x).answers.predicted(),
    predictWithStd: (x) => {
      const r = latent(x)
      return { mean: r.mean, std: primalOf(sqrt(r.variance)) as Tensor }
    },
    latent,
    observation: (x) => observation(marginals(x)),
    bound: (data) => {
      const p = prepare(data, h, likelihood, { yMean: params.yMean, yStd: params.yStd })
      return svgpFullBound(problem, q, p.x, p.y)
    },
    kernel,
    likelihood,
    nFeaturesIn: d,
  }
}

/**
 * The stochastic variational Gaussian process as an estimator on the iterative base: scikit-learn's surface (`fit`,
 * `predict`, `score`), the method and a session of the fit, one {@link svgpAlgorithm} step per step. `likelihood` picks
 * the observation model from `svgpLikelihoods`; `inducing`, `whiten`, `batch`, `natural` and `optimiser` the approximation
 * and how it is fitted. Verbs: `predict` (the mean of a new observation), `latent` and `predictWithStd` (the latent
 * function), `observation` (mean and variance of a new observation, integrated by quadrature for the non-Gaussian
 * likelihoods) and `bound` (the bound on any dataset). The tape logs `svgp/elbo`, `svgp/expectedLogLik`, `svgp/kl`,
 * `svgp/hyper` (the kernel's hyperparameters in natural units), `svgp/likelihood` and `svgp/inducing`, and offers
 * `model/posterior` (the latent function over the first feature).
 *
 * Nothing is recorded unless switched on with `withObservables`. `query(x)` answers `predicted` and reports the kernel
 * with the inducing points (`query/kernel`) and the latent function’s mean (`query/score`) and variance
 * (`query/variance`).
 *
 * @concept sparse-gaussian-processes
 * @index estimator Stochastic variational GP: whitened, minibatch, any likelihood, Adam or natural gradient.
 * @example
 * ```ts
 * import { svgp } from 'omai-engine/gp'
 * import { linspace, reshape, sin, toFlat } from 'omai-engine/tensor'
 * const x = reshape(linspace(0, 5, 40), [40, 1])
 * const y = sin(reshape(x, [40]))
 * const fitted = svgp.with({ inducing: 8, batch: 0, learningRate: 0.05, maxIter: 400 }).fit({ x, y })
 * Math.abs((toFlat(fitted.predict([[2.5]]))[0] as number) - Math.sin(2.5)) < 0.15 // => true
 * ```
 */
export const svgp: ObservableEstimator<
  SvgpHyper,
  SvgpState,
  SvgpParams,
  SvgpVerbs,
  SvgpPath,
  RegressorAnswers,
  SvgpFitChannels,
  SvgpPredictChannels
> = observable<
  SvgpHyper,
  SvgpState,
  SvgpParams,
  SvgpVerbs,
  SvgpPath,
  RegressorAnswers,
  SvgpFitChannels,
  SvgpPredictChannels
>({
  name: 'gp/svgp',
  kind: 'regressor',
  defaults: svgpDefaults,
  hyperSpace: (h) =>
    dict({
      ...(typeof h.inducing === 'number'
        ? { inducing: int(1, 1000, { default: Math.min(Math.max(h.inducing, 1), 1000), label: 'inducing points' }) }
        : {}),
      likelihood: svgpLikelihoods.space,
      whiten: bool({ default: h.whiten, label: 'whitened q' }),
      batch: int(0, 1_000_000, { default: h.batch, label: 'minibatch size (0: all points)' }),
      optimiser: optimisers.space,
      learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
      schedule: schedules.space,
      natural: bool({ default: h.natural, label: 'natural-gradient steps on q' }),
      naturalRate: real(1e-3, 1, { log: true, default: h.naturalRate, label: 'natural-gradient step' }),
    }),
  algorithm: (data, h): Algorithm<SvgpState, SvgpPath> => svgpSteps(data, h),
  maxSteps: (h) => h.maxIter,
  params: (s, data, h) => {
    const p = prepare(data, h, likelihoodOf(h))
    const fitted = paramsOf(s, p)
    const { problem, q } = fittedProblem(fitted, h)
    return { ...fitted, elbo: svgpFullBound(problem, q, p.x, p.y) }
  },
  channels: { fit: SVGP_FIT, predict: SVGP_PREDICT },
  chain: svgpChain,
  verbs: verbsOf,
  contract: (data, h): Contract<SvgpState, SvgpPath> => {
    const likelihood = likelihoodOf(h)
    const p = prepare(data, h, likelihood)
    return defineContract({
      ...SVGP_LOGS,
      'model/posterior': derived<SvgpState>({
        description: 'the latent function over the first feature with the training data (args: resolution)',
        cost: 'dear',
        compute: (s, args): PosteriorGrid =>
          posteriorOverFirstFeature(
            p.x,
            fromStorage(targetVector(data.y ?? [], WHO, p.n), [p.n], 'float64'),
            (inputs) => verbsOf(paramsOf(s, p), h).latent(inputs),
            (args as { resolution?: number } | undefined)?.resolution ?? 100,
          ),
      }),
    })
  },
})
