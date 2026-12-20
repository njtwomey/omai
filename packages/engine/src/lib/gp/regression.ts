/**
 * Gaussian-process regression over any kernel (scikit-learn's `GaussianProcessRegressor`) as an estimator on the
 * iterative base. The fit is the optimisation of the kernel's hyperparameters on the exact log marginal likelihood,
 * one L-BFGS-B iteration per step with random restarts in turn, each step recording the likelihood and the hyperparameters when they are switched on;
 * the fitted value predicts the posterior mean, standard deviation and covariance and draws posterior samples.
 */

import { maxOf, minOf, OmaiError } from '../base/index.ts'
import { type Distribution, normal as normalDistribution } from '../dists/index.ts'
import {
  type Chain,
  cachedByData,
  type LearnData,
  type ModelProbeContext,
  matrixView,
  type NoChannels,
  type ObservableEstimator,
  observable,
  type PredictChain,
  type RegressorAnswers,
  targetVector,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import {
  type HyperparameterSurface,
  hyperparameterSurface,
  type PosteriorGrid,
  posteriorGrid,
} from '../exposition/index.ts'
import { hyperparameters, type Kernel, rbfKernel, scaleKernel, theta as thetaOf, withTheta } from '../kernels/index.ts'
import { choleskyJitter, choSolve, solveTriangular } from '../numerics/linalg/index.ts'
import { boundedSolvers } from '../optim/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import { dict, int, real, type SpaceValue } from '../space/index.ts'
import { samplePosterior } from '../stochastic/index.ts'
import {
  add,
  expandDims,
  eye,
  fromStorage,
  matmul,
  maximum,
  mul,
  primalOf,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  transpose,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type Contract,
  channelSchema,
  defineContract,
  type ProbeDecl,
  probe,
  scalar,
  steps,
  tensor,
} from '../trace/index.ts'
import {
  currentOf,
  defaultSearchSolver,
  gradNormOf,
  lbfgsbSearch,
  type SearchState,
  searchReason,
  searchStatus,
  thetaBox,
} from './_search.ts'
import {
  GP_REGRESSION_FIT,
  GP_REGRESSION_PREDICT,
  type GpRegressionFitChannels,
  type GpRegressionPredictChannels,
  searchChannels,
} from './channels.ts'
import { logMarginalLikelihood, negativeLogMarginalLikelihood } from './likelihood.ts'

/** The hyperparameters of {@link gpRegression}. */
export interface GpHyper {
  /** The covariance function; its hyperparameters are the starting point of the fit. */
  readonly kernel: Kernel
  /** Noise variance added to the diagonal of the kernel matrix (scikit-learn's alpha; default 1e-10). */
  readonly alpha: number
  /** Fit the targets standardised (mean and standard deviation removed), predicting back in their units. */
  readonly normalizeY: boolean
  /** Whether to optimise the kernel's hyperparameters; otherwise the kernel is used as given. */
  readonly optimise: boolean
  /** Extra optimiser runs from starting points drawn uniformly in log space within the bounds (n_restarts_optimizer). */
  readonly restarts: number
  /** The bounds of every positive hyperparameter, in natural units (default scikit-learn's 1e-5 to 1e5). */
  readonly bounds: readonly [number, number]
  /** The solver stops when its gradient (the projected one, for L-BFGS-B) falls below this (scipy's gtol). */
  readonly gradTol: number
  /** The most solver iterations of one run. */
  readonly maxIterations: number
  /**
   * How the likelihood is maximised over the bounded hyperparameters: a value of `boundedSolvers.space` (default
   * L-BFGS-B, as scikit-learn's; SLSQP and every generic solver on a reparametrisation of the box are the others).
   * `gradTol` is the gradient tolerance of whichever solver is chosen.
   */
  readonly solver?: SpaceValue
}

/** The state of {@link gpRegression}: a multi-start L-BFGS-B search over the hyperparameters. */
export type GpState = SearchState

/** The fitted parameters of {@link gpRegression}: plain JSON. */
export type GpParams = {
  /** The fitted hyperparameters in log space (the order of `theta(kernel)`). */
  readonly theta: number[]
  readonly logMarginalLikelihood: number
  /** The training inputs and targets (in their own units). */
  readonly x: number[][]
  readonly y: number[]
  readonly yMean: number
  readonly yStd: number
}

/**
 * What a fitted Gaussian-process regressor offers. The first prediction factorises `K + alpha I` and keeps the factor with the
 * fitted value, so every later one costs the cross-covariance and a triangular solve (the mean alone needs no solve).
 */
export interface GpVerbs {
  /** The posterior mean `[m]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The posterior mean and standard deviation `[m]` of the function (plus the noise, if the kernel carries a white-noise part). */
  readonly predictWithStd: (x: TensorLike) => { readonly mean: Tensor; readonly std: Tensor }
  /** The posterior covariance `[m, m]`. */
  readonly predictCovariance: (x: TensorLike) => Tensor
  /** The predictive distribution of each row (normal). */
  readonly predictDistribution: (x: TensorLike) => Distribution
  /** `n` functions drawn from the posterior at the rows of x, `[n, m]`. */
  readonly sample: (x: TensorLike, n: number, key: Key) => Tensor
  /** The coefficient of determination of the mean on a labelled dataset. */
  readonly score: (data: LearnData) => number
  /** The fitted kernel. */
  readonly kernel: Kernel
  readonly logMarginalLikelihood: number
  readonly nFeaturesIn: number
}

const WHO = 'gpRegression'

interface Prepared {
  readonly n: number
  readonly d: number
  readonly rows: number[][]
  readonly y: Float64Array
  readonly yn: Float64Array
  readonly yMean: number
  readonly yStd: number
  readonly xs: Tensor
}

function prepare(data: LearnData, h: GpHyper): Prepared {
  const m = matrixView(data.x, WHO)
  const y = targetVector(data.y ?? [], WHO, m.n)
  const rows = Array.from({ length: m.n }, (_, i) => Array.from(m.data.subarray(i * m.d, (i + 1) * m.d)))
  let yMean = 0
  let yStd = 1
  if (h.normalizeY) {
    yMean = y.reduce((a, b) => a + b, 0) / m.n
    const sd = Math.sqrt(y.reduce((a, b) => a + (b - yMean) ** 2, 0) / m.n)
    yStd = sd > 0 ? sd : 1
  }
  const yn = Float64Array.from(y, (v) => (v - yMean) / yStd)
  return { n: m.n, d: m.d, rows, y, yn, yMean, yStd, xs: fromStorage(m.data, [m.n, m.d], 'float64') }
}

/** What a fit prepares from its data, made once per data and hyperparameters (the probes read it at every call). */
const prepareOnce = cachedByData(prepare)

const DEFAULT_KERNEL: Kernel = scaleKernel(rbfKernel(), 1)

/** The best theta so far and its negative log marginal likelihood. */
function modelOf(s: GpState): { readonly theta: number[]; readonly value: number } {
  const m = currentOf(s)
  return { theta: m.x, value: m.value }
}

const natural = (kernel: Kernel, theta: readonly number[]): number[] =>
  hyperparameters(theta.length === 0 ? kernel : withTheta(kernel, theta)).flatMap((hp) => [...hp.value])

/** What every prediction of a fitted GP shares: the Cholesky factor of `K + alpha I` (with its jitter) and `K^-1 y`. */
interface Factor {
  readonly l: Value
  readonly a: Value
}

/** The factor of the training Gram matrix plus the noise, and the weights `K^-1 y` of the (standardised) targets. */
function factorOf(kernel: Kernel, p: Prepared, alpha: number): Factor {
  const K = add(kernel.k(p.xs), mul(eye(p.n), alpha))
  const { l } = choleskyJitter(K, 1e-6)
  const a = choSolve(l, fromStorage(p.yn, [p.n], 'float64'))
  return { l: primalOf(l), a: primalOf(a) }
}

/**
 * The posterior of a GP at the rows `xs`, in the units of the standardised targets, from the shared factor: the mean is the
 * cross-covariance times `K^-1 y`; the variance and the covariance, which need a triangular solve against the cross-covariance
 * (one for both), are computed when they are asked for.
 */
function conditional(
  kernel: Kernel,
  p: Prepared,
  factor: Factor,
  xs: Value,
): {
  readonly cross: Value
  readonly mean: Value
  readonly variance: () => Value
  readonly covariance: () => Value
} {
  const Ks = kernel.k(xs, p.xs)
  const mean = reshape(matmul(Ks, expandDims(factor.a, -1)), [-1])
  let solved: Value | undefined
  const V = (): Value => {
    solved ??= solveTriangular(factor.l, transpose(Ks), { lower: true })
    return solved
  }
  return {
    cross: Ks,
    mean,
    variance: () => maximum(sub(kernel.diag(xs), sum(square(V()), 0)), 0),
    covariance: () => sub(kernel.k(xs), matmul(transpose(V()), V())),
  }
}

/** A fitted model: its kernel at the fitted hyperparameters, its training set and the posterior at any rows. */
function fittedGp(params: GpParams, h: GpHyper) {
  const kernel = params.theta.length === 0 ? h.kernel : withTheta(h.kernel, params.theta)
  const d = params.x[0]?.length ?? 0
  const train: Prepared = {
    n: params.y.length,
    d,
    rows: params.x,
    y: Float64Array.from(params.y),
    yn: Float64Array.from(params.y, (v) => (v - params.yMean) / params.yStd),
    yMean: params.yMean,
    yStd: params.yStd,
    xs: fromStorage(Float64Array.from(params.x.flat()), [params.y.length, d], 'float64'),
  }
  const inputs = (x: TensorLike): Value => {
    const m = matrixView(x, WHO, { nFeatures: d })
    return fromStorage(m.data, [m.n, m.d], 'float64')
  }
  // The factor is built on the first prediction and kept with the fit, so every later one is a cross-covariance and a solve.
  let factored: Factor | undefined
  const factor = (): Factor => {
    factored ??= factorOf(kernel, train, h.alpha)
    return factored
  }
  const conditionalAt = (x: TensorLike): ReturnType<typeof conditional> =>
    conditional(kernel, train, factor(), inputs(x))
  return { kernel, d, factor, conditionalAt }
}

// The model of each set of parameters, so that the verbs and the queries of a fitted value factorise once between them.
const kept = new WeakMap<GpParams, ReturnType<typeof fittedGp>>()

/** A new model for a fitted value being built: its factor is made at its first prediction. */
function renewed(params: GpParams, h: GpHyper): ReturnType<typeof fittedGp> {
  const model = fittedGp(params, h)
  kept.set(params, model)
  return model
}

/** A prediction as steps: the posterior at the query rows, then the mean, what each training row adds and the spread. */
function gpChain(params: GpParams, h: GpHyper): Chain<RegressorAnswers, GpRegressionPredictChannels> {
  return (x, step) => {
    const { factor, conditionalAt } = kept.get(params) ?? renewed(params, h)
    const post = step('posterior', () => conditionalAt(x))
    const predicted = step(
      'predicted',
      () => primalOf(add(mul(post().mean, params.yStd), params.yMean)) as Tensor<'float64'>,
    )
    return {
      answers: { predicted },
      channels: {
        'query/kernel': step('kernel', () => primalOf(post().cross) as Tensor<'float64'>),
        'query/contributions': step(
          'contributions',
          () => primalOf(mul(mul(post().cross, expandDims(factor().a, 0)), params.yStd)) as Tensor<'float64'>,
        ),
        'query/std': step('std', () => primalOf(mul(sqrt(post().variance()), params.yStd)) as Tensor<'float64'>),
      },
    }
  }
}

function verbsOf(
  params: GpParams,
  h: GpHyper,
  chain: (x: TensorLike) => PredictChain<RegressorAnswers, GpRegressionPredictChannels> = (x) =>
    gpChain(params, h)(x, steps()),
): GpVerbs {
  const { kernel, d, conditionalAt } = renewed(params, h)
  const meanOf = (x: TensorLike): Tensor => chain(x).answers.predicted()
  const withStd = (x: TensorLike): { mean: Tensor; std: Tensor } => {
    const c = chain(x)
    return { mean: c.answers.predicted(), std: c.channels['query/std']() }
  }
  return {
    predict: meanOf,
    predictWithStd: withStd,
    predictCovariance: (x) => {
      const post = conditionalAt(x)
      return primalOf(mul(post.covariance(), params.yStd ** 2))
    },
    predictDistribution: (x) => {
      const { mean, std } = withStd(x)
      return normalDistribution(mean, std)
    },
    sample: (x, n, key) => {
      const post = conditionalAt(x)
      const draws = samplePosterior(
        key,
        {
          mean: post.mean,
          covariance: post.covariance(),
          std: sqrt(post.variance()),
          logMarginalLikelihood: post.mean,
        },
        n,
      )
      return primalOf(add(mul(draws, params.yStd), params.yMean))
    },
    score: (data) => {
      const truth = targetVector(data.y ?? [], WHO)
      const fit = toFlat(meanOf(data.x))
      const mean = truth.reduce((a, b) => a + b, 0) / Math.max(1, truth.length)
      let rss = 0
      let tss = 0
      truth.forEach((v, i) => {
        rss += (v - (fit[i] ?? 0)) ** 2
        tss += (v - mean) ** 2
      })
      return tss === 0 ? 0 : 1 - rss / tss
    },
    kernel,
    logMarginalLikelihood: params.logMarginalLikelihood,
    nFeaturesIn: d,
  }
}

/**
 * The paths of Gaussian-process regression: the log marginal likelihood, the hyperparameters, the derived posterior, its function samples and the likelihood surface over the hyperparameters.
 *
 * @example
 * ```ts
 * import type { GpPath } from 'omai-engine/gp'
 * const path: GpPath = 'gp/hyper'
 * path // => 'gp/hyper'
 * ```
 */
export type GpPath = 'gp/logMarginalLikelihood' | 'gp/hyper' | 'model/posterior' | 'model/samples' | 'solver/surface'

/** The arguments of the posterior grid of a GP: points along the first feature, functions drawn and their seed. */
export interface GpGridArgs {
  readonly resolution: number
  readonly samples: number
  readonly seed: number
}

/**
 * The probes of a GP regression: the posterior over the first feature (with draws when asked), draws alone, and the log
 * marginal likelihood over two hyperparameters.
 */
export type GpRegressionProbes = {
  readonly 'model/posterior': ProbeDecl<GpState, GpGridArgs, PosteriorGrid, ModelProbeContext<GpState, GpHyper>>
  readonly 'model/samples': ProbeDecl<GpState, GpGridArgs, PosteriorGrid, ModelProbeContext<GpState, GpHyper>>
  readonly 'solver/surface': ProbeDecl<
    GpState,
    { readonly resolution: number },
    HyperparameterSurface,
    ModelProbeContext<GpState, GpHyper>
  >
}

/**
 * Gaussian-process regression over any kernel of `omai-engine/kernels`. The fit maximises the exact log marginal
 * likelihood over the kernel's free hyperparameters with L-BFGS-B, the gradient coming from `gramGradient`, restarting from
 * random points inside the bounds `restarts` times and keeping the best; each step is one L-BFGS-B iteration, logging
 * `gp/logMarginalLikelihood` and `gp/hyper` (the hyperparameters in natural units), so the fit can be watched climbing.
 * The probes `model/posterior` (mean, variance and samples over the first feature), `model/samples` and `solver/surface`
 * (the likelihood over two hyperparameters, with the optimiser's path) are derived from any step.
 *
 * Nothing is recorded unless switched on with `withObservables`. `query(x)` answers `predicted` and reports the kernel
 * with the training rows (`query/kernel`), what each row adds to the mean (`query/contributions`) and the standard
 * deviation (`query/std`).
 *
 * @concept gaussian-process-regression
 * @reference C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning (2006), chapter 2 and 5.
 * @index estimator Gaussian process regression with exact marginal likelihood.
 * @example
 * ```ts
 * import { gpRegression } from 'omai-engine/gp'
 * import { toFlat } from 'omai-engine/tensor'
 * const x = [[0], [1], [2], [3], [4]]
 * const fitted = gpRegression({ alpha: 1e-4 }).fit({ x, y: [0, 0.8, 0.9, 0.1, -0.8] })
 * toFlat(fitted.predict([[0], [4]])).map((v) => Math.round(v * 100) / 100) // => [0, -0.8]
 * ```
 */
export const gpRegression: EstimatorFactory<
  ObservableEstimator<
    GpHyper,
    GpState,
    GpParams,
    GpVerbs,
    GpPath,
    RegressorAnswers,
    GpRegressionFitChannels,
    GpRegressionPredictChannels,
    NoChannels,
    NoChannels,
    never,
    GpRegressionProbes
  >
> = estimatorFactory(
  observable<
    GpHyper,
    GpState,
    GpParams,
    GpVerbs,
    GpPath,
    RegressorAnswers,
    GpRegressionFitChannels,
    GpRegressionPredictChannels,
    NoChannels,
    NoChannels,
    never,
    GpRegressionProbes
  >({
    name: 'gp/regression',
    kind: 'regressor',
    defaults: {
      kernel: DEFAULT_KERNEL,
      alpha: 1e-10,
      normalizeY: false,
      optimise: true,
      restarts: 0,
      bounds: [1e-5, 1e5],
      gradTol: 1e-5,
      maxIterations: 500,
      solver: defaultSearchSolver,
    },
    hyperSpace: (h) =>
      dict({
        alpha: real(1e-10, 10, { log: true, default: Math.min(Math.max(h.alpha, 1e-10), 10), label: 'noise variance' }),
        restarts: int(0, 10, { default: Math.min(Math.max(h.restarts, 0), 10), label: 'restarts' }),
        solver: boundedSolvers.space,
      }),
    algorithm: (data, h): Algorithm<GpState, GpPath> => {
      const p = prepare(data, h)
      const p0 = thetaOf(h.kernel).shape[0] ?? 0
      const box = thetaBox(h.kernel, h.bounds)
      const search = lbfgsbSearch({
        objective: negativeLogMarginalLikelihood(h.kernel, p.xs, p.yn, { alpha: h.alpha }),
        lower: box.lower,
        upper: box.upper,
        optimise: h.optimise,
        gradTol: h.gradTol,
        ...(h.solver === undefined ? {} : { solver: h.solver }),
        maxIterations: h.maxIterations,
        starts: (k) => {
          const first = Array.from(toFlat(thetaOf(h.kernel)))
          const out = [first]
          for (let r = 1; r <= (h.optimise && p0 > 0 ? h.restarts : 0); r++) {
            const u = toFlat(uniform(foldIn(k, r), [p0]))
            out.push(
              first.map((t, i) => {
                const lo = box.lower[i] ?? -Infinity
                const hi = box.upper[i] ?? Infinity
                return Number.isFinite(lo) && Number.isFinite(hi)
                  ? lo + (hi - lo) * (u[i] ?? 0)
                  : t + (4 * (u[i] ?? 0.5) - 2)
              }),
            )
          }
          return out
        },
      })
      return {
        name: 'gp-regression',
        config: { alpha: h.alpha, normalizeY: h.normalizeY, restarts: h.restarts, optimise: h.optimise },
        schema: channelSchema(
          searchChannels('the likelihood in theta', 'the optimiser run in progress (0 is the kernel’s own start)'),
        ),
        init: (k) => search.init(k),
        step: (s, ctx) => {
          const next = search.step(s, ctx)
          if (s.inner !== null) {
            const now = search.current(next)
            ctx.log('gp/logMarginalLikelihood', -now.value)
            ctx.log('gp/hyper', natural(h.kernel, now.x))
          }
          return next
        },
        done: (s) => searchStatus(s),
        reason: (s) => searchReason(s),
        observe: (s) => ({
          metrics: {
            run: s.run,
            ...(s.inner === null ? {} : { gradNorm: gradNormOf(s.inner) }),
          },
        }),
      }
    },
    maxSteps: (h) => (h.restarts + 1) * h.maxIterations + 1,
    params: (s, data, h) => {
      const p = prepare(data, h)
      const model = modelOf(s)
      return {
        theta: model.theta,
        logMarginalLikelihood: -model.value,
        x: p.rows,
        y: Array.from(p.y),
        yMean: p.yMean,
        yStd: p.yStd,
      }
    },
    channels: { fit: GP_REGRESSION_FIT, predict: GP_REGRESSION_PREDICT },
    chain: gpChain,
    verbs: verbsOf,
    contract: (): Partial<Contract<GpState, GpPath>> =>
      defineContract({
        'gp/logMarginalLikelihood': scalar({
          description: 'the log marginal likelihood at the current hyperparameters',
          direction: 'higher',
          quantity: 'evidence',
        }),
        'gp/hyper': tensor({
          role: 'param',
          description: 'the kernel hyperparameters in natural units, in the order of `hyperparameters(kernel)`',
          shape: ['hyperparameters'],
        }),
      }),
    probes: {
      'model/posterior': probe({
        description: 'the posterior mean and variance over the first feature, with the training data',
        cost: 'dear',
        args: gridArgs(0),
        compute: (s: GpState, args, ctx: ModelProbeContext<GpState, GpHyper>) =>
          gridOf(ctx.hyper, prepareOnce(ctx.data, ctx.hyper), s, args),
      }),
      'model/samples': probe({
        description: 'functions drawn from the posterior over the first feature',
        cost: 'dear',
        args: gridArgs(5),
        compute: (s: GpState, args, ctx: ModelProbeContext<GpState, GpHyper>) =>
          gridOf(ctx.hyper, prepareOnce(ctx.data, ctx.hyper), s, args),
      }),
      'solver/surface': probe({
        description:
          'the log marginal likelihood over a grid of the first two free hyperparameters (log scale), other hyperparameters at the fit',
        cost: 'dear',
        args: { resolution: int(2, 200, { default: 25, description: 'points along each axis of the grid' }) },
        compute: (s: GpState, { resolution }, ctx: ModelProbeContext<GpState, GpHyper>) =>
          surfaceOf(ctx.hyper, prepareOnce(ctx.data, ctx.hyper), s, resolution),
      }),
    },
  }),
  {
    kernel: 'any',
    alpha: 'number',
    normalizeY: 'boolean',
    optimise: 'boolean',
    restarts: 'number',
    bounds: 'any',
    gradTol: 'number',
    maxIterations: 'number',
    solver: 'any',
  },
)

import { key as keyOf } from '../random/index.ts'

/** The arguments of the posterior grid probes: points along the first feature, functions drawn and their seed. */
function gridArgs(samples: number) {
  return {
    resolution: int(2, 400, { default: 100, description: 'points along the first feature' }),
    samples: int(0, 100, { default: samples, description: 'functions drawn from the posterior' }),
    seed: int(0, 2 ** 31 - 1, { default: 0, description: 'the seed of the draws' }),
  }
}

/** The posterior over the first feature at a state, the other features at their means, with draws when asked. */
function gridOf(h: GpHyper, p: Prepared, s: GpState, args: GpGridArgs): PosteriorGrid {
  const model = modelOf(s)
  const verbs = verbsOf(
    {
      theta: model.theta,
      logMarginalLikelihood: -model.value,
      x: p.rows,
      y: Array.from(p.y),
      yMean: p.yMean,
      yStd: p.yStd,
    },
    h,
  )
  const resolution = Math.max(2, Math.min(args.resolution, 400))
  const column = p.rows.map((r) => r[0] ?? 0)
  const lo = minOf(column)
  const hi = maxOf(column)
  const pad = 0.15 * (hi - lo || 1)
  const centre = Array.from({ length: p.d }, (_, j) => p.rows.reduce((a, r) => a + (r[j] ?? 0), 0) / p.n)
  const inputs = Array.from({ length: resolution }, (_, i) => {
    const row = [...centre]
    row[0] = lo - pad + ((hi - lo + 2 * pad) * i) / (resolution - 1)
    return row
  })
  const { mean, std } = verbs.predictWithStd(inputs)
  const count = args.samples
  const draws = count > 0 ? toFlat(verbs.sample(inputs, count, foldIn(keyOf(args.seed), 0))) : undefined
  return posteriorGrid({
    inputs,
    mean: Array.from(toFlat(mean)),
    variance: Array.from(toFlat(std), (v) => v * v),
    ...(draws === undefined
      ? {}
      : {
          samples: Array.from({ length: count }, (_, i) =>
            Array.from(draws.slice(i * resolution, (i + 1) * resolution)),
          ),
        }),
    observed: { inputs: p.rows, targets: Array.from(p.y) },
  })
}

function surfaceOf(h: GpHyper, p: Prepared, s: GpState, resolution: number): HyperparameterSurface {
  const model = modelOf(s)
  const free = hyperparameters(h.kernel).filter((hp) => hp.size > 0)
  if (model.theta.length < 2) throw new OmaiError('value', 'solver/surface: needs at least two free hyperparameters')
  const names = free.flatMap((hp) =>
    Array.from({ length: hp.size }, (_, i) => (hp.size === 1 ? hp.name : `${hp.name}[${i}]`)),
  )
  const around = (i: number): number[] => {
    const c = model.theta[i] ?? 0
    return Array.from({ length: resolution }, (_, k) => c - 3 + (6 * k) / (resolution - 1))
  }
  const xs = around(0)
  const ys = around(1)
  const values = ys.map((b) =>
    xs.map((a) => {
      const t = [...model.theta]
      t[0] = a
      t[1] = b
      const v = logMarginalLikelihood(h.kernel, p.xs, p.yn, { alpha: h.alpha, theta: t }).value
      return Number.isFinite(v) ? v : -1e10
    }),
  )
  return hyperparameterSurface({
    parameters: [names[0] ?? 'theta0', names[1] ?? 'theta1'],
    x: xs.map(Math.exp),
    y: ys.map(Math.exp),
    values,
    logScale: [true, true],
    objective: 'log marginal likelihood',
    higherIsBetter: true,
    path: [[Math.exp(model.theta[0] ?? 0), Math.exp(model.theta[1] ?? 0)]],
  })
}
