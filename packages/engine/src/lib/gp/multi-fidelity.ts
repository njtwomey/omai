/**
 * Kennedy and O'Hagan's autoregressive model of two fidelities: an expensive function is a multiple of a cheap one plus
 * an independent Gaussian process, `f_high(x) = rho f_low(x) + delta(x)`. Many cheap evaluations shape the function, a few
 * expensive ones correct it, and the posterior of the expensive function is read from the joint Gaussian of both. `rho`
 * and the two kernels' hyperparameters are fitted on the joint log marginal likelihood.
 */

import { OmaiError } from '../base/index.ts'
import {
  type Chain,
  type LearnData,
  matrixView,
  type ObservableEstimator,
  observable,
  type RegressorAnswers,
  targetVector,
} from '../estimator/index.ts'
import { type EstimatorFactory, estimatorFactory } from '../estimator/options.ts'
import { gramGradient, type Kernel, rbfKernel, scaleKernel, theta as thetaOf, withTheta } from '../kernels/index.ts'
import { choInverse, choleskyJitter, choSolve, solveTriangular } from '../numerics/linalg/index.ts'
import { foldIn, uniform } from '../random/index.ts'
import { dict, int } from '../space/index.ts'
import { medianHeuristic } from '../stats/tests/index.ts'
import {
  abs,
  add,
  concat,
  diagonal,
  div,
  expandDims,
  eye,
  fromStorage,
  full,
  item,
  log,
  matmul,
  max,
  maximum,
  mean,
  mul,
  outer,
  primalOf,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  onceChannel,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import {
  currentOf,
  gradNormOf,
  lbfgsbSearch,
  negatedObjective,
  type SearchState,
  searchReason,
  searchStatus,
  thetaBox,
} from './_search.ts'

const WHO = 'multiFidelityGp'
type F = Tensor<'float64'>

/** The evaluations of the two fidelities. */
export interface MultiFidelityData {
  /** The cheap function's inputs `[m, d]` and values `[m]`. */
  readonly low: { readonly x: TensorLike; readonly y: TensorLike }
  /** The expensive function's inputs `[n, d]` and values `[n]`. */
  readonly high: { readonly x: TensorLike; readonly y: TensorLike }
}

/** The options of {@link multiFidelityGpAlgorithm}. */
export interface MultiFidelityGpOptions {
  /**
   * The covariance of the cheap function. By default (`null`) a squared exponential of variance 1 whose length scale is
   * the median distance between the inputs.
   */
  readonly kernel?: Kernel | null
  /** The covariance of the correction, with the same default. */
  readonly deltaKernel?: Kernel | null
  /**
   * The noise variance on the diagonal of both fidelities, in units of the values' own scale (default 1e-8:
   * deterministic simulators).
   */
  readonly alpha?: number
  /** Whether to optimise; otherwise the kernels are used as given with `rho`. */
  readonly optimise?: boolean
  /** The starting value of `rho` (default 1). */
  readonly rho?: number
  /** Extra optimiser runs from starting points drawn from the key (default 3). */
  readonly restarts?: number
}

/** The state of {@link multiFidelityGpAlgorithm}: a hyperparameter search. */
export type MultiFidelityGpState = SearchState

/** What every iteration of {@link multiFidelityGpAlgorithm} can report. */
export interface MultiFidelityGpChannels {
  readonly logMarginalLikelihood: RealSteps
  readonly gradNorm: RealSteps
  readonly rho: RealSteps
  readonly theta: TensorSteps
}

/**
 * The channels of {@link multiFidelityGpAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { multiFidelityGpChannels } from 'omai-engine/gp'
 * Object.keys(multiFidelityGpChannels) // => ['logMarginalLikelihood', 'gradNorm', 'rho', 'theta']
 * ```
 */
export const multiFidelityGpChannels: ChannelTable<MultiFidelityGpChannels> = {
  logMarginalLikelihood: stepChannels.real('log marginal likelihood of both fidelities', 'higher'),
  gradNorm: stepChannels.real('infinity norm of the projected gradient in the hyperparameters', 'lower'),
  rho: stepChannels.real('the multiplier of the cheap function in the expensive one'),
  theta: stepChannels.float64(
    'log hyperparameters of the cheap kernel, then of the correction, then rho',
    'parameters',
  ),
}

interface Prepared {
  /** Both fidelities' inputs, the cheap rows first. */
  readonly x: F
  /** Their values, each less its own fidelity's mean and divided by `scale`. */
  readonly y: F
  readonly low: number
  readonly high: number
  readonly lowMean: number
  readonly highMean: number
  /** The root mean square of the centred values of both, so that kernels of variance 1 fit data of any units. */
  readonly scale: number
}

function read(data: { readonly x: TensorLike; readonly y: TensorLike }, name: string): { x: F; y: F; mean: number } {
  const m = matrixView(data.x, `${WHO}: ${name}`, { minSamples: 2 })
  const y = tensor(Array.from(targetVector(data.y, `${WHO}: ${name}`, m.n))) as F
  const centre = item(mean(y))
  return { x: fromStorage(m.data, [m.n, m.d], 'float64') as F, y: sub(y, centre) as F, mean: centre }
}

function prepare(data: MultiFidelityData): Prepared {
  const low = read(data.low, 'low')
  const high = read(data.high, 'high')
  if (low.x.shape[1] !== high.x.shape[1])
    throw new OmaiError('shape', `${WHO}: the two fidelities must have the same number of columns`)
  const centred = concat([low.y, high.y], 0) as F
  // Taken relative to the largest value first, so that squaring cannot overflow.
  const largest = item(max(abs(centred))) || 1
  const scale = largest * Math.sqrt(item(mean(square(div(centred, largest))))) || 1
  return {
    x: concat([low.x, high.x], 0) as F,
    y: div(centred, scale) as F,
    low: low.y.shape[0] as number,
    high: high.y.shape[0] as number,
    lowMean: low.mean,
    highMean: high.mean,
    scale,
  }
}

const kernelOr = (given: Kernel | null | undefined, x: F): Kernel =>
  given ?? scaleKernel(rbfKernel({ lengthScale: medianHeuristic(x) }), 1)

interface Model {
  readonly kernel: Kernel
  readonly deltaKernel: Kernel
  readonly rho: number
}

/** The weights of the cheap process (1 on cheap rows, rho on expensive ones) and of the correction (0 and 1). */
const loadings = (low: number, high: number, rho: number): { a: F; b: F } => ({
  a: concat([full([low], 1), full([high], rho)], 0) as F,
  b: concat([zeros([low]), full([high], 1)], 0) as F,
})

/**
 * The log marginal likelihood of both datasets and its gradient in (theta_low, theta_delta, rho): the covariance is
 * `aa' * K_low + bb' * K_delta + alpha I` over all rows.
 */
function likelihood(p: Prepared, m: Model, alpha: number): { value: number; gradient: Value } {
  const n = p.low + p.high
  const { a, b } = loadings(p.low, p.high, m.rho)
  const low = gramGradient(m.kernel, p.x)
  const delta = gramGradient(m.deltaKernel, p.x)
  const A = outer(a, a) as F
  const B = outer(b, b) as F
  const K = add(add(mul(A, low.gram), mul(B, delta.gram)), mul(eye(n), alpha)) as F
  const count = (low.gradient.shape[2] ?? 0) + (delta.gradient.shape[2] ?? 0) + 1
  let l: F
  try {
    l = primalOf(choleskyJitter(K, 1e-10).l) as F
  } catch {
    return { value: -Infinity, gradient: zeros([count]) }
  }
  const weights = choSolve(l, p.y)
  const value = -0.5 * item(sum(mul(p.y, weights))) - item(sum(log(diagonal(l)))) - (n / 2) * Math.log(2 * Math.PI)
  const W = sub(outer(weights, weights), choInverse(l)) as F
  const along = (factor: F, gradient: TensorLike, size: number): F =>
    size === 0
      ? (zeros([0]) as F)
      : (reshape(mul(matmul(reshape(mul(W, factor), [1, n * n]), reshape(gradient as F, [n * n, size])), 0.5), [
          size,
        ]) as F)
  // d K / d rho = (b a' + a b') * K_low, and W is symmetric.
  const rho = item(sum(mul(W, mul(outer(a, b), low.gram))))
  const gradient = concat(
    [
      along(A, low.gradient, low.gradient.shape[2] ?? 0),
      along(B, delta.gradient, delta.gradient.shape[2] ?? 0),
      tensor([rho]),
    ],
    0,
  )
  return { value, gradient }
}

/** The model a parameter vector stands for. */
function modelAt(kernel: Kernel, deltaKernel: Kernel, params: readonly number[]): Model {
  const first = thetaOf(kernel).shape[0] ?? 0
  const second = thetaOf(deltaKernel).shape[0] ?? 0
  return {
    kernel: first === 0 ? kernel : withTheta(kernel, params.slice(0, first)),
    deltaKernel: second === 0 ? deltaKernel : withTheta(deltaKernel, params.slice(first, first + second)),
    rho: params[first + second] as number,
  }
}

const BOUNDS = [1e-5, 1e5] as const

/**
 * The fit of the autoregressive two-fidelity Gaussian process: L-BFGS-B on the joint log marginal likelihood in the two
 * kernels' hyperparameters and `rho`, one iteration per step, restarted from further points and keeping the best.
 * `currentOf`-style, the best parameters so far are the `theta` channel.
 *
 * @param data - The cheap and the expensive evaluations.
 * @param options - See {@link MultiFidelityGpOptions}.
 * @returns The algorithm.
 * @throws OmaiError `shape` when the fidelities have different numbers of columns.
 * @reference M. C. Kennedy and A. O'Hagan, Predicting the output from a complex computer code when fast approximations
 *   are available (Biometrika 87, 2000).
 * @index algorithm Two-fidelity Gaussian process: fit the autoregressive model's hyperparameters.
 * @example
 * ```ts
 * import { multiFidelityGpAlgorithm } from 'omai-engine/gp'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const low = { x: [[0], [0.25], [0.5], [0.75], [1]], y: [0, 0.4, 0.5, 0.9, 1] }
 * const high = { x: [[0], [0.5], [1]], y: [0.1, 1.1, 2.1] }
 * runAlgorithm(multiFidelityGpAlgorithm({ low, high }, { restarts: 0 }), { maxSteps: 200 }).status // => 'converged'
 * ```
 */
export function multiFidelityGpAlgorithm(
  data: MultiFidelityData,
  options: MultiFidelityGpOptions = {},
): Algorithm<MultiFidelityGpState, keyof MultiFidelityGpChannels> {
  const alpha = options.alpha ?? 1e-8
  const restarts = options.restarts ?? 3
  const optimise = options.optimise ?? true
  if (!(alpha >= 0)) throw new OmaiError('value', `${WHO}: the noise variance cannot be negative`)
  const p = prepare(data)
  const kernel = kernelOr(options.kernel, p.x)
  const deltaKernel = kernelOr(options.deltaKernel, p.x)
  const own = [...toFlat(primalOf(thetaOf(kernel))), ...toFlat(primalOf(thetaOf(deltaKernel))), options.rho ?? 1]
  const boxes = [thetaBox(kernel, BOUNDS), thetaBox(deltaKernel, BOUNDS)]
  const lower = [...boxes.flatMap((b) => b.lower), -100]
  const upper = [...boxes.flatMap((b) => b.upper), 100]
  const search = lbfgsbSearch({
    objective: negatedObjective('multi-fidelity-negative-log-marginal-likelihood', (params) =>
      likelihood(p, modelAt(kernel, deltaKernel, Array.from(params)), alpha),
    ),
    lower,
    upper,
    optimise,
    gradTol: 1e-5,
    maxIterations: 200,
    starts: (key) => {
      const out = [own]
      for (let r = 1; r <= (optimise ? restarts : 0); r++) {
        // Log hyperparameters within two of 0, and rho within two of its start.
        const u = toFlat(uniform(foldIn(key, r), [own.length], { low: -2, high: 2 }))
        out.push(own.map((t, i) => (i === own.length - 1 ? t : 0) + (u[i] ?? 0)))
      }
      return out
    },
  })
  return {
    name: 'multi-fidelity-gp',
    config: { alpha, restarts, optimise },
    schema: channels({
      metrics: {
        logMarginalLikelihood: {
          description: multiFidelityGpChannels.logMarginalLikelihood.description,
          direction: 'higher',
          quantity: 'objective',
        },
        gradNorm: {
          description: multiFidelityGpChannels.gradNorm.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
        rho: { description: multiFidelityGpChannels.rho.description },
      },
      tensors: {
        theta: { role: 'param', description: multiFidelityGpChannels.theta.description, shape: [own.length] },
      },
    }),
    init: (key) => search.init(key),
    step: (s, ctx) => search.step(s, ctx),
    done: (s) => searchStatus(s),
    reason: (s) => searchReason(s),
    observe: (s) => {
      const now = currentOf(s)
      return {
        metrics: {
          // The likelihood of the values in their own units.
          logMarginalLikelihood: -now.value - (p.low + p.high) * Math.log(p.scale),
          rho: now.x[now.x.length - 1] as number,
          ...(s.inner === null ? {} : { gradNorm: gradNormOf(s.inner) }),
        },
        tensors: { theta: { role: 'param', value: tensor(now.x) as F } },
      }
    },
  }
}

/** The hyperparameters of {@link multiFidelityGp}. */
export interface MultiFidelityGpHyper {
  /** The cheap function's evaluations; the data given to `fit` are the expensive ones. */
  readonly low: MultiFidelityData['low']
  readonly kernel: Kernel | null
  readonly deltaKernel: Kernel | null
  readonly alpha: number
  readonly optimise: boolean
  /** The multiplier the fit starts from, held there when not optimising. */
  readonly rho: number
  readonly restarts: number
  /** The most iterations over all runs. */
  readonly maxIterations: number
}

/** The fitted parameters of {@link multiFidelityGp}: plain JSON. */
export type MultiFidelityGpParams = {
  readonly theta: number[]
  readonly rho: number
  readonly logMarginalLikelihood: number
  /** Both fidelities' inputs, the cheap rows first. */
  readonly x: number[][]
  /** Their values less their own fidelity's mean, divided by `scale`. */
  readonly y: number[]
  readonly low: number
  readonly lowMean: number
  readonly highMean: number
  readonly scale: number
}

/** A posterior mean and standard deviation at new rows. */
export interface FidelityPosterior {
  readonly mean: Tensor
  readonly std: Tensor
}

/** What a fitted {@link multiFidelityGp} offers. */
export interface MultiFidelityGpVerbs {
  /** The posterior mean of the expensive function `[m]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** Its posterior mean and standard deviation `[m]`. */
  readonly predictWithStd: (x: TensorLike) => FidelityPosterior
  /** The posterior of the cheap function `[m]`. */
  readonly predictLow: (x: TensorLike) => FidelityPosterior
  /** The fitted multiplier of the cheap function in the expensive one. */
  readonly rho: number
  readonly logMarginalLikelihood: number
  /** The coefficient of determination of the expensive prediction on a labelled dataset. */
  readonly score: (data: LearnData) => number
}

/** The fit channels of {@link multiFidelityGp}. */
export interface MultiFidelityGpFitChannels {
  readonly 'solver/logMarginalLikelihood': RealSteps
  readonly 'solver/gradNorm': RealSteps
  readonly 'solver/rho': RealSteps
  readonly 'solver/theta': TensorSteps
}

/** The predict channels of {@link multiFidelityGp}. */
export interface MultiFidelityGpPredictChannels {
  readonly 'query/std': F
  readonly 'query/low': F
  readonly 'query/lowStd': F
}

const FIT: ChannelTable<MultiFidelityGpFitChannels> = {
  'solver/logMarginalLikelihood': multiFidelityGpChannels.logMarginalLikelihood,
  'solver/gradNorm': multiFidelityGpChannels.gradNorm,
  'solver/rho': multiFidelityGpChannels.rho,
  'solver/theta': multiFidelityGpChannels.theta,
}

const PREDICT: ChannelTable<MultiFidelityGpPredictChannels> = {
  'query/std': onceChannel(
    'standard deviation of the expensive function at each query',
    valueTypes.float64(['queries']),
  ),
  'query/low': onceChannel('posterior mean of the cheap function at each query', valueTypes.float64(['queries'])),
  'query/lowStd': onceChannel(
    'standard deviation of the cheap function at each query',
    valueTypes.float64(['queries']),
  ),
}

function chainOf(
  p: MultiFidelityGpParams,
  h: MultiFidelityGpHyper,
): Chain<RegressorAnswers, MultiFidelityGpPredictChannels> {
  const d = p.x[0]?.length ?? 0
  const x = tensor(p.x) as F
  const y = tensor(p.y) as F
  const high = p.x.length - p.low
  const m = modelAt(kernelOr(h.kernel, x), kernelOr(h.deltaKernel, x), p.theta)
  const { a, b } = loadings(p.low, high, m.rho)
  let factored: { l: F; weights: F } | undefined
  const factor = (): { l: F; weights: F } => {
    if (factored === undefined) {
      const K = add(
        add(mul(outer(a, a), primalOf(m.kernel.k(x))), mul(outer(b, b), primalOf(m.deltaKernel.k(x)))),
        mul(eye(p.x.length), h.alpha),
      ) as F
      const l = primalOf(choleskyJitter(K, 1e-10).l) as F
      factored = { l, weights: primalOf(choSolve(l, y)) as F }
    }
    return factored
  }
  /** The posterior of `scale * f_low + correction * delta` at new rows, about its prior mean. */
  const posterior = (rows: F, scale: number, correction: number, centre: number): { mean: F; std: F } => {
    const cross = add(
      mul(primalOf(m.kernel.k(rows, x)), expandDims(mul(a, scale), 0)),
      mul(mul(primalOf(m.deltaKernel.k(rows, x)), expandDims(b, 0)), correction),
    ) as F
    const prior = add(
      mul(m.kernel.diag(rows), scale * scale),
      mul(m.deltaKernel.diag(rows), correction * correction),
    ) as F
    const { l, weights } = factor()
    const predicted = add(mul(reshape(matmul(cross, expandDims(weights, -1)), [-1]), p.scale), centre) as F
    const v = solveTriangular(l, transpose(cross), { lower: true })
    return { mean: predicted, std: mul(sqrt(maximum(sub(prior, sum(square(v), 0)), 0)), p.scale) as F }
  }
  return (queries, step) => {
    const rows = step('design', () => {
      const view = matrixView(queries, `${WHO}.predict`, { nFeatures: d })
      return fromStorage(view.data, [view.n, view.d], 'float64') as F
    })
    const top = step('high', () => posterior(rows(), m.rho, 1, p.highMean))
    const bottom = step('low', () => posterior(rows(), 1, 0, p.lowMean))
    const predicted = step('predicted', () => top().mean)
    return {
      answers: { predicted },
      channels: {
        'query/std': step('query/std', () => top().std),
        'query/low': step('query/low', () => bottom().mean),
        'query/lowStd': step('query/lowStd', () => bottom().std),
      },
    }
  }
}

const emptyLow = { x: zeros([0, 1]), y: zeros([0]) }

/**
 * Gaussian-process regression with a cheap and an expensive source (Kennedy and O'Hagan's autoregressive model): the
 * cheap evaluations are the hyperparameter `low`, the data given to `fit` are the expensive ones. `predict` is the
 * expensive function, `predictLow` the cheap one, both with their uncertainty, and `rho` says how much of the cheap
 * function the expensive one carries. Where the cheap source is informative, a handful of expensive points suffices.
 *
 * @index estimator Gaussian process regression from a cheap and an expensive source.
 * @example
 * ```ts
 * import { multiFidelityGp } from 'omai-engine/gp'
 * import { toFlat } from 'omai-engine/tensor'
 * // Forrester's function and its cheap version.
 * const fine = (v: number) => (6 * v - 2) ** 2 * Math.sin(12 * v - 4)
 * const coarse = (v: number) => 0.5 * fine(v) + 10 * (v - 0.5) - 5
 * const at = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
 * const low = { x: at.map((v) => [v]), y: at.map(coarse) }
 * const x = [[0], [0.4], [0.6], [1]]
 * const fitted = multiFidelityGp({ low }).fit({ x, y: x.map(([v = 0]) => fine(v)) })
 * Math.abs((toFlat(fitted.predict([[0.75]]))[0] ?? 0) - fine(0.75)) < 0.5 // => true
 * ```
 */
export const multiFidelityGp: EstimatorFactory<
  ObservableEstimator<
    MultiFidelityGpHyper,
    MultiFidelityGpState,
    MultiFidelityGpParams,
    MultiFidelityGpVerbs,
    never,
    RegressorAnswers,
    MultiFidelityGpFitChannels,
    MultiFidelityGpPredictChannels
  >
> = estimatorFactory(
  observable<
    MultiFidelityGpHyper,
    MultiFidelityGpState,
    MultiFidelityGpParams,
    MultiFidelityGpVerbs,
    never,
    RegressorAnswers,
    MultiFidelityGpFitChannels,
    MultiFidelityGpPredictChannels
  >({
    name: 'gp/multi-fidelity',
    kind: 'regressor',
    defaults: {
      low: emptyLow,
      kernel: null,
      deltaKernel: null,
      alpha: 1e-8,
      optimise: true,
      rho: 1,
      restarts: 3,
      maxIterations: 1000,
    },
    hyperSpace: (h) => dict({ restarts: int(0, Math.max(10, h.restarts), { default: h.restarts, label: 'restarts' }) }),
    algorithm: (data, h) => multiFidelityGpAlgorithm({ low: h.low, high: { x: data.x, y: data.y ?? [] } }, h),
    maxSteps: (h) => h.maxIterations,
    params: (s, data, h): MultiFidelityGpParams => {
      const p = prepare({ low: h.low, high: { x: data.x, y: data.y ?? [] } })
      const best = currentOf(s)
      return {
        theta: best.x,
        rho: best.x[best.x.length - 1] as number,
        logMarginalLikelihood: -best.value - (p.low + p.high) * Math.log(p.scale),
        x: toArray(p.x) as number[][],
        y: toFlat(p.y),
        low: p.low,
        lowMean: p.lowMean,
        highMean: p.highMean,
        scale: p.scale,
      }
    },
    channels: { fit: FIT, predict: PREDICT },
    chain: chainOf,
    verbs: (p, _h, chain) => {
      const posterior = (x: TensorLike): FidelityPosterior => {
        const c = chain(x)
        return { mean: c.answers.predicted(), std: c.channels['query/std']() }
      }
      return {
        predict: (x) => chain(x).answers.predicted(),
        predictWithStd: posterior,
        predictLow: (x) => {
          const c = chain(x)
          return { mean: c.channels['query/low'](), std: c.channels['query/lowStd']() }
        },
        rho: p.rho,
        logMarginalLikelihood: p.logMarginalLikelihood,
        score: (data) => {
          const truth = tensor(Array.from(targetVector(data.y ?? [], WHO))) as F
          const residual = item(sum(square(sub(truth, chain(data.x).answers.predicted())))) as number
          const total = item(sum(square(sub(truth, mean(truth))))) as number
          return total === 0 ? 0 : 1 - residual / total
        },
      }
    },
  }),
  {
    low: 'any',
    kernel: 'any',
    deltaKernel: 'any',
    alpha: 'number',
    optimise: 'boolean',
    rho: 'number',
    restarts: 'number',
    maxIterations: 'number',
  },
)
