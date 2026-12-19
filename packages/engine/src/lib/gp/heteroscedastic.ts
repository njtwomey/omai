/**
 * Gaussian-process regression whose noise changes with the input. The logarithm of the noise variance has its own
 * Gaussian-process prior (Goldberg, Williams and Bishop 1998) and is estimated by EM: given the noise, the function has
 * its usual Gaussian posterior; given that posterior, the noise at the training rows is the mode of its own posterior,
 * found by Newton's method. Each round raises the log marginal likelihood of the targets plus the log prior of the noise.
 */

import { OmaiError } from '../base/index.ts'
import { type Distribution, normal } from '../dists/index.ts'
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
import {
  type Kernel,
  rbfKernel,
  scaleKernel,
  sumKernel,
  theta as thetaOf,
  whiteNoiseKernel,
  withTheta,
} from '../kernels/index.ts'
import { choleskyJitter, choSolve, solveTriangular } from '../numerics/linalg/index.ts'
import { dict, int } from '../space/index.ts'
import { medianHeuristic } from '../stats/tests/index.ts'
import {
  abs,
  add,
  diagonal,
  exp,
  expandDims,
  eye,
  fromStorage,
  item,
  log,
  matmul,
  max,
  maximum,
  mean,
  mul,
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
import { gpRegression } from './regression.ts'

const WHO = 'heteroscedasticGp'
const JITTER = 1e-6
type F = Tensor<'float64'>

/** The options of {@link heteroscedasticGpAlgorithm}. */
export interface HeteroscedasticGpOptions {
  /** The covariance of the function (default a scaled squared exponential). */
  readonly kernel?: Kernel
  /**
   * The covariance of the log noise variance, used as given. By default (`null`) a squared exponential of variance 1 whose
   * length scale is the median heuristic of the inputs.
   */
  readonly noiseKernel?: Kernel | null
  /** The constant noise variance the fit starts from, and the prior mean of its logarithm (default 0.1). */
  readonly alpha?: number
  /** Fit `kernel` and `alpha` first, by the marginal likelihood with a constant noise (default true). */
  readonly optimise?: boolean
  /** Stop when no log noise variance moves by more than this in a round (default 1e-4). */
  readonly tol?: number
}

/** The state of {@link heteroscedasticGpAlgorithm}. */
export interface HeteroscedasticGpState {
  /** The log hyperparameters of the function's kernel. */
  readonly theta: F
  /** The prior mean of the log noise variance. */
  readonly prior: number
  /** The log noise variance at each training row. */
  readonly logNoise: F
  /** `C^-1 (logNoise - prior)`, with C the noise kernel's matrix: what predicts the noise at new rows. */
  readonly noiseWeights: F
  /** The posterior mean of the function at the training rows. */
  readonly fitted: F
  /** Its posterior variance there. */
  readonly latentVariance: F
  readonly logMarginalLikelihood: number
  /** The log marginal likelihood plus the log prior of the noise, up to a constant: what every round raises. */
  readonly objective: number
  readonly change: number
  readonly iteration: number
}

/** What every round of {@link heteroscedasticGpAlgorithm} can report. */
export interface HeteroscedasticGpChannels {
  readonly objective: RealSteps
  readonly change: RealSteps
  readonly fitted: TensorSteps
  readonly noiseStd: TensorSteps
}

/**
 * The channels of {@link heteroscedasticGpAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { heteroscedasticGpChannels } from 'omai-engine/gp'
 * Object.keys(heteroscedasticGpChannels) // => ['objective', 'change', 'fitted', 'noiseStd']
 * ```
 */
export const heteroscedasticGpChannels: ChannelTable<HeteroscedasticGpChannels> = {
  objective: stepChannels.real('log marginal likelihood plus the log prior of the noise', 'higher'),
  change: stepChannels.real('largest change of a log noise variance in the round', 'lower'),
  fitted: stepChannels.float64('posterior mean of the function at the training rows', 'rows'),
  noiseStd: stepChannels.float64('noise standard deviation at the training rows', 'rows'),
}

const noiseKernelOf = (given: Kernel | null | undefined, x: F): Kernel =>
  given ?? scaleKernel(rbfKernel({ lengthScale: medianHeuristic(x) }), 1)

interface Prepared {
  readonly xs: F
  readonly y: F
  readonly n: number
  readonly d: number
  readonly yMean: number
}

function prepare(data: LearnData): Prepared {
  const m = matrixView(data.x, WHO, { minSamples: 2 })
  const raw = fromStorage(Float64Array.from(targetVector(data.y ?? [], WHO, m.n)), [m.n], 'float64')
  const yMean = item(mean(raw))
  return { xs: fromStorage(m.data, [m.n, m.d], 'float64'), y: sub(raw, yMean) as F, n: m.n, d: m.d, yMean }
}

const times = (a: TensorLike, v: TensorLike): F => {
  const c = expandDims(v as F, -1)
  return reshape(matmul(a, c), [-1]) as F
}

/** The posterior of the function at the training rows under a noise variance per row, and the marginal likelihood. */
function regress(gram: F, y: F, logNoise: F) {
  const n = y.shape[0] as number
  const { l } = choleskyJitter(add(gram, mul(eye(n), exp(logNoise))), 1e-6)
  const weights = choSolve(l, y)
  const v = solveTriangular(l, gram, { lower: true })
  return {
    l: primalOf(l) as F,
    weights: primalOf(weights) as F,
    fitted: times(gram, weights),
    latentVariance: maximum(sub(diagonal(gram), sum(square(v), 0)), 0) as F,
    logMarginalLikelihood:
      -0.5 * item(sum(mul(y, weights))) - item(sum(log(diagonal(l)))) - (n / 2) * Math.log(2 * Math.PI),
  }
}

/**
 * The mode of the log noise variances given the expected squared errors `s`: maximise
 * `sum(-g / 2 - s e^-g / 2) - (g - prior)' C^-1 (g - prior) / 2` by Newton's method in `a = C^-1 (g - prior)`
 * (Rasmussen and Williams, algorithm 3.1), halving a step that does not raise it.
 */
function noiseMode(c: F, s: F, prior: number, start: F): F {
  const n = s.shape[0] as number
  const at = (a: F) => {
    const g = add(times(c, a), prior) as F
    const value = -0.5 * item(sum(mul(a, sub(g, prior)))) - 0.5 * item(sum(add(g, mul(s, exp(mul(g, -1))))))
    return { a, g, value }
  }
  let now = at(start)
  for (let it = 0; it < 100; it++) {
    const w = mul(0.5, mul(s, exp(mul(now.g, -1)))) as F
    const root = sqrt(w) as F
    const b = add(mul(w, sub(now.g, prior)), sub(w, 0.5)) as F
    const { l } = choleskyJitter(add(eye(n), mul(mul(expandDims(root, 1), c), expandDims(root, 0))), 1e-10)
    const inner = choSolve(l, mul(root, times(c, b)))
    const step = sub(sub(b, mul(root, inner)), now.a) as F
    let next = at(add(now.a, step) as F)
    for (let h = 1; h <= 30 && !(next.value >= now.value); h++) next = at(add(now.a, mul(step, 0.5 ** h)) as F)
    if (!(next.value >= now.value)) break
    const moved = item(max(abs(sub(next.g, now.g))))
    now = next
    if (moved < 1e-10) break
  }
  return now.a
}

/**
 * The EM fit of a Gaussian process with input-dependent noise. The first state is the fit with a constant noise; each
 * step takes the expected squared error `(y - mean)^2 + variance` at every row, moves the log noise variances to the mode
 * of their posterior under it and refits the function. It stops `converged` when they settle.
 *
 * @param data - The inputs `x` `[n, d]` and the targets `y` `[n]`.
 * @param options - See {@link HeteroscedasticGpOptions}.
 * @returns The algorithm.
 * @throws OmaiError `value` for a starting noise variance that is not positive.
 * @reference P. W. Goldberg, C. K. I. Williams and C. M. Bishop, Regression with input-dependent noise (NIPS 1998).
 * @reference K. Kersting, C. Plagemann, P. Pfaff and W. Burgard, Most likely heteroscedastic Gaussian process
 * regression (ICML 2007).
 * @index algorithm Heteroscedastic Gaussian process: EM for the input-dependent noise.
 * @example
 * ```ts
 * import { heteroscedasticGpAlgorithm } from 'omai-engine/gp'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const x = [[0], [1], [2], [3], [4], [5]]
 * const algorithm = heteroscedasticGpAlgorithm({ x, y: [0, 0.1, -0.1, 1, -1, 0.9] }, { optimise: false })
 * runAlgorithm(algorithm, { seed: 0, maxSteps: 100 }).status // => 'converged'
 * ```
 */
export function heteroscedasticGpAlgorithm(
  data: LearnData,
  options: HeteroscedasticGpOptions = {},
): Algorithm<HeteroscedasticGpState, keyof HeteroscedasticGpChannels> {
  const kernel = options.kernel ?? scaleKernel(rbfKernel(), 1)
  const alpha = options.alpha ?? 0.1
  const optimise = options.optimise ?? true
  const tol = options.tol ?? 1e-4
  if (!(alpha > 0)) throw new OmaiError('value', `${WHO}: the starting noise variance must be positive`)
  const p = prepare(data)
  const c = add(primalOf(noiseKernelOf(options.noiseKernel, p.xs).k(p.xs)), mul(eye(p.n), JITTER)) as F
  const kernelAt = (theta: F): Kernel => (theta.shape[0] === 0 ? kernel : withTheta(kernel, toFlat(theta)))
  const gramAt = (theta: F): F => primalOf(kernelAt(theta).k(p.xs)) as F

  const start = (): { theta: F; prior: number } => {
    const own = primalOf(thetaOf(kernel)) as F
    if (!optimise) return { theta: own, prior: Math.log(alpha) }
    const noisy = sumKernel(kernel, whiteNoiseKernel({ noiseLevel: alpha }))
    const fitted = gpRegression({ kernel: noisy }).fit({ x: p.xs, y: p.y }).params.theta
    const count = own.shape[0] as number
    return { theta: tensor(fitted.slice(0, count)) as F, prior: fitted[count] as number }
  }

  const stateOf = (theta: F, prior: number, noiseWeights: F, change: number, iteration: number) => {
    const logNoise = add(times(c, noiseWeights), prior) as F
    const fit = regress(gramAt(theta), p.y, logNoise)
    return {
      theta,
      prior,
      logNoise,
      noiseWeights,
      fitted: fit.fitted,
      latentVariance: fit.latentVariance,
      logMarginalLikelihood: fit.logMarginalLikelihood,
      objective: fit.logMarginalLikelihood - 0.5 * item(sum(mul(noiseWeights, sub(logNoise, prior)))),
      change,
      iteration,
    }
  }

  return {
    name: 'heteroscedastic-gp',
    config: { alpha, optimise, tol },
    schema: channels({
      metrics: {
        objective: {
          description: heteroscedasticGpChannels.objective.description,
          direction: 'higher',
          quantity: 'objective',
        },
        change: { description: heteroscedasticGpChannels.change.description, direction: 'lower', quantity: 'change' },
      },
      tensors: {
        fitted: { role: 'state', description: heteroscedasticGpChannels.fitted.description, shape: ['n'] },
        noiseStd: { role: 'state', description: heteroscedasticGpChannels.noiseStd.description, shape: ['n'] },
      },
    }),
    init: () => {
      const { theta, prior } = start()
      return stateOf(theta, prior, zeros([p.n]) as F, Number.POSITIVE_INFINITY, 0)
    },
    step: (s) => {
      const s2 = add(square(sub(p.y, s.fitted)), s.latentVariance) as F
      const weights = noiseMode(c, s2, s.prior, s.noiseWeights)
      const logNoise = add(times(c, weights), s.prior) as F
      return stateOf(s.theta, s.prior, weights, item(max(abs(sub(logNoise, s.logNoise)))), s.iteration + 1)
    },
    done: (s) => (s.change <= tol ? 'converged' : undefined),
    reason: (s) => (s.change <= tol ? 'the noise variances have stopped moving' : undefined),
    observe: (s) => ({
      metrics: { objective: s.objective, ...(s.iteration === 0 ? {} : { change: s.change }) },
      tensors: {
        fitted: { role: 'state', value: s.fitted },
        noiseStd: { role: 'state', value: exp(mul(s.logNoise, 0.5)) as F },
      },
    }),
  }
}

/** The hyperparameters of {@link heteroscedasticGp}. */
export interface HeteroscedasticGpHyper {
  readonly kernel: Kernel
  readonly noiseKernel: Kernel | null
  readonly alpha: number
  readonly optimise: boolean
  readonly tol: number
  /** The most EM rounds. */
  readonly maxIterations: number
}

/** The fitted parameters of {@link heteroscedasticGp}: plain JSON. */
export type HeteroscedasticGpParams = {
  readonly theta: number[]
  readonly prior: number
  readonly logNoise: number[]
  readonly noiseWeights: number[]
  /** The training inputs, and the targets less their mean. */
  readonly x: number[][]
  readonly y: number[]
  readonly yMean: number
  readonly logMarginalLikelihood: number
}

/** What a fitted {@link heteroscedasticGp} offers. */
export interface HeteroscedasticGpVerbs {
  /** The posterior mean `[m]`. */
  readonly predict: (x: TensorLike) => Tensor
  /** The posterior mean and standard deviation `[m]` of the function, without the noise. */
  readonly predictWithStd: (x: TensorLike) => { readonly mean: Tensor; readonly std: Tensor }
  /** The noise standard deviation `[m]` at new rows. */
  readonly predictNoise: (x: TensorLike) => Tensor
  /** The normal distribution of a new observation at each row: the function's uncertainty and the noise there. */
  readonly predictDistribution: (x: TensorLike) => Distribution
  /** The coefficient of determination of the mean on a labelled dataset. */
  readonly score: (data: LearnData) => number
  readonly logMarginalLikelihood: number
}

/** The fit channels of {@link heteroscedasticGp}. */
export interface HeteroscedasticGpFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/fitted': TensorSteps
  readonly 'solver/noiseStd': TensorSteps
}

/** The predict channels of {@link heteroscedasticGp}. */
export interface HeteroscedasticGpPredictChannels {
  readonly 'query/std': F
  readonly 'query/noiseStd': F
}

const FIT: ChannelTable<HeteroscedasticGpFitChannels> = {
  'solver/objective': heteroscedasticGpChannels.objective,
  'solver/change': heteroscedasticGpChannels.change,
  'solver/fitted': heteroscedasticGpChannels.fitted,
  'solver/noiseStd': heteroscedasticGpChannels.noiseStd,
}

const PREDICT: ChannelTable<HeteroscedasticGpPredictChannels> = {
  'query/std': onceChannel('the standard deviation of the function at each query', valueTypes.float64(['queries'])),
  'query/noiseStd': onceChannel('the noise standard deviation at each query', valueTypes.float64(['queries'])),
}

const chainOf =
  (h: HeteroscedasticGpHyper) =>
  (p: HeteroscedasticGpParams): Chain<RegressorAnswers, HeteroscedasticGpPredictChannels> => {
    const d = p.x[0]?.length ?? 0
    const train = tensor(p.x) as F
    const kernel = p.theta.length === 0 ? h.kernel : withTheta(h.kernel, p.theta)
    const noiseKernel = noiseKernelOf(h.noiseKernel, train)
    let factored: ReturnType<typeof regress> | undefined
    const factor = (): ReturnType<typeof regress> => {
      factored ??= regress(primalOf(kernel.k(train)) as F, tensor(p.y) as F, tensor(p.logNoise) as F)
      return factored
    }
    return (x, step) => {
      const rows = step('design', () => {
        const m = matrixView(x, `${WHO}.predict`, { nFeatures: d })
        return fromStorage(m.data, [m.n, m.d], 'float64') as F
      })
      const cross = step('cross', () => primalOf(kernel.k(rows(), train)) as F)
      const predicted = step('predicted', () => add(times(cross(), factor().weights), p.yMean) as F)
      const std = step('query/std', () => {
        const v = solveTriangular(factor().l, transpose(cross()), { lower: true })
        return sqrt(maximum(sub(kernel.diag(rows()), sum(square(v), 0)), 0)) as F
      })
      const noiseStd = step('query/noiseStd', () => {
        const g = add(times(primalOf(noiseKernel.k(rows(), train)) as F, tensor(p.noiseWeights) as F), p.prior)
        return exp(mul(g, 0.5)) as F
      })
      return { answers: { predicted }, channels: { 'query/std': std, 'query/noiseStd': noiseStd } }
    }
  }

/**
 * Gaussian-process regression with input-dependent noise on the iterative base ({@link heteroscedasticGpAlgorithm}): the
 * fit gives the function and how noisy the data are at each place. `predictNoise` is the noise's standard deviation and
 * `predictDistribution` includes it; the objective, the fitted mean and the noise of every round are channels.
 *
 * @index estimator Gaussian process regression with input-dependent noise.
 * @example
 * ```ts
 * import { heteroscedasticGp } from 'omai-engine/gp'
 * import { toFlat } from 'omai-engine/tensor'
 * // Quiet on the left, loud on the right.
 * const x = Array.from({ length: 40 }, (_, i) => [i / 39])
 * const y = x.map(([v = 0], i) => (i % 2 ? 1 : -1) * (v > 0.5 ? 1 : 0.05))
 * const [quiet = 0, loud = 0] = toFlat(heteroscedasticGp().fit({ x, y }).predictNoise([[0.2], [0.8]]))
 * loud > 5 * quiet // => true
 * ```
 */
export const heteroscedasticGp: EstimatorFactory<
  ObservableEstimator<
    HeteroscedasticGpHyper,
    HeteroscedasticGpState,
    HeteroscedasticGpParams,
    HeteroscedasticGpVerbs,
    never,
    RegressorAnswers,
    HeteroscedasticGpFitChannels,
    HeteroscedasticGpPredictChannels
  >
> = estimatorFactory(
  observable<
    HeteroscedasticGpHyper,
    HeteroscedasticGpState,
    HeteroscedasticGpParams,
    HeteroscedasticGpVerbs,
    never,
    RegressorAnswers,
    HeteroscedasticGpFitChannels,
    HeteroscedasticGpPredictChannels
  >({
    name: 'gp/heteroscedastic',
    kind: 'regressor',
    defaults: {
      kernel: scaleKernel(rbfKernel(), 1),
      noiseKernel: null,
      alpha: 0.1,
      optimise: true,
      tol: 1e-4,
      maxIterations: 200,
    },
    hyperSpace: (h) =>
      dict({ maxIterations: int(1, Math.max(500, h.maxIterations), { default: h.maxIterations, label: 'rounds' }) }),
    algorithm: (data, h) => heteroscedasticGpAlgorithm(data, h),
    maxSteps: (h) => h.maxIterations,
    params: (s, data): HeteroscedasticGpParams => {
      const p = prepare(data)
      return {
        theta: toFlat(s.theta),
        prior: s.prior,
        logNoise: toFlat(s.logNoise),
        noiseWeights: toFlat(s.noiseWeights),
        x: toArray(p.xs) as number[][],
        y: toFlat(p.y),
        yMean: p.yMean,
        logMarginalLikelihood: s.logMarginalLikelihood,
      }
    },
    channels: { fit: FIT, predict: PREDICT },
    chain: (p, h) => chainOf(h)(p),
    verbs: (p, _h, chain) => {
      const meanOf = (x: TensorLike): Tensor => chain(x).answers.predicted()
      const withStd = (x: TensorLike): { mean: Tensor; std: Tensor } => {
        const c2 = chain(x)
        return { mean: c2.answers.predicted(), std: c2.channels['query/std']() }
      }
      const noiseOf = (x: TensorLike): Tensor => chain(x).channels['query/noiseStd']()
      return {
        predict: meanOf,
        predictWithStd: withStd,
        predictNoise: noiseOf,
        predictDistribution: (x) => {
          const c2 = chain(x)
          const spread = sqrt(add(square(c2.channels['query/std']()), square(c2.channels['query/noiseStd']())))
          return normal(c2.answers.predicted(), spread as F)
        },
        score: (data) => {
          const truth = tensor(Array.from(targetVector(data.y ?? [], WHO))) as F
          const residual = item(sum(square(sub(truth, meanOf(data.x))))) as number
          const total = item(sum(square(sub(truth, mean(truth))))) as number
          return total === 0 ? 0 : 1 - residual / total
        },
        logMarginalLikelihood: p.logMarginalLikelihood,
      }
    },
  }),
  { kernel: 'any', noiseKernel: 'any', alpha: 'number', optimise: 'boolean', tol: 'number', maxIterations: 'number' },
)
