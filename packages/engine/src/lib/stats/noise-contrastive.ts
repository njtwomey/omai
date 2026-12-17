/**
 * Noise-contrastive estimation (Gutmann and Hyvarinen 2010, 2012) of an unnormalised density model: the model's log
 * density, plus a free log normaliser c, is fitted by logistic regression of the observations against draws from a known
 * noise distribution, the classifier's logit being log p(x; theta) + c - log(nu q(x)), so no integral of the model is
 * taken. The ranking variant (Jozefowicz et al. 2016; Ma and Collins 2018) scores each observation against K noise
 * draws in a softmax, for conditional models, where the normaliser of each context cancels. The objectives are smooth
 * problems fitted by `newtonMle`, so any solver of `smoothSolvers` can be put in the `solver` slot.
 */

import { OmaiError } from '../base/index.ts'
import type { Distribution } from '../dists/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  add,
  asTensor,
  logsumexp,
  neg,
  sliceAxis,
  softplus,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import { type TraceTarget, traceTarget } from '../trace/index.ts'
import { vec } from './_util.ts'
import { type NewtonMleOptions, type NewtonMleResult, newtonMle } from './fit.ts'

/** Options of {@link noiseContrastiveEstimation}. */
export interface NceOptions extends TraceTarget {
  /** The observations: `[N]` or `[N, D]`. */
  readonly data: TensorLike
  /** The log of the unnormalised model at each row of `x` for parameters `theta`, as a differentiable vector `[M]`. */
  readonly logModel: (theta: Value, x: TensorLike) => Value
  /** The starting parameters. */
  readonly theta0: TensorLike
  /** The noise distribution, with the observations' event shape. */
  readonly noise: Distribution
  /** Noise draws per observation, nu (default 10). */
  readonly nu?: number
  /** The key of the noise draws. */
  readonly key: Key
  /** `'free'` (default) adds the log normaliser c as a parameter; `'none'` leaves it out for a model that is normalised itself (c is 0). */
  readonly normaliser?: 'free' | 'none'
  /** The starting log normaliser (default 0). */
  readonly c0?: number
  /** The solver slot and the iteration limits of `newtonMle`. */
  readonly solver?: NewtonMleOptions['solver']
  readonly maxIterations?: number
}

/** The result of {@link noiseContrastiveEstimation} and {@link rankingNce}. */
export interface NceFit {
  /** The fitted parameters `[P]`. */
  readonly theta: Tensor
  /** The fitted log normaliser: the model's estimate of minus the log of its integral (0 for `normaliser: 'none'` and for the ranking variant). */
  readonly c: number
  /** The value of the objective at the fit. */
  readonly logLikelihood: number
  readonly converged: boolean
  readonly iterations: number
}

/** A noise-contrastive estimation set up and not yet solved: the objective, its start and how a maximiser reads. */
export interface NceProblem {
  /** The objective: the log likelihood of the discrimination. */
  readonly logLikelihood: (eta: Value) => Value
  /** The starting point: the parameters, and the log normaliser after them when it is free. */
  readonly eta0: TensorLike
  /**
   * The fit of a maximiser.
   *
   * @param result - The solver's result on the objective.
   * @returns The parameters, the log normaliser, the objective's value and whether the solver converged.
   */
  fit(result: NewtonMleResult): NceFit
}

/**
 * The problem of {@link noiseContrastiveEstimation}: the noise drawn and the objective built, for a solver to maximise.
 *
 * @param options - As for {@link noiseContrastiveEstimation}.
 * @returns The problem.
 * @throws OmaiError with code `value` when `nu` is not positive.
 * @index function The objective of noise-contrastive estimation, for any solver.
 * @example
 * ```ts
 * import { noiseContrastiveProblem } from 'omai-engine/stats'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { mul, neg, square } from 'omai-engine/tensor'
 * const logModel = (theta, x) => mul(neg(square(x)), mul(theta, 0.5))
 * const p = noiseContrastiveProblem({ data: [0.1, -0.2], logModel, theta0: [1], noise: normal(0, 2), key: key(0) })
 * p.eta0 // => [1, 0]
 * ```
 */
export function noiseContrastiveProblem(options: NceOptions): NceProblem {
  const { data, logModel, noise, key } = options
  const nu = options.nu ?? 10
  if (!(nu > 0)) throw new OmaiError('value', 'noiseContrastiveEstimation: nu must be positive')
  const x = asTensor(data)
  const n = x.shape[0] ?? 0
  const draws = noise.sample(key, [Math.max(1, Math.round(nu * n))])
  const theta0 = Array.from(toFlat(asTensor(options.theta0)))
  const p = theta0.length
  const free = (options.normaliser ?? 'free') === 'free'
  const offsetData = add(noise.logProb(x), Math.log(nu))
  const offsetNoise = add(noise.logProb(draws), Math.log(nu))
  const split = (eta: Value): { theta: Value; c: Value | number } =>
    free ? { theta: sliceAxis(eta, 0, 0, p), c: sliceAxis(eta, 0, p, p + 1) } : { theta: eta, c: 0 }
  const objective = (eta: Value): Value => {
    const { theta, c } = split(eta)
    const gData = sub(add(logModel(theta, x), c), offsetData)
    const gNoise = sub(add(logModel(theta, draws), c), offsetNoise)
    // log sigma(g) = -softplus(-g) for the observations and log (1 - sigma(g)) = -softplus(g) for the noise.
    return neg(add(sum(softplus(neg(gData))), sum(softplus(gNoise))))
  }
  const start = free ? [...theta0, options.c0 ?? 0] : theta0
  return {
    logLikelihood: objective,
    eta0: start,
    fit: (result) => {
      const eta = Array.from(toFlat(result.eta))
      return {
        theta: vec(Float64Array.from(eta.slice(0, p))),
        c: free ? (eta[p] ?? 0) : 0,
        logLikelihood: result.logLikelihood,
        converged: result.converged,
        iterations: result.iterations,
      }
    },
  }
}

/**
 * Noise-contrastive estimation: maximise the log-likelihood of the classifier that separates the observations from nu N
 * draws of `noise`, sum log sigma(G(x_i)) + sum log (1 - sigma(G(y_j))), with the logit G(x) = log p(x; theta) + c - log(nu
 * q(x)). The maximiser is consistent for theta and for the normaliser: c approaches -log of the integral of the model.
 *
 * @param options - `data`, `logModel`, `theta0`, `noise`, `nu`, `key`, `normaliser`, `solver`.
 * @returns The parameters, the log normaliser, the objective's value and whether the solver converged.
 * @throws OmaiError with code `value` when `nu` is not positive.
 * @index function Noise-contrastive estimation of an unnormalised density by logistic regression against noise.
 * @example
 * ```ts
 * import { noiseContrastiveEstimation } from 'omai-engine/stats'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { mul, neg, sum, square } from 'omai-engine/tensor'
 * // A zero-mean Gaussian with unknown precision t: log p = -t x^2 / 2 plus the free normaliser.
 * const logModel = (theta, x) => mul(neg(square(x)), mul(theta, 0.5))
 * const fit = noiseContrastiveEstimation({ data: [0.1, -0.2, 0.3, -0.1], logModel, theta0: [1], noise: normal(0, 2), key: key(0) })
 * fit.theta.shape // => [1]
 * ```
 */
export function noiseContrastiveEstimation(options: NceOptions): NceFit {
  return solveNce(noiseContrastiveProblem(options), options)
}

/** Options of {@link rankingNce}. */
export interface RankingNceOptions extends TraceTarget {
  /** The observations `[N]` or `[N, D]`. */
  readonly data: TensorLike
  /** The conditioning of each observation `[N, ...]`, passed to `logModel` (the same context scores the observation and its noise). */
  readonly context?: TensorLike
  /** The unnormalised log model at the rows of `x` given the matching rows of `context`, a differentiable vector `[N]`. */
  readonly logModel: (theta: Value, x: TensorLike, context?: TensorLike) => Value
  readonly theta0: TensorLike
  /** The noise distribution (it does not depend on the context). */
  readonly noise: Distribution
  /** Noise draws competing with each observation, K (default 5). */
  readonly k?: number
  readonly key: Key
  readonly solver?: NewtonMleOptions['solver']
  readonly maxIterations?: number
}

/**
 * The problem of {@link rankingNce}: the noise drawn and the objective built, for a solver to maximise.
 *
 * @param options - As for {@link rankingNce}.
 * @returns The problem.
 * @throws OmaiError with code `value` when k is not a positive integer, and `shape` when the context has a different number of rows.
 * @index function The objective of ranking noise-contrastive estimation, for any solver.
 * @example
 * ```ts
 * import { rankingNceProblem } from 'omai-engine/stats'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { mul, neg, square } from 'omai-engine/tensor'
 * const logModel = (theta, x) => mul(neg(square(x)), mul(theta, 0.5))
 * const p = rankingNceProblem({ data: [0.1, -0.2], logModel, theta0: [1], noise: normal(0, 2), key: key(0) })
 * p.eta0 // => [1]
 * ```
 */
export function rankingNceProblem(options: RankingNceOptions): NceProblem {
  const { data, context, logModel, noise, key } = options
  const k = options.k ?? 5
  if (!(Number.isInteger(k) && k >= 1)) throw new OmaiError('value', 'rankingNce: k must be a positive integer')
  const x = asTensor(data)
  const n = x.shape[0] ?? 0
  if (context !== undefined && (asTensor(context).shape[0] ?? 0) !== n)
    throw new OmaiError('shape', 'rankingNce: the context needs one row per observation')
  const draws = Array.from({ length: k }, (_, j) => noise.sample(foldIn(key, j), [n]))
  const noiseData = noise.logProb(x)
  const noiseDraws = draws.map((y) => noise.logProb(y))
  const objective = (theta: Value): Value => {
    const winner = sub(logModel(theta, x, context), noiseData)
    const rivals = draws.map((y, j) => sub(logModel(theta, y, context), noiseDraws[j] as Value))
    const scores = stack([winner, ...rivals], 1)
    return sum(sub(winner, logsumexp(scores, 1)))
  }
  return {
    logLikelihood: objective,
    eta0: options.theta0,
    fit: (result) => ({
      theta: result.eta,
      c: 0,
      logLikelihood: result.logLikelihood,
      converged: result.converged,
      iterations: result.iterations,
    }),
  }
}

/**
 * Ranking noise-contrastive estimation for a conditional model: each observation x_i with context c_i competes against K
 * noise draws in a softmax over the scores s(x) = log p(x | c_i; theta) - log q(x), and the objective is the sum over
 * observations of the log probability that the observation wins. The model's normaliser for each context cancels in the
 * softmax, so none is fitted.
 *
 * @param options - `data`, `context`, `logModel`, `theta0`, `noise`, `k`, `key`, `solver`.
 * @returns The parameters and the value of the objective.
 * @throws OmaiError with code `value` when k is not a positive integer, and `shape` when the context has a different number of rows.
 * @index function Ranking noise-contrastive estimation of a conditional model against K noise draws.
 * @example
 * ```ts
 * import { rankingNce } from 'omai-engine/stats'
 * import { normal } from 'omai-engine/dists'
 * import { key } from 'omai-engine/random'
 * import { mul, neg, square } from 'omai-engine/tensor'
 * const logModel = (theta, x) => mul(neg(square(x)), mul(theta, 0.5))
 * rankingNce({ data: [0.1, -0.2, 0.3], logModel, theta0: [1], noise: normal(0, 2), key: key(0) }).theta.shape // => [1]
 * ```
 */
export function rankingNce(options: RankingNceOptions): NceFit {
  return solveNce(rankingNceProblem(options), options)
}

// A problem maximised by the solver of the slot, on the caller's tape.
function solveNce(problem: NceProblem, options: NceOptions | RankingNceOptions): NceFit {
  const result = newtonMle(problem.logLikelihood, problem.eta0, {
    ...traceTarget(options),
    ...(options.solver === undefined ? {} : { solver: options.solver }),
    ...(options.maxIterations === undefined ? {} : { maxIterations: options.maxIterations }),
  })
  return problem.fit(result)
}
