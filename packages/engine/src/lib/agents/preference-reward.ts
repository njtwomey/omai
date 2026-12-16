/**
 * Reward learning from pairwise preferences: a linear Bradley-Terry reward model fitted to which of two trajectory
 * segments a rater preferred (logistic regression with no intercept on the difference of the segments' feature sums),
 * and the rules that choose the next pair to ask about: the pair the model is least sure of, the pair that adds most
 * information about the weights (a D-optimal score) and the pair that removes most posterior volume (Sadigh et al.
 * 2017).
 */

import { OmaiError } from '../base/index.ts'
import { cholesky, solve } from '../numerics/linalg/index.ts'
import { analyticObjective, newtonAt, type SmoothProblem, type SolverReached, smoothSolvers } from '../optim/index.ts'
import { type Key, key as makeKey, normal } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  add,
  eye,
  matmul,
  mean,
  mul,
  neg,
  sigmoid,
  softplus,
  sub,
  sum,
  tensor,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { runAlgorithm, type TraceTarget } from '../trace/index.ts'

/** Options of {@link preferenceRewardModel}. */
export interface PreferenceRewardOptions {
  /** The ridge penalty of the logistic fit, on the per-answer deviance (default 0.01, so every fit is well posed). */
  readonly alpha?: number
  /** How the objective is minimised: a value of `smoothSolvers.space` (default Newton with the exact Hessian). */
  readonly solver?: SpaceValue
}

/** A fitted linear Bradley-Terry reward model. */
export interface PreferenceModel {
  /** The reward weights: the reward of a state is `weights · features`. */
  readonly weights: readonly number[]
  readonly alpha: number
  /** The feature differences the model was fitted to (first segment minus second). */
  readonly differences: readonly (readonly number[])[]
  /** P(the first segment is preferred) for a feature difference: `sigmoid(weights · difference)`. */
  probability(difference: readonly number[]): number
  /** The reward the model assigns to a feature vector. */
  reward(features: readonly number[]): number
}

/** The estimator returned by {@link preferenceRewardModel}. */
export interface PreferenceRewardEstimator {
  readonly alpha: number
  /** The model before any answer: zero weights, which prefer neither segment. */
  prior(dimension: number): PreferenceModel
  /**
   * Fit to answered comparisons.
   *
   * @param differences - One row per answered pair: the first segment's summed features minus the second's.
   * @param preferred - 1 when the first segment was preferred, 0 when the second was.
   */
  fit(differences: readonly (readonly number[])[], preferred: readonly number[], options?: TraceTarget): PreferenceModel
}

const modelOf = (
  weights: readonly number[],
  alpha: number,
  differences: readonly (readonly number[])[],
): PreferenceModel => ({
  weights,
  alpha,
  differences,
  probability: (d) => 1 / (1 + Math.exp(-weights.reduce((acc, w, i) => acc + w * (d[i] ?? 0), 0))),
  reward: (f) => weights.reduce((acc, w, i) => acc + w * (f[i] ?? 0), 0),
})

/**
 * The objective of the preference model as a smooth problem for the solver slot: the penalised mean negative
 * log-likelihood `(1/n) sum_i [softplus(w . d_i) - y_i w . d_i] + alpha |w|^2 / 2` of the answers (`y_i` = 1 when the
 * first segment was preferred) with its exact gradient and Hessian, so Newton's method converges in a few iterations and
 * every other smooth solver minimises the same function.
 *
 * @param differences - One row per answered pair: the first segment's summed features minus the second's.
 * @param preferred - 1 when the first segment was preferred, 0 otherwise.
 * @param alpha - The ridge penalty (default 0.01).
 * @returns The objective over the weights and the start (zeros).
 * @concept reward-learning
 * @example
 * ```ts
 * import { preferenceProblem } from 'omai-engine/agents'
 * preferenceProblem([[1], [-1]], [1, 0]).x0.length // => 1
 * ```
 */
export function preferenceProblem(
  differences: readonly (readonly number[])[],
  preferred: readonly number[],
  alpha = 0.01,
): SmoothProblem {
  const n = differences.length
  const m = differences[0]?.length ?? 0
  const d = tensor(differences.map((row) => [...row]))
  const y = tensor(preferred.map((v) => [v]))
  const margins = (w: ArrayLike<number>): Value => matmul(d, tensor(Array.from(w, (x) => [x])))
  const penalty = (w: ArrayLike<number>): number => (alpha * Array.from(w).reduce((acc, x) => acc + x * x, 0)) / 2
  return {
    objective: analyticObjective({
      value: (w) => {
        const z = margins(w)
        return (toFlat(mean(sub(softplus(z), mul(y, z))))[0] ?? 0) + penalty(w)
      },
      gradient: (w) => {
        const residual = sub(sigmoid(margins(w)), y)
        const g = toFlat(mul(matmul(transpose(d), residual), 1 / n))
        return g.map((v, i) => v + alpha * (w[i] ?? 0))
      },
      hessian: (w) => {
        const p = sigmoid(margins(w))
        const curvature = mul(p, sub(1, p))
        const h = matmul(transpose(mul(d, curvature)), d)
        return toFlat(add(mul(h, 1 / n), mul(eye(m), alpha)))
      },
    }),
    x0: toFlat(zeros([m])),
  }
}

/**
 * A linear reward model from pairwise preferences (Bradley-Terry; Christiano et al. 2017 with a linear reward): the
 * rater prefers the first of two segments with probability `sigmoid(w · (phi_1 - phi_2))`, where `phi` is a segment's
 * summed state features, and `w` is fitted by ridge-penalised logistic regression without an intercept (the
 * {@link linearModel} binomial family, so the solver is its automatic choice). `prior` gives the zero-weight model for
 * the first round, before any answer; the ridge makes a fit finite even when every answer so far agrees.
 *
 * @param options - The penalty.
 * @returns The estimator.
 * @concept reward-learning
 * @index estimator Linear Bradley-Terry reward model fitted to pairwise preferences.
 * @reference Bradley and Terry (1952); Christiano, Leike, Brown, Martic, Legg and Amodei (2017), Deep reinforcement
 *   learning from human preferences.
 * @example
 * ```ts
 * import { preferenceRewardModel } from 'omai-engine/agents'
 * // The first segment is preferred when its feature is larger.
 * const model = preferenceRewardModel({ alpha: 0.01 }).fit([[2], [1], [-1], [-2]], [1, 1, 0, 0])
 * model.weights[0] > 0 && model.probability([3]) > 0.5 // => true
 * ```
 */
export function preferenceRewardModel(options: PreferenceRewardOptions = {}): PreferenceRewardEstimator {
  const alpha = options.alpha ?? 0.01
  const solver = options.solver ?? newtonAt(1e-10)
  if (!(alpha >= 0)) throw new OmaiError('value', 'preferenceRewardModel: alpha must be non-negative')
  return {
    alpha,
    prior: (dimension) => modelOf(toFlat(zeros([dimension])), alpha, []),
    fit: (differences, preferred, target = {}) => {
      if (differences.length === 0 || differences.length !== preferred.length) {
        throw new OmaiError('value', 'preferenceRewardModel: need one preference per difference, and at least one')
      }
      const problem = preferenceProblem(differences, preferred, alpha)
      const { tracer, policy, parent } = target
      const run = runAlgorithm(smoothSolvers.make(problem, solver, makeKey(0)), {
        maxSteps: 200,
        ...(tracer === undefined ? {} : { tracer }),
        ...(policy === undefined ? {} : { policy }),
        ...(parent === undefined ? {} : { parent }),
      })
      return modelOf(Array.from((run.state as SolverReached).x), alpha, differences)
    },
  }
}

/** How the next pair is chosen. */
export type QueryRule = 'uncertainty' | 'information' | 'volume'

/** Options of {@link selectQuery}. */
export interface SelectQueryOptions {
  /** The precision of the prior on the weights in the information matrix (default 1). */
  readonly prior?: number
  /** For `volume`: the key of the posterior samples (default `key(0)`). */
  readonly key?: Key
  /** For `volume`: the number of posterior samples (default 200). */
  readonly samples?: number
}

/** The information matrix `prior I + sum_i p_i (1 - p_i) d_i d_i'` of the answered differences at the model's weights. */
function information(model: PreferenceModel, answered: readonly (readonly number[])[], prior: number): Value {
  const base = mul(eye(model.weights.length), prior)
  if (answered.length === 0) return base
  const d = tensor(answered.map((row) => [...row]))
  const curvature = tensor(
    answered.map((row) => {
      const p = model.probability(row)
      return [p * (1 - p)]
    }),
  )
  return add(base, matmul(transpose(mul(d, curvature)), d))
}

/**
 * The pair to ask about next, among candidate pairs given by their feature differences, as the index of the candidate.
 * A candidate with identical features (a zero difference) tells nothing and is never chosen unless every one is.
 *
 * `uncertainty` picks the pair the model is least sure of, the largest `p (1 - p)`. `information` picks the largest
 * `p (1 - p) d' A^-1 d`, with `A` the Fisher information of the answered pairs (`prior I + sum p_i (1 - p_i) d_i d_i'`),
 * the gain in the log-determinant of the information (a D-optimal design). `volume` draws samples of the weights from
 * the Gaussian posterior at the model (covariance `A^-1`) and picks the pair whose answer would remove the most
 * volume in the worse case, the largest `min(sum_k sigmoid(-w_k . d), sum_k sigmoid(w_k . d))` (Sadigh, Dragan,
 * Sastry and Seshia 2017). Ties go to the earliest candidate.
 *
 * @param model - The fitted model.
 * @param candidates - Feature differences of the candidate pairs.
 * @param answered - Feature differences of the pairs already answered.
 * @param rule - The selection rule.
 * @param options - The prior precision and, for `volume`, the key and the number of samples.
 * @returns The index into `candidates`.
 * @throws OmaiError with code `value` when there are no candidates.
 * @concept reward-learning
 * @index function Next pair to ask a rater about: least sure, most informative or most volume removed.
 * @reference Sadigh, Dragan, Sastry and Seshia (2017), Active preference-based learning of reward functions.
 * @example
 * ```ts
 * import { preferenceRewardModel, selectQuery } from 'omai-engine/agents'
 * const model = preferenceRewardModel().fit([[3, 0], [-3, 0]], [1, 0])
 * // The model is sure about the first feature and knows nothing of the second.
 * selectQuery(model, [[3, 0], [0, 3]], [[3, 0], [-3, 0]], 'information') // => 1
 * ```
 */
export function selectQuery(
  model: PreferenceModel,
  candidates: readonly (readonly number[])[],
  answered: readonly (readonly number[])[],
  rule: QueryRule,
  options: SelectQueryOptions = {},
): number {
  if (candidates.length === 0) throw new OmaiError('value', 'selectQuery: no candidates')
  const prior = options.prior ?? 1
  const p = candidates.map((d) => model.probability(d))
  const blank = candidates.map((d) => d.every((x) => x === 0))
  let score: number[]
  if (rule === 'uncertainty') {
    score = p.map((q) => q * (1 - q))
  } else {
    const a = information(model, answered, prior)
    const c = tensor(candidates.map((d) => [...d]))
    if (rule === 'information') {
      const quad = toFlat(sum(mul(c, transpose(solve(a, transpose(c)))), 1))
      score = p.map((q, i) => q * (1 - q) * (quad[i] ?? 0))
    } else {
      // Posterior samples w_k = weights + L^-T z_k with A = L L', so that their covariance is A^-1.
      const draws = solve(
        transpose(cholesky(a)),
        normal(options.key ?? makeKey(0), [model.weights.length, options.samples ?? 200]),
      )
      const margins = add(matmul(c, draws), matmul(c, tensor(model.weights.map((w) => [w]))))
      const removedIfFirst = toFlat(sum(sigmoid(neg(margins)), 1))
      const removedIfSecond = toFlat(sum(sigmoid(margins), 1))
      score = removedIfFirst.map((v, i) => Math.min(v, removedIfSecond[i] ?? 0))
    }
  }
  let best = -1
  let bestScore = -Infinity
  for (const [i, s] of score.entries()) {
    if (blank[i] === true) continue
    if (s > bestScore + 1e-12) {
      best = i
      bestScore = s
    }
  }
  return Math.max(best, 0)
}
