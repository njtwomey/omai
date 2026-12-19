/**
 * Reward learning from pairwise preferences: a linear Bradley-Terry reward model fitted to which of two trajectory
 * segments a rater preferred (logistic regression with no intercept on the difference of the segments' feature sums),
 * and the rules that choose the next pair to ask about: the pair the model is least sure of, the pair that adds most
 * information about the weights (a D-optimal score) and the pair that removes most posterior volume (Sadigh et al.
 * 2017).
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { type LearnData, type ObservableEstimator, observable } from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { cholesky, solve } from '../numerics/linalg/index.ts'
import {
  analyticObjective,
  gradientContract,
  loggedSolverOf,
  newtonAt,
  type SmoothProblem,
  type SolverChannels,
  type SolverReached,
  smoothSolvers,
  solverChannels,
  solverConfigOf,
  solverContract,
} from '../optim/index.ts'
import { type Key, key as makeKey, normal } from '../random/index.ts'
import { dict, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  asTensor,
  eye,
  matmul,
  mean,
  mul,
  neg,
  reshape,
  sigmoid,
  softplus,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toArray,
  toFlat,
  toMatrix,
  toVector,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type ChannelTable, onceChannel, stepChannels, type TensorSteps, valueTypes } from '../trace/index.ts'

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

/** What a preference fit can report: the solver's channels and the weights at each step. */
export interface PreferenceFitChannels extends SolverChannels {
  /** The reward weights at the iterate. */
  readonly 'solver/weights': TensorSteps
  /** The gradient of the objective at the iterate. */
  readonly 'solver/grad': TensorSteps
}

/** What lies behind a preference's probability. */
export interface PreferencePredictChannels {
  /** The difference of the two segments' rewards, `weights · difference`, per query. */
  readonly 'query/margins': Tensor<'float64'>
}

const PREFERENCE_FIT: ChannelTable<PreferenceFitChannels> = {
  ...solverChannels,
  'solver/weights': stepChannels.float64('the reward weights', 'features'),
  'solver/grad': stepChannels.float64('the gradient of the objective at the reward weights', 'features'),
}

const PREFERENCE_PREDICT: ChannelTable<PreferencePredictChannels> = {
  'query/margins': onceChannel('the difference of the two rewards per query', valueTypes.float64(['queries'])),
}

/** The answers of a reward model's query. */
export interface PreferenceAnswers {
  /** P(the first segment is preferred) for each feature difference `[queries]`. */
  readonly probability: Tensor
}

/** The parameters of a fitted reward model. */
export type PreferenceParams = {
  readonly weights: number[]
  readonly alpha: number
  /** The feature differences the model was fitted to. */
  readonly differences: number[][]
}

/** The verbs of a fitted reward model: those of a {@link PreferenceModel}. */
export interface PreferenceVerbs extends PreferenceModel {
  readonly nFeaturesIn: number
}

/** The hyperparameters of {@link preferenceRewardModel}. */
export interface PreferenceRewardHyper {
  readonly alpha: number
  readonly solver: SpaceValue
}

/** The estimator returned by {@link preferenceRewardModel}. */
export type PreferenceRewardEstimator = ObservableEstimator<
  PreferenceRewardHyper,
  unknown,
  PreferenceParams,
  PreferenceVerbs,
  never,
  PreferenceAnswers,
  PreferenceFitChannels,
  PreferencePredictChannels
>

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
export function preferenceProblem(differences: TensorLike, preferred: TensorLike, alpha = 0.01): SmoothProblem {
  const preferredFlat = toVector(preferred, 'preferenceProblem')
  const differencesRows = toMatrix(differences, 'preferenceProblem')
  const n = differencesRows.length
  const m = differencesRows[0]?.length ?? 0
  const d = tensor(differencesRows.map((row) => [...row]))
  const y = tensor(preferredFlat.map((v) => [v]))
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

// The rows of a fit: one feature difference and one answer each.
function answersOf(data: LearnData): { differences: number[][]; preferred: number[] } {
  const differences = data.x === undefined ? [] : (toArray(asTensor(data.x)) as number[][])
  const preferred = data.y === undefined ? [] : (toArray(asTensor(data.y)) as number[])
  if (differences.length === 0 || differences.length !== preferred.length) {
    throw new OmaiError('value', 'preferenceRewardModel: need one preference per difference, and at least one')
  }
  return { differences, preferred }
}

/**
 * A linear reward model from pairwise preferences (Bradley-Terry; Christiano et al. 2017 with a linear reward): the
 * rater prefers the first of two segments with probability `sigmoid(w · (phi_1 - phi_2))`, where `phi` is a segment's
 * summed state features, and `w` is fitted by ridge-penalised logistic regression without an intercept, with the solver
 * as a slot (Newton by default). The data of a fit are one row per answered pair: `x` the first segment's summed
 * features minus the second's, `y` 1 when the first segment was preferred and 0 when the second was. The ridge makes a
 * fit finite even when every answer so far agrees. Before any answer, use {@link preferencePrior}.
 *
 * @param options - The penalty and the solver.
 * @returns The estimator.
 * @throws OmaiError with code `value` for a negative penalty, and at a fit without one preference per difference.
 * @concept reward-learning
 * @index estimator Linear Bradley-Terry reward model fitted to pairwise preferences.
 * @reference Bradley and Terry (1952); Christiano, Leike, Brown, Martic, Legg and Amodei (2017), Deep reinforcement
 *   learning from human preferences.
 * @example
 * ```ts
 * import { preferenceRewardModel } from 'omai-engine/agents'
 * // The first segment is preferred when its feature is larger.
 * const model = preferenceRewardModel({ alpha: 0.01 }).fit({ x: [[2], [1], [-1], [-2]], y: [1, 1, 0, 0] })
 * model.weights[0] > 0 && model.probability([3]) > 0.5 // => true
 * ```
 */
export function preferenceRewardModel(options: PreferenceRewardOptions = {}): PreferenceRewardEstimator {
  checkOptions('agents/preference-reward', options, { alpha: 'number', solver: 'any' })
  const defaults: PreferenceRewardHyper = {
    alpha: options.alpha ?? 0.01,
    solver: options.solver === undefined ? newtonAt(1e-10) : solverConfigOf(smoothSolvers, options.solver),
  }
  if (!(defaults.alpha >= 0)) throw new OmaiError('value', 'preferenceRewardModel: alpha must be non-negative')
  return observable<
    PreferenceRewardHyper,
    unknown,
    PreferenceParams,
    PreferenceVerbs,
    never,
    PreferenceAnswers,
    PreferenceFitChannels,
    PreferencePredictChannels
  >(
    {
      name: 'agents/preference-reward',
      kind: 'other',
      defaults,
      hyperSpace: (h) =>
        dict({
          alpha: real(0, Math.max(1, h.alpha), { default: h.alpha, description: 'the ridge penalty' }),
          solver: smoothSolvers.space,
        }),
      algorithm: (data, h) => {
        const { differences, preferred } = answersOf(data)
        const problem = preferenceProblem(differences, preferred, h.alpha)
        return loggedSolverOf<SmoothProblem, 'solver/weights' | 'solver/grad'>(
          smoothSolvers,
          problem,
          h.solver,
          makeKey(0),
          (x, ctx, reached) => {
            ctx.log('solver/weights', x)
            ctx.log('solver/grad', reached.grad)
          },
        )
      },
      // The solver's own quantities: the objective and the stationarity it stops on.
      contract: (_data, h) =>
        (h.solver as { readonly kind: string }).kind === 'gradient'
          ? { ...solverContract, ...gradientContract }
          : solverContract,
      maxSteps: () => 200,
      params: (s, data, h) => ({
        weights: Array.from((s as SolverReached).x),
        alpha: h.alpha,
        differences: answersOf(data).differences,
      }),
      channels: { fit: PREFERENCE_FIT, predict: PREFERENCE_PREDICT },
      chain: (p) => (x, step) => {
        const margins = step('query/margins', () => {
          const rows = asTensor(x) as Value
          return reshape(matmul(rows, tensor(p.weights.map((w) => [w]))), [rows.shape[0] ?? 0]) as Tensor<'float64'>
        })
        return {
          answers: { probability: step('probability', () => sigmoid(margins()) as Tensor) },
          channels: { 'query/margins': margins },
        }
      },
      verbs: (p) => ({ ...modelOf(p.weights, p.alpha, p.differences), nFeaturesIn: p.weights.length }),
    },
    defaults,
  )
}

/**
 * The reward model before any answer: zero weights, which prefer neither segment.
 *
 * @param dimension - The number of features.
 * @param options - The penalty the later fits use.
 * @returns The model.
 * @concept reward-learning
 * @example
 * ```ts
 * import { preferencePrior } from 'omai-engine/agents'
 * preferencePrior(3).probability([1, 2, 3]) // => 0.5
 * ```
 */
export function preferencePrior(dimension: number, options: PreferenceRewardOptions = {}): PreferenceModel {
  return modelOf(toFlat(zeros([dimension])), options.alpha ?? 0.01, [])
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
 * const model = preferenceRewardModel().fit({ x: [[3, 0], [-3, 0]], y: [1, 0] })
 * // The model is sure about the first feature and knows nothing of the second.
 * selectQuery(model, [[3, 0], [0, 3]], [[3, 0], [-3, 0]], 'information') // => 1
 * ```
 */
export function selectQuery(
  model: PreferenceModel,
  candidates: TensorLike,
  answered: TensorLike,
  rule: QueryRule,
  options: SelectQueryOptions = {},
): number {
  const answeredRows = toMatrix(answered, 'selectQuery')
  const candidatesRows = toMatrix(candidates, 'selectQuery')
  if (candidatesRows.length === 0) throw new OmaiError('value', 'selectQuery: no candidates')
  const prior = options.prior ?? 1
  const p = candidatesRows.map((d) => model.probability(d))
  const blank = candidatesRows.map((d) => d.every((x) => x === 0))
  let score: number[]
  if (rule === 'uncertainty') {
    score = p.map((q) => q * (1 - q))
  } else {
    const a = information(model, answeredRows, prior)
    const c = tensor(candidatesRows.map((d) => [...d]))
    if (rule === 'information') {
      const quad = toFlat(sum(mul(c, transpose(solve(a, transpose(c)))), 1))
      score = p.map((q, i) => q * (1 - q) * (quad[i] ?? 0))
    } else {
      // Posterior samples w_k = weights + L^-T z_k with A = L L', so that their covariance is A^-1.
      const draws = solve(
        transpose(cholesky(a)),
        normal(resolveKey(options, 'selectQuery'), [model.weights.length, options.samples ?? 200]),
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
