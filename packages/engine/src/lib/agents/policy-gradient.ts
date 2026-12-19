/**
 * On-policy policy-gradient agents, which move a parametrised policy along the gradient of expected return: REINFORCE
 * (Monte Carlo returns with a baseline), A2C (advantage actor-critic on short rollouts), TRPO (natural-gradient steps
 * inside a KL trust region) and PPO (clipped or KL-penalised surrogate objectives, as stable-baselines3 implements it),
 * also with forbidden actions masked out and with a recurrent memory (stable-baselines3-contrib's MaskablePPO and
 * RecurrentPPO).
 * The surrogate objectives, the adaptive KL rule and the TRPO step are exported on their own as well.
 */

import { grad, jvp, valueAndGrad } from '../autodiff/index.ts'
import { type Json, meanOf, OmaiError, range } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { GRU, LSTM, type Params } from '../nn/index.ts'
import { daxpy, dnrm2 } from '../numerics/linalg/index.ts'
import { cg } from '../numerics/sparse/index.ts'
import { adam, type ParamTree, rmsprop } from '../optim/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import {
  type Decision,
  discountedReturns,
  minibatchIndices,
  type ObservableAgent,
  observableAgent,
  type PerStep,
  type Transition,
} from '../rl/index.ts'
import { box } from '../space/index.ts'
import {
  add,
  asTensor,
  clip,
  concat,
  exp,
  item,
  mean,
  minimum,
  mul,
  primalOf,
  ravel,
  reshape,
  square,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  toVector,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  innerRunOptions,
  type MetricChannel,
  type RealSteps,
  runAlgorithm,
  type Steps,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import { actionCount, gradientStep, observationSize, rowsTensor, type Spaces, vectorTensor } from './_common.ts'
import {
  type ActorCritic,
  type ActorCriticParams,
  actionDistribution,
  actionMasks,
  actorCritic,
  explainedVariance,
  type PolicyActChannels,
  type PolicyAction,
  type PolicyDist,
  type PpoMinibatch,
  policyActChannels,
  policyKl,
  ppoEpochs,
  prepareRollout,
  type RolloutBatch,
  rowMinibatches,
  standardize,
} from './_on-policy.ts'
import {
  EPOCH_METRICS,
  initialState,
  KL_METRICS,
  METRICS,
  onPolicyAgent,
  type PolicyGradientLearnChannels,
  type PolicyGradientOptions,
  type PolicyGradientState,
  type PpoLearnChannels,
  policyLearnChannels,
  policyReport,
  ppoLearnChannels,
  ppoReport,
  valueLossOf,
  withClip,
} from './_on-policy-agent.ts'
import { checkRanges } from './_options.ts'

export type {
  ActionDistribution,
  ActorCriticOptions,
  ActorCriticParams,
  PolicyActChannels,
  PolicyAction,
} from './_on-policy.ts'
export type {
  PolicyGradientLearnChannels,
  PolicyGradientOptions,
  PolicyGradientState,
  PpoLearnChannels,
} from './_on-policy-agent.ts'

// ------------------------------------------------------------------------------------------------------ channels

/** What a learning step of {@link trpo} can report: the policy-gradient channels, the step's KL and its acceptance. */
export interface TrpoLearnChannels extends PolicyGradientLearnChannels {
  readonly 'learn/approx-kl': RealSteps
  readonly 'learn/line-search-success': CountSteps
}

const trpoLearnChannels: ChannelTable<TrpoLearnChannels> = {
  ...policyLearnChannels,
  'learn/approx-kl': stepChannels.real('KL divergence of the accepted step from the old policy'),
  'learn/line-search-success': stepChannels.integer('1 when the line search accepted a step, 0 otherwise'),
}

// ------------------------------------------------------------------------------------------------- objectives

/**
 * The clipped surrogate objective of PPO (Schulman et al. 2017), to be maximised:
 * `mean(min(r A, clip(r, 1 - eps, 1 + eps) A))` with probability ratios `r = exp(logProb - oldLogProb)` (the negative
 * of stable-baselines3's `policy_loss`).
 *
 * @param logProb - Log-probabilities of the actions under the current policy `[B]`.
 * @param oldLogProb - Log-probabilities under the behaviour policy `[B]`.
 * @param advantages - Advantage estimates `[B]`.
 * @param clipRange - The clipping parameter epsilon (default 0.2).
 * @returns The objective (a scalar value, differentiable in `logProb`).
 * @concept policy-gradient
 * @reference Schulman, Wolski, Dhariwal, Radford and Klimov (2017), Proximal policy optimization algorithms.
 * @example
 * ```ts
 * import { ppoClipObjective } from 'omai-engine/agents'
 * import { item } from 'omai-engine/tensor'
 * item(ppoClipObjective([0, 0], [0, 0], [1, 3])) // => 2
 * item(ppoClipObjective([Math.log(2)], [0], [1], 0.2)) // => 1.2
 * ```
 */
export function ppoClipObjective(
  logProb: TensorLike,
  oldLogProb: TensorLike,
  advantages: TensorLike,
  clipRange = 0.2,
): Value {
  const ratio = exp(sub(logProb, oldLogProb))
  return mean(minimum(mul(ratio, advantages), mul(clip(ratio, 1 - clipRange, 1 + clipRange), advantages)))
}

/**
 * The KL-penalised surrogate objective of PPO (Schulman et al. 2017, section 4), to be maximised:
 * `mean(r A) - beta mean(KL(old || new))`.
 *
 * @param logProb - Log-probabilities under the current policy `[B]`.
 * @param oldLogProb - Log-probabilities under the behaviour policy `[B]`.
 * @param advantages - Advantage estimates `[B]`.
 * @param kl - KL divergences from the behaviour policy to the current one per state `[B]`.
 * @param beta - The penalty coefficient.
 * @returns The objective.
 * @concept policy-gradient
 * @reference Schulman et al. (2017), Proximal policy optimization algorithms, section 4.
 * @example
 * ```ts
 * import { ppoKlObjective } from 'omai-engine/agents'
 * import { item } from 'omai-engine/tensor'
 * item(ppoKlObjective([0, 0], [0, 0], [1, 3], [0.5, 0.5], 2)) // => 1
 * ```
 */
export function ppoKlObjective(
  logProb: TensorLike,
  oldLogProb: TensorLike,
  advantages: TensorLike,
  kl: TensorLike,
  beta: number,
): Value {
  return sub(mean(mul(exp(sub(logProb, oldLogProb)), advantages)), mul(beta, mean(kl)))
}

/**
 * The adaptive penalty rule of KL-penalised PPO: halve `beta` when the measured KL is below `target / 1.5`, double it
 * above `1.5 target`, and keep it otherwise.
 *
 * @param beta - The current coefficient.
 * @param kl - The mean KL divergence measured after the update.
 * @param target - The target KL.
 * @returns The next coefficient.
 * @concept policy-gradient
 * @example
 * ```ts
 * import { adaptKlCoefficient } from 'omai-engine/agents'
 * [adaptKlCoefficient(1, 0.1, 0.01), adaptKlCoefficient(1, 0.001, 0.01), adaptKlCoefficient(1, 0.01, 0.01)] // => [2, 0.5, 1]
 * ```
 */
export function adaptKlCoefficient(beta: number, kl: number, target: number): number {
  if (kl < target / 1.5) return beta / 2
  if (kl > target * 1.5) return beta * 2
  return beta
}

/** Options of {@link trpoStep}. */
export interface TrpoStepOptions {
  /** The trust-region radius delta on the mean KL (default 0.01). */
  readonly maxKl?: number
  /** Damping added to the Fisher matrix, `F + damping I` (default 0.1, sb3-contrib's `cg_damping`). */
  readonly damping?: number
  /** Conjugate-gradient iterations (default 15, sb3-contrib's `cg_max_steps`). */
  readonly cgIterations?: number
}

/** The natural-gradient step of {@link trpoStep}. */
export interface TrpoStepResult {
  /** The search direction `x ~ (F + damping I)^{-1} g` from conjugate gradients. */
  readonly direction: number[]
  /** `x^T (F + damping I) x`. */
  readonly curvature: number
  /** The largest step along `x` within the quadratic trust region, `sqrt(2 delta / x^T F x)`. */
  readonly stepSize: number
  /** `stepSize * x`, the full step before the line search. */
  readonly step: number[]
  readonly iterations: number
  readonly residualNorm: number
}

/**
 * TRPO's natural-gradient step (Schulman et al. 2015, appendix C): solve `(F + damping I) x = g` by conjugate gradients
 * (numerics/sparse `cg`) using only Fisher-vector products, then scale `x` to the edge of the quadratic KL trust region
 * `1/2 s^T F s = delta`.
 *
 * @param fvp - The Fisher-vector product `v -> F v` (without damping).
 * @param gradient - The gradient `g` of the surrogate objective.
 * @param options - Trust-region radius, damping and iterations.
 * @returns The direction, its curvature, the step size and the full step.
 * @concept policy-gradient
 * @reference Schulman, Levine, Moritz, Jordan and Abbeel (2015), Trust region policy optimization.
 * @example
 * ```ts
 * import { trpoStep } from 'omai-engine/agents'
 * trpoStep((v) => v.map((x) => 4 * x), [2, 0], { maxKl: 0.5, damping: 0 }).step // => [0.5, 0]
 * ```
 */
export function trpoStep(
  fvp: (v: readonly number[]) => number[],
  gradient: readonly number[],
  options: TrpoStepOptions = {},
): TrpoStepResult {
  const n = gradient.length
  const damping = options.damping ?? 0.1
  const maxKl = options.maxKl ?? 0.01
  const product = (v: readonly number[]): number[] => {
    const fv = fvp(v)
    return fv.map((x, i) => x + damping * (v[i] ?? 0))
  }
  const solve = cg(
    {
      shape: [n, n],
      matvec: (x: Value) => vectorTensor(product(toFlat(x))),
      // The same product on plain arrays, which the conjugate gradient takes when the operator has it (no tensor per product).
      matvecKernel: (x: Float64Array): Float64Array => Float64Array.from(product(Array.from(x))),
    },
    vectorTensor(gradient),
    { rtol: 1e-12, atol: 1e-14, maxIterations: options.cgIterations ?? 15 },
  )
  const direction = toFlat(solve.x)
  const ax = product(direction)
  let curvature = 0
  for (const [i, x] of direction.entries()) curvature += x * (ax[i] ?? 0)
  const stepSize = curvature > 0 ? Math.sqrt((2 * maxKl) / curvature) : 0
  return {
    direction,
    curvature,
    stepSize,
    step: direction.map((x) => x * stepSize),
    iterations: solve.iterations,
    residualNorm: solve.residualNorm,
  }
}

// ------------------------------------------------------------------------------------------------------ REINFORCE

/** Options of {@link reinforce}. */
export interface ReinforceOptions extends PolicyGradientOptions {
  /** The baseline subtracted from returns (default `'value'`: a learned state-value function). */
  readonly baseline?: 'none' | 'average' | 'value'
  /** Step size of the running-average baseline (default 0.1). */
  readonly baselineRate?: number
  /** Weight each action by the return from its step on (default true) rather than the whole episode's return. */
  readonly rewardToGo?: boolean
  /** Standardise the weights (returns minus baseline) of each update (default false). */
  readonly normalizeReturns?: boolean
  /** Episodes per update (default 1). */
  readonly episodesPerUpdate?: number
  /** Learning rate of the value baseline (default 1e-2). */
  readonly valueLearningRate?: number
  /** Gradient steps on the value baseline per update (default 5). */
  readonly valueSteps?: number
}

/**
 * REINFORCE (Williams 1992): after every `episodesPerUpdate` episodes, one gradient step on
 * `-mean(log pi(a_t | s_t) (G_t - b_t))` with reward-to-go returns `G_t` (or the whole episode's return) and a baseline:
 * none, a running average of the returns, or a learned value function `V(s_t)` regressed on the returns (which also
 * bootstraps the return of a truncated episode from its final observation). Works with categorical policies for
 * discrete actions and Gaussian ones (optionally tanh-squashed) for box actions. Reports the policy and value losses,
 * the entropy and the explained variance.
 *
 * @param env - The environment's spaces (vector observations).
 * @param options - Network, optimiser, baseline and return options.
 * @returns The agent.
 * @concept policy-gradient
 * @reference Williams (1992), Simple statistical gradient-following algorithms for connectionist reinforcement learning.
 * @index agent REINFORCE policy gradient.
 * @example
 * ```ts
 * import { reinforce } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * reinforce(cartPole.create(), { hidden: [16], baseline: 'average' }).name // => 'reinforce'
 * ```
 */
export function reinforce<A extends PolicyAction = PolicyAction>(
  env: Spaces,
  options: ReinforceOptions = {},
): ObservableAgent<PolicyGradientState, readonly number[], A, PolicyGradientLearnChannels, PolicyActChannels> {
  checkOptions('reinforce', options, {
    baseline: ['none', 'average', 'value'],
    baselineRate: 'number',
    rewardToGo: 'boolean',
    normalizeReturns: 'boolean',
    episodesPerUpdate: 'number',
    valueLearningRate: 'number',
    valueSteps: 'number',
    learningRate: 'number',
    optimizer: 'any',
    gamma: 'number',
    entCoef: 'number',
    maxGradNorm: 'number',
    hidden: 'any',
    valueHidden: 'any',
    activation: [
      'relu',
      'relu6',
      'leakyRelu',
      'elu',
      'celu',
      'selu',
      'gelu',
      'geluTanh',
      'silu',
      'mish',
      'softplus',
      'softsign',
      'tanh',
      'sigmoid',
      'logsigmoid',
      'hardtanh',
      'hardsigmoid',
      'hardswish',
      'tanhshrink',
      'identity',
    ],
    logStdInit: 'number',
    stateDependentStd: 'boolean',
    squash: 'boolean',
    key: 'any',
    actionMask: 'any',
  })
  const net = actorCritic(env, options, 'reinforce')
  checkRanges('reinforce', options, { gamma: 'discount', learningRate: 'nonnegative' })
  const gamma = options.gamma ?? 0.99
  const baseline = options.baseline ?? 'value'
  const rate = options.baselineRate ?? 0.1
  const rewardToGo = options.rewardToGo ?? true
  const perUpdate = options.episodesPerUpdate ?? 1
  const entCoef = options.entCoef ?? 0
  const opt = withClip(options.optimizer ?? adam({ learningRate: options.learningRate ?? 5e-3 }), options.maxGradNorm)
  const valueOpt = adam({ learningRate: options.valueLearningRate ?? 1e-2 })
  const valueSteps = options.valueSteps ?? 5
  const d = net.observationSize

  const update = (s: PolicyGradientState): PolicyGradientState => {
    const steps = s.pending
    const obs = rowsTensor(
      steps.map((t) => t.observation),
      d,
    )
    const values = baseline === 'value' ? toFlat(net.value(s.params.value, obs)) : []
    // Returns per episode, bootstrapping truncated episodes from the value of their final observation.
    const returns: number[] = []
    let start = 0
    for (const [i, t] of steps.entries()) {
      if (!(t.terminated || t.truncated) && i < steps.length - 1) continue
      const episode = steps.slice(start, i + 1)
      const bootstrap =
        baseline === 'value' && t.truncated && !t.terminated
          ? item(net.value(s.params.value, rowsTensor([t.nextObservation], d)))
          : 0
      const g = discountedReturns(
        episode.map((e) => e.reward),
        gamma,
        { bootstrap },
      )
      for (const v of rewardToGo ? g : g.map(() => g[0] ?? 0)) returns.push(v)
      start = i + 1
    }
    const b =
      baseline === 'value'
        ? values
        : baseline === 'average'
          ? returns.map(() => (s.updates === 0 ? meanOf(returns) : s.baseline))
          : returns.map(() => 0)
    const raw = returns.map((g, i) => g - (b[i] ?? 0))
    const weights = vectorTensor(options.normalizeReturns === true ? standardize(raw) : raw)
    const actions = net.actions(steps.map((t) => t.action))
    let entropy = 0
    const policyLoss = (p: ParamTree): Value => {
      const head = net.head(net.dist(p as Params, obs))
      const ent = mean(head.entropy())
      entropy = item(primalOf(ent))
      return sub(mul(-1, mean(mul(head.logProb(actions), weights))), mul(entCoef, ent))
    }
    const step = gradientStep(policyLoss, s.params.policy, opt, s.optState)
    let value = s.params.value
    let valueOptState = s.valueOptState
    let valueLoss = 0
    if (baseline === 'value') {
      const targets = vectorTensor(returns)
      for (let i = 0; i < valueSteps; i++) {
        const v = gradientStep(valueLossOf(net, obs, targets), value, valueOpt, valueOptState)
        value = v.params as Params
        valueOptState = v.optState
        valueLoss = v.loss
      }
    }
    return {
      ...s,
      params: { ...s.params, policy: step.params as Params, value },
      optState: step.optState,
      valueOptState,
      baseline:
        baseline === 'average'
          ? s.updates === 0
            ? meanOf(returns)
            : s.baseline + rate * (meanOf(returns) - s.baseline)
          : 0,
      stats: {
        policyLoss: step.loss,
        valueLoss,
        entropy,
        explainedVariance: baseline === 'value' ? explainedVariance(values, returns) : 0,
      },
    }
  }

  return onPolicyAgent<A, PolicyGradientLearnChannels>(
    'reinforce',
    {
      hidden: [...(options.hidden ?? [64, 64])],
      gamma,
      baseline,
      rewardToGo,
      normalizeReturns: options.normalizeReturns ?? false,
      episodesPerUpdate: perUpdate,
    } as Json,
    METRICS,
    net,
    () => initialState(net, opt.init(net.params.policy), valueOpt.init(net.params.value)),
    (s, t) => (t.terminated || t.truncated) && s.episodes % perUpdate === 0,
    update,
    policyLearnChannels,
    policyReport,
  )
}

// ------------------------------------------------------------------------------------------------------------ A2C

/** Options of {@link a2c}. */
export interface A2cOptions extends PolicyGradientOptions {
  /** Steps per rollout (default 5). */
  readonly nSteps?: number
  /** `'nstep'` bootstrapped returns over the rollout (default, stable-baselines3's `gae_lambda = 1`) or `'gae'`. */
  readonly advantages?: 'nstep' | 'gae'
  /** The GAE lambda when `advantages` is `'gae'` (default 0.95). */
  readonly gaeLambda?: number
  /** The value loss coefficient (default 0.5). */
  readonly vfCoef?: number
  readonly normalizeAdvantage?: boolean
}

/**
 * Advantage actor-critic (A2C, the synchronous form of Mnih et al. 2016's A3C, as in stable-baselines3): every
 * `nSteps` steps one gradient step on the rollout with `policy loss + vfCoef value loss - entCoef entropy`, advantages
 * from n-step returns (or GAE) bootstrapped by the value network (including truncated steps, from their final
 * observations), RMSprop (alpha 0.99, eps 1e-5) and gradient clipping at norm 0.5 by default.
 *
 * @param env - The environment's spaces.
 * @param options - Network, optimiser, rollout length and loss coefficients.
 * @returns The agent.
 * @concept actor-critic
 * @reference Mnih et al. (2016), Asynchronous methods for deep reinforcement learning.
 * @index agent Advantage actor-critic (A2C).
 * @example
 * ```ts
 * import { a2c } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * a2c(cartPole.create(), { nSteps: 8 }).config // => { hidden: [64, 64], gamma: 0.99, nSteps: 8, gaeLambda: 1, entCoef: 0, vfCoef: 0.5 }
 * ```
 */
export function a2c<A extends PolicyAction = PolicyAction>(
  env: Spaces,
  options: A2cOptions = {},
): ObservableAgent<PolicyGradientState, readonly number[], A, PolicyGradientLearnChannels, PolicyActChannels> {
  checkOptions('a2c', options, {
    nSteps: 'number',
    advantages: ['nstep', 'gae'],
    gaeLambda: 'number',
    vfCoef: 'number',
    normalizeAdvantage: 'boolean',
    learningRate: 'number',
    optimizer: 'any',
    gamma: 'number',
    entCoef: 'number',
    maxGradNorm: 'number',
    hidden: 'any',
    valueHidden: 'any',
    activation: [
      'relu',
      'relu6',
      'leakyRelu',
      'elu',
      'celu',
      'selu',
      'gelu',
      'geluTanh',
      'silu',
      'mish',
      'softplus',
      'softsign',
      'tanh',
      'sigmoid',
      'logsigmoid',
      'hardtanh',
      'hardsigmoid',
      'hardswish',
      'tanhshrink',
      'identity',
    ],
    logStdInit: 'number',
    stateDependentStd: 'boolean',
    squash: 'boolean',
    key: 'any',
    actionMask: 'any',
  })
  const net = actorCritic(env, options, 'a2c')
  checkRanges('a2c', options, { gamma: 'discount', learningRate: 'nonnegative' })
  const gamma = options.gamma ?? 0.99
  const nSteps = options.nSteps ?? 5
  const lambda = options.advantages === 'gae' ? (options.gaeLambda ?? 0.95) : 1
  const entCoef = options.entCoef ?? 0
  const vfCoef = options.vfCoef ?? 0.5
  const opt = withClip(
    options.optimizer ?? rmsprop({ learningRate: options.learningRate ?? 7e-4, decay: 0.99, eps: 1e-5 }),
    options.maxGradNorm ?? 0.5,
  )
  const d = net.observationSize
  const update = (s: PolicyGradientState): PolicyGradientState => {
    const batch = prepareRollout(net, s.params, s.pending, gamma, lambda)
    const obs = rowsTensor(batch.observations, d)
    const actions = net.actions(batch.actions)
    const adv = batch.reward.advantages
    const advT = vectorTensor(options.normalizeAdvantage === true ? standardize(adv) : adv)
    const returns = vectorTensor(batch.reward.returns)
    const aux = { policyLoss: 0, valueLoss: 0, entropy: 0 }
    const loss = (p: ParamTree): Value => {
      const q = p as ActorCriticParams
      const head = net.head(net.dist(q.policy, obs))
      const pl = mul(-1, mean(mul(head.logProb(actions), advT)))
      const vl = mean(square(sub(returns, net.value(q.value, obs))))
      const ent = mean(head.entropy())
      aux.policyLoss = item(primalOf(pl))
      aux.valueLoss = item(primalOf(vl))
      aux.entropy = item(primalOf(ent))
      return sub(add(pl, mul(vfCoef, vl)), mul(entCoef, ent))
    }
    const step = gradientStep(loss, s.params, opt, s.optState)
    return {
      ...s,
      params: step.params as ActorCriticParams,
      optState: step.optState,
      stats: { ...aux, explainedVariance: explainedVariance(batch.reward.values, batch.reward.returns) },
    }
  }
  return onPolicyAgent<A, PolicyGradientLearnChannels>(
    'a2c',
    { hidden: [...(options.hidden ?? [64, 64])], gamma, nSteps, gaeLambda: lambda, entCoef, vfCoef } as Json,
    METRICS,
    net,
    () => initialState(net, opt.init(net.params), null),
    (s) => s.pending.length >= nSteps,
    update,
    policyLearnChannels,
    policyReport,
  )
}

/** Options of {@link trpoLineSearch}. */
export interface TrpoLineSearchOptions {
  /** The surrogate objective to improve, as a function of the parameters. */
  readonly surrogate: (theta: readonly number[]) => number
  /** The mean KL divergence from the old policy at the parameters. */
  readonly kl: (theta: readonly number[]) => number
  /** The trust-region radius: a trial is accepted only with KL strictly below it. */
  readonly maxKl: number
  /** The backtracking factor (default 0.8): trial i takes the fraction `shrink^i` of the step. */
  readonly shrink?: number
  /** The number of trials (default 10). */
  readonly maxSteps?: number
  /** The surrogate at `theta` when the caller has it already, which saves one evaluation. */
  readonly baseline?: number
}

/** One trial of {@link trpoLineSearch}. */
export interface TrpoLineSearchTrial {
  /** The fraction of the full step. */
  readonly fraction: number
  readonly kl: number
  /** The surrogate at the trial minus the surrogate at `theta`. */
  readonly improvement: number
  readonly accepted: boolean
}

/** The outcome of {@link trpoLineSearch}. */
export interface TrpoLineSearchResult {
  /** The accepted parameters, or `theta` itself when no trial was accepted. */
  readonly theta: number[]
  /** The accepted fraction of the step (0 when none was). */
  readonly fraction: number
  readonly accepted: boolean
  /** Every trial made, in order, the last of them the accepted one when there is one. */
  readonly trials: TrpoLineSearchTrial[]
}

/**
 * TRPO's backtracking line search (Schulman et al. 2015, appendix C): try the full step `theta + step`, then
 * fractions `shrink^i` of it, and accept the first trial whose KL from the old policy is strictly below `maxKl` and
 * whose surrogate is higher than at `theta`. Every trial is returned, so a figure can show the rejected steps; when
 * none is accepted the parameters are kept. This is the search the {@link trpo} agent runs.
 *
 * @param theta - The old parameters.
 * @param step - The full step, usually {@link trpoStep}'s `step`.
 * @param options - The surrogate, the KL, the radius, the backtracking factor and the number of trials.
 * @returns The accepted parameters, their fraction of the step and the trials.
 * @concept policy-gradient
 * @index function TRPO's backtracking line search with every trial returned.
 * @reference Schulman, Levine, Moritz, Jordan and Abbeel (2015), Trust region policy optimization.
 * @example
 * ```ts
 * import { trpoLineSearch } from 'omai-engine/agents'
 * // Maximise -x^2 from x = 1 with a step that overshoots to -2, under KL = x^2 / 2 from the old point.
 * const r = trpoLineSearch([1], [-3], {
 *   surrogate: ([x]) => -((x ?? 0) ** 2),
 *   kl: ([x]) => (((x ?? 0) - 1) ** 2) / 2,
 *   maxKl: 2,
 *   shrink: 0.5,
 * })
 * [r.fraction, r.theta[0], r.trials.map((t) => t.accepted)] // => [0.5, -0.5, [false, true]]
 * ```
 */
export function trpoLineSearch(
  theta: TensorLike,
  step: TensorLike,
  options: TrpoLineSearchOptions,
): TrpoLineSearchResult {
  const stepFlat = toVector(step, 'trpoLineSearch')
  const thetaFlat = toVector(theta, 'trpoLineSearch')
  const shrink = options.shrink ?? 0.8
  const maxSteps = options.maxSteps ?? 10
  const start = Array.from(thetaFlat)
  const base = options.baseline ?? options.surrogate(start)
  const trials: TrpoLineSearchTrial[] = []
  for (let i = 0; i < maxSteps; i++) {
    const fraction = shrink ** i
    const candidate = Array.from(daxpy(fraction, stepFlat, start))
    const kl = options.kl(candidate)
    const improvement = options.surrogate(candidate) - base
    const accepted = kl < options.maxKl && improvement > 0
    trials.push({ fraction, kl, improvement, accepted })
    if (accepted) return { theta: candidate, fraction, accepted, trials }
  }
  return { theta: start, fraction: 0, accepted: false, trials }
}

// The statistics of one trial of the line search, written by its run under the step.
const LINE_SEARCH_METRICS = {
  fraction: { description: 'the fraction of the full step the trial takes' },
  kl: { description: 'the mean KL of the trial from the old policy' },
  improvement: { description: 'the change of the surrogate from the old policy', direction: 'higher' as const },
  accepted: { description: 'whether the trial was accepted (1) or not (0)' },
}

// Inside a step that names its run (an agent base's session), the trials of a line search as a run of their own under
// it, one step per trial; elsewhere nothing.
function lineSearchRun(search: TrpoLineSearchResult, k: Key): void {
  const parent = innerRunOptions()
  const n = search.trials.length
  if (parent.parent === undefined || n === 0) return
  const algorithm: Algorithm<number, string> = {
    name: 'trpoLineSearch',
    config: { trials: n } as Json,
    schema: channels({ metrics: LINE_SEARCH_METRICS }),
    init: () => 0,
    step: (i) => i + 1,
    done: (i) => (i < n ? undefined : search.accepted ? 'converged' : 'completed'),
    reason: (_i, _t, status) =>
      status === 'converged'
        ? `the trial at fraction ${search.fraction} kept the KL in the region and improved the surrogate`
        : status === 'completed'
          ? `none of the ${n} trials was accepted`
          : undefined,
    observe: (i) => {
      const t = search.trials[i - 1]
      if (t === undefined) return { metrics: {} }
      return { metrics: { fraction: t.fraction, kl: t.kl, improvement: t.improvement, accepted: t.accepted ? 1 : 0 } }
    },
  }
  runAlgorithm(algorithm, { key: k, maxSteps: n, ...parent })
}

// ----------------------------------------------------------------------------------------------------------- TRPO

/** Options of {@link trpo}. */
export interface TrpoOptions extends PolicyGradientOptions, TrpoStepOptions {
  /** Steps per rollout (default 512; sb3-contrib uses 2048). */
  readonly nSteps?: number
  readonly gaeLambda?: number
  /** Minibatch size of the value regression (default 128). */
  readonly batchSize?: number
  /** Epochs of value regression per update (default 10, sb3-contrib's `n_critic_updates`). */
  readonly criticUpdates?: number
  /** Backtracking factor of the line search (default 0.8). */
  readonly lineSearchShrink?: number
  /** Line-search trials (default 10). */
  readonly lineSearchSteps?: number
  readonly normalizeAdvantage?: boolean
}

/**
 * Trust region policy optimisation (Schulman et al. 2015, as sb3-contrib's TRPO): every `nSteps` steps, the natural
 * gradient of the importance-weighted surrogate `mean(r A)` by conjugate gradients on Fisher-vector products (the
 * Hessian of the mean KL, by forward-over-reverse differentiation), scaled to the trust region `KL <= maxKl`, then a
 * backtracking line search that accepts the first step with `KL < maxKl` and an improved surrogate (else the policy is
 * kept); the value network is regressed separately with Adam (`learningRate`, default 1e-3) for `criticUpdates`
 * epochs. Reports the line-search outcome besides the usual losses.
 *
 * @param env - The environment's spaces.
 * @param options - Network, trust region, conjugate gradients, line search and critic options.
 * @returns The agent.
 * @concept policy-gradient
 * @reference Schulman, Levine, Moritz, Jordan and Abbeel (2015), Trust region policy optimization.
 * @index agent Trust region policy optimisation.
 * @example
 * ```ts
 * import { trpo } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * trpo(cartPole.create(), { maxKl: 0.02 }).name // => 'trpo'
 * ```
 */
export function trpo<A extends PolicyAction = PolicyAction>(
  env: Spaces,
  options: TrpoOptions = {},
): ObservableAgent<PolicyGradientState, readonly number[], A, TrpoLearnChannels, PolicyActChannels> {
  checkOptions('trpo', options, {
    nSteps: 'number',
    gaeLambda: 'number',
    batchSize: 'number',
    criticUpdates: 'number',
    lineSearchShrink: 'number',
    lineSearchSteps: 'number',
    normalizeAdvantage: 'boolean',
    learningRate: 'number',
    optimizer: 'any',
    gamma: 'number',
    entCoef: 'number',
    maxGradNorm: 'number',
    hidden: 'any',
    valueHidden: 'any',
    activation: [
      'relu',
      'relu6',
      'leakyRelu',
      'elu',
      'celu',
      'selu',
      'gelu',
      'geluTanh',
      'silu',
      'mish',
      'softplus',
      'softsign',
      'tanh',
      'sigmoid',
      'logsigmoid',
      'hardtanh',
      'hardsigmoid',
      'hardswish',
      'tanhshrink',
      'identity',
    ],
    logStdInit: 'number',
    stateDependentStd: 'boolean',
    squash: 'boolean',
    key: 'any',
    actionMask: 'any',
    maxKl: 'number',
    damping: 'number',
    cgIterations: 'number',
  })
  const net = actorCritic(env, options, 'trpo')
  checkRanges('trpo', options, { gamma: 'discount', learningRate: 'nonnegative' })
  const gamma = options.gamma ?? 0.99
  const lambda = options.gaeLambda ?? 0.95
  const nSteps = options.nSteps ?? 512
  const maxKl = options.maxKl ?? 0.01
  const shrink = options.lineSearchShrink ?? 0.8
  const trials = options.lineSearchSteps ?? 10
  const batchSize = options.batchSize ?? 128
  const criticUpdates = options.criticUpdates ?? 10
  const valueOpt = withClip(
    options.optimizer ?? adam({ learningRate: options.learningRate ?? 1e-3 }),
    options.maxGradNorm,
  )
  const d = net.observationSize
  const update = (s: PolicyGradientState, k: Key): PolicyGradientState => {
    const batch = prepareRollout(net, s.params, s.pending, gamma, lambda)
    const obs = rowsTensor(batch.observations, d)
    const actions = net.actions(batch.actions)
    const oldLogProb = vectorTensor(batch.logProbs)
    const adv = batch.reward.advantages
    const advT = vectorTensor((options.normalizeAdvantage ?? true) ? standardize(adv) : adv)
    const surrogate = (p: Params): Value =>
      mean(mul(exp(sub(net.head(net.dist(p, obs)).logProb(actions), oldLogProb)), advT))
    const meanKl = (p: Params): Value => mean(policyKl(batch.oldDist, net.dist(p, obs)))
    const policy = s.params.policy
    const { value: l0, grad: g } = valueAndGrad(surrogate)(policy)
    const { flat: theta, unravel } = ravel(policy)
    const gradKl = grad(meanKl)
    const fvp = (v: readonly number[]): number[] => Array.from(ravel(jvp(gradKl, policy, unravel(v)).tangent).flat)
    const gFlat = ravel(g).flat
    const base = item(l0)
    let next = policy
    let accepted = 0
    let kl = 0
    let objective = base
    if (dnrm2(gFlat) > 0) {
      const { step } = trpoStep(fvp, Array.from(gFlat), options)
      const search = trpoLineSearch(theta, step, {
        surrogate: (x) => item(surrogate(unravel(x))),
        kl: (x) => item(meanKl(unravel(x))),
        maxKl,
        shrink,
        maxSteps: trials,
        baseline: base,
      })
      lineSearchRun(search, foldIn(k, 0x6c73))
      const last = search.trials[search.trials.length - 1]
      if (search.accepted && last !== undefined) {
        next = unravel(search.theta)
        accepted = 1
        kl = last.kl
        objective = base + last.improvement
      }
    }
    // Value regression on the lambda-returns, in minibatch epochs.
    let value = s.params.value
    let valueOptState = s.valueOptState
    let valueLoss = 0
    for (let epoch = 0; epoch < criticUpdates; epoch++) {
      for (const idx of minibatchIndices(batch.observations.length, batchSize, foldIn(k, epoch))) {
        const o = rowsTensor(
          idx.map((i) => batch.observations[i] ?? []),
          d,
        )
        const y = vectorTensor(idx.map((i) => batch.reward.returns[i] ?? 0))
        const v = gradientStep(valueLossOf(net, o, y), value, valueOpt, valueOptState)
        value = v.params as Params
        valueOptState = v.optState
        valueLoss = v.loss
      }
    }
    return {
      ...s,
      params: { ...s.params, policy: next, value },
      valueOptState,
      stats: {
        policyLoss: -objective,
        valueLoss,
        entropy: item(mean(net.head(net.dist(next, obs)).entropy())),
        approxKl: kl,
        lineSearchSuccess: accepted,
        explainedVariance: explainedVariance(batch.reward.values, batch.reward.returns),
      },
    }
  }
  return onPolicyAgent<A, TrpoLearnChannels>(
    'trpo',
    { hidden: [...(options.hidden ?? [64, 64])], gamma, gaeLambda: lambda, nSteps, maxKl } as Json,
    {
      ...METRICS,
      ...KL_METRICS,
      lineSearchSuccess: { description: 'whether the line search accepted a step (1) or not (0)' },
    },
    net,
    () => initialState(net, null, valueOpt.init(net.params.value)),
    (s) => s.pending.length >= nSteps,
    update,
    trpoLearnChannels,
    (s) => ({
      ...policyReport(s),
      'learn/approx-kl': () => s.stats['approxKl'] ?? 0,
      'learn/line-search-success': () => s.stats['lineSearchSuccess'] ?? 0,
    }),
  )
}

// ------------------------------------------------------------------------------------------------------------ PPO

/** Options of {@link ppo}. */
export interface PpoOptions extends PolicyGradientOptions {
  /** Steps per rollout (default 256; stable-baselines3 uses 2048). */
  readonly nSteps?: number
  /** Minibatch size (default 64). */
  readonly batchSize?: number
  /** Epochs over each rollout (default 10). */
  readonly nEpochs?: number
  readonly gaeLambda?: number
  /** `'clip'` (the clipped surrogate, default) or `'kl'` (the adaptive KL penalty). */
  readonly objective?: 'clip' | 'kl'
  readonly clipRange?: number
  /** Clip value predictions to within this distance of their old values (default none). */
  readonly clipRangeVf?: number
  readonly vfCoef?: number
  /** Standardise advantages per minibatch (default true). */
  readonly normalizeAdvantage?: boolean
  /** Stop the epochs of an update once the approximate KL exceeds 1.5 times this (default none). */
  readonly targetKl?: number
  /** The KL target of the penalty variant (default 0.01). */
  readonly klTarget?: number
  /** The initial penalty coefficient of the penalty variant (default 1). */
  readonly klCoef?: number
  /** Anneal the learning rate linearly to zero over `totalSteps` environment steps (default false). */
  readonly annealLearningRate?: boolean
  readonly totalSteps?: number
}

/**
 * Proximal policy optimisation (Schulman et al. 2017) as stable-baselines3 implements it, with its defaults scaled
 * down for small problems: every `nSteps` steps, `nEpochs` epochs over shuffled minibatches of the rollout, maximising
 * the clipped surrogate ({@link ppoClipObjective}) or the KL-penalised one ({@link ppoKlObjective}, with
 * {@link adaptKlCoefficient} after each update), with GAE advantages standardised per minibatch, an optionally
 * clipped value loss, an entropy bonus, gradient clipping at norm 0.5, optional target-KL early stopping and linear
 * learning-rate annealing. Truncated steps bootstrap from the value of their final observation. Reports the policy
 * and value losses, entropy, approximate KL, clip fraction and explained variance.
 *
 * @param env - The environment's spaces.
 * @param options - Network, optimiser, rollout, objective and regularisation options.
 * @returns The agent.
 * @concept policy-gradient
 * @reference Schulman et al. (2017), Proximal policy optimization algorithms.
 * @index agent Proximal policy optimisation; REINFORCE, A2C and TRPO beside it.
 * @example
 * ```ts
 * import { ppo } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * ppo(cartPole.create(), { objective: 'kl' }).name // => 'ppo'
 * ```
 */
export function ppo<A extends PolicyAction = PolicyAction>(
  env: Spaces,
  options: PpoOptions = {},
): ObservableAgent<PolicyGradientState, readonly number[], A, PpoLearnChannels, PolicyActChannels> {
  checkOptions('ppo', options, {
    nSteps: 'number',
    batchSize: 'number',
    nEpochs: 'number',
    gaeLambda: 'number',
    objective: ['clip', 'kl'],
    clipRange: 'number',
    clipRangeVf: 'number',
    vfCoef: 'number',
    normalizeAdvantage: 'boolean',
    targetKl: 'number',
    klTarget: 'number',
    klCoef: 'number',
    annealLearningRate: 'boolean',
    totalSteps: 'number',
    learningRate: 'number',
    optimizer: 'any',
    gamma: 'number',
    entCoef: 'number',
    maxGradNorm: 'number',
    hidden: 'any',
    valueHidden: 'any',
    activation: [
      'relu',
      'relu6',
      'leakyRelu',
      'elu',
      'celu',
      'selu',
      'gelu',
      'geluTanh',
      'silu',
      'mish',
      'softplus',
      'softsign',
      'tanh',
      'sigmoid',
      'logsigmoid',
      'hardtanh',
      'hardsigmoid',
      'hardswish',
      'tanhshrink',
      'identity',
    ],
    logStdInit: 'number',
    stateDependentStd: 'boolean',
    squash: 'boolean',
    key: 'any',
    actionMask: 'any',
  })
  return ppoAgent<A, Record<never, never>>(env, options, 'ppo')
}

/** Options of {@link maskablePpo}. */
export interface MaskablePpoOptions extends PpoOptions {
  /** The actions each observation allows (see {@link ActorCriticOptions.actionMask}). */
  readonly actionMask: (observation: readonly number[]) => ArrayLike<number | boolean>
}

/** What lies behind an action of {@link maskablePpo}: a policy agent's channels and the actions that were allowed. */
export interface MaskablePpoActChannels extends PolicyActChannels {
  readonly 'act/mask': TensorSteps
}

/**
 * PPO with invalid action masking (Huang and Ontanon 2022; stable-baselines3-contrib's MaskablePPO): a forbidden action
 * has probability exactly zero when acting and when updating, so no experience is spent finding out that it does nothing
 * and the policy's gradient is over the allowed actions. Otherwise it is {@link ppo}; it also reports the mask behind
 * each action. The mask is read off the observation: for Taxi seen as one-hot vectors (`oneHotObservation`) it is
 * `(o) => taxiActionMask(o.indexOf(1))`.
 *
 * @param env - The environment's spaces (discrete actions).
 * @param options - The mask, and PPO's options.
 * @returns The agent.
 * @throws OmaiError with code `value` for actions that are not discrete, or an observation that allows none.
 * @concept policy-gradient
 * @reference Huang and Ontanon (2022), A closer look at invalid action masking in policy gradient algorithms.
 * @index agent PPO that never takes a forbidden action (invalid action masking).
 * @example
 * ```ts
 * import { maskablePpo } from 'omai-engine/agents'
 * import { tMaze, tMazeActionMask } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = maskablePpo(tMaze.create(), { actionMask: tMazeActionMask })
 * // At the start only east leads anywhere.
 * agent.act(agent.init(key(0)), [1, 0, 0, 0], key(1)) // => 1
 * ```
 */
export function maskablePpo<A extends PolicyAction = number>(
  env: Spaces,
  options: MaskablePpoOptions,
): ObservableAgent<PolicyGradientState, readonly number[], A, PpoLearnChannels, MaskablePpoActChannels> {
  checkOptions('maskablePpo', options, {
    actionMask: 'any',
    nSteps: 'number',
    batchSize: 'number',
    nEpochs: 'number',
    gaeLambda: 'number',
    objective: ['clip', 'kl'],
    clipRange: 'number',
    clipRangeVf: 'number',
    vfCoef: 'number',
    normalizeAdvantage: 'boolean',
    targetKl: 'number',
    klTarget: 'number',
    klCoef: 'number',
    annealLearningRate: 'boolean',
    totalSteps: 'number',
    learningRate: 'number',
    optimizer: 'any',
    gamma: 'number',
    entCoef: 'number',
    maxGradNorm: 'number',
    hidden: 'any',
    valueHidden: 'any',
    activation: [
      'relu',
      'relu6',
      'leakyRelu',
      'elu',
      'celu',
      'selu',
      'gelu',
      'geluTanh',
      'silu',
      'mish',
      'softplus',
      'softsign',
      'tanh',
      'sigmoid',
      'logsigmoid',
      'hardtanh',
      'hardsigmoid',
      'hardswish',
      'tanhshrink',
      'identity',
    ],
    logStdInit: 'number',
    stateDependentStd: 'boolean',
    squash: 'boolean',
    key: 'any',
  })
  const size = observationSize(env.observationSpace)
  const actions = actionCount(env.actionSpace, 'maskablePpo')
  return ppoAgent<A, { readonly 'act/mask': TensorSteps }>(env, options, 'maskablePpo', {
    table: { 'act/mask': stepChannels.float64('1 for each action allowed, 0 for each forbidden', 'actions') },
    behind: (observation, step) => ({
      'act/mask': step('act/mask', () => {
        const rows = rowsTensor([observation], size)
        return reshape(actionMasks(rows, actions, options.actionMask), [actions]) as Tensor<'float64'>
      }),
    }),
  })
}

/** A rollout as PPO reads it. */
interface PpoRollout {
  readonly batch: RolloutBatch
  /** The minibatches of one epoch. */
  readonly minibatches: (key: Key) => readonly PpoMinibatch[]
  /** The distributions at every step of the rollout under other policy parameters. */
  dist(policy: Params): PolicyDist
}

/** What a reader of a rollout needs to know of PPO's options. */
interface PpoReadOptions {
  readonly gamma: number
  readonly lambda: number
  readonly batchSize: number
}

/** PPO's optimiser, configuration, metrics and update, for networks however their rollouts are read. */
function ppoRule<S extends PolicyGradientState>(
  net: Pick<ActorCritic, 'head' | 'actions'>,
  options: PpoOptions,
  name: string,
  read: (s: S, options: PpoReadOptions) => PpoRollout,
) {
  checkRanges('ppoRule', options, { gamma: 'discount', learningRate: 'nonnegative' })
  const gamma = options.gamma ?? 0.99
  const lambda = options.gaeLambda ?? 0.95
  const nSteps = options.nSteps ?? 256
  const clipRange = options.clipRange ?? 0.2
  const variant = options.objective ?? 'clip'
  const klTarget = options.klTarget ?? 0.01
  const anneal = options.annealLearningRate ?? false
  const totalSteps = options.totalSteps
  if (anneal && totalSteps === undefined) throw new OmaiError('value', `${name}: annealing needs totalSteps`)
  const opt = withClip(
    options.optimizer ?? adam({ learningRate: options.learningRate ?? 3e-4, eps: 1e-5 }),
    options.maxGradNorm ?? 0.5,
  )
  const batchSize = options.batchSize ?? 64
  const base = {
    epochs: options.nEpochs ?? 10,
    clipRange,
    ...(options.clipRangeVf === undefined ? {} : { clipRangeVf: options.clipRangeVf }),
    entCoef: options.entCoef ?? 0,
    vfCoef: options.vfCoef ?? 0.5,
    normalizeAdvantage: options.normalizeAdvantage ?? true,
    ...(options.targetKl === undefined ? {} : { targetKl: options.targetKl }),
  }
  const update = (s: S, k: Key): S => {
    const rollout = read(s, { gamma, lambda, batchSize })
    const { batch } = rollout
    const scale = anneal ? Math.max(0, 1 - s.steps / (totalSteps ?? 1)) : 1
    const beta = s.klCoef
    const result = ppoEpochs(
      net,
      s.params,
      s.optState,
      opt,
      batch,
      batch.reward.advantages,
      [{ slot: 'value', returns: batch.reward.returns, oldValues: batch.reward.values }],
      {
        ...base,
        minibatches: rollout.minibatches,
        scale,
        objective:
          variant === 'clip'
            ? (i) => ppoClipObjective(i.logProb, i.oldLogProb, i.advantages, clipRange)
            : (i) => ppoKlObjective(i.logProb, i.oldLogProb, i.advantages, i.kl(), beta),
      },
      k,
    )
    let klCoef = beta
    const stats: Record<string, number> = { ...result.stats }
    if (variant === 'kl') {
      const kl = item(mean(policyKl(batch.oldDist, rollout.dist(result.params.policy))))
      klCoef = adaptKlCoefficient(beta, kl, klTarget)
      stats['kl'] = kl
      stats['klCoef'] = klCoef
    }
    return { ...s, params: result.params, optState: result.optState, klCoef, stats }
  }
  return {
    opt,
    nSteps,
    klCoef: options.klCoef ?? 1,
    config: {
      hidden: [...(options.hidden ?? [64, 64])],
      gamma,
      gaeLambda: lambda,
      nSteps,
      batchSize,
      nEpochs: base.epochs,
      objective: variant,
      clipRange,
    },
    metrics: {
      ...METRICS,
      ...KL_METRICS,
      ...EPOCH_METRICS,
      ...(variant === 'kl'
        ? {
            kl: { description: 'KL divergence between the behaviour and the updated policy on the rollout' },
            klCoef: { description: 'the adaptive KL penalty coefficient' },
          }
        : {}),
    } as Readonly<Record<string, MetricChannel>>,
    update,
  }
}

/** PPO under a name, with what else it reports behind an action. */
function ppoAgent<A extends PolicyAction, E extends PerStep<E>>(
  env: Spaces,
  options: PpoOptions,
  name: string,
  more?: {
    readonly table: ChannelTable<E>
    behind(observation: readonly number[], step: Steps): Decision<A, E>['channels']
  },
): ObservableAgent<PolicyGradientState, readonly number[], A, PpoLearnChannels, PolicyActChannels & E> {
  const net = actorCritic(env, options, name)
  const rule = ppoRule<PolicyGradientState>(net, options, name, (s, { gamma, lambda, batchSize }) => {
    const batch = prepareRollout(net, s.params, s.pending, gamma, lambda)
    return {
      batch,
      minibatches: rowMinibatches(net, batch, batchSize),
      dist: (policy) => net.dist(policy, rowsTensor(batch.observations, net.observationSize)),
    }
  })
  return onPolicyAgent<A, PpoLearnChannels, E>(
    name,
    rule.config as Json,
    rule.metrics,
    net,
    () => initialState(net, rule.opt.init(net.params), null, rule.klCoef),
    (s) => s.pending.length >= rule.nSteps,
    rule.update,
    ppoLearnChannels,
    ppoReport,
    more,
  )
}

/** The kind of recurrent layer of {@link recurrentPpo}. */
export type RecurrentCell = 'lstm' | 'gru'

/** Options of {@link recurrentPpo}: PPO's, and the recurrent layer's. */
export interface RecurrentPpoOptions extends Omit<PpoOptions, 'actionMask'> {
  /** The recurrent layer of the policy and of the critic (default `lstm`). */
  readonly cell?: RecurrentCell
  /** The width of its state (default 64). */
  readonly hiddenSize?: number
}

/** What one network of {@link recurrentPpo} remembers of an episode. */
export interface CellMemory {
  /** The hidden state `[H]`. */
  readonly h: Tensor
  /** The cell state `[H]` (LSTM only). */
  readonly c?: Tensor
}

/** What the policy and the critic of {@link recurrentPpo} remember of an episode. */
export interface RecurrentMemory {
  readonly policy: CellMemory
  readonly value: CellMemory
}

/** The state of {@link recurrentPpo}. */
export interface RecurrentPpoState extends PolicyGradientState {
  /** The memory of the episode the agent is in, after the last observation it learnt from. */
  readonly memory: RecurrentMemory
  /** The memory before the first pending transition, where the next update starts reading. */
  readonly start: RecurrentMemory
}

/** What lies behind an action of {@link recurrentPpo}: a policy agent's channels and the policy's memory. */
export interface RecurrentPpoActChannels extends PolicyActChannels {
  readonly 'act/memory': TensorSteps
}

/** One episode's steps within a rollout, or the part of it that the rollout holds. */
interface Sequence {
  /** The transitions, by their index in the rollout. */
  readonly steps: readonly number[]
  /** The observations read in order: those of the steps, then the one to bootstrap from, if any. */
  readonly rows: readonly number[]
}

/** The rollout cut where episodes end; `boot` says which row follows a sequence that did not reach a terminal state. */
function sequencesOf(
  pending: readonly Transition<readonly number[], PolicyAction>[],
  boot: ReadonlyMap<number, number>,
): Sequence[] {
  const out: Sequence[] = []
  let steps: number[] = []
  for (const [i, t] of pending.entries()) {
    steps.push(i)
    const ended = t.terminated || t.truncated
    if (!ended && i + 1 < pending.length) continue
    const next = boot.get(ended ? i : i + 1)
    out.push({ steps, rows: next === undefined ? steps : [...steps, next] })
    steps = []
  }
  return out
}

/** A recurrent layer read over sequences. */
function recurrentLayer(mode: RecurrentCell, inputSize: number, hiddenSize: number, key: Key) {
  const net = mode === 'lstm' ? new LSTM(inputSize, hiddenSize, { key }) : new GRU(inputSize, hiddenSize, { key })
  if (mode === 'lstm') {
    // A forget bias of 1 keeps the state from one step to the next until the layer learns otherwise.
    const gates = [zeros([hiddenSize]), add(zeros([hiddenSize]), 1), zeros([2 * hiddenSize])]
    net.params = { ...net.params, bias_ih_l0: add(net.params['bias_ih_l0'] as Value, concat(gates, 0)) as Tensor }
  }
  const blank: CellMemory =
    mode === 'lstm' ? { h: zeros([hiddenSize]), c: zeros([hiddenSize]) } : { h: zeros([hiddenSize]) }
  const layer = (x: Value): Value => reshape(x, [1, 1, x.shape[0] ?? 0])
  return {
    params: net.params,
    blank,
    /** The state after one more observation; its `h` is the layer's output. */
    read(params: Params, observation: readonly number[], memory: CellMemory): CellMemory {
      const out = net.apply(params, {
        input: reshape(rowsTensor([observation], inputSize), [1, 1, inputSize]),
        h0: layer(memory.h),
        ...(memory.c === undefined ? {} : { c0: layer(memory.c) }),
      })
      const h = reshape(out.h, [hiddenSize]) as Tensor
      return out.c === undefined ? { h } : { h, c: reshape(out.c, [hiddenSize]) as Tensor }
    },
    /**
     * The outputs `[n, H]` at the given positions of each sequence, one sequence after another. The first of the rollout
     * starts from the carried memory, every other from a blank one.
     */
    unroll(
      params: Params,
      observations: readonly (readonly number[])[],
      sequences: readonly Sequence[],
      carried: CellMemory,
      positions: (sequence: Sequence) => readonly [from: number, to: number],
    ): Value {
      const b = sequences.length
      const lengths = sequences.map((q) => q.rows.length)
      const t = Math.max(...lengths)
      // The padded batch is one gather from the observations and a row of zeros after them.
      const source = concat([rowsTensor(observations, inputSize), zeros([1, inputSize])], 0)
      const gather = range(t * b).map((i) => sequences[i % b]?.rows[Math.floor(i / b)] ?? observations.length)
      const input = reshape(take(source, asTensor(gather, 'int32'), 0), [t, b, inputSize])
      const startOf = (pick: (m: CellMemory) => Tensor): Value =>
        reshape(
          stack(
            sequences.map((q) => pick(q.steps[0] === 0 ? carried : blank)),
            0,
          ),
          [1, b, hiddenSize],
        )
      const out = net.apply(params, {
        input,
        lengths,
        h0: startOf((m) => m.h),
        ...(blank.c === undefined ? {} : { c0: startOf((m) => m.c as Tensor) }),
      })
      const kept = sequences.flatMap((q, j) => {
        const [from, to] = positions(q)
        return range(to - from).map((s) => (from + s) * b + j)
      })
      const flat = reshape(out.output as Value, [t * b, hiddenSize])
      return take(flat, asTensor(kept, 'int32'), 0)
    },
  }
}

/**
 * PPO with a memory (stable-baselines3-contrib's RecurrentPPO): the policy and the critic each read the observations of
 * an episode in order through a recurrent layer of their own, then a feed-forward head, so that what was seen earlier
 * can decide the action. Where the observation is not the whole state (a corridor whose start says which way to turn at
 * the end) a feed-forward policy can only guess and this one learns. The update replays the rollout episode by episode
 * from the memory it started with, and takes its gradients back through time; minibatches are whole episodes. An LSTM's
 * forget gate starts with a bias of 1 (Jozefowicz et al. 2015). Learning what to remember is chancy: a run can settle on
 * guessing, more often with the LSTM than with `cell: 'gru'`, so try more than one seed. Evaluate
 * it with `memoryPolicy` (the training loop does): `greedy` sees the memory of the episode the agent is learning in.
 *
 * @param env - The environment's spaces.
 * @param options - The recurrent layer and PPO's options (`hidden` sizes the heads after the layer).
 * @returns The agent; behind each action it reports the policy's memory, distribution and the critic's value.
 * @throws OmaiError with code `value` for a state width that is not a positive integer, or annealing without
 * `totalSteps`.
 * @concept policy-gradient
 * @reference Hausknecht and Stone (2015), Deep recurrent Q-learning for partially observable MDPs.
 * @reference Raffin et al. (2021), Stable-Baselines3: reliable reinforcement learning implementations.
 * @reference Jozefowicz, Zaremba and Sutskever (2015), An empirical exploration of recurrent network architectures.
 * @index agent PPO with an LSTM or GRU memory for partially observed problems.
 * @example
 * ```ts
 * import { recurrentPpo } from 'omai-engine/agents'
 * import { tMaze } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const agent = recurrentPpo(tMaze.create(), { hiddenSize: 8, hidden: [] })
 * const policy = agent.memoryPolicy?.(agent.init(key(0)))
 * const first = policy?.step(policy.start(), [1, 0, 0, 0], key(1))
 * const second = policy?.step(first?.memory, [0, 0, 1, 0], key(2))
 * ;[0, 1, 2, 3].includes(second?.action as number) // => true
 * ```
 */
export function recurrentPpo<A extends PolicyAction = number>(
  env: Spaces,
  options: RecurrentPpoOptions = {},
): ObservableAgent<RecurrentPpoState, readonly number[], A, PpoLearnChannels, RecurrentPpoActChannels> {
  checkOptions('recurrentPpo', options, {
    cell: ['lstm', 'gru'],
    hiddenSize: 'number',
    squash: 'boolean',
    learningRate: 'number',
    optimizer: 'any',
    gamma: 'number',
    batchSize: 'number',
    maxGradNorm: 'number',
    key: 'any',
    hidden: 'any',
    nSteps: 'number',
    nEpochs: 'number',
    gaeLambda: 'number',
    objective: ['clip', 'kl'],
    clipRange: 'number',
    clipRangeVf: 'number',
    vfCoef: 'number',
    normalizeAdvantage: 'boolean',
    targetKl: 'number',
    klTarget: 'number',
    klCoef: 'number',
    annealLearningRate: 'boolean',
    totalSteps: 'number',
    entCoef: 'number',
    valueHidden: 'any',
    activation: [
      'relu',
      'relu6',
      'leakyRelu',
      'elu',
      'celu',
      'selu',
      'gelu',
      'geluTanh',
      'silu',
      'mish',
      'softplus',
      'softsign',
      'tanh',
      'sigmoid',
      'logsigmoid',
      'hardtanh',
      'hardsigmoid',
      'hardswish',
      'tanhshrink',
      'identity',
    ],
    logStdInit: 'number',
    stateDependentStd: 'boolean',
  })
  const mode = options.cell ?? 'lstm'
  const width = options.hiddenSize ?? 64
  if (!(Number.isInteger(width) && width >= 1)) {
    throw new OmaiError('value', `recurrentPpo: hiddenSize ${width} must be a positive integer`)
  }
  const d = observationSize(env.observationSpace)
  // The heads are an actor-critic over the layer's outputs.
  const heads = actorCritic(
    { observationSpace: box(-1, 1, [width]), actionSpace: env.actionSpace },
    options,
    'recurrentPpo',
  )
  const key = resolveKey(options, 'recurrentPpo')
  const policyLayer = recurrentLayer(mode, d, width, foldIn(key, 10))
  const valueLayer = recurrentLayer(mode, d, width, foldIn(key, 11))
  const params: ActorCriticParams = {
    policy: { ...heads.params.policy, cell: policyLayer.params },
    value: { net: heads.params.value, cell: valueLayer.params },
  }
  const blank: RecurrentMemory = { policy: policyLayer.blank, value: valueLayer.blank }
  const cellOf = (p: Params): Params => p['cell'] as Params
  const headOf = (p: Params): Params => p['net'] as Params

  const rule = ppoRule<RecurrentPpoState>(heads, options, 'recurrentPpo', (s, { gamma, lambda, batchSize }) => {
    let read: { readonly observations: readonly (readonly number[])[]; readonly sequences: Sequence[] } | undefined
    const stepsOnly = (q: Sequence): readonly [number, number] => [0, q.steps.length]
    const bootOnly = (q: Sequence): readonly [number, number] => [q.steps.length, q.rows.length]
    const distOf = (
      policy: Params,
      observations: readonly (readonly number[])[],
      sequences: readonly Sequence[],
    ): PolicyDist =>
      heads.dist(policy, policyLayer.unroll(cellOf(policy), observations, sequences, s.start.policy, stepsOnly))
    const batch = prepareRollout(heads, s.params, s.pending, gamma, lambda, undefined, (rows, boot) => {
      const sequences = sequencesOf(s.pending, boot)
      read = { observations: rows, sequences }
      const booted = sequences.filter((q) => q.rows.length > q.steps.length)
      return {
        dist: distOf(s.params.policy, rows, sequences),
        values: (net) => {
          const valuesAt = (qs: readonly Sequence[], positions: typeof stepsOnly): number[] =>
            qs.length === 0
              ? []
              : toFlat(heads.value(headOf(net), valueLayer.unroll(cellOf(net), rows, qs, s.start.value, positions)))
          // In the order of the rows: every step, then every bootstrap.
          return [...valuesAt(sequences, stepsOnly), ...valuesAt(booted, bootOnly)]
        },
      }
    })
    const { observations, sequences } = read as NonNullable<typeof read>
    return {
      batch,
      dist: (policy) => distOf(policy, observations, sequences),
      minibatches: (k) => {
        const order = minibatchIndices(sequences.length, sequences.length, k)[0] ?? []
        const groups: Sequence[][] = [[]]
        let size = 0
        for (const i of order) {
          if (size >= batchSize) {
            groups.push([])
            size = 0
          }
          const q = sequences[i] as Sequence
          groups.at(-1)?.push(q)
          size += q.steps.length
        }
        return groups.map((group) => ({
          rows: group.flatMap((q) => q.steps),
          dist: (policy: Params) => distOf(policy, observations, group),
          value: (net: Params) =>
            heads.value(headOf(net), valueLayer.unroll(cellOf(net), observations, group, s.start.value, stepsOnly)),
        }))
      },
    }
  })

  const rowOf = (h: Tensor): Value => reshape(h, [1, width])
  const init = (): RecurrentPpoState => ({
    params,
    optState: rule.opt.init(params),
    valueOptState: null,
    pending: [],
    steps: 0,
    updates: 0,
    episodes: 0,
    baseline: 0,
    klCoef: rule.klCoef,
    stats: {},
    memory: blank,
    start: blank,
  })

  return observableAgent<RecurrentPpoState, readonly number[], A, PpoLearnChannels, RecurrentPpoActChannels>({
    name: 'recurrentPpo',
    config: { ...rule.config, cell: mode, hiddenSize: width } as Json,
    metrics: rule.metrics,
    init,
    channels: {
      learn: ppoLearnChannels,
      act: {
        ...policyActChannels,
        'act/memory': stepChannels.float64("the policy's hidden state after reading the observation", 'hidden'),
      },
    },
    report: ppoReport,
    decide: (s, obs, k, step) => {
      const { h } = policyLayer.read(cellOf(s.params.policy), obs, s.memory.policy)
      return {
        action: step('action', () => heads.sample(s.params.policy, toFlat(h), k) as A),
        channels: {
          'act/memory': step('act/memory', () => h as Tensor<'float64'>),
          'act/policy': step('act/policy', () => actionDistribution(heads.dist(s.params.policy, rowOf(h)))),
          'act/value': step('act/value', () => {
            const critic = valueLayer.read(cellOf(s.params.value), obs, s.memory.value)
            return toFlat(heads.value(headOf(s.params.value), rowOf(critic.h)))[0] ?? 0
          }),
        },
      }
    },
    greedy: (s, obs) =>
      heads.greedy(s.params.policy, toFlat(policyLayer.read(cellOf(s.params.policy), obs, s.memory.policy).h)) as A,
    memoryPolicy: (s) => ({
      start: () => blank.policy,
      step: (memory, obs) => {
        const seen = policyLayer.read(cellOf(s.params.policy), obs, memory as CellMemory)
        return { action: heads.greedy(s.params.policy, toFlat(seen.h)) as A, memory: seen }
      },
    }),
    learn: (s, t, k) => {
      const tr = t as Transition<readonly number[], PolicyAction>
      const done = tr.terminated || tr.truncated
      const memory = done
        ? blank
        : {
            policy: policyLayer.read(cellOf(s.params.policy), tr.observation, s.memory.policy),
            value: valueLayer.read(cellOf(s.params.value), tr.observation, s.memory.value),
          }
      const next: RecurrentPpoState = {
        ...s,
        memory,
        pending: [...s.pending, tr],
        steps: s.steps + 1,
        episodes: s.episodes + (done ? 1 : 0),
      }
      if (next.pending.length < rule.nSteps) return next
      return { ...rule.update(next, k), pending: [], start: memory, updates: next.updates + 1 }
    },
    stats: (s) => s.stats,
  })
}
