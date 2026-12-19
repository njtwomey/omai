/**
 * Imitation learning and inverse reinforcement learning: learning a policy from an expert's behaviour, or the reward
 * that behaviour implies. DAgger (repeatedly labelling the learner's own states with the expert's actions), GAIL (a
 * policy trained against a discriminator that tells its behaviour from the expert's), and maximum-entropy IRL for
 * tabular MDPs with its building blocks: soft value iteration, expected state visitation frequencies and feature
 * expectations of demonstrations.
 */

import { type Json, meanOf, OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { binaryCrossEntropyWithLogits } from '../losses/index.ts'
import type { ActivationName, Params } from '../nn/index.ts'
import { adam, type ParamTree } from '../optim/index.ts'
import { foldIn, type Key, randint, uniform } from '../random/index.ts'
import {
  type Env,
  type NoAgentChannels,
  type ObservableAgent,
  occupancyMeasure,
  type Policy,
  resetAfter,
  type TabularMdp,
  type Transition,
  wrappedAgent,
} from '../rl/index.ts'
import {
  concat,
  fromStorage,
  logsumexp,
  oneHot,
  softplus,
  sum,
  type Tensor,
  type TensorLike,
  toFlat,
  toMatrix,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  type RunOptions,
  runAlgorithm,
  stepChannels,
  type TensorSteps,
  toleranceStop,
} from '../trace/index.ts'
import { gradientNormMetric, gradientStep, observationSize, rowsTensor, type Spaces, vectorTensor } from './_common.ts'
import { type Demonstration, learner } from './_learner.ts'
import { mlpNet } from './_networks.ts'
import type { PolicyAction } from './_on-policy.ts'
import { ppoLearnChannels, ppoReport } from './_on-policy-agent.ts'
import {
  type PolicyActChannels,
  type PolicyGradientState,
  type PpoLearnChannels,
  type PpoOptions,
  ppo,
} from './policy-gradient.ts'

export type { Demonstration } from './_learner.ts'

// --------------------------------------------------------------------------------------------------------- DAgger

/** Options of {@link daggerAlgorithm} and {@link dagger}. */
export interface DaggerOptions {
  /** Episodes collected per iteration (default 2). */
  readonly episodesPerIteration?: number
  /** The probability of following the expert at iteration i (default `0.5^i`: the expert alone first). */
  readonly beta?: (iteration: number) => number
  /** Hidden widths of the learner (default `[32]`). */
  readonly hidden?: readonly number[]
  readonly activation?: ActivationName
  readonly learningRate?: number
  /** Passes over the aggregated dataset per iteration (default 20). */
  readonly epochs?: number
  readonly batchSize?: number
  /** A cap on episode length (default 1000; use a time-limited environment). */
  readonly maxEpisodeSteps?: number
  /** The learner's initialisation key (default key(0)). */
  readonly key?: Key
}

/** The state of {@link daggerAlgorithm}. */
export interface DaggerState<A> {
  readonly params: Params
  /** The hidden widths of the learner network, so the state alone says how to rebuild the policy ({@link daggerPolicy}). */
  readonly hidden: readonly number[]
  /** The learner's activation. */
  readonly activation: ActivationName
  readonly optState: unknown
  /** The aggregated dataset of visited observations labelled by the expert. */
  readonly dataset: readonly Demonstration<A>[]
  readonly iteration: number
  /** The probability of following the expert in the next iteration. */
  readonly beta: number
  readonly loss: number
  /** The gradient norm of the last training minibatch. */
  readonly gradientNorm: number
  /** Agreement of the learner with the expert on the dataset (discrete) or minus the mean squared error. */
  readonly agreement: number
  /** Mean return of the episodes collected in the last iteration. */
  readonly episodeReturn: number
  /** A reward of some collected step was not a number. */
  readonly lost?: boolean
}

/** What {@link daggerAlgorithm} writes. */
export interface DaggerChannels {
  readonly loss: RealSteps
  readonly gradientNorm: RealSteps
  readonly agreement: RealSteps
  readonly beta: RealSteps
  readonly datasetSize: RealSteps
  readonly episodeReturn: RealSteps
}

/**
 * The channels of {@link daggerAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { daggerChannels } from 'omai-engine/agents'
 * Object.keys(daggerChannels).length // => 6
 * ```
 */
export const daggerChannels: ChannelTable<DaggerChannels> = {
  loss: stepChannels.real('training loss on the aggregated dataset', 'lower'),
  gradientNorm: stepChannels.real('global norm of the gradient of the last minibatch', 'lower'),
  agreement: stepChannels.real('agreement of the learner with the expert on the dataset', 'higher'),
  beta: stepChannels.real('probability of following the expert in the next iteration'),
  datasetSize: stepChannels.real('labelled observations aggregated so far'),
  episodeReturn: stepChannels.real('mean return of the episodes collected in the last iteration'),
}

/**
 * DAgger (Ross, Gordon and Bagnell 2011) as an {@link Algorithm}: each iteration rolls out the mixture policy that
 * follows the expert with probability `beta_i` and the learner otherwise (per step), labels every visited observation
 * with the expert's action, aggregates the labels into one dataset, and retrains the learner (an MLP classifier for
 * discrete actions, trained with cross-entropy, or a regressor with squared error for box actions) by Adam on
 * minibatches. Records the loss, the learner's agreement with the expert, beta, the dataset size and the return of the
 * collected episodes.
 *
 * @param env - The environment (vector observations; time-limited).
 * @param expert - The expert policy.
 * @param options - Iteration schedule, learner and optimiser options.
 * @returns The algorithm.
 * @concept imitation-learning
 * @reference Ross, Gordon and Bagnell (2011), A reduction of imitation learning and structured prediction to no-regret
 *   online learning.
 * @index algorithm DAgger imitation learning.
 * @example
 * ```ts
 * import { daggerAlgorithm } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * daggerAlgorithm(cartPole.create(), (o) => ((o[2] ?? 0) > 0 ? 1 : 0)).name // => 'dagger'
 * ```
 */
export function daggerAlgorithm<S, A extends PolicyAction>(
  env: Env<S, readonly number[], A>,
  expert: Policy<readonly number[], A>,
  options: DaggerOptions = {},
): Algorithm<DaggerState<A>, keyof DaggerChannels> {
  const net = learner(env, options)
  const opt = adam({ learningRate: options.learningRate ?? 1e-2 })
  const beta = options.beta ?? ((i: number) => 0.5 ** i)
  const episodes = options.episodesPerIteration ?? 2
  const epochs = options.epochs ?? 20
  const batchSize = options.batchSize ?? 64
  const cap = options.maxEpisodeSteps ?? 1000
  return {
    name: 'dagger',
    config: { episodesPerIteration: episodes, epochs, batchSize, hidden: [...(options.hidden ?? [32])] } as Json,
    schema: channels({
      metrics: {
        loss: { description: daggerChannels.loss.description, direction: 'lower', quantity: 'objective' },
        gradientNorm: gradientNormMetric,
        agreement: { description: daggerChannels.agreement.description, direction: 'higher' },
        beta: { description: daggerChannels.beta.description },
        datasetSize: { description: daggerChannels.datasetSize.description },
        episodeReturn: { description: daggerChannels.episodeReturn.description },
      },
    }),
    init: () => ({
      params: net.params,
      hidden: [...(options.hidden ?? [32])],
      activation: options.activation ?? 'relu',
      optState: opt.init(net.params),
      dataset: [],
      iteration: 0,
      beta: beta(0),
      loss: 0,
      gradientNorm: 0,
      agreement: 0,
      episodeReturn: 0,
    }),
    step: (s, ctx) => {
      const b = s.beta
      const collected: Demonstration<A>[] = []
      const returns: number[] = []
      let nan = false
      let previous: S | undefined
      for (let e = 0; e < episodes; e++) {
        const ek = foldIn(ctx.key, e)
        const r = resetAfter(env, previous, foldIn(ek, 0))
        let state = r.state
        let obs = r.observation
        let ret = 0
        for (let t = 0; t < cap; t++) {
          const tk = foldIn(foldIn(ek, 1), t)
          const label = expert(obs, foldIn(tk, 0))
          collected.push({ observation: obs, action: label })
          const useExpert = (uniform(foldIn(tk, 1), []).data[0] ?? 0) < b
          const action = useExpert ? label : (net.predict(s.params, obs) as A)
          const step = env.step(state, action, foldIn(tk, 2))
          nan ||= Number.isNaN(step.reward)
          ret += step.reward
          state = step.state
          obs = step.observation
          if (step.terminated || step.truncated) break
        }
        previous = state
        returns.push(ret)
      }
      const dataset = [...s.dataset, ...collected]
      let params = s.params
      let optState = s.optState
      let loss = 0
      let gradientNorm = 0
      for (let epoch = 0; epoch < epochs; epoch++) {
        const n = Math.min(batchSize, dataset.length)
        const idx = Array.from(randint(foldIn(foldIn(ctx.key, 100), epoch), [n], 0, dataset.length).data)
        const batch = idx.map((i) => dataset[i] as Demonstration<A>)
        const step = gradientStep((p: ParamTree) => net.loss(p as Params, batch), params, opt, optState)
        params = step.params as Params
        optState = step.optState
        loss = step.loss
        if (epoch === epochs - 1) gradientNorm = step.gradientNorm
      }
      return {
        ...s,
        params,
        optState,
        dataset,
        iteration: s.iteration + 1,
        beta: beta(s.iteration + 1),
        loss,
        gradientNorm,
        agreement: net.agreement(params, dataset),
        episodeReturn: meanOf(returns),
        ...(nan || s.lost === true ? { lost: true } : {}),
      }
    },
    // The learner is fitted to the expert's actions, not to the returns, which may be infinite in a task that
    // penalises a failure or pays a success without bound, so that their mean need not be a number.
    done: (s) => divergedIfNotFinite(s.loss, s.gradientNorm) ?? (s.lost === true ? 'diverged' : undefined),
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the loss or its gradient norm is not finite, or a reward is not a number' : undefined,
    // Before the first iteration nothing has been collected or trained.
    observe: (s): ObservationOf<DaggerChannels> => ({
      metrics:
        s.iteration === 0
          ? { beta: s.beta, datasetSize: s.dataset.length }
          : {
              loss: s.loss,
              gradientNorm: s.gradientNorm,
              agreement: s.agreement,
              beta: s.beta,
              datasetSize: s.dataset.length,
              episodeReturn: s.episodeReturn,
            },
    }),
  }
}

/**
 * The learner's policy in a DAgger state (which is also behaviour cloning's, with `beta` always 1): the same network as
 * {@link daggerAlgorithm} trains, rebuilt from the state's own hidden widths and activation and applied to one
 * observation, the most likely class for discrete actions or the regression output for box actions. It needs only the
 * state and the environment's spaces, so a figure can run the current learner at every iteration.
 *
 * @param state - A state of {@link daggerAlgorithm}.
 * @param env - The environment (its spaces give the network's input and output sizes).
 * @returns The deterministic policy.
 * @concept imitation-learning
 * @index function The learner's policy from a DAgger state.
 * @example
 * ```ts
 * import { daggerAlgorithm, daggerPolicy } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * import { key } from 'omai-engine/random'
 * const env = cartPole.create()
 * const state = daggerAlgorithm(env, () => 1, { hidden: [4] }).init(key(0))
 * [0, 1].includes(daggerPolicy(state, env)([0, 0, 0, 0])) // => true
 * ```
 */
export function daggerPolicy<S, A extends PolicyAction>(
  state: Pick<DaggerState<A>, 'params' | 'hidden' | 'activation'>,
  env: Env<S, readonly number[], A>,
): Policy<readonly number[], A> {
  const net = learner(env, { hidden: state.hidden, activation: state.activation })
  return (o) => net.predict(state.params, o) as A
}

/** The result of {@link dagger}. */
export interface DaggerResult<A> {
  readonly params: Params
  /** The learner's (deterministic) policy. */
  readonly policy: Policy<readonly number[], A>
  readonly dataset: readonly Demonstration<A>[]
  readonly iterations: number
  readonly agreement: number
}

/**
 * Run DAgger for a number of iterations and return the learner (see {@link daggerAlgorithm}).
 *
 * @param env - The environment (vector observations; time-limited).
 * @param expert - The expert policy.
 * @param options - DAgger's options, the number of iterations (default 5) and the run options.
 * @returns The learner's parameters and policy, the aggregated dataset and the final agreement.
 * @concept imitation-learning
 * @example
 * ```ts
 * import { dagger } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * import { timeLimit } from 'omai-engine/rl'
 * dagger(timeLimit(cartPole.create(), 20), (o) => ((o[2] ?? 0) > 0 ? 1 : 0), { iterations: 1 }).dataset.length // => 40
 * ```
 */
export function dagger<S, A extends PolicyAction>(
  env: Env<S, readonly number[], A>,
  expert: Policy<readonly number[], A>,
  options: DaggerOptions & { readonly iterations?: number } & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): DaggerResult<A> {
  const { iterations, episodesPerIteration, beta, hidden, activation, learningRate, epochs, batchSize, ...rest } =
    options
  const { maxEpisodeSteps, key, ...run } = rest
  const algorithmOptions: DaggerOptions = {
    ...(episodesPerIteration === undefined ? {} : { episodesPerIteration }),
    ...(beta === undefined ? {} : { beta }),
    ...(hidden === undefined ? {} : { hidden }),
    ...(activation === undefined ? {} : { activation }),
    ...(learningRate === undefined ? {} : { learningRate }),
    ...(epochs === undefined ? {} : { epochs }),
    ...(batchSize === undefined ? {} : { batchSize }),
    ...(maxEpisodeSteps === undefined ? {} : { maxEpisodeSteps }),
    ...(key === undefined ? {} : { key }),
  }
  const result = runAlgorithm(daggerAlgorithm(env, expert, algorithmOptions), { ...run, maxSteps: iterations ?? 5 })
  const params = result.state.params
  return {
    params,
    policy: daggerPolicy(result.state, env),
    dataset: result.state.dataset,
    iterations: result.state.iteration,
    agreement: result.state.agreement,
  }
}

// ----------------------------------------------------------------------------------------------------------- GAIL

/** Options of {@link gail}. */
export interface GailOptions extends PpoOptions {
  /** Hidden widths of the discriminator (default `[32]`). */
  readonly discriminatorHidden?: readonly number[]
  readonly discriminatorLearningRate?: number
  /** Discriminator steps per rollout (default 5). */
  readonly discriminatorSteps?: number
  /** `'gail'`: `-log(1 - D(s, a))` (default); `'airl'`: `log D - log(1 - D)`, the discriminator logit. */
  readonly rewardType?: 'gail' | 'airl'
}

/** The state of {@link gail}. */
export interface GailState {
  /** The PPO learner's state. */
  readonly policy: PolicyGradientState
  readonly discriminator: Params
  readonly discriminatorOptState: unknown
  readonly pending: readonly Transition<readonly number[], PolicyAction>[]
  readonly steps: number
  readonly stats: Readonly<Record<string, number>>
}

/**
 * What a learning step of {@link gail} can report: PPO's channels, and what the discriminator did with the last
 * rollout (0 before the first).
 */
export interface GailLearnChannels extends PpoLearnChannels {
  readonly 'learn/discriminator-loss': RealSteps
  readonly 'learn/expert-accuracy': RealSteps
  readonly 'learn/policy-accuracy': RealSteps
  readonly 'learn/imitation-reward': RealSteps
}

const gailLearnChannels: ChannelTable<GailLearnChannels> = {
  ...ppoLearnChannels,
  'learn/discriminator-loss': stepChannels.real('logistic loss of the discriminator', 'lower'),
  'learn/expert-accuracy': stepChannels.real('fraction of expert pairs the discriminator labels as expert'),
  'learn/policy-accuracy': stepChannels.real('fraction of policy pairs the discriminator labels as the policy'),
  'learn/imitation-reward': stepChannels.real('mean discriminator reward of the last rollout', 'higher'),
}

/**
 * Generative adversarial imitation learning (Ho and Ermon 2016): a discriminator `D(s, a)` (an MLP on the observation
 * and the one-hot or continuous action) is trained by logistic regression to tell expert pairs (label 1) from the
 * policy's (label 0), and the policy is trained by {@link ppo} on the discriminator's reward `-log(1 - D(s, a))`
 * instead of the environment's. Every `nSteps` steps the discriminator takes its steps on the new rollout and minibatches
 * of demonstrations, the rollout is relabelled with the updated discriminator, and PPO updates on it. The environment's
 * reward is ignored (kept in `info.envReward` of the relabelled transitions). Its typed channels are PPO's, with the
 * discriminator's beside them.
 *
 * @param env - The environment's spaces.
 * @param demonstrations - Expert (observation, action) pairs.
 * @param options - PPO's options and the discriminator's.
 * @returns The agent.
 * @concept imitation-learning
 * @reference Ho and Ermon (2016), Generative adversarial imitation learning.
 * @index agent Generative adversarial imitation learning.
 * @example
 * ```ts
 * import { gail } from 'omai-engine/agents'
 * import { cartPole } from 'omai-engine/environments'
 * gail(cartPole.create(), [{ observation: [0, 0, 0, 0], action: 1 }]).name // => 'gail'
 * ```
 */
export function gail<A extends PolicyAction = PolicyAction>(
  env: Spaces,
  demonstrations: readonly Demonstration<A>[],
  options: GailOptions = {},
): ObservableAgent<GailState, readonly number[], A, GailLearnChannels, PolicyActChannels> {
  checkOptions('gail', options, {
    discriminatorHidden: 'any',
    discriminatorLearningRate: 'number',
    discriminatorSteps: 'number',
    rewardType: ['gail', 'airl'],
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
  if (demonstrations.length === 0) throw new OmaiError('value', 'gail: needs demonstrations')
  // The policy is a PPO over the options PPO takes; the discriminator's are GAIL's own.
  const {
    discriminatorHidden: _discriminatorHidden,
    discriminatorLearningRate: _discriminatorLearningRate,
    discriminatorSteps: _discriminatorSteps,
    rewardType: _rewardType,
    ...ppoOptions
  } = options
  const inner = ppo<A>(env, ppoOptions)
  const nSteps = options.nSteps ?? 256
  const d = observationSize(env.observationSpace)
  const discrete = env.actionSpace.kind === 'discrete'
  const k = discrete ? (env.actionSpace.kind === 'discrete' ? env.actionSpace.n : 0) : observationSize(env.actionSpace)
  const disc = mlpNet(
    [d + k, ...(options.discriminatorHidden ?? [32]), 1],
    'tanh',
    foldIn(resolveKey(options, 'gail'), 77),
  )
  const opt = adam({ learningRate: options.discriminatorLearningRate ?? 1e-3 })
  const steps = options.discriminatorSteps ?? 5
  const rewardType = options.rewardType ?? 'gail'
  const actionRows = (actions: readonly PolicyAction[]): Tensor =>
    discrete
      ? (oneHot(vectorTensor(actions as readonly number[]), k) as Tensor)
      : rowsTensor(actions as (readonly number[])[], k)
  const inputs = (pairs: readonly { observation: readonly number[]; action: PolicyAction }[]): Value =>
    concat(
      [
        rowsTensor(
          pairs.map((p) => p.observation),
          d,
        ),
        actionRows(pairs.map((p) => p.action)),
      ],
      1,
    )
  const logits = (p: Params, pairs: readonly { observation: readonly number[]; action: PolicyAction }[]): Value =>
    sum(disc.apply(p, inputs(pairs)), -1)

  const relabel = (s: GailState, k2: Key): GailState => {
    const policyPairs = s.pending
    let params = s.discriminator
    let optState = s.discriminatorOptState
    let loss = 0
    for (let i = 0; i < steps; i++) {
      const idx = Array.from(randint(foldIn(k2, i), [policyPairs.length], 0, demonstrations.length).data)
      const expertPairs = idx.map((j) => demonstrations[j] as Demonstration<A>)
      const labels = vectorTensor([...expertPairs.map(() => 1), ...policyPairs.map(() => 0)])
      const both = [...expertPairs, ...policyPairs]
      const step = gradientStep(
        (p: ParamTree) => binaryCrossEntropyWithLogits(logits(p as Params, both), labels),
        params,
        opt,
        optState,
      )
      params = step.params as Params
      optState = step.optState
      loss = step.loss
    }
    const z = logits(params, policyPairs)
    const rewards = toFlat(rewardType === 'gail' ? softplus(z) : z)
    const expertAccuracy = meanOf(toFlat(logits(params, demonstrations.slice(0, 256))).map((x) => (x > 0 ? 1 : 0)))
    const policyAccuracy = meanOf(toFlat(z).map((x) => (x < 0 ? 1 : 0)))
    let ppoState = s.policy
    for (const [i, t] of policyPairs.entries()) {
      const relabelled: Transition<readonly number[], A> = {
        ...(t as Transition<readonly number[], A>),
        reward: rewards[i] ?? 0,
        info: { ...(t.info ?? {}), envReward: t.reward },
      }
      ppoState = inner.learn(ppoState, relabelled, foldIn(k2, 1000 + i))
    }
    return {
      ...s,
      policy: ppoState,
      discriminator: params,
      discriminatorOptState: optState,
      pending: [],
      stats: {
        ...ppoState.stats,
        discriminatorLoss: loss,
        expertAccuracy,
        policyAccuracy,
        imitationReward: meanOf(rewards),
      },
    }
  }

  return wrappedAgent<
    GailState,
    PolicyGradientState,
    readonly number[],
    A,
    PpoLearnChannels,
    PolicyActChannels,
    NoAgentChannels,
    NoAgentChannels,
    GailLearnChannels
  >(inner, {
    name: 'gail',
    config: { nSteps, discriminatorSteps: steps, rewardType, demonstrations: demonstrations.length } as Json,
    metrics: {
      discriminatorLoss: { description: 'logistic loss of the discriminator', direction: 'lower' },
      expertAccuracy: { description: 'fraction of expert pairs the discriminator labels as expert' },
      policyAccuracy: { description: 'fraction of policy pairs the discriminator labels as the policy' },
      imitationReward: { description: 'mean discriminator reward of the last rollout', direction: 'higher' },
      ...(inner.metrics ?? {}),
    },
    init: (k2) => ({
      policy: inner.init(k2),
      discriminator: disc.params,
      discriminatorOptState: opt.init(disc.params),
      pending: [],
      steps: 0,
      stats: {},
    }),
    inner: (s) => s.policy,
    // Every learn channel of PPO is reported here, under its name: PPO learns only at the end of a rollout, from the
    // relabelled transitions, and each channel has a value at every step.
    channels: { learn: gailLearnChannels },
    report: (s) => ({
      ...ppoReport(s.policy),
      'learn/discriminator-loss': () => s.stats['discriminatorLoss'] ?? 0,
      'learn/expert-accuracy': () => s.stats['expertAccuracy'] ?? 0,
      'learn/policy-accuracy': () => s.stats['policyAccuracy'] ?? 0,
      'learn/imitation-reward': () => s.stats['imitationReward'] ?? 0,
    }),
    learn: (s, t, k2) => {
      const next: GailState = {
        ...s,
        pending: [...s.pending, t as Transition<readonly number[], PolicyAction>],
        steps: s.steps + 1,
      }
      return next.pending.length >= nSteps ? relabel(next, k2) : next
    },
    stats: (s) => s.stats,
  })
}

// ------------------------------------------------------------------------------------- maximum-entropy IRL (tabular)

/** Options of {@link softValueIteration}. */
export interface SoftValueIterationOptions {
  /** The discount (default the MDP's). */
  readonly gamma?: number
  /** Stop when the largest value change falls below this (default 1e-12). */
  readonly tol?: number
  readonly maxIterations?: number
}

/** The result of {@link softValueIteration}. */
export interface SoftValues {
  readonly V: number[]
  readonly Q: number[][]
  /** The maximum-entropy policy `pi(a | s) = exp(Q(s, a) - V(s))`. */
  readonly policy: number[][]
  readonly iterations: number
}

function rewardTable(mdp: TabularMdp, reward: readonly number[] | readonly (readonly number[])[]): Float64Array {
  const { nStates: nS, nActions: nA } = mdp
  const R = new Float64Array(nS * nA)
  for (let s = 0; s < nS; s++) {
    const r = reward[s]
    for (let a = 0; a < nA; a++) R[s * nA + a] = typeof r === 'number' ? r : (r?.[a] ?? 0)
  }
  return R
}

/**
 * Soft value iteration (Ziebart et al. 2008; Ziebart 2010): iterate `Q(s, a) = r(s, a) + gamma sum_s' P(s' | s, a)
 * V(s')` and the soft maximum `V(s) = log sum_a exp Q(s, a)` to a fixed point; the maximum-entropy policy is
 * `exp(Q - V)`. Outcomes that end the episode contribute no future value.
 *
 * @param mdp - The MDP (its transitions; its own rewards are not used).
 * @param reward - Rewards per state `r(s)` or per state-action `r(s, a)`.
 * @param options - Discount, tolerance and iteration cap.
 * @returns Soft state and action values and the policy.
 * @concept inverse-reinforcement-learning
 * @example
 * ```ts
 * import { softValueIteration } from 'omai-engine/agents'
 * import { tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[0, 1], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 0], [0, 0]], terminalStates: [1] })
 * softValueIteration(mdp, [0, 0]).policy[0] // => [0.5, 0.5]
 * ```
 */
export function softValueIteration(
  mdp: TabularMdp,
  reward: readonly number[] | readonly (readonly number[])[],
  options: SoftValueIterationOptions = {},
): SoftValues {
  const { nStates: nS, nActions: nA, transitions: P } = mdp
  const gamma = options.gamma ?? mdp.gamma
  const tol = options.tol ?? 1e-12
  const maxIterations = options.maxIterations ?? 100_000
  const R = rewardTable(mdp, reward)
  let V = new Float64Array(nS)
  const Q = new Float64Array(nS * nA)
  let iterations = 0
  for (; iterations < maxIterations; iterations++) {
    for (let j = 0; j < nS * nA; j++) {
      let future = 0
      const base = j * nS
      for (let s2 = 0; s2 < nS; s2++) future += (P[base + s2] ?? 0) * (V[s2] ?? 0)
      Q[j] = (R[j] ?? 0) + gamma * future
    }
    const next = Float64Array.from(toFlat(logsumexp(fromStorage(Float64Array.from(Q), [nS, nA], 'float64'), 1)))
    let delta = 0
    for (let s = 0; s < nS; s++) delta = Math.max(delta, Math.abs((next[s] ?? 0) - (V[s] ?? 0)))
    V = next
    if (delta < tol) {
      iterations += 1
      break
    }
  }
  // One more backup so that Q is consistent with the final V, and V its soft maximum.
  for (let j = 0; j < nS * nA; j++) {
    let future = 0
    const base = j * nS
    for (let s2 = 0; s2 < nS; s2++) future += (P[base + s2] ?? 0) * (V[s2] ?? 0)
    Q[j] = (R[j] ?? 0) + gamma * future
  }
  const Vs = toFlat(logsumexp(fromStorage(Float64Array.from(Q), [nS, nA], 'float64'), 1))
  const Qs = Array.from({ length: nS }, (_, s) => Array.from(Q.subarray(s * nA, (s + 1) * nA)))
  return {
    V: Vs,
    Q: Qs,
    policy: Qs.map((q, s) => q.map((x) => Math.exp(x - (Vs[s] ?? 0)))),
    iterations,
  }
}

/**
 * Expected state visitation frequencies of a stochastic policy from the MDP's initial distribution: over a finite
 * horizon, `D = sum_{t < T} D_t` with `D_0 = mu_0` and `D_{t+1}(s') = sum_{s, a} D_t(s) pi(a | s) P(s' | s, a)`
 * (Ziebart et al. 2008, algorithm 1, with a stationary policy; mass that ends the episode leaves), or without a horizon
 * the discounted occupancy measure (lib/rl `occupancyMeasure`).
 *
 * @param mdp - The MDP.
 * @param policy - Action probabilities per state.
 * @param options - The horizon `T`, or the discount for the infinite-horizon form (default the MDP's).
 * @returns The expected visits per state.
 * @concept inverse-reinforcement-learning
 * @example
 * ```ts
 * import { stateVisitationFrequencies } from 'omai-engine/agents'
 * import { tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[0, 1]], [[0, 1]]], rewards: [[0], [0]], terminalStates: [1], initial: [1, 0] })
 * stateVisitationFrequencies(mdp, [[1], [1]], { horizon: 3 }) // => [1, 0]
 * ```
 */
export function stateVisitationFrequencies(
  mdp: TabularMdp,
  policy: TensorLike,
  options: { readonly horizon?: number; readonly gamma?: number } = {},
): number[] {
  const policyRows = toMatrix(policy, 'stateVisitationFrequencies')
  if (options.horizon === undefined)
    return occupancyMeasure(mdp, policyRows, { gamma: options.gamma ?? mdp.gamma }).state
  const { nStates: nS, nActions: nA, transitions: P } = mdp
  let D = Array.from(mdp.initial)
  const total = new Array<number>(nS).fill(0)
  for (let t = 0; t < options.horizon; t++) {
    const next = new Array<number>(nS).fill(0)
    for (let s = 0; s < nS; s++) {
      const ds = D[s] ?? 0
      total[s] = (total[s] ?? 0) + ds
      if (ds === 0) continue
      for (let a = 0; a < nA; a++) {
        const w = ds * (policyRows[s]?.[a] ?? 0)
        if (w === 0) continue
        const base = (s * nA + a) * nS
        for (let s2 = 0; s2 < nS; s2++) next[s2] = (next[s2] ?? 0) + w * (P[base + s2] ?? 0)
      }
    }
    D = next
  }
  return total
}

/**
 * Empirical feature expectations of demonstrations: the mean over trajectories of `sum_t gamma^t phi(s_t)` (with
 * `gamma = 1` for the finite-horizon form), over the first `horizon` states of each.
 *
 * @param trajectories - State-index sequences (the states in which actions were taken).
 * @param features - Feature vectors per state `phi[s]`.
 * @param options - Discount (default 1) and horizon (default all states).
 * @returns The feature expectations.
 * @concept inverse-reinforcement-learning
 * @example
 * ```ts
 * import { featureExpectations } from 'omai-engine/agents'
 * featureExpectations([[0, 1], [0]], [[1, 0], [0, 1]]) // => [1, 0.5]
 * ```
 */
export function featureExpectations(
  trajectories: readonly (readonly number[])[],
  features: TensorLike,
  options: { readonly gamma?: number; readonly horizon?: number } = {},
): number[] {
  const featuresRows = toMatrix(features, 'featureExpectations')
  const m = featuresRows[0]?.length ?? 0
  const out = new Array<number>(m).fill(0)
  const gamma = options.gamma ?? 1
  for (const traj of trajectories) {
    let w = 1
    for (const [t, s] of traj.entries()) {
      if (options.horizon !== undefined && t >= options.horizon) break
      const phi = featuresRows[s] ?? []
      for (let j = 0; j < m; j++) out[j] = (out[j] ?? 0) + (w * (phi[j] ?? 0)) / trajectories.length
      w *= gamma
    }
  }
  return out
}

/** Options of {@link maxEntIrlAlgorithm} and {@link maxEntIrl}. */
export interface MaxEntIrlOptions {
  /** Feature vectors per state (default one-hot states). */
  readonly features?: readonly (readonly number[])[]
  /** Gradient-ascent step size on the reward weights (default 0.1). */
  readonly learningRate?: number
  /**
   * `'discounted'` (default): discounted occupancies and discounted expert features, consistent with the stationary
   * soft-optimal policy; a number: Ziebart's finite-horizon visitation frequencies over that many steps.
   */
  readonly horizon?: number | 'discounted'
  /** The discount of the soft value iteration and of discounted occupancies (default the MDP's). */
  readonly gamma?: number
  /** Stop when the gradient norm falls below this (default 1e-6). */
  readonly tol?: number
}

/** The state of {@link maxEntIrlAlgorithm}. */
export interface MaxEntIrlState {
  readonly theta: readonly number[]
  readonly reward: readonly number[]
  readonly policy: readonly (readonly number[])[]
  readonly svf: readonly number[]
  readonly gradientNorm: number
}

/** What {@link maxEntIrlAlgorithm} writes. */
export interface MaxEntIrlChannels {
  readonly gradientNorm: RealSteps
  readonly reward: TensorSteps<'float64'>
  readonly svf: TensorSteps<'float64'>
}

/**
 * The channels of {@link maxEntIrlAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { maxEntIrlChannels } from 'omai-engine/agents'
 * Object.keys(maxEntIrlChannels) // => ['gradientNorm', 'reward', 'svf']
 * ```
 */
export const maxEntIrlChannels: ChannelTable<MaxEntIrlChannels> = {
  gradientNorm: stepChannels.real('norm of the feature-expectation gap', 'lower'),
  reward: stepChannels.float64('the recovered reward per state', 'states'),
  svf: stepChannels.float64('expected state visitation frequencies', 'states'),
}

/**
 * Maximum-entropy inverse reinforcement learning (Ziebart, Maas, Bagnell and Dey 2008) for tabular MDPs with a model,
 * as an {@link Algorithm}: the reward is linear in state features, `r(s) = phi(s) . theta`; each step solves the
 * maximum-entropy policy by {@link softValueIteration}, computes its expected state visitation frequencies
 * ({@link stateVisitationFrequencies}) and ascends the log-likelihood of the demonstrations, whose gradient is the
 * difference of feature expectations `f_expert - sum_s D(s) phi(s)`.
 *
 * @param mdp - The MDP (its transitions and initial distribution).
 * @param demonstrations - State-index trajectories of the expert.
 * @param options - Features, step size, horizon, discount and tolerance.
 * @returns The algorithm.
 * @concept inverse-reinforcement-learning
 * @reference Ziebart, Maas, Bagnell and Dey (2008), Maximum entropy inverse reinforcement learning.
 * @index algorithm Maximum-entropy inverse reinforcement learning.
 * @example
 * ```ts
 * import { maxEntIrlAlgorithm } from 'omai-engine/agents'
 * import { tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[0, 1], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 0], [0, 0]], terminalStates: [1] })
 * maxEntIrlAlgorithm(mdp, [[0]]).name // => 'maxEntIrl'
 * ```
 */
export function maxEntIrlAlgorithm(
  mdp: TabularMdp,
  demonstrations: readonly (readonly number[])[],
  options: MaxEntIrlOptions = {},
): Algorithm<MaxEntIrlState, keyof MaxEntIrlChannels> {
  const nS = mdp.nStates
  const features =
    options.features ?? Array.from({ length: nS }, (_, s) => Array.from({ length: nS }, (_, j) => (s === j ? 1 : 0)))
  const m = features[0]?.length ?? 0
  const lr = options.learningRate ?? 0.1
  const gamma = options.gamma ?? mdp.gamma
  const discounted = typeof options.horizon !== 'number'
  const horizon = typeof options.horizon === 'number' ? options.horizon : 0
  const expert = featureExpectations(demonstrations, features, discounted ? { gamma } : { horizon })
  const tol = options.tol ?? 1e-6
  const evaluate = (theta: readonly number[]): Omit<MaxEntIrlState, 'theta'> => {
    const reward = features.map((phi) => {
      let r = 0
      for (let j = 0; j < m; j++) r += (phi[j] ?? 0) * (theta[j] ?? 0)
      return r
    })
    const { policy } = softValueIteration(mdp, reward, { gamma })
    const svf = stateVisitationFrequencies(mdp, policy, discounted ? { gamma } : { horizon })
    let norm = 0
    for (let j = 0; j < m; j++) {
      let learner = 0
      for (let s = 0; s < nS; s++) learner += (svf[s] ?? 0) * (features[s]?.[j] ?? 0)
      norm += ((expert[j] ?? 0) - learner) ** 2
    }
    return { reward, policy, svf, gradientNorm: Math.sqrt(norm) }
  }
  return {
    name: 'maxEntIrl',
    config: { learningRate: lr, gamma, horizon: discounted ? 'discounted' : horizon, features: m } as Json,
    schema: channels({
      metrics: {
        gradientNorm: {
          description: maxEntIrlChannels.gradientNorm.description,
          direction: 'lower',
          quantity: 'stationarity',
        },
      },
      tensors: {
        reward: { role: 'state', description: maxEntIrlChannels.reward.description, shape: [nS] },
        svf: { role: 'state', description: maxEntIrlChannels.svf.description, shape: [nS] },
      },
    }),
    init: () => {
      const theta = new Array<number>(m).fill(0)
      return { theta, ...evaluate(theta) }
    },
    step: (s) => {
      const theta = s.theta.map((t, j) => {
        let learner = 0
        for (let i = 0; i < nS; i++) learner += (s.svf[i] ?? 0) * (features[i]?.[j] ?? 0)
        return t + lr * ((expert[j] ?? 0) - learner)
      })
      return { theta, ...evaluate(theta) }
    },
    done: (s) => divergedIfNotFinite(s.gradientNorm) ?? (s.gradientNorm < tol ? 'converged' : undefined),
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the feature-expectation gap fell below the tolerance', s.gradientNorm, tol)
        : undefined,
    observe: (s): ObservationOf<MaxEntIrlChannels> => ({
      metrics: { gradientNorm: s.gradientNorm },
      tensors: { reward: { role: 'state', value: s.reward }, svf: { role: 'state', value: s.svf } },
    }),
  }
}

/** The result of {@link maxEntIrl}. */
export interface MaxEntIrlResult extends MaxEntIrlState {
  readonly iterations: number
  readonly converged: boolean
}

/**
 * Recover a reward from demonstrations by maximum-entropy IRL (see {@link maxEntIrlAlgorithm}).
 *
 * @param mdp - The MDP.
 * @param demonstrations - State-index trajectories of the expert.
 * @param options - The algorithm's options, an iteration cap (default 200) and the run options.
 * @returns The reward weights, the reward per state, the maximum-entropy policy and its visitation frequencies.
 * @concept inverse-reinforcement-learning
 * @example
 * ```ts
 * import { maxEntIrl } from 'omai-engine/agents'
 * import { tabularMdp } from 'omai-engine/rl'
 * const mdp = tabularMdp({ transitions: [[[0, 1], [0, 1]], [[0, 1], [0, 1]]], rewards: [[0, 0], [0, 0]], terminalStates: [1], initial: [1, 0] })
 * maxEntIrl(mdp, [[0]]).converged // => true
 * ```
 */
export function maxEntIrl(
  mdp: TabularMdp,
  demonstrations: readonly (readonly number[])[],
  options: MaxEntIrlOptions & { readonly maxIterations?: number } & Partial<Omit<RunOptions, 'maxSteps'>> = {},
): MaxEntIrlResult {
  const { features, learningRate, horizon, gamma, tol, maxIterations, ...run } = options
  const algorithmOptions: MaxEntIrlOptions = {
    ...(features === undefined ? {} : { features }),
    ...(learningRate === undefined ? {} : { learningRate }),
    ...(horizon === undefined ? {} : { horizon }),
    ...(gamma === undefined ? {} : { gamma }),
    ...(tol === undefined ? {} : { tol }),
  }
  const result = runAlgorithm(maxEntIrlAlgorithm(mdp, demonstrations, algorithmOptions), {
    ...run,
    maxSteps: maxIterations ?? 200,
  })
  return { ...result.state, iterations: result.steps, converged: result.status === 'converged' }
}
