/**
 * Plumbing shared by the policy-gradient agents (policy-gradient.ts), private to the agents: their state, metrics and
 * channels, gradient-norm clipping of the optimiser, and the agent that collects transitions and updates when a rollout
 * or episode is complete.
 */

import type { Json } from '../base/index.ts'
import type { Params } from '../nn/index.ts'
import { chain, clipByGlobalNorm, type GradientTransformation, type ParamTree } from '../optim/index.ts'
import type { Key } from '../random/index.ts'
import {
  type Decision,
  type LearnReport,
  type ObservableAgent,
  observableAgent,
  type PerStep,
  type Transition,
} from '../rl/index.ts'
import { mean, square, sub, type Value } from '../tensor/index.ts'
import { type ChannelTable, type MetricChannel, type RealSteps, type Steps, stepChannels } from '../trace/index.ts'
import {
  type ActorCritic,
  type ActorCriticOptions,
  type ActorCriticParams,
  type PolicyActChannels,
  type PolicyAction,
  policyActChannels,
  policyBehind,
} from './_on-policy.ts'

/** The state of the policy-gradient agents. */
export interface PolicyGradientState {
  readonly params: ActorCriticParams
  /** Optimiser state of the policy (or of the whole actor-critic, for A2C and PPO). */
  readonly optState: unknown
  /** Optimiser state of the separate value network (REINFORCE, TRPO). */
  readonly valueOptState: unknown
  /** Transitions since the last update. */
  readonly pending: readonly Transition<readonly number[], PolicyAction>[]
  readonly steps: number
  readonly updates: number
  readonly episodes: number
  /** REINFORCE's running-average baseline. */
  readonly baseline: number
  /** The penalty coefficient of KL-penalised PPO. */
  readonly klCoef: number
  readonly stats: Readonly<Record<string, number>>
}

export const METRICS: Readonly<Record<string, MetricChannel>> = {
  policyLoss: { description: 'policy loss (negative surrogate objective) of the last update', direction: 'lower' },
  valueLoss: { description: 'value regression loss of the last update', direction: 'lower' },
  entropy: { description: 'mean policy entropy on the last rollout' },
  explainedVariance: { description: 'explained variance of the value predictions', direction: 'higher' },
}

/** The statistics an update that measures its step's KL reports beside {@link METRICS} (TRPO and PPO). */
export const KL_METRICS: Readonly<Record<string, MetricChannel>> = {
  approxKl: { description: 'KL divergence between the behaviour and the updated policy' },
}

/** The statistics of PPO's epochs beside {@link METRICS} and {@link KL_METRICS}. */
export const EPOCH_METRICS: Readonly<Record<string, MetricChannel>> = {
  earlyStop: { description: 'whether the last update stopped its epochs early on the target KL (1) or not (0)' },
  clipFraction: { description: 'fraction of probability ratios outside the clip range' },
}

/** What a learning step of a policy-gradient agent can report: those of the last update, 0 before the first. */
export interface PolicyGradientLearnChannels {
  readonly 'learn/policy-loss': RealSteps
  readonly 'learn/value-loss': RealSteps
  readonly 'learn/entropy': RealSteps
  readonly 'learn/explained-variance': RealSteps
}

export const policyLearnChannels: ChannelTable<PolicyGradientLearnChannels> = {
  'learn/policy-loss': stepChannels.real('policy loss (negative surrogate objective) of the last update', 'lower'),
  'learn/value-loss': stepChannels.real('value regression loss of the last update', 'lower'),
  'learn/entropy': stepChannels.real('mean policy entropy on the last rollout'),
  'learn/explained-variance': stepChannels.real('explained variance of the value predictions', 'higher'),
}

/** The values of {@link policyLearnChannels} after a step. */
export const policyReport = (s: PolicyGradientState): LearnReport<PolicyGradientLearnChannels> => ({
  'learn/policy-loss': () => s.stats['policyLoss'] ?? 0,
  'learn/value-loss': () => s.stats['valueLoss'] ?? 0,
  'learn/entropy': () => s.stats['entropy'] ?? 0,
  'learn/explained-variance': () => s.stats['explainedVariance'] ?? 0,
})

/** What a learning step of {@link ppo} can report: the policy-gradient channels and those of its minibatch epochs. */
export interface PpoLearnChannels extends PolicyGradientLearnChannels {
  readonly 'learn/approx-kl': RealSteps
  readonly 'learn/clip-fraction': RealSteps
  readonly 'learn/kl-coefficient': RealSteps
}

export const ppoLearnChannels: ChannelTable<PpoLearnChannels> = {
  ...policyLearnChannels,
  'learn/approx-kl': stepChannels.real('approximate KL divergence, the mean over the minibatches of the update'),
  'learn/clip-fraction': stepChannels.real('fraction of probability ratios outside the clip range'),
  'learn/kl-coefficient': stepChannels.real(
    "the penalty coefficient of the 'kl' objective (the 'clip' objective does not use it)",
  ),
}

/** The values of {@link ppoLearnChannels} after a step. */
export const ppoReport = (s: PolicyGradientState): LearnReport<PpoLearnChannels> => ({
  ...policyReport(s),
  'learn/approx-kl': () => s.stats['approxKl'] ?? 0,
  'learn/clip-fraction': () => s.stats['clipFraction'] ?? 0,
  'learn/kl-coefficient': () => s.klCoef,
})

/** Options shared by the policy-gradient agents. */
export interface PolicyGradientOptions extends ActorCriticOptions {
  readonly learningRate?: number
  /** An optimiser replacing the default one built from `learningRate`. */
  readonly optimizer?: GradientTransformation
  readonly gamma?: number
  /** The entropy bonus coefficient (default 0). */
  readonly entCoef?: number
  /** Clip gradients to this global norm (A2C and PPO default 0.5). */
  readonly maxGradNorm?: number
}

export function initialState(
  net: ActorCritic,
  optState: unknown,
  valueOptState: unknown,
  klCoef = 0,
): PolicyGradientState {
  return {
    params: net.params,
    optState,
    valueOptState,
    pending: [],
    steps: 0,
    updates: 0,
    episodes: 0,
    baseline: 0,
    klCoef,
    stats: {},
  }
}

export function withClip(opt: GradientTransformation, maxGradNorm: number | undefined): GradientTransformation {
  return maxGradNorm === undefined ? opt : chain(clipByGlobalNorm(maxGradNorm), opt)
}

/**
 * An agent that collects transitions and calls `update` when `ready` says so (after appending the transition). Its learn
 * channels are those given; behind each action it reports the policy's distribution and the critic's value, and what
 * `more` adds to them.
 *
 */
export function onPolicyAgent<A, L extends PerStep<L>, E extends PerStep<E> = Record<never, never>>(
  name: string,
  config: Json,
  metrics: Readonly<Record<string, MetricChannel>>,
  net: ActorCritic,
  init: () => PolicyGradientState,
  ready: (s: PolicyGradientState, t: Transition<readonly number[], PolicyAction>) => boolean,
  update: (s: PolicyGradientState, key: Key) => PolicyGradientState,
  learnChannels: ChannelTable<L>,
  report: (s: PolicyGradientState) => LearnReport<L>,
  more?: {
    readonly table: ChannelTable<E>
    behind(observation: readonly number[], step: Steps): Decision<A, E>['channels']
  },
): ObservableAgent<PolicyGradientState, readonly number[], A, L, PolicyActChannels & E> {
  return observableAgent<PolicyGradientState, readonly number[], A, L, PolicyActChannels & E>({
    name,
    config,
    metrics,
    init,
    channels: {
      learn: learnChannels,
      act: { ...policyActChannels, ...more?.table } as ChannelTable<PolicyActChannels & E>,
    },
    report,
    decide: (s, obs, k, step) => ({
      action: step('action', () => net.sample(s.params.policy, obs, k) as A),
      channels: {
        ...policyBehind(net, s.params, obs, step),
        ...more?.behind(obs, step),
      } as Decision<A, PolicyActChannels & E>['channels'],
    }),
    greedy: (s, obs) => net.greedy(s.params.policy, obs) as A,
    learn: (s, t, k) => {
      const tr = t as Transition<readonly number[], PolicyAction>
      const next: PolicyGradientState = {
        ...s,
        pending: [...s.pending, tr],
        steps: s.steps + 1,
        episodes: s.episodes + (t.terminated || t.truncated ? 1 : 0),
      }
      if (!ready(next, tr)) return next
      return { ...update(next, k), pending: [], updates: next.updates + 1 }
    },
    stats: (s) => s.stats,
  })
}

export const valueLossOf =
  (net: ActorCritic, obs: Value, targets: Value) =>
  (p: ParamTree): Value =>
    mean(square(sub(targets, net.value(p as Params, obs))))
