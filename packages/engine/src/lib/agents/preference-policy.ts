/**
 * A reply policy tuned from preferences. For each request the policy is a softmax over its candidate replies: the
 * reference policy's log-probability plus a weight for every property a reply has, so what is learnt on some requests
 * carries to others. It is tuned either from comparisons alone (DPO, IPO and the other objectives of
 * `losses/preference.ts`) or on a verifier's reward with group-relative advantages (GRPO, as
 * `group-relative.ts`). A fit is one Adam step at a time, with the whole policy on the tape after each.
 */

import { stopGradient, valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import type { ReplyPreferences } from '../datasets/index.ts'
import {
  type Chain,
  type ChannelListing,
  fittedSession,
  type IterativePath,
  type IterativeSession,
  type IterativeSessionOptions,
  type LearnData,
  type NoChannels,
  type ObservableEstimator,
  type ObservableFitOptions,
  observable,
  type Query,
  type SerialisedFitted,
  type Verbs,
  type WrittenChoices,
} from '../estimator/index.ts'
import { checkOptions, estimatorOptions } from '../estimator/options.ts'
import { type PreferenceLoss, preferenceLosses } from '../losses/index.ts'
import { adam, applyUpdates, globalNorm } from '../optim/index.ts'
import { foldIn, gumbel, type Key } from '../random/index.ts'
import {
  completeOption,
  dict,
  int,
  type Option,
  type OptionTable,
  optionTable,
  real,
  type SpaceValue,
} from '../space/index.ts'
import {
  add,
  arange,
  argmax,
  asTensor,
  cast,
  equal,
  exp,
  greater,
  item,
  logSoftmax,
  matmul,
  mean,
  mul,
  neg,
  primalOf,
  reshape,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelChoices,
  type ChannelTable,
  type Chosen,
  type Config,
  type Contract,
  channels,
  derived,
  type Method,
  onceChannel,
  onlyWhen,
  type RealSteps,
  type Run,
  type Session,
  type StandardChannels,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'
import { groupAdvantages } from './group-relative.ts'
import { ppoClipObjective } from './policy-gradient.ts'

/** The requests a policy answers: what can be seen in each candidate reply and what the reference thinks of it. */
export interface ReplyRequests {
  /** The properties of each candidate reply `[P, A, F]`. */
  readonly features: TensorLike
  /** The reference policy's log-probability (or logit) of each reply `[P, A]`. */
  readonly reference: TensorLike
  /** A verifier's reward of each reply `[P, A]`, where one exists: GRPO trains on it, the others only report it. */
  readonly reward?: TensorLike
}

/** Requests and a rater's comparisons between their replies: the data of {@link preferencePolicy}. */
export interface PreferenceData extends LearnData, ReplyRequests {
  /** The preferred reply of each comparison `[n]`, as `request * A + reply`. */
  readonly winners: TensorLike
  /** The other reply of each comparison `[n]`. */
  readonly losers: TensorLike
  readonly featureNames?: readonly string[]
}

/**
 * A preference dataset as the data of {@link preferencePolicy}.
 *
 * @param data - Comparisons between replies, such as `replyPreferences` generates.
 * @param reward - A verifier's reward of every reply `[P, A]`, if there is one (the generator's truth).
 * @returns The data.
 * @throws OmaiError with code `value` for a tie, which says nothing about which reply is preferred.
 * @concept preference-optimisation
 * @example
 * ```ts
 * import { preferenceData } from 'omai-engine/agents'
 * import { generate } from 'omai-engine/data'
 * import { replyPreferences } from 'omai-engine/datasets'
 * import { toArray } from 'omai-engine/tensor'
 * const { data } = generate(replyPreferences, { knobs: { prompts: 2, replies: 3, pairs: 1 } })
 * toArray(preferenceData(data).winners).length // => 2
 * ```
 */
export function preferenceData(data: ReplyPreferences, reward?: TensorLike): PreferenceData {
  const column = (x: Tensor, i: number): Tensor => take(x, tensor([i], { dtype: 'int32' }), 1) as Tensor
  const places = sub(column(data.ranks, 1), column(data.ranks, 0)) as Tensor
  if (toFlat(places).includes(0)) throw new OmaiError('value', 'preferenceData: a comparison is a tie')
  const firstWins = greater(places, 0)
  const first = column(data.participants, 0)
  const second = column(data.participants, 1)
  const n = data.participants.shape[0] ?? 0
  const pick = (a: Tensor, b: Tensor): Tensor<'int32'> => reshape(where(firstWins, a, b), [n]) as Tensor<'int32'>
  return {
    x: arange(n),
    features: data.features,
    reference: data.reference,
    ...(reward === undefined ? {} : { reward }),
    winners: pick(first, second),
    losers: pick(second, first),
    featureNames: data.featureNames,
  }
}

/** What a preference objective needs. */
export interface PreferenceObjectiveProperties {
  /** Whether it samples replies from the policy and scores them with a verifier, instead of reading comparisons. */
  readonly online: boolean
}

/** A preference objective with its knobs bound: a loss on comparisons, or a sampled, group-relative step. */
export type PreferenceObjective =
  | { readonly kind: 'comparisons'; readonly loss: PreferenceLoss }
  | {
      readonly kind: 'reward'
      readonly groupSize: number
      readonly epochs: number
      readonly clipRange: number
      readonly klCoefficient: number
    }

/** The objectives of `losses/preference.ts` that train a policy rather than a reward model. */
const comparisonObjectives = (): [string, Option<PreferenceObjective, PreferenceObjectiveProperties>][] =>
  preferenceLosses
    .where((p) => !p.rewardModel)
    .map((name) => {
      const option = preferenceLosses.optionOf({ kind: name })
      return [
        name,
        {
          description: option.description ?? name,
          space: option.space,
          properties: { online: false },
          make: (knobs) => ({ kind: 'comparisons', loss: option.make(knobs) }),
        },
      ]
    })

/**
 * The objectives a policy can be tuned with, as one slot: DPO (default), IPO, SLiC, KTO, ORPO and SimPO on
 * comparisons, and GRPO, which samples groups of replies from the policy and moves towards those a verifier scores
 * above their group.
 *
 * @concept preference-optimisation
 * @index table Objectives for tuning a policy from preferences or a verifier.
 * @example
 * ```ts
 * import { preferenceObjectives } from 'omai-engine/agents'
 * preferenceObjectives.where((p) => p.online) // => ['grpo']
 * ```
 */
export const preferenceObjectives: OptionTable<PreferenceObjective, PreferenceObjectiveProperties> = optionTable(
  {
    ...Object.fromEntries(comparisonObjectives()),
    grpo: {
      description: 'group relative policy optimisation on a verifier: rewards standardised within each sampled group',
      space: dict({
        groupSize: int(2, 64, { default: 8, label: 'group size', description: 'Replies sampled per request' }),
        epochs: int(1, 16, { default: 1, label: 'epochs', description: 'Gradient steps on each sampled batch' }),
        clipRange: real(0.01, 1, { default: 0.2, label: 'clip', description: 'The clipping range of the surrogate' }),
        klCoefficient: real(0, 10, { default: 0, label: 'KL weight', description: 'Penalty on leaving the reference' }),
      }),
      properties: { online: true },
      make: (k) => ({
        kind: 'reward',
        groupSize: k['groupSize'] as number,
        epochs: k['epochs'] as number,
        clipRange: k['clipRange'] as number,
        klCoefficient: k['klCoefficient'] as number,
      }),
    },
  },
  { default: 'dpo', label: 'objective', description: 'what the policy is tuned on' },
)

/** The options of {@link preferencePolicyAlgorithm}. */
export interface PreferencePolicyOptions {
  /** The objective as a value of {@link preferenceObjectives} (default DPO); knobs left out take their defaults. */
  readonly objective?: SpaceValue
  /** Adam's learning rate (default 0.1). */
  readonly learningRate?: number
  /** Steps before the run is complete (default 100). */
  readonly steps?: number
}

/** The state of {@link preferencePolicyAlgorithm}. */
export interface PreferencePolicyState {
  /** The weight of each property `[F]`. */
  readonly weights: Tensor<'float64'>
  readonly optimiser: unknown
  readonly step: number
  /** The policy: the probability of each reply to each request `[P, A]`. */
  readonly probabilities: Tensor<'float64'>
  /** The objective: the loss on all comparisons at these weights, or the surrogate on the last sampled batch. */
  readonly loss: number
  /** The expected reward of a reply of the policy, averaged over the requests; NaN without a verifier. */
  readonly reward: number
  /** The mean over requests of KL(policy, reference). */
  readonly klFromReference: number
  /** The share of comparisons whose preferred reply gained more on the reference than the other (a tie counts half). */
  readonly agreement: number
  readonly gradientNorm: number
}

/** The tensors of a set of requests, shapes checked. */
function prepare(data: ReplyRequests): {
  features: Tensor
  reference: Value
  reward: Tensor | undefined
  P: number
  A: number
  F: number
} {
  const features = asTensor(data.features) as Tensor
  if (features.shape.length !== 3)
    throw new OmaiError('shape', `preferencePolicy: features ${features.shape} must be [requests, replies, properties]`)
  const [P = 0, A = 0, F = 0] = features.shape
  const table = (x: TensorLike, name: string): Tensor => {
    const t = asTensor(x) as Tensor
    if (t.shape.length !== 2 || t.shape[0] !== P || t.shape[1] !== A)
      throw new OmaiError('shape', `preferencePolicy: ${name} ${t.shape} must be [${P}, ${A}]`)
    return t
  }
  const reference = logSoftmax(table(data.reference, 'reference'))
  const reward = data.reward === undefined ? undefined : table(data.reward, 'reward')
  return { features: reshape(features, [P * A, F]) as Tensor, reference, reward, P, A, F }
}

/** What the weights add to each reply's log-probability `[P, A]`. */
const added = (features: Tensor, weights: Value, P: number, A: number): Value =>
  reshape(matmul(features, reshape(weights, [features.shape[1] ?? 0, 1])), [P, A])

/**
 * Tune a reply policy from preferences, as an algorithm: one Adam step on the chosen objective at each step, on all
 * the comparisons (DPO and its relatives) or on a fresh group of replies per request scored by the verifier (GRPO).
 * The run records the objective, the expected reward, the KL from the reference, the share of comparisons the policy
 * agrees with, the weights and the whole policy after every step. The key draws GRPO's replies; the other objectives
 * are deterministic.
 *
 * @param data - The requests with their comparisons, and a verifier's reward when there is one.
 * @param options - Objective, learning rate and steps.
 * @returns The algorithm.
 * @throws OmaiError with code `value` for GRPO without a reward or a comparison objective without comparisons, and
 *   `shape` for tables that disagree.
 * @concept preference-optimisation
 * @example
 * ```ts
 * import { preferencePolicyAlgorithm } from 'omai-engine/agents'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // One request with two replies, told apart by one property; the first is preferred.
 * const data = { features: [[[1], [0]]], reference: [[0, 0]], winners: [0], losers: [1], x: [0] }
 * const { state } = runAlgorithm(preferencePolicyAlgorithm(data, { steps: 30 }), { maxSteps: 30 })
 * state.weights.shape // => [1]
 * state.agreement // => 1
 * ```
 */
export function preferencePolicyAlgorithm(
  data: PreferenceData,
  options: PreferencePolicyOptions = {},
): Algorithm<PreferencePolicyState, never> {
  const config = completeOption(preferenceObjectives, options.objective)
  const objective = preferenceObjectives.make(config)
  const learningRate = options.learningRate ?? 0.1
  const steps = options.steps ?? 100
  if (!Number.isInteger(steps) || steps < 0)
    throw new OmaiError('value', 'preferencePolicy: steps must be a non-negative integer')
  const { features, reference, reward, P, A, F } = prepare(data)
  if (objective.kind === 'reward' && reward === undefined)
    throw new OmaiError('value', 'preferencePolicy: GRPO needs a reward for every reply')
  const winners = cast(asTensor(data.winners), 'int32') as Tensor<'int32'>
  const losers = cast(asTensor(data.losers), 'int32') as Tensor<'int32'>
  const n = winners.shape[0] ?? 0
  if ((losers.shape[0] ?? 0) !== n)
    throw new OmaiError('shape', 'preferencePolicy: there must be one loser for every winner')
  if (objective.kind === 'comparisons' && n === 0)
    throw new OmaiError('value', 'preferencePolicy: there are no comparisons to learn from')
  const optimiser = adam({ learningRate })
  const flat = (x: Value): Value => reshape(x, [P * A])
  const logPolicy = (weights: Value): Value => logSoftmax(add(reference, added(features, weights, P, A)))
  const flatReference = flat(reference)
  const klOf = (logp: Value): Value => mean(sum(mul(exp(logp), sub(logp, reference)), -1))

  const comparisonLoss = (loss: PreferenceLoss, weights: Value): Value => {
    const logp = flat(logPolicy(weights))
    return loss({
      policyChosen: take(logp, winners),
      policyRejected: take(logp, losers),
      referenceChosen: take(flatReference, winners),
      referenceRejected: take(flatReference, losers),
    })
  }

  const measure = (
    weights: Tensor<'float64'>,
    rest: { optimiser: unknown; step: number; loss: number; gradientNorm: number },
  ): PreferencePolicyState => {
    const logp = logPolicy(weights)
    const probabilities = exp(logp) as Tensor<'float64'>
    const gain = flat(added(features, weights, P, A))
    const margin = sub(take(gain, winners), take(gain, losers))
    const agreement =
      n === 0
        ? Number.NaN
        : toFlat(
            mean(add(cast(greater(margin, 0), 'float64'), mul(cast(equal(margin, 0), 'float64'), 0.5))) as Tensor,
          )[0]
    return {
      weights,
      probabilities,
      klFromReference: item(klOf(logp) as Tensor),
      reward: reward === undefined ? Number.NaN : item(mean(sum(mul(probabilities, reward), -1)) as Tensor),
      agreement: agreement as number,
      ...rest,
    }
  }

  // One gradient step from the weights on a function of them.
  const descend = (
    weights: Tensor<'float64'>,
    optimiserState: unknown,
    f: (w: Value) => Value,
  ): { weights: Tensor<'float64'>; optimiser: unknown; value: number; gradientNorm: number } => {
    const { value, grad } = valueAndGrad(f)(weights)
    const update = optimiser.update(grad as Tensor, optimiserState as never, weights)
    return {
      weights: primalOf(applyUpdates(weights, update.updates) as Value) as Tensor<'float64'>,
      optimiser: update.state,
      value: item(primalOf(value as Value) as Tensor),
      gradientNorm: item(globalNorm(grad as Tensor)),
    }
  }

  const sampled = (
    s: PreferencePolicyState,
    k: Key,
    step: Extract<PreferenceObjective, { kind: 'reward' }>,
  ): PreferencePolicyState => {
    const G = step.groupSize
    // Gumbel-max: a group of replies to every request, drawn from the policy.
    const logits = reshape(logPolicy(s.weights), [P, 1, A])
    const draws = argmax(add(logits, gumbel(foldIn(k, 0), [P, G, A])), -1) as Tensor<'int32'>
    const first = reshape(mul(arange(0, P, 1), A), [P, 1])
    const items = reshape(cast(add(cast(first, 'int32'), draws), 'int32'), [P * G]) as Tensor<'int32'>
    const rewards = reshape(take(reshape(reward as Tensor, [P * A]), items), [P, G])
    const advantages = reshape(groupAdvantages(rewards as Tensor).advantages, [P * G])
    const behaviour = stopGradient(take(flat(logPolicy(s.weights)), items))
    const surrogate = (w: Value): Value => {
      const logp = logPolicy(w)
      const clipped = neg(ppoClipObjective(take(flat(logp), items), behaviour, advantages, step.clipRange))
      return step.klCoefficient === 0 ? clipped : add(clipped, mul(step.klCoefficient, klOf(logp)))
    }
    let next = descend(s.weights, s.optimiser, surrogate)
    const loss = next.value
    for (let e = 1; e < step.epochs; e++) next = descend(next.weights, next.optimiser, surrogate)
    return measure(next.weights, {
      optimiser: next.optimiser,
      step: s.step + 1,
      loss,
      gradientNorm: next.gradientNorm,
    })
  }

  return {
    name: 'preferencePolicy',
    config: { objective: config as Json, learningRate, steps },
    schema: channels({
      metrics: {
        loss: { description: 'the objective the step minimised', direction: 'lower', quantity: 'objective' },
        ...(reward === undefined
          ? {}
          : { reward: { description: 'the expected reward of a reply of the policy', direction: 'higher' as const } }),
        klFromReference: { description: 'mean KL from the reference policy, in nats' },
        agreement: { description: 'the share of comparisons the policy agrees with', direction: 'higher' },
        gradientNorm: {
          description: 'the norm of the gradient of the step',
          direction: 'lower',
          quantity: 'stationarity',
        },
      },
      tensors: {
        weights: { role: 'param', description: 'the weight of each property of a reply', shape: [F] },
        probabilities: { role: 'state', description: 'the policy over the replies to each request', shape: [P, A] },
      },
    }),
    init: () => {
      const weights = zeros([F]) as Tensor<'float64'>
      return measure(weights, {
        optimiser: optimiser.init(weights),
        step: 0,
        loss: objective.kind === 'comparisons' ? item(comparisonLoss(objective.loss, weights) as Tensor) : 0,
        gradientNorm: 0,
      })
    },
    step: (s, ctx) => {
      if (objective.kind === 'reward') return sampled(s, ctx.key, objective)
      const next = descend(s.weights, s.optimiser, (w) => comparisonLoss(objective.loss, w))
      // The loss reported is the one at the new weights.
      return measure(next.weights, {
        optimiser: next.optimiser,
        step: s.step + 1,
        loss: item(comparisonLoss(objective.loss, next.weights) as Tensor),
        gradientNorm: next.gradientNorm,
      })
    },
    done: (s) =>
      !Number.isFinite(s.loss) || !Number.isFinite(s.klFromReference)
        ? 'diverged'
        : s.step >= steps
          ? 'completed'
          : undefined,
    reason: (_s, _t, status) => {
      if (status === 'diverged') return 'the objective or the policy is not finite'
      return status === 'completed' ? `all ${steps} updates are done` : undefined
    },
    observe: (s) => ({
      metrics: {
        loss: s.loss,
        ...(reward === undefined ? {} : { reward: s.reward }),
        klFromReference: s.klFromReference,
        agreement: s.agreement,
        gradientNorm: s.gradientNorm,
      },
      tensors: {
        weights: { role: 'param', value: s.weights },
        probabilities: { role: 'state', value: s.probabilities },
      },
    }),
  }
}

/** The hyperparameters of {@link preferencePolicy}. */
export interface PreferencePolicyHyper {
  /** The objective, a value of {@link preferenceObjectives} (default `{ kind: 'dpo' }`). */
  readonly objective: SpaceValue
  readonly learningRate: number
  readonly steps: number
}

const defaults: PreferencePolicyHyper = { objective: { kind: 'dpo' }, learningRate: 0.1, steps: 100 }

/** What a fitted policy learnt, as plain JSON. */
export type PreferencePolicyParams = {
  /** The weight of each property of a reply. */
  readonly weights: number[]
  readonly featureNames: string[]
}

/** The answers of a query over requests. */
export interface PreferencePolicyAnswers {
  /** The likeliest reply to each request. */
  readonly predicted: number[]
  /** The probability of each reply `[requests, replies]`. */
  readonly proba: Tensor<'float64'>
}

/** What a fit reports, at every step. */
export interface PreferencePolicyFitChannels {
  readonly 'policy/loss': RealSteps
  readonly 'policy/reward': RealSteps
  readonly 'policy/klFromReference': RealSteps
  readonly 'policy/agreement': RealSteps
  readonly 'policy/gradientNorm': RealSteps
  readonly 'policy/weights': TensorSteps<'float64'>
  readonly 'policy/probabilities': TensorSteps<'float64'>
}

/** What lies behind a fitted policy's answer. */
export interface PreferencePolicyPredictChannels {
  /** The reference policy's log-probability of each reply `[requests, replies]`. */
  readonly 'query/reference': Tensor<'float64'>
  /** What each property adds to each reply's log-probability before normalising `[requests, replies, properties]`. */
  readonly 'query/contributions': Tensor<'float64'>
}

const FIT: ChannelTable<PreferencePolicyFitChannels> = {
  'policy/loss': stepChannels.real('the objective the step minimised', 'lower'),
  'policy/reward': onlyWhen('with a reward', stepChannels.real('the expected reward of the policy', 'higher')),
  'policy/klFromReference': stepChannels.real('mean KL from the reference policy, in nats'),
  'policy/agreement': stepChannels.real('the share of comparisons the policy agrees with', 'higher'),
  'policy/gradientNorm': stepChannels.real('the norm of the gradient of the step', 'lower'),
  'policy/weights': stepChannels.float64('the weight of each property of a reply', 'properties'),
  'policy/probabilities': stepChannels.float64('the probability of each reply', 'requests', 'replies'),
}

const PREDICT: ChannelTable<PreferencePolicyPredictChannels> = {
  'query/reference': onceChannel(
    'the log-probability of each reply under the reference',
    valueTypes.float64(['inputs', 'replies']),
  ),
  'query/contributions': onceChannel(
    'what each property adds to a reply before normalising',
    valueTypes.float64(['inputs', 'replies', 'properties']),
  ),
}

/** The query chain over requests; the observable base passes what a query is given through as it is. */
function queryChain(params: PreferencePolicyParams): Chain<PreferencePolicyAnswers, PreferencePolicyPredictChannels> {
  return (x, step) => {
    const requests = step('requests', () => prepare(x as unknown as ReplyRequests))
    const contributions = step('query/contributions', () => {
      const { features, P, A, F } = requests()
      if (F !== params.weights.length)
        throw new OmaiError('shape', `preferencePolicy: ${F} properties, fitted on ${params.weights.length}`)
      return reshape(mul(features, tensor(params.weights)), [P, A, F]) as Tensor<'float64'>
    })
    const proba = step(
      'proba',
      () => exp(logSoftmax(add(requests().reference, sum(contributions(), -1)))) as Tensor<'float64'>,
    )
    return {
      answers: {
        predicted: step('predicted', () => toFlat(argmax(proba(), -1) as Tensor)),
        proba,
      },
      channels: {
        'query/reference': step('query/reference', () => requests().reference as Tensor<'float64'>),
        'query/contributions': contributions,
      },
    }
  }
}

/** A fitted policy. */
export interface PreferencePolicyFitted<FC = NoChannels, C = NoChannels> {
  readonly estimator: 'agents/preferencePolicy'
  readonly kind: 'other'
  /** The learnt weights (plain JSON; see `serialise`). */
  readonly params: PreferencePolicyParams
  /** The tape of the fit. */
  readonly run: Run
  /** The likeliest reply to each request. */
  predict(requests: ReplyRequests): number[]
  /** The probability of each reply to each request `[P, A]`. */
  probabilities(requests: ReplyRequests): Tensor<'float64'>
  /** The expected reward of the policy's reply, averaged over the requests (higher is better). */
  score(requests: ReplyRequests): number
  /** The fit channels switched on. */
  readonly observed: Chosen<PreferencePolicyFitChannels & StandardChannels, FC>
  /** Every answer about the requests in one object, with what was observed on the way. */
  query(requests: ReplyRequests): Query<PreferencePolicyAnswers, PreferencePolicyPredictChannels & StandardChannels, C>
  /** The same fitted policy with other predict channels. */
  withObservables<
    const U extends ChannelChoices<PreferencePolicyPredictChannels & StandardChannels> = NoChannels,
  >(choices: {
    readonly predict?: WrittenChoices<U, PreferencePolicyPredictChannels & StandardChannels>
  }): PreferencePolicyFitted<FC, U>
  serialise(): SerialisedFitted
}

/** A session of the fit, with the policy at any step. */
export type PreferencePolicySession = Omit<
  IterativeSession<PreferencePolicyState, PreferencePolicyParams, Verbs, IterativePath<never>>,
  'fittedAt'
> & { fittedAt(t: number): PreferencePolicyFitted }

/** The estimator returned by {@link preferencePolicy}. */
export interface PreferencePolicyEstimator<FC = NoChannels, C = NoChannels> {
  readonly name: 'agents/preferencePolicy'
  readonly kind: 'other'
  readonly hyper: PreferencePolicyHyper
  readonly hyperSpace: ReturnType<typeof dict>
  /** What this model can report, by phase and name. */
  readonly channels: ChannelListing<
    PreferencePolicyFitChannels & StandardChannels,
    PreferencePolicyPredictChannels & StandardChannels
  >
  /** The same estimator with these channels switched on and every other off. */
  withObservables<
    const U extends ChannelChoices<PreferencePolicyFitChannels & StandardChannels> = NoChannels,
    const W extends ChannelChoices<PreferencePolicyPredictChannels & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, PreferencePolicyFitChannels & StandardChannels>
    readonly predict?: WrittenChoices<W, PreferencePolicyPredictChannels & StandardChannels>
  }): PreferencePolicyEstimator<U, W>
  /** Tune on requests and comparisons (`preferenceData`). */
  fit(
    data: PreferenceData,
    options?: ObservableFitOptions<PreferencePolicyFitChannels, never>,
  ): PreferencePolicyFitted<FC, C>
  /** Rebuild a fitted policy from its weights. */
  revive(params: Json): PreferencePolicyFitted<FC, C>
  /** A copy with some hyperparameters changed. */
  with(changes: Partial<PreferencePolicyHyper>): PreferencePolicyEstimator<FC, C>
  /** The method of the fit on a dataset, to drive as a session or to read its contract. */
  method(data: PreferenceData): Method<PreferencePolicyState, Config, IterativePath<never>>
  /** A session of the fit: live by default, with the policy at any step. */
  session(data: PreferenceData, options?: IterativeSessionOptions<IterativePath<never>>): PreferencePolicySession
}

const space = dict({
  objective: preferenceObjectives.space,
  learningRate: real(1e-4, 1, { log: true, default: 0.1, label: 'learning rate', description: "Adam's step size" }),
  steps: int(0, 10_000, { default: 100, label: 'steps', description: 'Gradient steps; 0 leaves the reference' }),
})

const paramsOf = (s: PreferencePolicyState, data: LearnData): PreferencePolicyParams => ({
  weights: toFlat(s.weights),
  featureNames: [...((data as PreferenceData).featureNames ?? [])],
})

const baseOf = (hyper: PreferencePolicyHyper) =>
  observable<
    PreferencePolicyHyper,
    PreferencePolicyState,
    PreferencePolicyParams,
    Verbs,
    never,
    PreferencePolicyAnswers,
    PreferencePolicyFitChannels,
    PreferencePolicyPredictChannels
  >(
    {
      name: 'agents/preferencePolicy',
      kind: 'other',
      defaults: hyper,
      hyperSpace: () => space,
      algorithm: (data, h) => preferencePolicyAlgorithm(data as PreferenceData, h),
      maxSteps: (h) => h.steps,
      params: (s, data) => paramsOf(s, data),
      channels: { fit: FIT, predict: PREDICT },
      chain: (params) => queryChain(params),
      verbs: () => ({}),
      contract: (data): Contract<PreferencePolicyState, never> => {
        const source = (
          description: string,
          compute: (s: PreferencePolicyState) => number | Tensor,
        ): ReturnType<typeof derived<PreferencePolicyState>> => derived<PreferencePolicyState>({ description, compute })
        return {
          'policy/loss': source('the objective the step minimised', (s) => s.loss),
          ...((data as PreferenceData).reward === undefined
            ? {}
            : { 'policy/reward': source('the expected reward of the policy', (s) => s.reward) }),
          'policy/klFromReference': source('mean KL from the reference policy', (s) => s.klFromReference),
          'policy/agreement': source('the share of comparisons the policy agrees with', (s) => s.agreement),
          'policy/gradientNorm': source('the norm of the gradient of the step', (s) => s.gradientNorm),
          'policy/weights': source('the weight of each property', (s) => s.weights),
          'policy/probabilities': source('the probability of each reply', (s) => s.probabilities),
        } as unknown as Contract<PreferencePolicyState, never>
      },
    },
    hyper,
  )

type Base = ObservableEstimator<
  PreferencePolicyHyper,
  PreferencePolicyState,
  PreferencePolicyParams,
  Verbs,
  never,
  PreferencePolicyAnswers,
  PreferencePolicyFitChannels,
  PreferencePolicyPredictChannels
>

/** What the base's fitted value gives the policy's. */
interface Observed<C> {
  readonly params: PreferencePolicyParams
  readonly run: Run
  readonly observed: unknown
  query(x: TensorLike): Query<PreferencePolicyAnswers, PreferencePolicyPredictChannels & StandardChannels, C>
  withObservables(choices: unknown): unknown
}

function fittedOf<FC, C>(fitted: Observed<C>): PreferencePolicyFitted<FC, C> {
  const { params } = fitted
  const query = (requests: ReplyRequests) => fitted.query(requests as unknown as TensorLike)
  return {
    estimator: 'agents/preferencePolicy',
    kind: 'other',
    params,
    run: fitted.run,
    predict: (requests) => query(requests).predicted,
    probabilities: (requests) => query(requests).proba,
    score: (requests) => {
      if (requests.reward === undefined)
        throw new OmaiError('value', 'preferencePolicy: a score needs the reward of every reply')
      return item(mean(sum(mul(query(requests).proba, requests.reward), -1)) as Tensor)
    },
    observed: fitted.observed as PreferencePolicyFitted<FC, C>['observed'],
    query,
    withObservables: (next) => fittedOf(fitted.withObservables(next) as never),
    serialise: () => ({ estimator: 'agents/preferencePolicy', params: params as unknown as Json }),
  }
}

// A union value must be whole, so the knobs an objective leaves out are filled with their defaults.
const whole = (hyper: PreferencePolicyHyper): PreferencePolicyHyper => ({
  ...hyper,
  objective: completeOption(preferenceObjectives, hyper.objective),
})

function estimatorOf<FC, C>(base: Base, hyper: PreferencePolicyHyper): PreferencePolicyEstimator<FC, C> {
  const wrap = (fitted: unknown): PreferencePolicyFitted<FC, C> => fittedOf<FC, C>(fitted as Observed<C>)
  return {
    name: 'agents/preferencePolicy',
    kind: 'other',
    hyper,
    hyperSpace: space,
    channels: base.channels,
    withObservables: (choices) => estimatorOf(base.withObservables(choices as never) as unknown as Base, hyper),
    fit: (data, options) => wrap(base.fit(data, options as never)),
    revive: (params) => wrap(base.revive(params)),
    with: (changes) => {
      const next = whole(estimatorOptions('preferencePolicy', hyper, changes))
      return estimatorOf<FC, C>(base.with(next) as unknown as Base, next)
    },
    method: (data) => base.method(data) as unknown as Method<PreferencePolicyState, Config, IterativePath<never>>,
    session: (data, options) => {
      const inner = base.session(data, options) as unknown as Session<PreferencePolicyState, Config, never>
      return fittedSession<PreferencePolicyState, PreferencePolicyParams, Verbs, never>(
        inner,
        (state) => wrap(base.revive(paramsOf(state, data) as unknown as Json)) as never,
      ) as unknown as PreferencePolicySession
    },
  }
}

/**
 * A reply policy tuned from preferences. `fit` takes requests with their candidate replies and a rater's comparisons
 * (`preferenceData`) and tunes the weights of a softmax over the replies, starting from the reference policy, by the
 * chosen objective: DPO and its relatives learn from the comparisons alone, GRPO samples replies and learns from a
 * verifier's reward. The fitted value answers new requests (`predict`, `probabilities`, `score`) and the tape shows
 * the policy moving: its probabilities, weights, expected reward and distance from the reference at every step.
 *
 * @param hyper - Objective, learning rate and steps, as {@link PreferencePolicyHyper}.
 * @returns The estimator.
 * @concept preference-optimisation
 * @concept policy-gradient
 * @index estimator Reply policy tuned by DPO, IPO or GRPO, watched step by step.
 * @reference Rafailov et al. (2023), Direct preference optimization: your language model is secretly a reward model.
 * @example
 * ```ts
 * import { preferenceData, preferencePolicy } from 'omai-engine/agents'
 * import { generate } from 'omai-engine/data'
 * import { replyPreferences } from 'omai-engine/datasets'
 * const made = generate(replyPreferences)
 * const data = preferenceData(made.data, (made.truth?.extra as { reward: number[][] }).reward)
 * const before = preferencePolicy({ steps: 1, learningRate: 1e-4 }).fit(data).score(data)
 * const after = preferencePolicy().fit(data).score(data)
 * after > before + 1 // => true
 * ```
 */
export function preferencePolicy(hyper: Partial<PreferencePolicyHyper> = {}): PreferencePolicyEstimator {
  checkOptions('agents/preferencePolicy', hyper, { objective: 'any', learningRate: 'number', steps: 'number' })
  const full = whole({ ...defaults, ...hyper })
  return estimatorOf(baseOf(full), full)
}
