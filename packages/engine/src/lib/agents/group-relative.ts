/**
 * Group relative policy optimisation (Shao et al. 2024; DeepSeek-AI 2025) on a softmax policy over a fixed set of
 * responses: the way reasoning models are trained against a verifier. Each step answers a batch of prompts with a group
 * of sampled responses each, scores them, standardises the rewards inside each group into advantages (no value
 * function), and takes a clipped policy-gradient step with an optional KL penalty to the starting policy.
 * `groupAdvantages` is the standardisation alone; `grpoAlgorithm` is the training loop as an `Algorithm`.
 */
import { stopGradient, valueAndGrad } from '../autodiff/index.ts'
import type { Json } from '../base/index.ts'
import { OmaiError } from '../base/index.ts'
import { adam, applyUpdates, globalNorm, type LearningRate } from '../optim/index.ts'
import { categorical, foldIn, type Key } from '../random/index.ts'
import {
  add,
  asTensor,
  cast,
  div,
  exp,
  greater,
  item,
  logSoftmax,
  mean,
  mul,
  neg,
  primalOf,
  reshape,
  sqrt,
  square,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor as tensorSource,
  withContract,
} from '../trace/index.ts'
import { ppoClipObjective } from './policy-gradient.ts'

/** Advantages of groups of responses, and which groups carried no signal. */
export interface GroupAdvantages {
  /** `(reward - group mean) / group std` for each response `[prompts, group]`; 0 in a group whose rewards are all equal. */
  readonly advantages: Value
  /** 1 for each prompt whose group had equal rewards (no gradient), else 0 `[prompts]`. */
  readonly equal: Value
}

/**
 * The group-relative advantages of GRPO: within each prompt's group of responses, the reward minus the group mean,
 * divided by the group's standard deviation (population form). A group whose rewards are all equal has no preferred
 * response and gets advantage 0 (rather than dividing 0 by 0).
 *
 * @param rewards - Rewards `[prompts, group]`.
 * @param options - `standardise`: divide by the group std (default true; false keeps the centred reward, as Dr. GRPO does); `epsilon`: a group whose std is below this counts as equal (default 1e-8).
 * @returns The advantages and the indicator of groups with no spread.
 * @throws OmaiError with code `shape` unless `rewards` is a matrix.
 * @concept policy-gradient
 * @index function Group-relative advantages of GRPO: rewards standardised within each prompt's group.
 * @reference Shao et al. (2024), DeepSeekMath: pushing the limits of mathematical reasoning in open language models.
 * @example
 * ```ts
 * import { groupAdvantages } from 'omai-engine/agents'
 * import { toFlat } from 'omai-engine/tensor'
 * // Two responses right out of four, and a group that agrees.
 * const g = groupAdvantages([[1, 0, 1, 0], [1, 1, 1, 1]])
 * toFlat(g.advantages) // => [1, -1, 1, -1, 0, 0, 0, 0]
 * toFlat(g.equal) // => [0, 1]
 * ```
 */
export function groupAdvantages(
  rewards: TensorLike,
  options: { readonly standardise?: boolean; readonly epsilon?: number } = {},
): GroupAdvantages {
  const r = asTensor(rewards)
  if (r.shape.length !== 2)
    throw new OmaiError('shape', `groupAdvantages: rewards must be [prompts, group], got [${r.shape}]`)
  const centred = sub(r, mean(r, 1, true))
  const std = sqrt(mean(square(centred), 1, true))
  const flat = greater(options.epsilon ?? 1e-8, std)
  const scale = options.standardise === false ? 1 : where(flat, 1, std)
  const advantages = where(flat, 0, div(centred, scale))
  return { advantages, equal: reshape(cast(flat, 'float64'), [r.shape[0] ?? 0]) }
}

/** What GRPO trains against: the number of responses the policy chooses between, and a verifier that scores a batch. */
export interface GrpoTask {
  /** The number of responses (actions) the policy chooses between. */
  readonly responses: number
  /**
   * The reward of each sampled response. Row i of `responses` (an int32 tensor `[prompts, group]`) is the group of
   * responses to prompt i; the task draws its prompts (and any luck in the verifier) from `key`, the same prompt for
   * every response of a row.
   */
  reward(responses: Value, key: Key): TensorLike
}

/** Options of {@link grpoAlgorithm}. */
export interface GrpoOptions {
  /** Responses per prompt, G (default 8). */
  readonly groupSize?: number
  /** Prompts per step (default 16). */
  readonly prompts?: number
  /** Adam's learning rate (default 0.05). */
  readonly learningRate?: LearningRate
  /** The starting logits `[responses]`, also the reference of the KL penalty (default zeros: uniform). */
  readonly initialLogits?: TensorLike
  /** The clipping range of the surrogate (default 0.2). */
  readonly clipRange?: number
  /** The weight of the KL penalty to the starting policy, estimated on the sampled responses (default 0). */
  readonly klCoefficient?: number
  /** Gradient steps on each batch (default 1: on-policy, the ratio is 1 and nothing is clipped). */
  readonly epochs?: number
  /** Divide advantages by the group std (default true). */
  readonly standardise?: boolean
  /** Steps before the algorithm reports completion (default 100). */
  readonly steps?: number
}

/** The state of {@link grpoAlgorithm}. */
export interface GrpoState {
  readonly logits: Value
  /** The starting logits, kept for the KL penalty. */
  readonly reference: Value
  readonly optimiser: unknown
  readonly step: number
  /** The batch's mean reward at the last step. */
  readonly reward: number
  /** The share of groups at the last step whose rewards were all equal. */
  readonly equalGroups: number
  /** The norm of the gradient of the last update. */
  readonly gradientNorm: number
}

/** The paths of {@link grpoAlgorithm}. */
export type GrpoPath = 'grpo/reward' | 'grpo/equalGroups' | 'grpo/gradientNorm' | 'grpo/policy'

/** What a GRPO run logs. */
export const grpoContract: Contract<GrpoState, GrpoPath> = defineContract({
  'grpo/reward': scalar({
    description: "the batch's mean reward before the update",
    direction: 'higher',
    quantity: 'objective',
  }),
  'grpo/equalGroups': scalar({ description: 'the share of groups whose rewards were all equal (no gradient)' }),
  'grpo/gradientNorm': scalar({
    description: 'global norm of the gradient of the update',
    direction: 'lower',
    quantity: 'stationarity',
  }),
  'grpo/policy': tensorSource({
    role: 'param',
    shape: ['responses'],
    description: 'the policy over responses after the update',
  }),
})

/** What {@link grpoAlgorithm} writes. */
export interface GrpoChannels {
  readonly 'grpo/reward': RealSteps
  readonly 'grpo/equalGroups': RealSteps
  readonly 'grpo/gradientNorm': RealSteps
  readonly logits: TensorSteps<'float64'>
  readonly 'grpo/policy': TensorSteps<'float64'>
}

/**
 * The channels of {@link grpoAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { grpoChannels } from 'omai-engine/agents'
 * Object.keys(grpoChannels).length // => 5
 * ```
 */
export const grpoChannels: ChannelTable<GrpoChannels> = {
  'grpo/reward': stepChannels.real(grpoContract['grpo/reward'].description, 'higher'),
  'grpo/equalGroups': stepChannels.real(grpoContract['grpo/equalGroups'].description),
  'grpo/gradientNorm': stepChannels.real(grpoContract['grpo/gradientNorm'].description, 'lower'),
  logits: stepChannels.float64('the logits over the responses', 'responses'),
  'grpo/policy': stepChannels.float64(grpoContract['grpo/policy'].description, 'responses'),
}

/**
 * Train a softmax policy over a fixed set of responses with group relative policy optimisation, as an algorithm. Each
 * step samples `prompts` x `groupSize` responses from the policy, asks the task for their rewards, standardises
 * them within each group ({@link groupAdvantages}) and takes `epochs` Adam steps on the clipped surrogate
 * ({@link ppoClipObjective}) plus `klCoefficient` times the KL estimate to the starting policy. With one epoch the
 * step is exactly the on-policy gradient `mean(A grad log pi)`. The run logs the mean reward, the share of groups
 * without signal and the policy.
 *
 * @param task - The responses to choose between and the verifier.
 * @param options - Group size, prompts per step, learning rate, starting logits, clipping, KL weight, epochs, steps.
 * @returns The algorithm (its key draws the responses and the prompts).
 * @throws OmaiError with code `value` for fewer than two responses, a group or batch below 1, and `shape` for starting logits or rewards of the wrong shape.
 * @concept policy-gradient
 * @index algorithm GRPO: softmax policy trained with group-standardised advantages and a clipped step.
 * @reference Shao et al. (2024), DeepSeekMath: pushing the limits of mathematical reasoning in open language models.
 * @example
 * ```ts
 * import { grpoAlgorithm } from 'omai-engine/agents'
 * import { runAlgorithm } from 'omai-engine/trace'
 * import { take, tensor } from 'omai-engine/tensor'
 * // Three responses, the second always right: the policy moves to it.
 * const table = tensor([0, 1, 0])
 * const task = { responses: 3, reward: (responses) => take(table, responses) }
 * const r = runAlgorithm(grpoAlgorithm(task, { steps: 60, learningRate: 0.2 }), { maxSteps: 60, seed: 0 })
 * r.state.reward > 0.8 // => true
 * ```
 */
export function grpoAlgorithm(task: GrpoTask, options: GrpoOptions = {}): Algorithm<GrpoState, keyof GrpoChannels> {
  const A = task.responses
  const G = options.groupSize ?? 8
  const X = options.prompts ?? 16
  const clipRange = options.clipRange ?? 0.2
  const beta = options.klCoefficient ?? 0
  const epochs = options.epochs ?? 1
  const steps = options.steps ?? 100
  if (!Number.isInteger(A) || A < 2)
    throw new OmaiError('value', 'grpoAlgorithm: the task needs at least two responses')
  for (const [name, v] of [
    ['groupSize', G],
    ['prompts', X],
    ['epochs', epochs],
  ] as const)
    if (!Number.isInteger(v) || v < 1) throw new OmaiError('value', `grpoAlgorithm: ${name} must be a positive integer`)
  const optimiser = adam({ learningRate: options.learningRate ?? 0.05 })
  return {
    name: 'grpo',
    config: { responses: A, groupSize: G, prompts: X, clipRange, klCoefficient: beta, epochs, steps } as Json,
    schema: withContract(
      channels({ tensors: { logits: { role: 'param', description: grpoChannels.logits.description, shape: [A] } } }),
      grpoContract,
    ),
    init: () => {
      const logits =
        options.initialLogits === undefined ? zeros([A]) : (primalOf(asTensor(options.initialLogits)) as Tensor)
      if (logits.shape.length !== 1 || logits.shape[0] !== A)
        throw new OmaiError('shape', `grpoAlgorithm: initialLogits must have ${A} entries`)
      return {
        logits,
        reference: logits,
        optimiser: optimiser.init(logits),
        step: 0,
        reward: Number.NaN,
        equalGroups: 0,
        gradientNorm: 0,
      }
    },
    step: (s, ctx) => {
      const policy = exp(logSoftmax(s.logits))
      const draws = categorical(foldIn(ctx.key, 0), policy, [X * G])
      const responses = reshape(draws, [X, G])
      const rewards = asTensor(task.reward(responses, foldIn(ctx.key, 1)))
      if (rewards.shape.length !== 2 || rewards.shape[0] !== X || rewards.shape[1] !== G)
        throw new OmaiError(
          'shape',
          `grpoAlgorithm: the task returned rewards of shape [${rewards.shape}], not [${X}, ${G}]`,
        )
      const { advantages, equal } = groupAdvantages(rewards, {
        ...(options.standardise === undefined ? {} : { standardise: options.standardise }),
      })
      const flatAdvantages = reshape(advantages, [X * G])
      const behaviour = stopGradient(take(logSoftmax(s.logits), draws))
      const reference = take(logSoftmax(s.reference), draws)
      const objective = valueAndGrad((th: Value): Value => {
        const logProb = take(logSoftmax(th), draws)
        const surrogate = neg(ppoClipObjective(logProb, behaviour, flatAdvantages, clipRange))
        if (beta === 0) return surrogate
        // The k3 estimator of KL(pi || reference) on the sampled responses: exp(d) - d - 1 with d = log ref - log pi.
        const d = sub(reference, logProb)
        return add(surrogate, mul(beta, mean(sub(sub(exp(d), d), 1))))
      })
      let logits: Value = s.logits
      let state = s.optimiser as unknown[]
      let gradientNorm = 0
      for (let e = 0; e < epochs; e++) {
        const { grad } = objective(logits)
        if (e === epochs - 1) gradientNorm = item(globalNorm(grad as Tensor))
        const update = optimiser.update(grad as Tensor, state, logits)
        state = update.state
        logits = applyUpdates(logits, update.updates) as Value
      }
      const reward = toFlat(mean(rewards))[0] as number
      const equalGroups = toFlat(mean(equal))[0] as number
      ctx.log('grpo/reward', reward)
      ctx.log('grpo/equalGroups', equalGroups)
      ctx.log('grpo/gradientNorm', gradientNorm)
      if (ctx.wants('grpo/policy')) ctx.log('grpo/policy', primalOf(exp(logSoftmax(logits))) as Tensor)
      return { logits, reference: s.reference, optimiser: state, step: s.step + 1, reward, equalGroups, gradientNorm }
    },
    // The reward of the start state is not a number: no batch has been drawn.
    done: (s) =>
      (s.step === 0 ? undefined : divergedIfNotFinite(s.reward, s.gradientNorm)) ??
      (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) => {
      if (status === 'diverged') return 'the reward or the gradient norm is not finite'
      return status === 'completed' ? `all ${steps} updates are done` : undefined
    },
    // The numbers of a step are the contract's paths, labelled with the step that drew the batch.
    observe: (s): ObservationOf<GrpoChannels> => ({ tensors: { logits: { role: 'param', value: s.logits } } }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as GrpoState,
  }
}
