/**
 * Discrete diffusion on token sequences with an absorbing state (masked diffusion, Austin et al. 2021; Sahoo et al. 2024;
 * Shi et al. 2024): the forward process hides each token behind a mask symbol with a probability m(t) that rises from 0
 * to 1 ({@link maskingSchedule}, {@link absorbingForward}); a network that predicts the hidden tokens is trained on the
 * masked cross-entropy weighted by m'(t) / m(t), which is the continuous-time negative ELBO ({@link maskedDiffusionLoss});
 * and the reverse process reveals the positions round by round ({@link unmaskSampler}, a stepped `Algorithm`). The
 * uniform-transition variant of D3PM is {@link uniformForward}.
 */

import { OmaiError } from '../base/index.ts'
import { type MaskRounding, maskSchedule } from '../nn/index.ts'
import { foldIn, gumbel, type Key, randint, uniform } from '../random/index.ts'
import {
  add,
  argmax,
  argsort,
  asTensor,
  cast,
  expandDims,
  full,
  less,
  log,
  logicalAnd,
  logicalNot,
  logSoftmax,
  mean,
  mul,
  neg,
  ones,
  promoteFloat,
  reshape,
  sum,
  type Tensor,
  type TensorLike,
  takeAlongAxis,
  tensor,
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
  Log,
  type LogSpec,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor as tensorSource,
  withContract,
} from '../trace/index.ts'
import { divergedState, withShapes } from './_shared.ts'

// --- The masking schedule ----------------------------------------------------------------------------------------------

/** The named masking schedules. */
export type MaskingKind = 'linear' | 'cosine'

/**
 * A masking schedule: the probability m(t) that a token is hidden at time t in [0, 1] (m(0) = 0, m(1) = 1), its
 * derivative, and the weight m'(t) / m(t) of the masked cross-entropy in the negative ELBO.
 *
 * @index structure Masking schedule of absorbing discrete diffusion: rate m(t) and ELBO weight.
 */
export interface MaskingSchedule {
  readonly name: string
  /** m(t), the probability that a token is masked at time t. */
  rate(t: number): number
  /** m'(t). */
  derivative(t: number): number
  /** m'(t) / m(t), unbounded as t goes to 0. */
  weight(t: number): number
}

/**
 * A masking schedule by name, or from its rate and derivative. 'linear' is m(t) = t (weight 1 / t); 'cosine' is m(t) =
 * sin(pi t / 2), which keeps most tokens masked through the early (noisy) times and is MaskGIT's cos(pi r / 2) in the
 * share r = 1 - t revealed.
 *
 * @param kind - 'linear', 'cosine', or `{ name, rate, derivative }` of your own (m(0) = 0, m(1) = 1, increasing).
 * @returns The schedule.
 * @throws OmaiError with code `value` for an unknown name.
 * @concept discrete-diffusion
 * @index function Masking schedule of absorbing discrete diffusion: linear or cosine.
 * @example
 * ```ts
 * import { maskingSchedule } from 'omai-engine/stochastic'
 * maskingSchedule('linear').weight(0.25) // => 4
 * maskingSchedule('cosine').rate(1) // => 1
 * ```
 */
export function maskingSchedule(
  kind:
    | MaskingKind
    | {
        readonly name?: string
        readonly rate: (t: number) => number
        readonly derivative: (t: number) => number
      },
): MaskingSchedule {
  if (typeof kind !== 'string') return build(kind.name ?? 'custom', kind.rate, kind.derivative)
  switch (kind) {
    case 'linear':
      return build(
        'linear',
        (t) => t,
        () => 1,
      )
    case 'cosine':
      return build(
        'cosine',
        (t) => Math.sin((Math.PI * t) / 2),
        (t) => (Math.PI / 2) * Math.cos((Math.PI * t) / 2),
      )
    default:
      throw new OmaiError('value', `maskingSchedule: unknown schedule ${String(kind)}`)
  }
}

function build(name: string, rate: (t: number) => number, derivative: (t: number) => number): MaskingSchedule {
  return { name, rate, derivative, weight: (t) => derivative(t) / rate(t) }
}

const resolve = (s: MaskingSchedule | MaskingKind): MaskingSchedule => (typeof s === 'string' ? maskingSchedule(s) : s)

/** One number per sample as a column `[N, 1, ...]` against tokens `[N, ...]`, or a scalar. */
function perSample(values: readonly number[], like: Value): Value {
  if (like.shape.length < 2 || (like.shape[0] ?? 0) !== values.length)
    throw new OmaiError('shape', `one time per sequence needs tokens [${values.length}, ...], got [${like.shape}]`)
  return reshape(tensor([...values]), [values.length, ...like.shape.slice(1).map(() => 1)])
}

// --- The forward processes ---------------------------------------------------------------------------------------------

/** Options of {@link absorbingForward}. */
export interface AbsorbingForwardOptions {
  /** The id written at masked positions (outside the vocabulary, or the model's mask token). */
  readonly maskId: number
  /** The schedule (default 'linear'). */
  readonly schedule?: MaskingSchedule | MaskingKind
}

/**
 * The absorbing forward process q(x_t | x_0): each token is replaced by the mask id, independently, with probability
 * m(t); a masked token stays masked. Any shape of tokens; with one time per sequence the first axis indexes sequences.
 *
 * @param tokens - Integer token ids `[N, ...]` (or one sequence `[L]` with a single time).
 * @param t - The time in [0, 1], or one per sequence.
 * @param k - The random key.
 * @param options - The mask id and the schedule.
 * @returns The corrupted tokens (int32) and which positions are masked (bool), shaped like `tokens`.
 * @throws OmaiError with code `shape` when the number of times is not the number of sequences.
 * @concept discrete-diffusion
 * @index function Absorbing-state forward noising of tokens: mask each with probability m(t).
 * @example
 * ```ts
 * import { key } from 'omai-engine/random'
 * import { absorbingForward } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * // At t = 1 every token is masked; at t = 0 none is.
 * toArray(absorbingForward([[5, 6]], 1, key(0), { maskId: 9 }).tokens) // => [[9, 9]]
 * toArray(absorbingForward([[5, 6]], 0, key(0), { maskId: 9 }).tokens) // => [[5, 6]]
 * ```
 */
export function absorbingForward(
  tokens: TensorLike,
  t: number | readonly number[],
  k: Key,
  options: AbsorbingForwardOptions,
): { readonly tokens: Value; readonly masked: Value } {
  const schedule = resolve(options.schedule ?? 'linear')
  const x = cast(asTensor(tokens), 'int32')
  const rate =
    typeof t === 'number'
      ? schedule.rate(t)
      : perSample(
          t.map((u) => schedule.rate(u)),
          x,
        )
  const masked = less(uniform(k, [...x.shape]), rate)
  return { tokens: where(masked, options.maskId, x), masked }
}

/** Options of {@link uniformForward}. */
export interface UniformForwardOptions {
  /** The number of token ids. */
  readonly vocabulary: number
  /** The schedule: the probability m(t) that a token is redrawn (default 'linear'). */
  readonly schedule?: MaskingSchedule | MaskingKind
}

/**
 * The uniform-transition forward process of D3PM: each token is redrawn uniformly from the vocabulary, independently,
 * with probability m(t), so the marginal keeps the token with probability 1 - m(t) + m(t) / V.
 *
 * @param tokens - Integer token ids `[N, ...]`.
 * @param t - The time in [0, 1], or one per sequence.
 * @param k - The random key.
 * @param options - The vocabulary size and the schedule.
 * @returns The corrupted tokens and which positions were redrawn (a redraw can give the same token back).
 * @concept discrete-diffusion
 * @index function Uniform-transition (D3PM) forward noising of tokens.
 * @example
 * ```ts
 * import { key } from 'omai-engine/random'
 * import { uniformForward } from 'omai-engine/stochastic'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(uniformForward([[3, 1]], 0, key(0), { vocabulary: 4 }).tokens) // => [[3, 1]]
 * ```
 */
export function uniformForward(
  tokens: TensorLike,
  t: number | readonly number[],
  k: Key,
  options: UniformForwardOptions,
): { readonly tokens: Value; readonly replaced: Value } {
  const schedule = resolve(options.schedule ?? 'linear')
  const x = cast(asTensor(tokens), 'int32')
  const rate =
    typeof t === 'number'
      ? schedule.rate(t)
      : perSample(
          t.map((u) => schedule.rate(u)),
          x,
        )
  const replaced = less(uniform(foldIn(k, 0), [...x.shape]), rate)
  const redraw = randint(foldIn(k, 1), [...x.shape], 0, options.vocabulary)
  return { tokens: where(replaced, redraw, x), replaced }
}

// --- The loss ----------------------------------------------------------------------------------------------------------

/** Options of {@link maskedDiffusionLoss}. */
export interface MaskedDiffusionLossOptions {
  /** How to combine the sequences: the 'mean' (default), the 'sum', or 'none' for one loss per sequence `[N]`. */
  readonly reduction?: 'mean' | 'sum' | 'none'
}

/**
 * The masked-diffusion training loss, the continuous-time negative ELBO of absorbing diffusion: for each sequence, the
 * weight m'(t) / m(t) times the cross-entropy summed over the masked positions only. Its expectation over t and the
 * masks equals the negative log-likelihood of a model that predicts each token from its context (Sahoo et al. 2024).
 *
 * @param logits - The network's logits for every position `[N, L, V]` (or one sequence `[L, V]`).
 * @param tokens - The clean token ids `[N, L]`.
 * @param masked - Which positions were masked, from {@link absorbingForward} `[N, L]`.
 * @param t - The time of each sequence (one number for all).
 * @param schedule - The masking schedule.
 * @param options - The reduction over sequences.
 * @returns The loss, in nats per sequence (a scalar unless the reduction is 'none'); differentiable in the logits.
 * @throws OmaiError with code `shape` for mismatched shapes.
 * @concept discrete-diffusion
 * @index function Masked-diffusion loss: ELBO weight times cross-entropy on the masked positions.
 * @example
 * ```ts
 * import { maskedDiffusionLoss } from 'omai-engine/stochastic'
 * import { item } from 'omai-engine/tensor'
 * // Uniform logits over 4 tokens, both positions masked at t = 0.5: weight 2 times 2 ln 4.
 * const logits = [[[0, 0, 0, 0], [0, 0, 0, 0]]]
 * Math.abs(item(maskedDiffusionLoss(logits, [[1, 2]], [[true, true]], 0.5, 'linear')) - 4 * Math.log(4)) < 1e-12 // => true
 * ```
 */
export function maskedDiffusionLoss(
  logits: TensorLike,
  tokens: TensorLike,
  masked: TensorLike,
  t: number | readonly number[],
  schedule: MaskingSchedule | MaskingKind,
  options: MaskedDiffusionLossOptions = {},
): Value {
  const [raw] = promoteFloat(logits) as [Value]
  const z = raw.shape.length === 2 ? expandDims(raw, 0) : raw
  const [n, l] = [z.shape[0] ?? 1, z.shape[1] ?? 1]
  const ids = reshape(cast(asTensor(tokens), 'int32'), [n, l, 1])
  const hidden = cast(reshape(asTensor(masked), [n, l]), 'float64')
  const s = resolve(schedule)
  const times = typeof t === 'number' ? full([n], t) : tensor([...t])
  if (toFlat(times).length !== n)
    throw new OmaiError('shape', `maskedDiffusionLoss: ${n} sequences but ${toFlat(times).length} times`)
  const nll = neg(reshape(takeAlongAxis(logSoftmax(z, -1), ids, -1), [n, l]))
  const weights = tensor(toFlat(times).map((u) => s.weight(u)))
  const perSequence = mul(sum(mul(nll, hidden), -1), weights)
  switch (options.reduction ?? 'mean') {
    case 'mean':
      return mean(perSequence)
    case 'sum':
      return sum(perSequence)
    case 'none':
      return perSequence
  }
}

// --- The reverse sampler -----------------------------------------------------------------------------------------------

/** The state of an unmasking run. */
export interface UnmaskState {
  /** The sequence so far, with the mask id at hidden positions `[L]` (int32). */
  readonly tokens: Tensor
  /** Which positions are still masked `[L]` (bool). */
  readonly masked: Tensor
  /** The step that revealed each position, 0 while it is masked `[L]` (int32). */
  readonly revealedAt: Tensor
  /** The diffusion time: 1 before the first step, 0 after the last. */
  readonly t: number
  readonly step: number
  /** Whether the model gave a probability that was not finite, which ends the run. */
  readonly undefinedProbabilities?: boolean
}

/** The paths an unmasking run logs. */
export type UnmaskPath = 'unmask/tokens' | 'unmask/revealedAt' | 'unmask/masked' | 'unmask/time' | 'unmask/step'

/** The contract of {@link unmaskSampler}. */
export const unmaskContract: Contract<UnmaskState, UnmaskPath> = defineContract({
  'unmask/tokens': tensorSource({
    role: 'state',
    description: 'the sequence after the step, mask ids at hidden positions',
  }),
  'unmask/revealedAt': tensorSource({
    role: 'state',
    description: 'the step that revealed each position (0: still masked)',
  }),
  'unmask/masked': scalar({ description: 'positions still masked after the step', direction: 'lower' }),
  'unmask/time': scalar({ description: 'the diffusion time after the step', direction: 'lower', quantity: 'progress' }),
  'unmask/step': scalar({ description: 'the steps taken' }),
})

/** What an unmasking run keeps by default. */
export const unmaskDefaults: Readonly<Record<UnmaskPath, LogSpec>> = {
  'unmask/tokens': Log(),
  'unmask/revealedAt': Log(),
  'unmask/masked': Log(),
  'unmask/time': Log(),
  'unmask/step': Log(),
}

/** Whether the model gave a probability that is not finite at a position that was still hidden. */
function lostProbabilities(probs: Value, masked: Tensor): boolean {
  return divergedState(where(reshape(masked, [masked.shape[0] ?? 0, 1]), probs, 0)) !== undefined
}

/** Options of {@link unmaskSampler}. */
export interface UnmaskSamplerOptions {
  /** The sequence length L. */
  readonly length: number
  /** The number of rounds; each reveals at least one position when there are no more rounds than positions. */
  readonly steps: number
  /** The masking schedule: m(1 - r) is the share still masked after a share r of the rounds. */
  readonly schedule: MaskingSchedule | MaskingKind
  /** The model: probabilities of every position's token given the partly masked sequence, as `[L, V]`. */
  readonly predict: (tokens: Tensor) => TensorLike
  /** Which masked positions to reveal: at 'random' (default), or the 'confidence' of the sampled tokens, highest first. */
  readonly order?: 'random' | 'confidence'
  /**
   * The score of a masked position in the `'confidence'` order, in place of the model's probability of the token it
   * sampled there (giving it selects that order). It is read before the step reveals anything.
   */
  readonly confidence?: (state: UnmaskState, position: number) => number
  /** How the schedule's share is turned into a count, as in {@link maskSchedule} (default `'ceil'`). */
  readonly rounding?: MaskRounding
  /** The id of masked positions as the model sees them (default -1). */
  readonly maskId?: number
  readonly name?: string
}

/** What {@link unmaskSampler} writes. */
export interface UnmaskSamplerChannels {
  readonly 'unmask/masked': RealSteps
  readonly 'unmask/time': RealSteps
  readonly 'unmask/step': RealSteps
  readonly 'unmask/tokens': TensorSteps<'int32'>
  readonly 'unmask/revealedAt': TensorSteps<'int32'>
}

/**
 * The channels of {@link unmaskSampler}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { unmaskSamplerChannels } from 'omai-engine/stochastic'
 * Object.keys(unmaskSamplerChannels).length // => 5
 * ```
 */
export const unmaskSamplerChannels: ChannelTable<UnmaskSamplerChannels> = {
  'unmask/masked': stepChannels.real(unmaskContract['unmask/masked'].description, 'lower'),
  'unmask/time': stepChannels.real(unmaskContract['unmask/time'].description, 'lower'),
  'unmask/step': stepChannels.real(unmaskContract['unmask/step'].description),
  'unmask/tokens': stepChannels.int32(unmaskContract['unmask/tokens'].description, 'positions'),
  'unmask/revealedAt': stepChannels.int32(unmaskContract['unmask/revealedAt'].description, 'positions'),
}

/**
 * Absorbing-state diffusion's reverse process as an {@link Algorithm}: from a fully masked sequence, each step asks the
 * model for every position's token distribution, samples a token for each masked position, and reveals as many of them
 * as the schedule lets go this round ({@link maskSchedule}): chosen at random (absorbing discrete diffusion) or the
 * ones whose sampled token the model gives the highest probability (MaskGIT). Revealed tokens are not revised.
 *
 * @param options - Length, rounds, schedule, the model and the reveal order.
 * @returns The algorithm; its paths are {@link UnmaskPath} and its state {@link UnmaskState}.
 * @throws OmaiError with code `value` for a non-positive length or rounds, or `shape` when the model's output is not `[L, V]`.
 * @concept discrete-diffusion
 * @index algorithm Parallel unmasking sampler of absorbing discrete diffusion, random or by confidence.
 * @example
 * ```ts
 * import { unmaskSampler } from 'omai-engine/stochastic'
 * import { runAlgorithm } from 'omai-engine/trace'
 * // A model that always puts all its mass on token 1.
 * const predict = () => [[0, 1], [0, 1], [0, 1]]
 * const sampler = unmaskSampler({ length: 3, steps: 3, schedule: 'linear', predict })
 * Array.from(runAlgorithm(sampler, { maxSteps: 4, seed: 0 }).state.tokens.data) // => [1, 1, 1]
 * ```
 */
export function unmaskSampler(options: UnmaskSamplerOptions): Algorithm<UnmaskState, UnmaskPath> {
  const { length, steps } = options
  const schedule = resolve(options.schedule)
  const scored = options.confidence
  const order = options.order ?? (scored === undefined ? 'random' : 'confidence')
  if (scored !== undefined && order === 'random')
    throw new OmaiError('value', "unmaskSampler: confidence needs the 'confidence' order, not 'random'")
  const rounding = options.rounding ?? 'ceil'
  const maskId = options.maskId ?? -1
  // The positions still masked after each round, as the decoder of MaskGIT counts them, with the share revealed r = 1 - t.
  const left = maskSchedule((r) => schedule.rate(1 - r), length, steps, { rounding })
  const counts = toFlat(left).map((m, i, all) => (i === 0 ? length : (all[i - 1] as number)) - m)
  return {
    name: options.name ?? 'unmask',
    config: { length, steps, schedule: schedule.name, order, maskId, rounding },
    schema: withShapes(withContract(channels({}), unmaskContract), {
      'unmask/tokens': [length],
      'unmask/revealedAt': [length],
    }),
    init: () => ({
      tokens: cast(full([length], maskId), 'int32') as Tensor,
      masked: cast(ones([length]), 'bool') as Tensor,
      revealedAt: cast(zeros([length]), 'int32') as Tensor,
      t: 1,
      step: 0,
    }),
    step: (s, ctx) => {
      const probs = promoteFloat(options.predict(s.tokens))[0] as Value
      if (probs.shape.length !== 2 || probs.shape[0] !== length)
        throw new OmaiError('shape', `unmaskSampler: predict must give [${length}, V], got [${probs.shape}]`)
      // Sample every position's token (Gumbel-max), then pick which masked ones to keep.
      const sampled = argmax(add(log(probs), gumbel(foldIn(ctx.key, 0), [...probs.shape])), -1)
      const confidence =
        scored === undefined
          ? reshape(takeAlongAxis(probs, reshape(sampled, [length, 1]), 1), [length])
          : tensor(Array.from({ length }, (_, i) => scored(s, i)))
      const jitter = uniform(foldIn(ctx.key, 1), [length])
      const score = order === 'random' ? jitter : add(confidence, mul(jitter, 1e-9))
      const rank = argsort(argsort(where(s.masked, score, Number.NEGATIVE_INFINITY), -1, true), -1)
      const reveal = less(rank, counts[s.step] ?? 0)
      const next: UnmaskState = {
        tokens: where(reveal, sampled, s.tokens) as Tensor,
        masked: logicalAnd(s.masked, logicalNot(reveal)) as Tensor,
        revealedAt: where(reveal, s.step + 1, s.revealedAt) as Tensor,
        t: 1 - (s.step + 1) / steps,
        step: s.step + 1,
        ...(s.undefinedProbabilities === true || lostProbabilities(probs, s.masked)
          ? { undefinedProbabilities: true }
          : {}),
      }
      ctx.log('unmask/tokens', next.tokens)
      ctx.log('unmask/revealedAt', next.revealedAt)
      ctx.log('unmask/masked', toFlat(left)[s.step] as number)
      ctx.log('unmask/time', next.t)
      ctx.log('unmask/step', next.step)
      return next
    },
    // Judged after the last round, so that every position is revealed whatever the model gave.
    done: (s) => {
      if (s.step < steps) return undefined
      return s.undefinedProbabilities === true ? 'diverged' : 'completed'
    },
    reason: (_s, _t, status) =>
      status === 'diverged' ? 'the model gave a probability that is not finite' : 'every round has been made',
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as UnmaskState,
  }
}
