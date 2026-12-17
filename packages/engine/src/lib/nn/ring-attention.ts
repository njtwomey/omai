/**
 * Ring attention for one head, step by step (Liu, Zaharia and Abbeel 2024): the sequence is split over P devices, each
 * keeps its own queries, and the key and value blocks travel round a ring, one hop per step. At step s device i holds
 * the keys and values of device (i - s) mod P and folds them into the online softmax of each of its queries
 * ({@link onlineSoftmaxMerge}, the same step as FlashAttention). After P steps every query has seen every key and the
 * output is exact attention. Which tokens a device owns is the layout: contiguous blocks, striped (token t on device
 * t mod P, Brandon et al. 2023) or zigzag (the sequence cut in 2P chunks, device i owning chunks i and 2P - 1 - i),
 * which spread the work of a causal mask over the devices. The run records what each device did at each step, so a
 * figure of the schedule or a count of the idle time can be read off it.
 */
import { type Json, OmaiError } from '../base/index.ts'
import { key as makeKey } from '../random/index.ts'
import {
  add,
  arange,
  cast,
  div,
  equal,
  expandDims,
  floor,
  full,
  less,
  lessEqual,
  logicalAnd,
  matmul,
  mod,
  mul,
  promoteFloat,
  scatter,
  sub,
  sum,
  swapaxes,
  take,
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
  divergedIfNotFinite,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor as tensorSource,
  withContract,
} from '../trace/index.ts'
import { onlineSoftmaxMerge, onlineSoftmaxOutput } from './functional/online-softmax.ts'

/** How the tokens are assigned to the devices of the ring. */
export type RingLayout = 'contiguous' | 'striped' | 'zigzag'

/** Options of {@link ringAttentionAlgorithm}. */
export interface RingAttentionOptions {
  /** Devices on the ring; it divides the number of tokens (twice the devices for `zigzag`). */
  readonly devices: number
  /** A query sees only keys at or before its own position (default false). */
  readonly causal?: boolean
  /** Which device owns each token (default `'contiguous'`). */
  readonly layout?: RingLayout
  /** Score scale (default 1 / sqrt(d)). */
  readonly scale?: number
}

/** The state after `t` ring steps. */
export interface RingState {
  /** Steps taken, 0 to the number of devices. */
  readonly t: number
  /** The device that owns each token `[n]`. */
  readonly owner: readonly number[]
  /** For each device, the device whose keys and values it folded at the last step (-1 before the first). */
  readonly holds: readonly number[]
  /** The running maximum `[n]`, normaliser `[n]` and unnormalised output `[n, dv]` of every query. */
  readonly max: Value
  readonly normaliser: Value
  readonly accumulator: Value
  /** The step (1 to P) at which each query-key pair was folded in, NaN if not yet or masked `[n, n]` (row i is query i). */
  readonly folded: Value
  /** The query-key pairs each device computed at each step so far, `[step][device]`. */
  readonly work: readonly (readonly number[])[]
  /** The attention output so far `[n, dv]` (exact attention after the last step). */
  readonly output: Value
}

/** The paths of {@link ringAttentionAlgorithm}. */
export type RingPath = 'ring/pairs' | 'ring/busiest' | 'ring/output'

/** What a ring attention run logs. */
export const ringAttentionContract: Contract<RingState, RingPath> = defineContract({
  'ring/pairs': scalar({ description: 'the query-key pairs computed at the step, over all devices' }),
  'ring/busiest': scalar({ description: "the pairs of the busiest device at the step (the step's time)" }),
  'ring/output': tensorSource({
    role: 'output',
    shape: ['n', 'dv'],
    description: 'the attention output so far, exact after the last step',
  }),
})

/**
 * Which device owns each token of a sequence on a ring: `contiguous` gives device i the tokens
 * [i n / P, (i + 1) n / P); `striped` gives token t to device t mod P; `zigzag` cuts the sequence into 2P chunks and
 * gives device i chunks i and 2P - 1 - i, so the early chunks (cheap under a causal mask) are paired with late ones.
 *
 * @param tokens - The number of tokens n.
 * @param devices - The number of devices P (it divides n; 2P does for `zigzag`).
 * @param layout - The layout.
 * @returns The owner of each token, `[n]` device indices.
 * @throws OmaiError with code `value` unless the devices divide the tokens as the layout needs.
 * @concept ring-attention
 * @index function Which device owns each token in ring attention.
 * @example
 * ```ts
 * import { ringOwners } from 'omai-engine/nn'
 * ringOwners(8, 2, 'contiguous') // => [0, 0, 0, 0, 1, 1, 1, 1]
 * ringOwners(8, 2, 'striped') // => [0, 1, 0, 1, 0, 1, 0, 1]
 * ringOwners(8, 2, 'zigzag') // => [0, 0, 1, 1, 1, 1, 0, 0]
 * ```
 */
export function ringOwners(tokens: number, devices: number, layout: RingLayout = 'contiguous'): number[] {
  if (!Number.isInteger(devices) || devices < 1)
    throw new OmaiError('value', `ringOwners: devices must be a positive integer, got ${devices}`)
  const chunks = layout === 'zigzag' ? 2 * devices : devices
  if (!Number.isInteger(tokens) || tokens < chunks || tokens % chunks !== 0)
    throw new OmaiError(
      'value',
      `ringOwners: ${tokens} tokens do not split into ${chunks} equal chunks for the ${layout} layout`,
    )
  const t = arange(tokens)
  if (layout === 'striped') return toFlat(mod(t, devices))
  const chunk = floor(div(t, tokens / chunks))
  if (layout === 'contiguous') return toFlat(chunk)
  return toFlat(where(less(chunk, devices), chunk, sub(2 * devices - 1, chunk)))
}

/** What {@link ringAttentionAlgorithm} writes. */
export interface RingAttentionChannels {
  readonly pairs: RealSteps
  readonly busiest: RealSteps
  readonly 'ring/pairs': RealSteps
  readonly 'ring/busiest': RealSteps
  readonly 'ring/output': TensorSteps<'float64'>
}

/**
 * The channels of {@link ringAttentionAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { ringAttentionChannels } from 'omai-engine/nn'
 * Object.keys(ringAttentionChannels).length // => 5
 * ```
 */
export const ringAttentionChannels: ChannelTable<RingAttentionChannels> = {
  pairs: stepChannels.real('query-key pairs computed at the step'),
  busiest: stepChannels.real('the pairs of the busiest device at the step'),
  'ring/pairs': stepChannels.real(ringAttentionContract['ring/pairs'].description),
  'ring/busiest': stepChannels.real(ringAttentionContract['ring/busiest'].description),
  'ring/output': stepChannels.float64(ringAttentionContract['ring/output'].description, 'n', 'dv'),
}

/**
 * Ring attention as an algorithm, one ring step per algorithm step: at step s every device folds the keys and values of
 * device (i - s) mod P into the online softmax of its own queries, so the run has P steps and the state after the last
 * holds exact attention. The state records which pairs were folded at which step and how many pairs each device
 * computed, which is what the schedule's cost is made of: the time of a step is the busiest device's pairs.
 *
 * @param q - Queries `[n, d]`.
 * @param k - Keys `[n, d]`.
 * @param v - Values `[n, dv]`.
 * @param options - The number of devices, causality, layout and score scale.
 * @returns The algorithm (it takes no randomness).
 * @throws OmaiError with code `shape` unless q and k are `[n, d]` and v `[n, dv]`, and `value` unless the devices divide the tokens as the layout needs.
 * @concept ring-attention
 * @index algorithm Ring attention schedule over devices with the online-softmax merge, one hop per step.
 * @reference Liu, Zaharia and Abbeel (2024), Ring attention with blockwise transformers for near-infinite context.
 * @example
 * ```ts
 * import { ringAttentionAlgorithm } from 'omai-engine/nn'
 * import { ones } from 'omai-engine/tensor'
 * const alg = ringAttentionAlgorithm(ones([4, 2]), ones([4, 2]), ones([4, 1]), { devices: 2, causal: true })
 * alg.name // => 'ringAttention'
 * ```
 */
export function ringAttentionAlgorithm(
  q: Value | number[][],
  k: Value | number[][],
  v: Value | number[][],
  options: RingAttentionOptions,
): Algorithm<RingState, keyof RingAttentionChannels> {
  const [query, key, value] = promoteFloat(q, k, v) as [Value, Value, Value]
  const [n = 0, d = 0] = query.shape
  const dv = value.shape[1] ?? 0
  if (query.shape.length !== 2 || key.shape.length !== 2 || value.shape.length !== 2)
    throw new OmaiError('shape', 'ringAttention: q, k and v must be matrices [n, d], [n, d] and [n, dv]')
  if (key.shape[0] !== n || value.shape[0] !== n || key.shape[1] !== d)
    throw new OmaiError('shape', 'ringAttention: q and k must be [n, d] and v [n, dv] with the same n')
  const P = options.devices
  const layout = options.layout ?? 'contiguous'
  const owner = ringOwners(n, P, layout)
  const causal = options.causal === true
  const scale = options.scale ?? 1 / Math.sqrt(d)
  const ownerT = cast(tensor(owner), 'int32')
  const scores = mul(matmul(query, swapaxes(key, 0, 1)), scale)
  const positions = arange(n)
  const reach = causal ? lessEqual(expandDims(positions, 0), expandDims(positions, 1)) : undefined
  const keyOwner = expandDims(ownerT, 0)
  return {
    name: 'ringAttention',
    config: { devices: P, layout, causal, tokens: n, keyWidth: d, valueWidth: dv } as Json,
    init: () => ({
      t: 0,
      owner,
      holds: toFlat(full([P], -1)),
      max: full([n], Number.NEGATIVE_INFINITY),
      normaliser: zeros([n]),
      accumulator: zeros([n, dv]),
      folded: full([n, n], Number.NaN),
      work: [],
      output: zeros([n, dv]),
    }),
    step: (s, ctx) => {
      // Device i holds the keys and values of device (i - t) mod P; a query meets exactly the keys its device holds.
      const held = mod(add(sub(arange(P), s.t), P), P)
      let allowed = equal(expandDims(take(held, ownerT), 1), keyOwner)
      if (reach !== undefined) allowed = logicalAnd(allowed, reach)
      const merged = onlineSoftmaxMerge(s, scores, value, allowed)
      const pairs = sum(cast(allowed, 'float64'), 1)
      const work = toFlat(scatter(zeros([P]), expandDims(ownerT, 1), pairs, 'add'))
      const output = onlineSoftmaxOutput(merged)
      ctx.log(
        'ring/pairs',
        work.reduce((a, b) => a + b, 0),
      )
      ctx.log('ring/busiest', Math.max(...work))
      ctx.log('ring/output', output)
      return {
        t: s.t + 1,
        owner,
        holds: toFlat(held),
        ...merged,
        folded: where(allowed, s.t + 1, s.folded),
        work: [...s.work, work],
        output,
      }
    },
    // A NaN score wins no comparison and would drop out of the softmax unnoticed, so the scores are looked at too; a
    // score of -Infinity is a forbidden pair, which the softmax leaves out by right. Only the last output is exact.
    done: (s) => {
      if (s.t < P) return undefined
      const lost = toFlat(scores).some((v) => Number.isNaN(v) || v === Number.POSITIVE_INFINITY)
      return lost ? 'diverged' : (divergedIfNotFinite(toFlat(s.output)) ?? 'completed')
    },
    reason: (_s, _t, status) => {
      if (status === 'completed') return `every device has held every block (${P} hops)`
      return status === 'diverged' ? 'the query-key scores or the output are not finite' : undefined
    },
    schema: withContract(
      channels({
        metrics: {
          pairs: { description: ringAttentionChannels.pairs.description },
          busiest: { description: ringAttentionChannels.busiest.description },
        },
      }),
      ringAttentionContract,
    ),
    observe: (s): ObservationOf<RingAttentionChannels> => {
      const last = s.work[s.work.length - 1] ?? []
      return { metrics: { pairs: last.reduce((a, b) => a + b, 0), busiest: Math.max(0, ...last) } }
    },
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as RingState,
  }
}

/**
 * Run the whole ring and return its final state: `output` is exact attention, `work` the pairs each device computed
 * at each step and `folded` the step at which each pair was computed.
 *
 * @param q - Queries `[n, d]`.
 * @param k - Keys `[n, d]`.
 * @param v - Values `[n, dv]`.
 * @param options - The number of devices, causality, layout and score scale.
 * @returns The state after the last step.
 * @throws OmaiError as {@link ringAttentionAlgorithm}.
 * @concept ring-attention
 * @index function Simulated ring attention across devices.
 * @example
 * ```ts
 * import { ringAttention } from 'omai-engine/nn'
 * import { ones } from 'omai-engine/tensor'
 * // Four tokens on two devices under a causal mask: device 1 does more at step 1 than device 0.
 * ringAttention(ones([4, 2]), ones([4, 2]), ones([4, 1]), { devices: 2, causal: true }).work // => [[3, 3], [0, 4]]
 * ```
 */
export function ringAttention(
  q: Value | number[][],
  k: Value | number[][],
  v: Value | number[][],
  options: RingAttentionOptions,
): RingState {
  return runAlgorithm(ringAttentionAlgorithm(q, k, v, options), { maxSteps: options.devices, key: makeKey(0) }).state
}
