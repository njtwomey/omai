/**
 * Position encodings for attention models, which tell a permutation-blind attention layer where each token sits: the
 * Transformer's sinusoidal encodings, learned absolute positions, rotary position embeddings (RoPE, which rotate
 * queries and keys so scores depend on relative position) and ALiBi's linear distance biases.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  arange,
  clip,
  concat,
  cos,
  div,
  fromStorage,
  mul,
  neg,
  outer,
  pow,
  promoteFloat,
  reshape,
  sin,
  sliceAxis,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  type Value,
} from '../../tensor/index.ts'

/**
 * Sinusoidal position encodings (Vaswani et al. 2017): PE[p, 2i] = sin(p / base^(2i / d)) and
 * PE[p, 2i + 1] = cos(p / base^(2i / d)), added to token embeddings so attention can use relative offsets.
 *
 * @param length - Number of positions.
 * @param dim - Encoding width (even).
 * @param options - `base` (default 10000) and the first position `offset` (default 0).
 * @returns `[length, dim]`.
 * @concept positional-encoding
 * @example
 * ```ts
 * import { sinusoidalPositions } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(sinusoidalPositions(2, 2)) // => [[0, 1], [0.8414709848078965, 0.5403023058681398]]
 * ```
 */
export function sinusoidalPositions(
  length: number,
  dim: number,
  options: { readonly base?: number; readonly offset?: number } = {},
): Tensor {
  if (dim % 2 !== 0) throw new OmaiError('value', 'sinusoidalPositions: the width must be even')
  const base = options.base ?? 10000
  const offset = options.offset ?? 0
  const out = new Float64Array(length * dim)
  for (let p = 0; p < length; p++) {
    for (let i = 0; i < dim / 2; i++) {
      const angle = (p + offset) / base ** ((2 * i) / dim)
      out[p * dim + 2 * i] = Math.sin(angle)
      out[p * dim + 2 * i + 1] = Math.cos(angle)
    }
  }
  return fromStorage(out, [length, dim], 'float64')
}

/**
 * Learned absolute positions (BERT, GPT-2): rows `offset .. offset + length` of a trainable table, to add to token
 * embeddings.
 *
 * @param table - The position table `[maxLength, dim]`.
 * @param length - Number of positions.
 * @param offset - The first position (default 0; a decoding step's cache length).
 * @returns `[length, dim]`, differentiable in the table.
 * @example
 * ```ts
 * import { learnedPositions } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(learnedPositions([[0, 0], [1, 1], [2, 2]], 2, 1)) // => [[1, 1], [2, 2]]
 * ```
 */
export function learnedPositions(table: TensorLike, length: number, offset = 0): Value {
  const [t] = promoteFloat(table) as [Value]
  if (offset + length > (t.shape[0] ?? 0))
    throw new OmaiError('value', `learnedPositions: positions up to ${offset + length} exceed the table`)
  return sliceAxis(t, 0, offset, offset + length)
}

/** The angles of rotary position embeddings. */
export interface RotaryAngles {
  /** cos of each angle `[length, dim / 2]`. */
  readonly cos: Value
  /** sin of each angle `[length, dim / 2]`. */
  readonly sin: Value
}

/**
 * How the rotary frequencies are changed to reach contexts longer than the model was trained on (the `rope_scaling`
 * types of Hugging Face configurations). `factor` is the extension s = L' / L (above 1 to extend).
 *
 * - `linear`: position interpolation (Chen et al. 2023), every frequency divided by s.
 * - `ntk`: NTK-aware scaling, the base `b` becomes `b s^(d / (d - 2))`: the fast pairs are nearly untouched and the
 *   slowest is divided by s.
 * - `yarn`: NTK-by-parts (Peng et al. 2024). A pair that turns `r = originalLength theta / (2 pi)` times within the
 *   original context keeps its frequency when `r >= beta` (default 32), is divided by s when `r <= alpha` (default 1)
 *   and is mixed linearly in `r` between. The paper's attention temperature is {@link yarnAttentionScale}.
 * - `llama3`: Llama 3.1's rule, the same mix with the cut-offs `lowFreqFactor` (default 1) and `highFreqFactor`
 *   (default 4) in place of alpha and beta.
 */
export type RopeScaling =
  | { readonly kind: 'linear'; readonly factor: number }
  | { readonly kind: 'ntk'; readonly factor: number }
  | {
      readonly kind: 'yarn'
      readonly factor: number
      readonly originalLength: number
      readonly alpha?: number
      readonly beta?: number
    }
  | {
      readonly kind: 'llama3'
      readonly factor: number
      readonly originalLength: number
      readonly lowFreqFactor?: number
      readonly highFreqFactor?: number
    }

/** Options of {@link rotaryAngles}. */
export interface RotaryOptions {
  /** Frequency base (default 10000; LLaMA 3 uses 500000). */
  readonly base?: number
  /** The first position (default 0). */
  readonly offset?: number
  /** Divide positions by this factor (linear position interpolation for longer contexts; default 1). */
  readonly scale?: number
  /** Explicit positions (a vector) instead of offset .. offset + length. */
  readonly positions?: TensorLike
  /** Change the frequencies for a longer context (not together with `scale`). */
  readonly scaling?: RopeScaling
}

/**
 * The frequencies theta_i = base^(-2i / d), i < d / 2, of rotary position embeddings, after an optional context
 * extension (see {@link RopeScaling}).
 *
 * @param dim - The rotated width (even).
 * @param options - Frequency base (default 10000) and the scaling.
 * @returns The d / 2 frequencies, in radians per position.
 * @throws OmaiError (`value`) for an odd width, a factor that is not positive and finite, a YaRN or Llama 3 scaling without
 *   a positive original length, or cut-offs that are not increasing.
 * @reference Peng, Quesnelle, Fan and Shippole (2024), YaRN: efficient context window extension of large language
 *   models. YaRN's ramp here is linear in the rotations r, as in the paper; the authors' code and Hugging Face ramp
 *   linearly in the pair index between the pairs with beta and alpha rotations, which differs between the cut-offs.
 * @index function Frequencies of rotary position embeddings.
 * @example
 * ```ts
 * import { rotaryFrequencies } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(rotaryFrequencies(4, { base: 100 })) // => [1, 0.1]
 * toArray(rotaryFrequencies(4, { base: 100, scaling: { kind: 'linear', factor: 4 } })) // => [0.25, 0.025]
 * ```
 */
export function rotaryFrequencies(
  dim: number,
  options: { readonly base?: number; readonly scaling?: RopeScaling } = {},
): Value {
  if (dim % 2 !== 0 || dim < 2) throw new OmaiError('value', 'rotaryFrequencies: the width must be even and positive')
  const base = options.base ?? 10000
  const scaling = options.scaling
  if (scaling !== undefined) checkScaling(scaling)
  const grown = scaling?.kind === 'ntk' && dim > 2 ? base * scaling.factor ** (dim / (dim - 2)) : base
  const theta = pow(grown, mul(arange(dim / 2), -2 / dim))
  if (scaling === undefined || scaling.kind === 'ntk') return theta
  if (scaling.kind === 'linear') return div(theta, scaling.factor)
  const [low, high] =
    scaling.kind === 'yarn'
      ? [scaling.alpha ?? 1, scaling.beta ?? 32]
      : [scaling.lowFreqFactor ?? 1, scaling.highFreqFactor ?? 4]
  // The share of the original frequency a pair keeps: 0 below `low` rotations in the original context, 1 above `high`.
  const rotations = div(mul(theta, scaling.originalLength), 2 * Math.PI)
  const keep = clip(div(sub(rotations, low), high - low), 0, 1)
  return mul(theta, add(keep, div(sub(1, keep), scaling.factor)))
}

function checkScaling(scaling: RopeScaling): void {
  if (!(scaling.factor > 0) || !Number.isFinite(scaling.factor))
    throw new OmaiError(
      'value',
      `rotaryFrequencies: the ${scaling.kind} factor must be positive and finite, got ${scaling.factor}`,
    )
  if (scaling.kind !== 'yarn' && scaling.kind !== 'llama3') return
  if (!(scaling.originalLength > 0))
    throw new OmaiError('value', `rotaryFrequencies: ${scaling.kind} needs a positive originalLength`)
  const [low, high] =
    scaling.kind === 'yarn'
      ? [scaling.alpha ?? 1, scaling.beta ?? 32]
      : [scaling.lowFreqFactor ?? 1, scaling.highFreqFactor ?? 4]
  if (!(low < high))
    throw new OmaiError(
      'value',
      `rotaryFrequencies: ${scaling.kind} needs its lower cut-off below the upper, got ${low} and ${high}`,
    )
}

/**
 * The factor YaRN multiplies the attention logits by to offset the entropy change of a longer context,
 * `(0.1 ln s + 1)^2` for an extension s (its 1 / t^2 with the temperature t; implementations multiply both the rotated
 * queries and keys by its square root, or scale the logits by this).
 *
 * @param factor - The context extension s.
 * @returns The multiplier of the logits (1 for s = 1).
 * @index function YaRN attention temperature for longer contexts.
 * @example
 * ```ts
 * import { yarnAttentionScale } from 'omai-engine/nn'
 * yarnAttentionScale(1) // => 1
 * yarnAttentionScale(8).toFixed(4) // => '1.4591'
 * ```
 */
export function yarnAttentionScale(factor: number): number {
  return (0.1 * Math.log(factor) + 1) ** 2
}

/**
 * The angles theta_{p, i} = p base^(-2i / d) of rotary position embeddings (Su et al. 2021) for positions p and
 * frequency pairs i, with the frequencies changed by a context extension when `scaling` is given.
 *
 * @param length - Number of positions.
 * @param dim - The rotated width (even; often the head size).
 * @param options - Base, offset, interpolation scale or explicit positions, and the scaling.
 * @returns cos and sin tables `[length, dim / 2]`.
 * @throws OmaiError (`value`) for an odd width, for `scale` together with `scaling`, and for the reasons of
 *   {@link rotaryFrequencies}.
 * @reference Su, Lu, Pan, Murtadha, Wen and Liu (2021), RoFormer: enhanced transformer with rotary position embedding.
 * @example
 * ```ts
 * import { rotaryAngles } from 'omai-engine/nn'
 * rotaryAngles(4, 8).cos.shape // => [4, 4]
 * ```
 */
export function rotaryAngles(length: number, dim: number, options: RotaryOptions = {}): RotaryAngles {
  if (dim % 2 !== 0) throw new OmaiError('value', 'rotaryAngles: the width must be even')
  if (options.scaling !== undefined && options.scale !== undefined && options.scale !== 1)
    throw new OmaiError('value', 'rotaryAngles: give scale or scaling, not both')
  const frequencies = rotaryFrequencies(dim, {
    ...(options.base === undefined ? {} : { base: options.base }),
    ...(options.scaling === undefined ? {} : { scaling: options.scaling }),
  })
  const [given] = options.positions === undefined ? [] : (promoteFloat(options.positions) as [Value])
  const positions = given === undefined ? add(arange(length), options.offset ?? 0) : reshape(given, [-1])
  const angles = outer(div(positions, options.scale ?? 1), frequencies)
  return { cos: cos(angles), sin: sin(angles) }
}

/**
 * Rotate pairs of features by position-dependent angles (rotary position embeddings): applied to queries and keys,
 * it makes q_m . k_n depend on the offset m - n only. Pairs are the two halves of the last axis (GPT-NeoX and LLaMA,
 * the default) or adjacent features (GPT-J and the RoFormer paper, `interleaved`).
 *
 * @param x - `[..., length, dim]`.
 * @param angles - From {@link rotaryAngles} for the same length and dim (or a prefix of the width).
 * @param interleaved - Pair adjacent features instead of halves (default false).
 * @returns The rotated values, differentiable in x.
 * @concept positional-encoding
 * @example
 * ```ts
 * import { applyRotary, rotaryAngles } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(applyRotary([[1, 0]], rotaryAngles(1, 2))) // => [[1, 0]]
 * ```
 */
export function applyRotary(x: TensorLike, angles: RotaryAngles, interleaved = false): Value {
  const [v] = promoteFloat(x) as [Value]
  const d = v.shape[v.shape.length - 1] ?? 0
  const half = angles.cos.shape[1] ?? 0
  const rot = 2 * half
  if (rot > d) throw new OmaiError('shape', 'applyRotary: the angles are wider than the input')
  const head = rot === d ? v : sliceAxis(v, -1, 0, rot)
  const tail = rot === d ? undefined : sliceAxis(v, -1, rot, d)
  let out: Value
  if (interleaved) {
    const pairs = reshape(head, [...head.shape.slice(0, -1), half, 2])
    const a = reshape(sliceAxis(pairs, -1, 0, 1), [...head.shape.slice(0, -1), half])
    const b = reshape(sliceAxis(pairs, -1, 1, 2), [...head.shape.slice(0, -1), half])
    const ra = add(mul(a, angles.cos), mul(neg(b), angles.sin))
    const rb = add(mul(b, angles.cos), mul(a, angles.sin))
    out = reshape(stack([ra, rb], ra.shape.length), head.shape)
  } else {
    const a = sliceAxis(head, -1, 0, half)
    const b = sliceAxis(head, -1, half, rot)
    out = concat([add(mul(a, angles.cos), mul(neg(b), angles.sin)), add(mul(b, angles.cos), mul(a, angles.sin))], -1)
  }
  return tail === undefined ? out : concat([out, tail], -1)
}

/**
 * The head slopes of ALiBi (Press et al. 2022): a geometric sequence 2^(-8 / n), 2^(-16 / n), ... for n heads, with
 * the paper's interleaving rule when n is not a power of two.
 *
 * @param numHeads - Number of heads.
 * @returns One slope per head.
 * @reference Press, Smith and Lewis (2022), Train short, test long: attention with linear biases enables input length
 *   extrapolation.
 * @example
 * ```ts
 * import { alibiSlopes } from 'omai-engine/nn'
 * alibiSlopes(4) // => [0.25, 0.0625, 0.015625, 0.00390625]
 * ```
 */
export function alibiSlopes(numHeads: number): number[] {
  const powerOfTwo = (n: number): number[] => {
    const start = 2 ** -(2 ** -(Math.log2(n) - 3))
    return Array.from({ length: n }, (_, i) => start * start ** i)
  }
  if (Number.isInteger(Math.log2(numHeads))) return powerOfTwo(numHeads)
  const closest = 2 ** Math.floor(Math.log2(numHeads))
  const extra = powerOfTwo(2 * closest).filter((_, i) => i % 2 === 0)
  return [...powerOfTwo(closest), ...extra.slice(0, numHeads - closest)]
}

/**
 * The ALiBi attention bias `[H, L, S]`: -slope_h |i - j| (or slope_h (j - i) for j <= i when causal, the paper's
 * form), added to the attention scores in place of position embeddings.
 *
 * @param numHeads - Number of heads.
 * @param length - Query length.
 * @param sourceLength - Key length (default the query length).
 * @param causal - Use the one-sided form (default true).
 * @returns The bias.
 * @example
 * ```ts
 * import { alibiBias } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(alibiBias(1, 2)) // => [[[0, 0], [-0.00390625, 0]]]
 * ```
 */
export function alibiBias(numHeads: number, length: number, sourceLength: number = length, causal = true): Tensor {
  const slopes = alibiSlopes(numHeads)
  const out = new Float64Array(numHeads * length * sourceLength)
  // Queries are aligned with the last keys (a decoding step attends to the whole cache).
  const shift = sourceLength - length
  for (let h = 0; h < numHeads; h++) {
    for (let i = 0; i < length; i++) {
      for (let j = 0; j < sourceLength; j++) {
        const distance = j - (i + shift)
        out[(h * length + i) * sourceLength + j] =
          (slopes[h] ?? 0) * (causal ? Math.min(distance, 0) : -Math.abs(distance))
      }
    }
  }
  return fromStorage(out, [numHeads, length, sourceLength], 'float64')
}
