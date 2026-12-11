/**
 * Attention as functions, torch.nn.functional style: scaled dot-product attention softmax(q k^T / sqrt(d)) v with
 * boolean or additive masks, causal, sliding-window and local masks, soft-capping and dropout, returning the attention
 * weights when asked. The masks of sparse attention (sliding, dilated, strided, global, BigBird, causal) with their reach
 * over stacked layers and their density. Also head splitting and merging, multi-head attention with PyTorch's parameter
 * layout, and linear attention (Katharopoulos et al. 2020) with its recurrent states.
 *
 * @index function Scaled dot-product attention with masks, causal and sliding-window forms.
 */

import { OmaiError } from '../../base/index.ts'
import { type Key, uniform } from '../../random/index.ts'
import {
  abs,
  add,
  any,
  arange,
  asTensor,
  cast,
  concat,
  cumsum,
  div,
  equal,
  exp,
  expandDims,
  eye,
  fromStorage,
  full,
  greater,
  greaterEqual,
  isfinite,
  less,
  lessEqual,
  logicalAnd,
  logicalOr,
  matmul,
  max,
  mean,
  mod,
  mul,
  promoteFloat,
  repeat,
  reshape,
  sliceAxis,
  sub,
  sum,
  swapaxes,
  type TensorLike,
  tanh,
  toFlat,
  topk,
  type Value,
  where,
  zeros,
} from '../../tensor/index.ts'
import { elu } from './activations.ts'
import { dropout } from './regularisation.ts'

const fl = (x: TensorLike): Value => promoteFloat(x)[0] as Value

/**
 * Softmax along the last axis over the positions a mask allows (true = take part), safe when a row allows nothing:
 * such a row gives zeros rather than NaN.
 *
 * @param logits - Scores `[..., S]`.
 * @param mask - Boolean mask broadcastable to the scores (true where a position takes part).
 * @returns Weights that sum to one over each row's allowed positions.
 * @example
 * ```ts
 * import { maskedSoftmax } from 'omai-engine/nn'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * toArray(maskedSoftmax([[0, 0, 5]], tensor([[true, true, false]], { dtype: 'bool' }))) // => [[0.5, 0.5, 0]]
 * ```
 */
export function maskedSoftmax(logits: TensorLike, mask: TensorLike): Value {
  const z = fl(logits)
  const m = asTensor(mask, 'bool')
  const masked = where(m, z, Number.NEGATIVE_INFINITY)
  const top = max(masked, -1, true)
  const shift = where(isfinite(top), top, 0)
  // A masked score can sit far above the row's largest allowed one, where exp overflows: the forward value is dropped by
  // the outer where, but the backward pass would multiply a zero gradient by infinity and fill the gradients with NaN. So
  // masked scores are replaced by the shift (exp 1, no gradient) before the exp.
  const e = where(m, exp(sub(where(m, z, shift), shift)), 0)
  const total = sum(e, -1, true)
  return div(e, where(equal(total, 0), 1, total))
}

/**
 * A causal mask `[L, S]`: position i attends to positions j <= i (aligned at the top left, as PyTorch's `is_causal`),
 * or, with `window`, to the `window` most recent positions i - window < j <= i (sliding-window attention, Mistral).
 *
 * @param length - Query length L.
 * @param sourceLength - Key length S (default L).
 * @param window - Window size (default: unlimited).
 * @returns A boolean mask, true where attention is allowed.
 * @example
 * ```ts
 * import { causalMask } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(causalMask(3, 3, 2)) // => [[1, 0, 0], [1, 1, 0], [0, 1, 1]]
 * ```
 */
export function causalMask(length: number, sourceLength: number = length, window?: number): Value {
  const data = new Uint8Array(length * sourceLength)
  for (let i = 0; i < length; i++) {
    for (let j = 0; j < sourceLength; j++) {
      data[i * sourceLength + j] = j <= i && (window === undefined || i - j < window) ? 1 : 0
    }
  }
  return fromStorage(data, [length, sourceLength], 'bool')
}

/**
 * A symmetric local mask `[L, S]`: position i attends to j with |i - j| <= radius (Longformer's local attention).
 *
 * @param length - Query length.
 * @param sourceLength - Key length (default L).
 * @param radius - How far each position sees on either side.
 * @returns A boolean mask.
 * @example
 * ```ts
 * import { localMask } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(localMask(3, 3, 1)) // => [[1, 1, 0], [1, 1, 1], [0, 1, 1]]
 * ```
 */
export function localMask(length: number, sourceLength: number = length, radius = 1): Value {
  const data = new Uint8Array(length * sourceLength)
  for (let i = 0; i < length; i++)
    for (let j = 0; j < sourceLength; j++) data[i * sourceLength + j] = Math.abs(i - j) <= radius ? 1 : 0
  return fromStorage(data, [length, sourceLength], 'bool')
}

/**
 * The sparse attention patterns of {@link sparseAttentionMask}.
 *
 * @example
 * ```ts
 * import { maskDensity, sparseAttentionMask, type SparsePattern } from 'omai-engine/nn'
 * const pattern: SparsePattern = 'strided'
 * maskDensity(sparseAttentionMask(16, pattern, { stride: 4, causal: true })).pairs // => 82
 * ```
 */
export type SparsePattern = 'full' | 'sliding' | 'dilated' | 'strided' | 'global' | 'bigbird'

/**
 * Options of {@link sparseAttentionMask}.
 *
 * @example
 * ```ts
 * import { maskDensity, sparseAttentionMask } from 'omai-engine/nn'
 * maskDensity(sparseAttentionMask(8, 'dilated', { window: 1, dilation: 3 })).pairs // => 18
 * ```
 */
export interface SparseMaskOptions {
  /** Positions on each side a query sees (before it, when causal): `sliding`, `dilated`, `global`, `bigbird` (default 1; 0 for `global`). */
  readonly window?: number
  /** The gap between the positions of a dilated window (default 2). */
  readonly dilation?: number
  /** The stride of the strided pattern (default about sqrt(n)). */
  readonly stride?: number
  /** Global tokens: their positions, or a count taking the first ones (default 1 for `global` and `bigbird`). */
  readonly globals?: number | readonly number[]
  /** Random keys per query of BigBird (default 2), drawn from `key`. */
  readonly random?: number
  /** Keep only keys at or before the query (default false). */
  readonly causal?: boolean
  readonly key?: Key
}

/**
 * The boolean mask `[n, n]` of a sparse attention pattern, true where query i may attend to key j, the diagonal always
 * set: `full`; `sliding` (a window of `window` positions on each side, Longformer's local attention); `dilated`
 * (offsets that are multiples of `dilation`, up to `window` of them on each side, Longformer's dilated window);
 * `strided` (the previous `stride` positions and every `stride`-th one, the two heads of the Sparse Transformer's
 * strided pattern in one mask, Child et al. 2019); `global` (tokens that attend to and are attended by every position,
 * with a sliding window when `window` is given); `bigbird` (a sliding window, global tokens and `random` keys per
 * query drawn from `key`, Zaheer et al. 2020). With `causal`, keys after the query are removed.
 *
 * @param n - The sequence length.
 * @param pattern - The pattern.
 * @param options - Window, dilation, stride, global tokens, random keys, causality and the key of the random keys.
 * @returns A boolean mask `[n, n]` for `scaledDotProductAttention`'s `mask`.
 * @throws OmaiError with code `value` for BigBird's random keys without a key.
 * @reference Beltagy, Peters and Cohan (2020), Longformer: the long-document transformer.
 * @reference Child, Gray, Radford and Sutskever (2019), Generating long sequences with sparse transformers.
 * @reference Zaheer et al. (2020), Big Bird: transformers for longer sequences.
 * @example
 * ```ts
 * import { sparseAttentionMask } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(sparseAttentionMask(4, 'sliding', { window: 1, causal: true })) // => [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]
 * toArray(sparseAttentionMask(4, 'global', { globals: [0] })) // => [[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]]
 * ```
 */
export function sparseAttentionMask(n: number, pattern: SparsePattern, options: SparseMaskOptions = {}): Value {
  const positions = arange(n)
  const rows = expandDims(positions, 1)
  const offset = sub(rows, expandDims(positions, 0))
  const distance = abs(offset)
  const window = options.window ?? (pattern === 'global' ? 0 : 1)
  const near = lessEqual(distance, window)
  const globalsOf = (fallback: number): Value => {
    const g = options.globals ?? fallback
    const chosen = typeof g === 'number' ? arange(Math.min(g, n)) : asTensor([...g])
    const member = any(equal(expandDims(positions, 1), expandDims(chosen, 0)), 1)
    return logicalOr(expandDims(member, 1), expandDims(member, 0))
  }
  let mask: Value
  switch (pattern) {
    case 'full':
      mask = greaterEqual(distance, 0)
      break
    case 'sliding':
      mask = near
      break
    case 'dilated': {
      const dilation = options.dilation ?? 2
      mask = logicalAnd(lessEqual(distance, window * dilation), equal(mod(distance, dilation), 0))
      break
    }
    case 'strided': {
      const stride = options.stride ?? Math.max(1, Math.round(Math.sqrt(n)))
      mask = logicalOr(less(distance, stride), equal(mod(distance, stride), 0))
      break
    }
    case 'global':
      mask = logicalOr(near, globalsOf(1))
      break
    case 'bigbird': {
      const r = Math.min(options.random ?? 2, n)
      mask = logicalOr(near, globalsOf(1))
      if (r > 0) {
        if (options.key === undefined)
          throw new OmaiError('value', 'sparseAttentionMask: BigBird random keys need a key')
        const scores = uniform(options.key, [n, n])
        const allowed = options.causal === true ? where(greaterEqual(offset, 0), scores, -1) : scores
        const picked = topk(allowed, r, 1).indices
        const chosen = any(equal(expandDims(picked, 2), expandDims(expandDims(positions, 0), 0)), 1)
        mask = logicalOr(mask, chosen)
      }
      break
    }
  }
  if (options.causal === true) mask = logicalAnd(mask, greaterEqual(offset, 0))
  return logicalOr(mask, equal(distance, 0))
}

/**
 * Which keys can reach each query through `layers` stacked attention layers with one mask: the boolean power of
 * (mask OR I), so true at (i, j) when information at position j can reach position i (the receptive field of a sparse
 * pattern, which grows with depth: a sliding window of radius w reaches w l positions after l layers). The power is
 * taken by repeated squaring, about 2 log2(layers) products of [n, n] matrices rather than one per layer.
 *
 * @param mask - A boolean mask `[n, n]`.
 * @param layers - The number of layers (0 gives the identity).
 * @returns A boolean mask `[n, n]`.
 * @example
 * ```ts
 * import { attentionReach, sparseAttentionMask } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(attentionReach(sparseAttentionMask(4, 'sliding', { window: 1, causal: true }), 2))[3] // => [0, 1, 1, 1]
 * ```
 */
export function attentionReach(mask: TensorLike, layers: number): Value {
  if (!Number.isInteger(layers) || layers < 0)
    throw new OmaiError('value', `attentionReach: layers must be a non-negative integer, got ${layers}`)
  const m = asTensor(mask, 'bool')
  const n = m.shape[0] ?? 0
  const step = cast(logicalOr(m, cast(eye(n), 'bool')), 'float64')
  // The boolean product: (i, j) is true when some k has a(i, k) and b(k, j).
  const product = (a: Value, b: Value): Value => cast(greater(matmul(a, b), 0), 'float64')
  // step^layers from the binary digits of layers: power runs through step^1, step^2, step^4, ...
  let reach: Value | undefined
  let power = step
  for (let l = layers; l > 0; l = Math.floor(l / 2)) {
    if (l % 2 === 1) reach = reach === undefined ? power : product(reach, power)
    if (l > 1) power = product(power, power)
  }
  return cast(reach ?? eye(n), 'bool')
}

/**
 * The density of an attention mask: the allowed query-key pairs, the mean keys per query and the share of all pairs.
 *
 * @param mask - A boolean mask `[..., L, S]`.
 * @returns `{ pairs, keysPerQuery, density }`.
 * @example
 * ```ts
 * import { causalMask, maskDensity } from 'omai-engine/nn'
 * maskDensity(causalMask(4)) // => { pairs: 10, keysPerQuery: 2.5, density: 0.625 }
 * ```
 */
export function maskDensity(mask: TensorLike): {
  readonly pairs: number
  readonly keysPerQuery: number
  readonly density: number
} {
  const m = cast(asTensor(mask, 'bool'), 'float64')
  const size = m.shape.reduce((a, b) => a * b, 1)
  const keys = m.shape.at(-1) ?? 1
  const pairs = toFlat(sum(m))[0] ?? 0
  return { pairs, keysPerQuery: (pairs * keys) / Math.max(1, size), density: pairs / Math.max(1, size) }
}

/** Options of {@link scaledDotProductAttention}. */
export interface AttentionOptions {
  /**
   * A boolean mask broadcastable to `[..., L, S]`, true where attention is allowed (torch's scaled_dot_product_attention
   * convention), or a float mask added to the scores.
   */
  readonly mask?: TensorLike
  /** An additive bias on the scores `[..., L, S]` (relative positions, ALiBi). */
  readonly bias?: TensorLike
  /** Causal attention (a query sees keys up to its own position). */
  readonly causal?: boolean
  /** Restrict a causal attention to this many most recent positions (sliding-window attention). */
  readonly window?: number
  /** Score scale (default 1 / sqrt(E)). */
  readonly scale?: number
  /** Soft-cap the scores: cap tanh(scores / cap) (Gemma 2). */
  readonly softCap?: number
  /** Dropout on the attention weights (needs `key` when training). */
  readonly dropout?: number
  readonly key?: Key
  readonly training?: boolean
  /** Query heads share key and value heads (grouped-query attention): repeat the key/value heads (axis -3). */
  readonly enableGqa?: boolean
  /**
   * An attention sink: one extra logit joined to the softmax over the keys, with a value of zero, so the sink can take
   * weight that then reaches no output (a head with nothing to attend to can attend to nothing). A number gives every
   * head the same logit (0 is Miller's softmax-one, `exp(s) / (1 + sum exp(s))`), a tensor of shape `[H]` one logit per
   * head (the heads on axis -3, as for `enableGqa`; gpt-oss learns it), and any shape broadcastable to `[..., L, 1]`
   * gives one per query. It is not scaled, soft-capped or masked.
   */
  readonly sink?: number | TensorLike
}

/** Result of {@link attention}: the output and the attention weights. */
export interface AttentionResult {
  /** `[..., L, Ev]`. */
  readonly output: Value
  /** `[..., L, S]`, each row summing to one over the attended positions (to one less the sink's share with a sink). */
  readonly weights: Value
  /** With a `sink`: the weight the sink took, `[..., L, 1]`. */
  readonly sink?: Value
}

const repeatKv = (x: Value, groups: number): Value => (groups === 1 ? x : repeat(x, groups, x.shape.length - 3))

/**
 * Scaled dot-product attention with its weights: softmax(q k^T scale + bias + mask) v, with boolean or additive masks,
 * causal and sliding-window masking, score soft-capping, dropout on the weights and grouped-query heads. Rows with no
 * allowed position give zeros.
 *
 * @param query - `[..., L, E]`.
 * @param key - `[..., S, E]`.
 * @param value - `[..., S, Ev]`.
 * @param options - Mask, bias, causal, window, scale, softCap, dropout (with key and training) and enableGqa.
 * @returns The output and the weights.
 * @concept attention
 * @reference Vaswani et al. (2017), Attention is all you need.
 * @example
 * ```ts
 * import { attention } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(attention([[1, 0]], [[1, 0], [0, 1]], [[1, 2], [3, 4]], { causal: true }).output) // => [[1, 2]]
 * ```
 */
export function attention(
  query: TensorLike,
  key: TensorLike,
  value: TensorLike,
  options: AttentionOptions = {},
): AttentionResult {
  const [q, k0, v0] = promoteFloat(query, key, value) as [Value, Value, Value]
  let k = k0
  let v = v0
  if (options.enableGqa === true) {
    const hq = q.shape[q.shape.length - 3] ?? 1
    const hk = k.shape[k.shape.length - 3] ?? 1
    if (hq % hk !== 0) throw new OmaiError('shape', `attention: ${hq} query heads do not divide into ${hk} groups`)
    k = repeatKv(k, hq / hk)
    v = repeatKv(v, hq / hk)
  }
  const e = q.shape[q.shape.length - 1] ?? 1
  const l = q.shape[q.shape.length - 2] ?? 1
  const s = k.shape[k.shape.length - 2] ?? 1
  let scores = mul(matmul(q, swapaxes(k, -1, -2)), options.scale ?? 1 / Math.sqrt(e))
  if (options.softCap !== undefined) scores = mul(tanh(div(scores, options.softCap)), options.softCap)
  if (options.bias !== undefined) scores = add(scores, fl(options.bias))
  let allowed: Value | undefined
  if (options.causal === true || options.window !== undefined) allowed = causalMask(l, s, options.window)
  if (options.mask !== undefined) {
    const m = asTensor(options.mask)
    if (m.dtype === 'bool') allowed = allowed === undefined ? m : logicalAnd(allowed, m)
    else scores = add(scores, m)
  }
  let weights: Value
  let sinkShare: Value | undefined
  if (options.sink === undefined) {
    weights = allowed === undefined ? softmaxLast(scores) : maskedSoftmax(scores, allowed)
  } else {
    // The sink is one more key, always allowed, whose value is zero: softmax over the keys and the sink, then drop it.
    const joined = concat([scores, sinkColumn(options.sink, scores)], -1)
    const open =
      allowed === undefined
        ? undefined
        : cast(concat([cast(allowed, 'float64'), full([...allowed.shape.slice(0, -1), 1], 1)], -1), 'bool')
    const all = open === undefined ? softmaxLast(joined) : maskedSoftmax(joined, open)
    weights = sliceAxis(all, -1, 0, s)
    sinkShare = sliceAxis(all, -1, s, s + 1)
  }
  if (options.dropout !== undefined && options.dropout > 0 && options.training !== false) {
    weights = dropout(weights, options.dropout, {
      training: true,
      ...(options.key === undefined ? {} : { key: options.key }),
    })
  }
  return { output: matmul(weights, v), weights, ...(sinkShare === undefined ? {} : { sink: sinkShare }) }
}

/** The sink logits as a column `[..., L, 1]` against the scores `[..., L, S]`: one per head when given as `[H]`. */
function sinkColumn(sink: number | TensorLike, scores: Value): Value {
  const column = zeros([...scores.shape.slice(0, -1), 1])
  const s = fl(sink)
  const count = s.shape[0] ?? 1
  if (s.shape.length === 1 && count !== 1) {
    if (scores.shape[scores.shape.length - 3] !== count)
      throw new OmaiError('shape', `attention: ${count} sink logits need ${count} heads on axis -3 of the scores`)
    return add(column, reshape(s, [count, 1, 1]))
  }
  return add(column, s)
}

const softmaxLast = (z: Value): Value => {
  const top = max(z, -1, true)
  const shift = where(isfinite(top), top, 0)
  const e = exp(sub(z, shift))
  return div(e, sum(e, -1, true))
}

/**
 * Scaled dot-product attention (torch.nn.functional.scaled_dot_product_attention): the output of {@link attention}.
 *
 * @param query - `[..., L, E]`.
 * @param key - `[..., S, E]`.
 * @param value - `[..., S, Ev]`.
 * @param options - Mask (true = attend, or additive), bias, causal, window, scale, softCap, dropout and enableGqa.
 * @returns `[..., L, Ev]`.
 * @concept attention
 * @example
 * ```ts
 * import { scaledDotProductAttention } from 'omai-engine/nn'
 * scaledDotProductAttention([[[1, 0], [0, 1]]], [[[1, 0], [0, 1]]], [[[1], [2]]]).shape // => [1, 2, 1]
 * ```
 */
export function scaledDotProductAttention(
  query: TensorLike,
  key: TensorLike,
  value: TensorLike,
  options: AttentionOptions = {},
): Value {
  return attention(query, key, value, options).output
}

/**
 * Split the feature axis into heads: `[B, L, H D]` to `[B, H, L, D]`.
 *
 * @param x - `[B, L, H D]`.
 * @param numHeads - H.
 * @returns `[B, H, L, D]`.
 * @example
 * ```ts
 * import { splitHeads } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * splitHeads(zeros([2, 5, 12]), 3).shape // => [2, 3, 5, 4]
 * ```
 */
export function splitHeads(x: TensorLike, numHeads: number): Value {
  const v = fl(x)
  const [b = 1, l = 1, e = 1] = v.shape
  if (e % numHeads !== 0) throw new OmaiError('shape', `splitHeads: ${e} does not divide into ${numHeads} heads`)
  return swapaxes(reshape(v, [b, l, numHeads, e / numHeads]), 1, 2)
}

/**
 * Merge heads back: `[B, H, L, D]` to `[B, L, H D]` (the inverse of {@link splitHeads}).
 *
 * @param x - `[B, H, L, D]`.
 * @returns `[B, L, H D]`.
 * @example
 * ```ts
 * import { mergeHeads } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * mergeHeads(zeros([2, 3, 5, 4])).shape // => [2, 5, 12]
 * ```
 */
export function mergeHeads(x: TensorLike): Value {
  const v = fl(x)
  const [b = 1, h = 1, l = 1, d = 1] = v.shape
  return reshape(swapaxes(v, 1, 2), [b, l, h * d])
}

/** The projection parameters of {@link multiHeadAttention} (PyTorch's nn.MultiheadAttention layout). */
export interface MultiHeadAttentionParams {
  /** Packed query, key and value projections `[3E, E]` (when the key and value widths equal E). */
  readonly inProjWeight?: Value
  /** Separate projections (when the key or value width differs from E). */
  readonly qProjWeight?: Value
  readonly kProjWeight?: Value
  readonly vProjWeight?: Value
  /** Packed biases `[3E]`. */
  readonly inProjBias?: Value
  readonly outProjWeight: Value
  readonly outProjBias?: Value
  /** Learnt key and value rows appended to the sequence (`add_bias_kv`), `[1, 1, E]`. */
  readonly biasK?: Value
  readonly biasV?: Value
}

/** Options of {@link multiHeadAttention}. */
export interface MultiHeadAttentionOptions {
  readonly numHeads: number
  /** `[B, S]`, true for padding positions to ignore (PyTorch's key_padding_mask). */
  readonly keyPaddingMask?: TensorLike
  /** `[L, S]` or `[B H, L, S]`: boolean true = not allowed (PyTorch's nn.MultiheadAttention convention), or additive. */
  readonly attnMask?: TensorLike
  readonly causal?: boolean
  /** Append a zero key and value (`add_zero_attn`). */
  readonly addZeroAttn?: boolean
  /** Average the returned weights over heads (default true). */
  readonly averageAttnWeights?: boolean
  readonly dropout?: number
  readonly key?: Key
  readonly training?: boolean
}

/**
 * Multi-head attention (torch.nn.functional.multi_head_attention_forward, batch first): project the query, key and
 * value, attend in each head, merge and project out. Takes PyTorch's packed `in_proj` layout, key padding masks,
 * attention masks (boolean true = masked, as nn.MultiheadAttention), causal masking, `add_bias_kv` and
 * `add_zero_attn`, and returns the weights averaged over heads (or per head).
 *
 * @param query - `[B, L, E]`.
 * @param key - `[B, S, kdim]`.
 * @param value - `[B, S, vdim]`.
 * @param params - The projections.
 * @param options - Heads, masks, causal, addZeroAttn, averageAttnWeights, dropout.
 * @returns The output `[B, L, E]` and weights `[B, L, S]` (or `[B, H, L, S]`).
 * @concept attention
 * @example
 * ```ts
 * import { multiHeadAttention } from 'omai-engine/nn'
 * import { eye, zeros } from 'omai-engine/tensor'
 * const x = [[[1, 0], [0, 1]]]
 * const p = { inProjWeight: zeros([6, 2]), outProjWeight: eye(2) }
 * multiHeadAttention(x, x, x, p, { numHeads: 2 }).output.shape // => [1, 2, 2]
 * ```
 */
export function multiHeadAttention(
  query: TensorLike,
  key: TensorLike,
  value: TensorLike,
  params: MultiHeadAttentionParams,
  options: MultiHeadAttentionOptions,
): AttentionResult {
  const [q0, k0, v0] = promoteFloat(query, key, value) as [Value, Value, Value]
  const e = params.outProjWeight.shape[0] ?? 1
  const h = options.numHeads
  const [b = 1, l = 1] = q0.shape
  const proj = (x: Value, i: number, separate: Value | undefined): Value => {
    if (separate === undefined && params.inProjWeight === undefined)
      throw new OmaiError('value', 'multiHeadAttention: need inProjWeight or separate projection weights')
    const w = separate ?? sliceAxis(params.inProjWeight as Value, 0, i * e, (i + 1) * e)
    const y = matmul(x, swapaxes(w, 0, 1))
    return params.inProjBias === undefined ? y : add(y, sliceAxis(params.inProjBias, 0, i * e, (i + 1) * e))
  }
  const q = proj(q0, 0, params.qProjWeight)
  let k = proj(k0, 1, params.kProjWeight)
  let v = proj(v0, 2, params.vProjWeight)
  let padding = options.keyPaddingMask === undefined ? undefined : asTensor(options.keyPaddingMask, 'bool')
  let attnMask = options.attnMask === undefined ? undefined : asTensor(options.attnMask)
  const extend = (n: number): void => {
    // Appended key positions are never padding and never masked.
    if (padding !== undefined) padding = cast(concatLast(cast(padding, 'float64'), n), 'bool')
    if (attnMask !== undefined)
      attnMask =
        attnMask.dtype === 'bool' ? cast(concatLast(cast(attnMask, 'float64'), n), 'bool') : concatLast(attnMask, n)
  }
  if (params.biasK !== undefined && params.biasV !== undefined) {
    k = concatRows(k, reshape(params.biasK, [1, 1, e]), b)
    v = concatRows(v, reshape(params.biasV, [1, 1, e]), b)
    extend(1)
  }
  if (options.addZeroAttn === true) {
    k = concat([k, zeros([b, 1, e])], 1)
    v = concat([v, zeros([b, 1, e])], 1)
    extend(1)
  }
  const s = k.shape[1] ?? 1
  // Allowed positions: not padding, not masked.
  let allowed: Value | undefined
  let additive: Value | undefined
  if (attnMask !== undefined) {
    const m = attnMask.shape.length === 3 ? reshape(attnMask, [b, h, l, s]) : attnMask
    if (attnMask.dtype === 'bool') allowed = notMask(m)
    else additive = m
  }
  if (padding !== undefined) {
    const keep = reshape(notMask(padding), [b, 1, 1, s])
    allowed = allowed === undefined ? keep : logicalAnd(allowed, keep)
  }
  const r = attention(splitHeads(q, h), splitHeads(k, h), splitHeads(v, h), {
    ...(allowed === undefined ? {} : { mask: allowed }),
    ...(additive === undefined ? {} : { bias: additive }),
    ...(options.causal === true ? { causal: true } : {}),
    ...(options.dropout === undefined ? {} : { dropout: options.dropout }),
    ...(options.key === undefined ? {} : { key: options.key }),
    ...(options.training === undefined ? {} : { training: options.training }),
  })
  let out = matmul(mergeHeads(r.output), swapaxes(params.outProjWeight, 0, 1))
  if (params.outProjBias !== undefined) out = add(out, params.outProjBias)
  return { output: out, weights: (options.averageAttnWeights ?? true) ? mean(r.weights, 1) : r.weights }
}

const notMask = (m: Value): Value => equal(cast(m, 'float64'), 0)

/** Append n zero columns to the last axis of a mask. */
const concatLast = (m: Value, n: number): Value => concat([m, zeros([...m.shape.slice(0, -1), n])], m.shape.length - 1)

/** Append one row (shared by the batch) along the sequence axis. */
const concatRows = (x: Value, row: Value, b: number): Value => concat([x, b === 1 ? row : repeat(row, b, 0)], 1)

/** Options of {@link linearAttention}. */
export interface LinearAttentionOptions {
  readonly causal?: boolean
  /** The positive feature map (default elu(x) + 1). */
  readonly featureMap?: (x: Value) => Value
  /** Added to the normaliser (default 1e-6). */
  readonly eps?: number
  /** Also return the states and normalisers the output is read from (default false). */
  readonly returnStates?: boolean
}

/**
 * {@link linearAttention} with `returnStates`: the output and the memory it reads.
 *
 * @example
 * ```ts
 * import { linearAttention } from 'omai-engine/nn'
 * linearAttention([[1, 0], [0, 1]], [[1, 0], [0, 1]], [[1], [2]], { returnStates: true }).normalisers.shape // => [2]
 * ```
 */
export interface LinearAttentionStates {
  /** `[..., L, Ev]`. */
  readonly output: Value
  /**
   * The state S = sum_j phi(k_j) v_j^T: causal, after each position `[..., L, E, Ev]` (S_i sums j <= i); otherwise the
   * one state of all keys `[..., E, Ev]`.
   */
  readonly states: Value
  /** The normaliser z = sum_j phi(k_j): causal `[..., L, E]`, otherwise `[..., E]`. */
  readonly normalisers: Value
}

/**
 * Linear attention (Katharopoulos et al. 2020): softmax(q k^T) replaced by phi(q) phi(k)^T with a positive feature map,
 * so attention costs O(L) by associativity: out_i = phi(q_i)^T sum_j phi(k_j) v_j^T / (phi(q_i)^T sum_j phi(k_j)). The
 * causal form uses prefix sums (a recurrent network in disguise): S_i = S_(i-1) + phi(k_i) v_i^T and z_i = z_(i-1) +
 * phi(k_i), the states `returnStates` gives back.
 *
 * @param query - `[..., L, E]`.
 * @param key - `[..., S, E]` (S = L when causal).
 * @param value - `[..., S, Ev]`.
 * @param options - Causal, feature map, eps and whether to return the states.
 * @returns `[..., L, Ev]`, or with `returnStates` the output, states and normalisers.
 * @reference Katharopoulos, Vyas, Pappas and Fleuret (2020), Transformers are RNNs.
 * @example
 * ```ts
 * import { linearAttention } from 'omai-engine/nn'
 * linearAttention([[1, 0], [0, 1]], [[1, 0], [0, 1]], [[1], [2]], { causal: true }).shape // => [2, 1]
 * linearAttention([[1, 0], [0, 1]], [[1, 0], [0, 1]], [[1], [2]], { causal: true, returnStates: true }).states.shape // => [2, 2, 1]
 * ```
 */
export function linearAttention(
  query: TensorLike,
  key: TensorLike,
  value: TensorLike,
  options?: LinearAttentionOptions & { readonly returnStates?: false },
): Value
export function linearAttention(
  query: TensorLike,
  key: TensorLike,
  value: TensorLike,
  options: LinearAttentionOptions & { readonly returnStates: true },
): LinearAttentionStates
export function linearAttention(
  query: TensorLike,
  key: TensorLike,
  value: TensorLike,
  options: LinearAttentionOptions = {},
): Value | LinearAttentionStates {
  const [q, k, v] = promoteFloat(query, key, value) as [Value, Value, Value]
  const phi = options.featureMap ?? ((x: Value) => add(elu(x), 1))
  const eps = options.eps ?? 1e-6
  const fq = phi(q)
  const fk = phi(k)
  if (options.causal !== true) {
    const kv = matmul(swapaxes(fk, -1, -2), v)
    const z = sum(fk, -2, true)
    const output = div(matmul(fq, kv), add(sum(mul(fq, z), -1, true), eps))
    return options.returnStates === true ? { output, states: kv, normalisers: sum(fk, -2) } : output
  }
  // Prefix sums of the outer products phi(k_j) v_j^T: [..., L, E, Ev].
  const outer = mul(expandDims(fk, -1), expandDims(v, -2))
  const kv = cumsum(outer, outer.shape.length - 3)
  const z = cumsum(fk, fk.shape.length - 2)
  const num = sum(mul(expandDims(fq, -1), kv), -2)
  const output = div(num, add(sum(mul(fq, z), -1, true), eps))
  return options.returnStates === true ? { output, states: kv, normalisers: z } : output
}
