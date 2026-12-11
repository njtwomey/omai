/**
 * The cost of attention and of the token-wise layers of a transformer from numbers alone, no module built: the
 * query-key pairs, multiply-adds and score memory of full, flash, windowed, block-local, factorised (space then time),
 * low-rank and kernelised attention, and the multiply-adds of a block's projections and feed-forward layer, per layer for
 * one sequence, in multiply-adds as in `cost.ts`. Also the whole decoder-only transformer from its sizes: parameters by
 * component (`transformerCost`), forward FLOPs per token (`transformerFlops`, two FLOPs per multiply-add) and the
 * roofline time of work on a device (`roofline`).
 */

import { OmaiError } from '../base/index.ts'
import { layerCost } from './cost.ts'

/** The attention patterns {@link attentionCost} counts. */
export type AttentionPattern = 'full' | 'flash' | 'window' | 'block' | 'factorised' | 'linformer' | 'linear' | 'lsh'

/** Options of {@link attentionCost}; each pattern reads the ones named in its description. */
export interface AttentionCostOptions {
  /** The total width of the heads (heads times head width), which multiplies every count (default 1). */
  readonly width?: number
  /** 'window': keys per query (a query sees the most recent `window` positions, itself included). */
  readonly window?: number
  /** 'block' and 'flash': the block (tile) side. */
  readonly blockSize?: number
  /** 'factorised': frames and tokens per frame; the sequence is `frames * perFrame` tokens in frame-major order. */
  readonly frames?: number
  readonly perFrame?: number
  /** 'linformer': the rank the keys and values are projected to. */
  readonly rank?: number
  /** 'linear': the feature dimension of the kernel feature map. */
  readonly features?: number
  /** 'lsh': buckets per round and rounds. */
  readonly buckets?: number
  readonly rounds?: number
}

/** What {@link attentionCost} returns. */
export interface AttentionCost {
  /** Query-key pairs scored per head (for the kernelised pattern, n times the features, the work in place of pairs). */
  readonly pairs: number
  /** Multiply-adds of the scores and the weighted sum of values: 2 * pairs * width. */
  readonly multiplyAdds: number
  /** Score entries held at once per head: the pairs, except for flash (one tile) and linear (the feature state). */
  readonly scoreMemory: number
}

const integer = (name: string, v: number | undefined, min = 1): number => {
  if (v === undefined || !Number.isInteger(v) || v < min)
    throw new OmaiError('value', `attentionCost: ${name} must be an integer of at least ${min}, got ${v}`)
  return v
}

/**
 * The work of one attention layer by pattern, for a sequence of n tokens. A pair is one scored query-key entry; the
 * scores and the weighted sum cost two multiply-adds per pair and unit of width.
 *
 * - 'full': every query sees every key, n^2 pairs.
 * - 'flash': the same pairs and multiply-adds, but only one `blockSize` by `blockSize` tile of scores is held (n entries
 *   of running statistics are kept besides).
 * - 'window': each query sees the `window` latest positions (fewer at the start): n w - w (w - 1) / 2 pairs.
 * - 'block': attention inside blocks of `blockSize`: floor(n / b) b^2 + (n mod b)^2 pairs.
 * - 'factorised': tokens in `frames` frames of `perFrame` tokens, attention within each frame and then, across
 *   frames, at each position: F P^2 + P F^2 pairs (the two layers added).
 * - 'linformer': keys and values projected to `rank` positions: n r pairs.
 * - 'linear': a kernel feature map of `features` dimensions replaces the softmax, so cost grows as n features (the
 *   'pairs' are n features and the state held is features by width).
 * - 'lsh': `rounds` rounds of attention inside `buckets` equal buckets: rounds n^2 / buckets pairs (Reformer).
 *
 * @param pattern - The attention pattern.
 * @param n - The number of tokens.
 * @param options - The width and the pattern's parameters.
 * @returns Pairs, multiply-adds and score memory.
 * @throws OmaiError with code `value` for a missing or non-integer parameter of the pattern.
 * @concept transformer-cost
 * @index function Attention pairs, multiply-adds and score memory by pattern: full, flash, window, factorised.
 * @example
 * ```ts
 * import { attentionCost } from 'omai-engine/nn'
 * attentionCost('full', 4096).pairs // => 16777216
 * // 16 frames of 256 tokens: attending within frames then across them.
 * attentionCost('factorised', 4096, { frames: 16, perFrame: 256 }).pairs // => 1114112
 * ```
 */
export function attentionCost(pattern: AttentionPattern, n: number, options: AttentionCostOptions = {}): AttentionCost {
  integer('n', n)
  const width = options.width ?? 1
  const done = (pairs: number, memory: number = pairs): AttentionCost => ({
    pairs,
    multiplyAdds: 2 * pairs * width,
    scoreMemory: memory,
  })
  switch (pattern) {
    case 'full':
      return done(n * n)
    case 'flash': {
      const b = Math.min(n, integer('blockSize', options.blockSize))
      return done(n * n, b * b + n)
    }
    case 'window': {
      const w = Math.min(n, integer('window', options.window))
      return done(n * w - (w * (w - 1)) / 2)
    }
    case 'block': {
      const b = Math.min(n, integer('blockSize', options.blockSize))
      return done(Math.floor(n / b) * b * b + (n % b) ** 2)
    }
    case 'factorised': {
      const [frames, perFrame] = [integer('frames', options.frames), integer('perFrame', options.perFrame)]
      if (frames * perFrame !== n)
        throw new OmaiError('value', `attentionCost: ${frames} frames of ${perFrame} tokens are not ${n} tokens`)
      return done(frames * perFrame * perFrame + perFrame * frames * frames)
    }
    case 'linformer':
      return done(n * Math.min(n, integer('rank', options.rank)))
    case 'linear': {
      const features = integer('features', options.features)
      return done(n * features, features * width)
    }
    case 'lsh': {
      const [buckets, rounds] = [integer('buckets', options.buckets), integer('rounds', options.rounds ?? 1)]
      return done((rounds * n * n) / buckets)
    }
    default:
      throw new OmaiError('value', `attentionCost: unknown pattern ${String(pattern)}`)
  }
}

/** The shape of the attention whose scores {@link attentionScores} counts. */
export interface AttentionScoresShape {
  /** 'self': every position attends to every other; 'cross': latents attend to an input; 'perceiver': a Perceiver encoder. */
  readonly kind: 'self' | 'cross' | 'perceiver'
  /** The length of the input array, n. */
  readonly n: number
  /** Latent vectors, M ('cross' and 'perceiver'). */
  readonly latents?: number
  /** Cross-attends from the latents to the input, C ('cross' multiplies by it, default 1; 'perceiver' default 1). */
  readonly crossAttends?: number
  /** Latent self-attention layers after each cross-attend, S ('perceiver', default 0). */
  readonly latentLayers?: number
  /** 'self': the number of attention layers (default the depth of the Perceiver with the same C and S, C (1 + S), or 1). */
  readonly layers?: number
}

/** The query-key scores of an attention stack, by kind of layer. */
export interface AttentionScores {
  /** Scores of the layers that attend across the whole input: layers times n squared. */
  readonly self: number
  /** Scores of the cross-attends from the latents to the input: C M n. */
  readonly cross: number
  /** Scores of the latent self-attention layers: C S M squared. */
  readonly latent: number
  readonly total: number
}

/**
 * The query-key scores of a stack of attention layers on an input of n positions, counted by layer kind: a transformer
 * that self-attends over the input scores n squared per layer; a Perceiver cross-attends from M latents (M n scores per
 * read) and then self-attends among the latents (M squared per layer), so it scores C M n + C S M squared whatever the
 * depth and grows linearly in n. Each score costs 2 d_k multiply-adds per head (see {@link attentionCost}); the
 * projections, which are linear in n in both, are left out.
 *
 * @param shape - The kind of attention and its sizes.
 * @returns The scores by kind of layer and in total.
 * @throws OmaiError with code `value` for a size that is not a positive integer, or a missing `latents` for a cross or
 *   Perceiver count.
 * @concept transformer-cost
 * @index function Query-key scores of self-attention, latent cross-attention and Perceiver stacks.
 * @example
 * ```ts
 * import { attentionScores } from 'omai-engine/nn'
 * // A transformer of the Perceiver's depth, 2 (1 + 6) = 14 layers, on 50000 inputs, against the Perceiver with 512 latents.
 * attentionScores({ kind: 'self', n: 50000, layers: 14 }).total // => 35000000000
 * attentionScores({ kind: 'perceiver', n: 50000, latents: 512, crossAttends: 2, latentLayers: 6 }).total // => 54345728
 * ```
 */
export function attentionScores(shape: AttentionScoresShape): AttentionScores {
  const n = integer('n', shape.n)
  const crossAttends = integer('crossAttends', shape.crossAttends ?? 1)
  const latentLayers = integer('latentLayers', shape.latentLayers ?? 0, 0)
  const latents = (): number => {
    if (shape.latents === undefined) throw new OmaiError('value', `attentionScores: kind '${shape.kind}' needs latents`)
    return integer('latents', shape.latents)
  }
  const done = (self: number, cross: number, latent: number): AttentionScores => ({
    self,
    cross,
    latent,
    total: self + cross + latent,
  })
  switch (shape.kind) {
    case 'self':
      return done(integer('layers', shape.layers ?? crossAttends * (1 + latentLayers)) * n * n, 0, 0)
    case 'cross':
      return done(0, crossAttends * latents() * n, 0)
    case 'perceiver': {
      const m = latents()
      return done(0, crossAttends * m * n, crossAttends * latentLayers * m * m)
    }
    default:
      throw new OmaiError('value', `attentionScores: unknown kind ${String(shape.kind)}`)
  }
}

/**
 * The multiply-adds of a transformer block's token-wise linear layers for n tokens at width d: four d by d projections
 * (queries, keys, values, output) and a feed-forward layer of hidden width rho d with two matrices, (4 + 2 rho) n d^2.
 *
 * @param n - The number of tokens.
 * @param width - The model width d.
 * @param ffnRatio - The feed-forward hidden width over d (default 4).
 * @returns The multiply-adds of one block's linear layers.
 * @concept transformer-cost
 * @index function Multiply-adds of a transformer block's projections and feed-forward layer.
 * @example
 * ```ts
 * import { layerLinearCost } from 'omai-engine/nn'
 * layerLinearCost(256, 1152) // => 4076863488
 * ```
 */
export function layerLinearCost(n: number, width: number, ffnRatio = 4): number {
  return (4 + 2 * ffnRatio) * n * width * width
}

/** The sizes that fix a decoder-only transformer's cost. */
export interface TransformerShape {
  /** Width of the residual stream, d. */
  readonly width: number
  /** Blocks applied, L (the depth: what the FLOPs follow). */
  readonly layers: number
  /**
   * Blocks that have parameters of their own (default `layers`). A weight-tied or looped transformer (Universal
   * Transformer, ALBERT, a looped language model) applies `layers` blocks but holds the parameters of this many, so its
   * parameter count follows this and its FLOPs follow `layers`.
   */
  readonly distinctBlocks?: number
  /** Query heads, h; each has width `headDim` (default d / h). */
  readonly heads: number
  /** Key-value heads, g (default `heads`; grouped-query attention when g < h, multi-query when 1). */
  readonly kvHeads?: number
  /** Width of one head (default `width / heads`). */
  readonly headDim?: number
  /** Hidden width of the feed-forward layer, f. */
  readonly ffnWidth: number
  /** A gated (SwiGLU) feed-forward layer of three matrices, or a plain one of two. */
  readonly gated: boolean
  /** Vocabulary size, V. */
  readonly vocabulary: number
  /** One shared embedding and output matrix, or two. */
  readonly tied: boolean
}

/** Parameters of a transformer by component, over the whole model. */
export interface TransformerParameters {
  readonly embedding: number
  readonly attention: number
  readonly feedForward: number
  readonly norms: number
  /** The output head (0 when tied to the embedding). */
  readonly head: number
  readonly total: number
  /** The block parameters without the embedding and the head: the N of Kaplan et al. (2020). */
  readonly nonEmbedding: number
}

/** Forward FLOPs for one token, by component. */
export interface TransformerFlops {
  /** The query, key, value and output projections. */
  readonly projections: number
  /** The query-key scores and the weighted sum of values. */
  readonly scores: number
  readonly feedForward: number
  /** The output head. */
  readonly head: number
  readonly total: number
}

const positive = (what: string, v: number | undefined): number => {
  if (v === undefined || !Number.isInteger(v) || v < 1)
    throw new OmaiError('value', `transformerCost: ${what} must be a positive integer, got ${v}`)
  return v
}

/** The validated sizes of a shape: head width, key-value heads. */
function dimensions(shape: TransformerShape): { dh: number; kv: number; blocks: number } {
  for (const [what, v] of [
    ['width', shape.width],
    ['layers', shape.layers],
    ['heads', shape.heads],
    ['ffnWidth', shape.ffnWidth],
    ['vocabulary', shape.vocabulary],
  ] as const)
    positive(what, v)
  const dh = positive('headDim', shape.headDim ?? shape.width / shape.heads)
  const kv = positive('kvHeads', shape.kvHeads ?? shape.heads)
  const blocks = positive('distinctBlocks', shape.distinctBlocks ?? shape.layers)
  if (blocks > shape.layers)
    throw new OmaiError('value', `transformerCost: ${blocks} distinct blocks cannot exceed the ${shape.layers} layers`)
  if (shape.heads % kv !== 0)
    throw new OmaiError('value', `transformerCost: ${shape.heads} query heads do not divide into ${kv} key-value heads`)
  return { dh, kv, blocks }
}

const dense = (fanIn: number, fanOut: number) => layerCost({ kind: 'dense', outFeatures: fanOut, bias: false }, [fanIn])

/**
 * The parameters of a decoder-only transformer by component: the embedding, the attention projections (queries over all
 * heads, keys and values over the key-value heads, the output), the feed-forward layers (two matrices, or three when
 * gated), the normalisation gains (RMSNorm: one per channel, two per block and one before the head), and the output head
 * unless it is tied to the embedding. Biases and positional tables are not counted. A weight-tied or looped model
 * (`distinctBlocks` below `layers`) counts the parameters of its distinct blocks only; `transformerFlops` still counts
 * every application.
 *
 * @param shape - The sizes of the model.
 * @returns The counts.
 * @throws OmaiError with code `value` for a size that is not a positive integer or key-value heads that do not divide
 *   the query heads.
 * @concept transformer-cost
 * @index function Parameter counts of a decoder-only transformer by component, from its sizes alone.
 * @example
 * ```ts
 * import { transformerCost } from 'omai-engine/nn'
 * // Llama 2 7B: its published size, 6,738,415,616 parameters.
 * const llama2 = { width: 4096, layers: 32, heads: 32, ffnWidth: 11008, gated: true, vocabulary: 32000, tied: false }
 * transformerCost(llama2).total // => 6738415616
 * ```
 */
export function transformerCost(shape: TransformerShape): TransformerParameters {
  const { dh, kv, blocks } = dimensions(shape)
  const q = dense(shape.width, shape.heads * dh).params
  const kvProjection = dense(shape.width, kv * dh).params
  const o = dense(shape.heads * dh, shape.width).params
  const attention = blocks * (q + 2 * kvProjection + o)
  const up = dense(shape.width, shape.ffnWidth).params
  const down = dense(shape.ffnWidth, shape.width).params
  const feedForward = blocks * ((shape.gated ? 2 : 1) * up + down)
  const norms = (2 * blocks + 1) * shape.width
  const embedding = shape.vocabulary * shape.width
  const head = shape.tied ? 0 : dense(shape.width, shape.vocabulary).params
  const nonEmbedding = attention + feedForward + norms
  return { embedding, attention, feedForward, norms, head, nonEmbedding, total: nonEmbedding + embedding + head }
}

/**
 * Forward FLOPs of one token that attends to `keys` tokens (itself included), two FLOPs per multiply-add: the
 * projections, the scores and the weighted values (2 d_h FLOPs per key and head for each, 4 keys d per block), the
 * feed-forward layers and the output head. Normalisations, activations and the softmax are not counted. Training costs
 * three times the forward pass (a backward pass is twice), and a sequence of n tokens attends on average to (n + 1) / 2
 * keys under a causal mask, so `transformerFlops(shape, { keys: (n + 1) / 2 })` is the forward cost per token of
 * training or prefill and `{ keys: n + 1 }` that of decoding after n cached tokens.
 *
 * @param shape - The sizes of the model.
 * @param options - `keys`: the number of tokens one token attends to.
 * @returns FLOPs by component.
 * @throws OmaiError with code `value` for a bad shape or a negative `keys`.
 * @concept transformer-cost
 * @index function Forward FLOPs per token of a decoder-only transformer by component.
 * @example
 * ```ts
 * import { transformerFlops } from 'omai-engine/nn'
 * const llama2 = { width: 4096, layers: 32, heads: 32, ffnWidth: 11008, gated: true, vocabulary: 32000, tied: false }
 * // With no keys a token costs two FLOPs per weight of the projections, feed-forward layers and head, 2 (6738415616 - 131072000 - 266240);
 * // with 2048 keys the scores add 4 * 2048 * 4096 * 32.
 * transformerFlops(llama2, { keys: 0 }).total // => 13214154752
 * transformerFlops(llama2, { keys: 2048 }).scores // => 1073741824
 * ```
 */
export function transformerFlops(shape: TransformerShape, options: { readonly keys: number }): TransformerFlops {
  const { dh, kv } = dimensions(shape)
  if (!(options.keys >= 0) || !Number.isFinite(options.keys))
    throw new OmaiError('value', `transformerFlops: keys must be a non-negative number, got ${options.keys}`)
  const mac = (fanIn: number, fanOut: number): number => dense(fanIn, fanOut).multiplyAdds
  const projections =
    2 *
    shape.layers *
    (mac(shape.width, shape.heads * dh) + 2 * mac(shape.width, kv * dh) + mac(shape.heads * dh, shape.width))
  const feedForward =
    2 * shape.layers * ((shape.gated ? 2 : 1) * mac(shape.width, shape.ffnWidth) + mac(shape.ffnWidth, shape.width))
  const scores = 2 * shape.layers * 2 * options.keys * shape.heads * dh
  const head = 2 * mac(shape.width, shape.vocabulary)
  return { projections, scores, feedForward, head, total: projections + scores + feedForward + head }
}

/** A device: its peak arithmetic rate (FLOP/s at the working precision) and its memory bandwidth (bytes/s). */
export interface RooflineDevice {
  readonly peakFlops: number
  readonly bandwidth: number
}

/** The roofline time of a piece of work. */
export interface Roofline {
  /** Seconds: the longer of the arithmetic time and the memory time. */
  readonly time: number
  /** The resource the work would exhaust first. */
  readonly bound: 'compute' | 'memory'
  /** FLOPs per byte of the work. */
  readonly intensity: number
  /** Seconds at the peak rate. */
  readonly computeTime: number
  /** Seconds at the full bandwidth. */
  readonly memoryTime: number
  /** The intensity where the two meet, peak FLOP/s over bytes/s: work below it waits for memory. */
  readonly ridge: number
}

/**
 * The roofline model (Williams et al., 2009): work of `flops` operations that moves `bytes` takes at least
 * flops / peak seconds and at least bytes / bandwidth seconds, and its time is the larger; it is bound by memory when its
 * intensity (flops per byte) is below the device's ridge point, peak over bandwidth. Decoding one token reads every
 * weight and the whole cache for two FLOPs per weight, far below the ridge of an accelerator, so it is memory bound.
 *
 * @param work - FLOPs and bytes moved.
 * @param device - Peak FLOP/s and bytes/s.
 * @returns The time, the bound, the intensity and the two times and the ridge point.
 * @throws OmaiError with code `value` for a negative amount of work or a device with a non-positive rate.
 * @concept transformer-cost
 * @index function Roofline time and bound of work from its FLOPs and bytes and a device's peak rates.
 * @example
 * ```ts
 * import { roofline } from 'omai-engine/nn'
 * // Decoding one token of a 7B model in 16 bits: about 14 GFLOPs over 13.5 GB of weights, on 989 TFLOP/s and 3.35 TB/s.
 * const r = roofline({ flops: 13.5e9, bytes: 13.5e9 }, { peakFlops: 989e12, bandwidth: 3.35e12 })
 * [r.bound, Math.round(r.time * 1e6)] // => ['memory', 4030]
 * ```
 */
export function roofline(work: { readonly flops: number; readonly bytes: number }, device: RooflineDevice): Roofline {
  if (!(work.flops >= 0) || !(work.bytes >= 0))
    throw new OmaiError('value', 'roofline: flops and bytes must be non-negative numbers')
  if (!(device.peakFlops > 0) || !(device.bandwidth > 0))
    throw new OmaiError('value', 'roofline: peakFlops and bandwidth must be positive')
  const computeTime = work.flops / device.peakFlops
  const memoryTime = work.bytes / device.bandwidth
  return {
    time: Math.max(computeTime, memoryTime),
    bound: computeTime > memoryTime ? 'compute' : 'memory',
    intensity: work.flops / work.bytes,
    computeTime,
    memoryTime,
    ridge: device.peakFlops / device.bandwidth,
  }
}
