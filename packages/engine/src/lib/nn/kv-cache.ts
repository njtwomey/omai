/**
 * The memory arithmetic of the key-value cache of a decoder: how many values and bytes it holds per token and for a
 * whole batch, for multi-head, grouped-query, multi-query and multi-head latent attention, and how many floating-point
 * operations attention does per byte of cache it reads when decoding one token (the arithmetic intensity that decides
 * whether decoding is bound by memory bandwidth or by compute). Closed forms, with no model built.
 */
import { OmaiError } from '../base/index.ts'

/** The dimensions of a decoder that its cache depends on. */
export interface CacheShape {
  /** Model width. */
  readonly width: number
  /** Layers, each with its own cache. */
  readonly layers: number
  /** Query heads. */
  readonly heads: number
  /** Key and value heads (default `heads`: multi-head attention; 1 is multi-query attention). */
  readonly kvHeads?: number
  /** Width of one head (default `width / heads`). */
  readonly headDim?: number
}

/**
 * What attention caches, when it is not what `shape` says: grouped-query attention with `kvHeads` key-value heads, or
 * multi-head latent attention (DeepSeek-V2), which caches one latent vector of width `latent` per token and layer, shared
 * by all heads, plus a rotary key of width `ropeWidth` shared by all heads.
 */
export type CacheAttention =
  | { readonly kind: 'gqa'; readonly kvHeads: number }
  | { readonly kind: 'mla'; readonly latent: number; readonly ropeWidth: number }

const positive = (what: string, v: number): void => {
  if (!Number.isInteger(v) || v < 1) throw new OmaiError('value', `${what} must be a positive integer, got ${v}`)
}

/** Number of values cached per token and layer, and the head width the shape implies. */
function perTokenLayer(shape: CacheShape, attention: CacheAttention | undefined): number {
  positive('kvCacheBytes: layers', shape.layers)
  positive('kvCacheBytes: heads', shape.heads)
  if (attention?.kind === 'mla') {
    positive('kvCacheBytes: latent', attention.latent)
    positive('kvCacheBytes: ropeWidth', attention.ropeWidth)
    return attention.latent + attention.ropeWidth
  }
  const kvHeads = attention?.kind === 'gqa' ? attention.kvHeads : (shape.kvHeads ?? shape.heads)
  positive('kvCacheBytes: kvHeads', kvHeads)
  if (shape.heads % kvHeads !== 0)
    throw new OmaiError(
      'value',
      `kvCacheBytes: ${shape.heads} query heads do not divide into ${kvHeads} key-value heads`,
    )
  const headDim = shape.headDim ?? shape.width / shape.heads
  if (!Number.isInteger(headDim) || headDim < 1)
    throw new OmaiError('value', `kvCacheBytes: width ${shape.width} does not divide into ${shape.heads} heads`)
  return 2 * kvHeads * headDim
}

/**
 * Numbers cached per token over all layers: keys and values of `kvHeads` heads for multi-head and grouped-query
 * attention (2 g d_h per layer), or the latent and the rotary key for latent attention (d_c + d_R per layer).
 *
 * @param shape - Layers, heads, key-value heads, width and head width.
 * @param attention - What is cached when it differs from `shape` (grouped-query heads or the latent form).
 * @returns The count of numbers per token.
 * @throws OmaiError with code `value` for non-positive sizes or key-value heads that do not divide the query heads.
 * @concept kv-cache
 * @index function Numbers a key-value cache stores per token.
 * @example
 * ```ts
 * import { kvCacheValuesPerToken } from 'omai-engine/nn'
 * const llama7b = { width: 4096, layers: 32, heads: 32 }
 * kvCacheValuesPerToken(llama7b) // => 262144
 * kvCacheValuesPerToken(llama7b, { kind: 'gqa', kvHeads: 8 }) // => 65536
 * kvCacheValuesPerToken(llama7b, { kind: 'mla', latent: 512, ropeWidth: 64 }) // => 18432
 * ```
 */
export function kvCacheValuesPerToken(shape: CacheShape, attention?: CacheAttention): number {
  return perTokenLayer(shape, attention) * shape.layers
}

/**
 * Bytes of key-value cache for a batch of sequences: numbers per token and layer times layers, tokens, batch and bytes
 * per number. A model with grouped-query attention caches g of its h heads, so g / h of the multi-head size; latent
 * attention caches d_c + d_R numbers per token and layer, independent of the number of heads.
 *
 * @param shape - Layers, heads, key-value heads, width and head width.
 * @param options - Tokens held per sequence, batch (default 1), bytes per number (default 2, 16-bit), and the attention kind when it differs from `shape`.
 * @returns Bytes.
 * @throws OmaiError with code `value` for non-positive sizes or key-value heads that do not divide the query heads.
 * @concept kv-cache
 * @index function Bytes of KV cache for a decoder, with grouped-query and latent attention.
 * @example
 * ```ts
 * import { kvCacheBytes } from 'omai-engine/nn'
 * const llama7b = { width: 4096, layers: 32, heads: 32 }
 * // 0.5 MiB per token in 16 bits, so 2 GiB for one sequence of 4096 tokens.
 * kvCacheBytes(llama7b, { tokens: 4096 }) // => 2147483648
 * kvCacheBytes(llama7b, { tokens: 4096, attention: { kind: 'gqa', kvHeads: 8 } }) // => 536870912
 * ```
 */
export function kvCacheBytes(
  shape: CacheShape,
  options: {
    readonly tokens: number
    readonly batch?: number
    readonly bytesPerValue?: number
    readonly attention?: CacheAttention
  },
): number {
  const batch = options.batch ?? 1
  const bytes = options.bytesPerValue ?? 2
  if (!Number.isInteger(options.tokens) || options.tokens < 0)
    throw new OmaiError('value', `kvCacheBytes: tokens must be a non-negative integer, got ${options.tokens}`)
  positive('kvCacheBytes: batch', batch)
  if (!(bytes > 0)) throw new OmaiError('value', `kvCacheBytes: bytesPerValue must be positive, got ${bytes}`)
  return kvCacheValuesPerToken(shape, options.attention) * options.tokens * batch * bytes
}

/**
 * Floating-point operations per byte of cache read when one new token attends to the cache (decoding), counting only
 * the attention over the cache (scores and the weighted sum, a multiply-add being two operations), not the projections.
 * For h query heads over g key-value heads of width d_h each cached token costs 4 h d_h operations and reads 2 g d_h
 * numbers, so the intensity is 2 h / (g b) for b bytes per number: grouped-query attention raises it by h / g, which is
 * why it speeds up decoding. For latent attention with the up-projections absorbed each head scores a vector of width
 * d_c + d_R and adds the d_c-wide latent to its output, 2 h (2 d_c + d_R) operations for (d_c + d_R) b bytes. Compare
 * with a device's ridge point (peak operations per second over bytes per second): below it decoding waits for memory.
 *
 * @param shape - Heads and key-value heads (the other fields are not used).
 * @param attention - What is cached when it differs from `shape`.
 * @param bytesPerValue - Bytes per cached number (default 2).
 * @returns Operations per byte read.
 * @throws OmaiError with code `value` for non-positive sizes or key-value heads that do not divide the query heads.
 * @concept kv-cache
 * @index function Attention FLOPs per byte of KV cache read when decoding one token.
 * @example
 * ```ts
 * import { decodeAttentionIntensity } from 'omai-engine/nn'
 * const shape = { width: 4096, layers: 32, heads: 32 }
 * decodeAttentionIntensity(shape) // => 1
 * decodeAttentionIntensity(shape, { kind: 'gqa', kvHeads: 8 }) // => 4
 * decodeAttentionIntensity({ width: 4096, layers: 60, heads: 128 }, { kind: 'mla', latent: 512, ropeWidth: 64 }) // => 241.77777777777777
 * ```
 */
export function decodeAttentionIntensity(shape: CacheShape, attention?: CacheAttention, bytesPerValue = 2): number {
  positive('decodeAttentionIntensity: heads', shape.heads)
  if (!(bytesPerValue > 0))
    throw new OmaiError('value', `decodeAttentionIntensity: bytesPerValue must be positive, got ${bytesPerValue}`)
  if (attention?.kind === 'mla') {
    positive('decodeAttentionIntensity: latent', attention.latent)
    positive('decodeAttentionIntensity: ropeWidth', attention.ropeWidth)
    const { latent, ropeWidth } = attention
    return (2 * shape.heads * (2 * latent + ropeWidth)) / ((latent + ropeWidth) * bytesPerValue)
  }
  const kvHeads = attention?.kind === 'gqa' ? attention.kvHeads : (shape.kvHeads ?? shape.heads)
  positive('decodeAttentionIntensity: kvHeads', kvHeads)
  if (shape.heads % kvHeads !== 0)
    throw new OmaiError(
      'value',
      `decodeAttentionIntensity: ${shape.heads} query heads do not divide into ${kvHeads} key-value heads`,
    )
  return (2 * shape.heads) / (kvHeads * bytesPerValue)
}
