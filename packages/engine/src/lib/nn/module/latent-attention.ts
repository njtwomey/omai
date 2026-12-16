/**
 * Multi-head latent attention (DeepSeek-V2): the keys and values of all heads are rebuilt from one small latent vector
 * per token, so the cache holds that latent and a shared rotary key (d_c + d_R numbers per token and layer) instead of
 * 2 h d_h numbers. A down-projection gives the latent c, per-head up-projections give the content keys and values,
 * and a decoupled rotary key (shared by all heads) carries the position, because a rotation applied to the up-projected
 * keys could not be folded into the weights. At decode time the up-projections are absorbed: the content key's
 * up-projection moves to the query and the value's into the output projection, so attention runs directly on the
 * cached latents. The two routes compute the same function.
 */
import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import {
  asTensor,
  concat,
  expandDims,
  fromStorage,
  isValue,
  logicalAnd,
  matmul,
  repeat,
  reshape,
  sliceAxis,
  squeeze,
  swapaxes,
  type TensorLike,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { attention, mergeHeads, splitHeads } from '../functional/attention.ts'
import { linear } from '../functional/linear.ts'
import { applyRotary, rotaryAngles } from '../functional/positional.ts'
import { torchDefaultUniform } from '../init.ts'
import type { GroupedQueryOutput, KVCache } from './attention.ts'
import { type ApplyContext, initKey, isTraining, Module, type Params, tap } from './module.ts'

/** The input of {@link MultiHeadLatentAttention}. */
export interface LatentAttentionInput {
  /** `[B, L, E]`. */
  readonly x: TensorLike
  /** The cache of earlier positions: `keys` the latents `[B, 1, T, d_c]`, `values` the rotary keys `[B, 1, T, d_R]`. */
  readonly cache?: KVCache
  /** A boolean `[L, S]` or `[B, 1, L, S]` mask, true = attend, combined with the causal mask. */
  readonly mask?: TensorLike
}

/** Options of {@link MultiHeadLatentAttention}. */
export interface LatentAttentionOptions {
  /** Width d_c of the key-value latent that is cached. */
  readonly latent: number
  /** Width d_R of the decoupled rotary key and of each head's rotary query (even). */
  readonly ropeWidth: number
  /** Width d_h of each head's content query and key (default embedDim / numHeads). */
  readonly headDim?: number
  /** Width of each head's value (default headDim). */
  readonly valueDim?: number
  /** Compress the queries through a latent of this width too (default: no compression). */
  readonly queryLatent?: number
  /** Decode with the up-projections absorbed, attending directly over the cached latents (default false). */
  readonly absorb?: boolean
  /** Causal self-attention (default true). */
  readonly causal?: boolean
  /** Sliding-window size. */
  readonly window?: number
  /** Rotary base (default 10000). */
  readonly rope?: number
  /** Soft-cap the scores. */
  readonly softCap?: number
  readonly dropout?: number
  readonly key?: Key
}

/**
 * Multi-head latent attention (DeepSeek-V2). Per token the layer caches the latent c = W_DKV x (d_c numbers) and the
 * rotary key k_R = RoPE(W_KR x) (d_R numbers, one for all heads); each head's content key is W_UK c, its value W_UV c,
 * and its score is (q_C . k_C + q_R . k_R) / sqrt(d_h + d_R) with q = [q_C, q_R] from `q_proj` (or from
 * `q_down` then `q_up` when the queries are compressed). With `absorb` the scores are computed as
 * (W_UK^T q_C) . c + q_R . k_R, attention is taken over the latents, and W_UV is folded into the output projection, so
 * no per-head key or value is ever built; the output is the same. The cache is returned in a `KVCache` with the
 * latents as `keys` and the rotary keys as `values`, so a stack threads it like any other cache. There are no biases and
 * no normalisation of the latents (DeepSeek-V2 puts an RMS norm on them).
 *
 * @concept latent-attention
 * @index module Multi-head latent attention with a small key-value latent and absorbed decoding.
 * @reference DeepSeek-AI (2024), DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model.
 * @example
 * ```ts
 * import { MultiHeadLatentAttention } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * const mla = new MultiHeadLatentAttention(16, 4, { latent: 6, ropeWidth: 2, key: key(0) })
 * const { cache } = mla.forward({ x: zeros([1, 3, 16]) })
 * cache.keys.shape // => [1, 1, 3, 6]
 * cache.values.shape // => [1, 1, 3, 2]
 * ```
 */
export class MultiHeadLatentAttention extends Module<LatentAttentionInput, GroupedQueryOutput> {
  readonly kind = 'MultiHeadLatentAttention'
  readonly embedDim: number
  readonly numHeads: number
  readonly headDim: number
  readonly valueDim: number
  readonly latent: number
  readonly ropeWidth: number
  readonly queryLatent: number | undefined
  readonly absorb: boolean
  readonly causal: boolean
  readonly window: number | undefined
  readonly rope: number
  readonly softCap: number | undefined
  readonly dropout: number

  constructor(embedDim: number, numHeads: number, options: LatentAttentionOptions) {
    super()
    const dh = options.headDim ?? embedDim / numHeads
    if (!Number.isInteger(dh) || dh < 1)
      throw new OmaiError('value', `MultiHeadLatentAttention: ${embedDim} does not divide into ${numHeads} heads`)
    if (!Number.isInteger(options.latent) || options.latent < 1)
      throw new OmaiError('value', `MultiHeadLatentAttention: latent must be a positive integer, got ${options.latent}`)
    if (!Number.isInteger(options.ropeWidth) || options.ropeWidth < 2 || options.ropeWidth % 2 !== 0)
      throw new OmaiError(
        'value',
        `MultiHeadLatentAttention: ropeWidth must be an even integer, got ${options.ropeWidth}`,
      )
    if (options.queryLatent !== undefined && (!Number.isInteger(options.queryLatent) || options.queryLatent < 1))
      throw new OmaiError(
        'value',
        `MultiHeadLatentAttention: queryLatent must be a positive integer, got ${options.queryLatent}`,
      )
    this.embedDim = embedDim
    this.numHeads = numHeads
    this.headDim = dh
    this.valueDim = options.valueDim ?? dh
    this.latent = options.latent
    this.ropeWidth = options.ropeWidth
    this.queryLatent = options.queryLatent
    this.absorb = options.absorb ?? false
    this.causal = options.causal ?? true
    this.window = options.window
    this.rope = options.rope ?? 10000
    this.softCap = options.softCap
    this.dropout = options.dropout ?? 0
    this.params = this.initParams(initKey('MultiHeadLatentAttention', options.key))
  }

  override initParams(key: Key): Params {
    const e = this.embedDim
    const h = this.numHeads
    const lin = (k: Key, out: number, fanIn: number): Params => ({
      weight: torchDefaultUniform(foldIn(k, 0), [out, fanIn], fanIn),
    })
    const queryWidth = h * (this.headDim + this.ropeWidth)
    return {
      ...(this.queryLatent === undefined
        ? { q_proj: lin(foldIn(key, 0), queryWidth, e) }
        : {
            q_down: lin(foldIn(key, 0), this.queryLatent, e),
            q_up: lin(foldIn(key, 1), queryWidth, this.queryLatent),
          }),
      kv_down: lin(foldIn(key, 2), this.latent + this.ropeWidth, e),
      k_up: lin(foldIn(key, 3), h * this.headDim, this.latent),
      v_up: lin(foldIn(key, 4), h * this.valueDim, this.latent),
      o_proj: lin(foldIn(key, 5), e, h * this.valueDim),
    }
  }

  protected override prepare(x: unknown): unknown {
    return isValue(x) || Array.isArray(x) ? { x: asTensor(x as TensorLike) } : x
  }

  /** An empty cache for a batch: no latents and no rotary keys. */
  emptyCache(batch: number): KVCache {
    return { keys: zeros([batch, 1, 0, this.latent]), values: zeros([batch, 1, 0, this.ropeWidth]) }
  }

  protected override ownTaps(): readonly string[] {
    return ['weights']
  }

  apply(params: Params, input: LatentAttentionInput, ctx: ApplyContext = {}): GroupedQueryOutput {
    const x = asTensor(input.x)
    const [batch = 1, l = 1] = x.shape
    const { numHeads: h, headDim: dh, valueDim: dv, latent: dc, ropeWidth: dr, embedDim: e } = this
    const weight = (name: string): Value => (params[name] as Params)['weight'] as Value
    const queries =
      this.queryLatent === undefined ? linear(x, weight('q_proj')) : linear(linear(x, weight('q_down')), weight('q_up'))
    const q = swapaxes(reshape(queries, [batch, l, h, dh + dr]), 1, 2)
    const qContent = sliceAxis(q, -1, 0, dh)
    const down = linear(x, weight('kv_down'))
    const past = input.cache?.keys.shape[2] ?? 0
    const angles = rotaryAngles(l, dr, { base: this.rope, offset: past })
    const qRope = applyRotary(sliceAxis(q, -1, dh, dh + dr), angles)
    const keyRope = applyRotary(expandDims(sliceAxis(down, -1, dc, dc + dr), 1), angles)
    const latent = expandDims(sliceAxis(down, -1, 0, dc), 1)
    const cache: KVCache =
      input.cache === undefined
        ? { keys: latent, values: keyRope }
        : { keys: concat([input.cache.keys, latent], 2), values: concat([input.cache.values, keyRope], 2) }
    const s = cache.keys.shape[2] ?? 0
    let mask: Value | undefined
    if (this.causal) {
      const data = new Uint8Array(l * s)
      for (let i = 0; i < l; i++)
        for (let j = 0; j < s; j++)
          data[i * s + j] = j <= past + i && (this.window === undefined || past + i - j < this.window) ? 1 : 0
      mask = fromStorage(data, [l, s], 'bool')
    }
    if (input.mask !== undefined) {
      const given = asTensor(input.mask, 'bool')
      mask = mask === undefined ? given : logicalAnd(mask, given)
    }
    const training = isTraining(ctx)
    const shared = {
      scale: 1 / Math.sqrt(dh + dr),
      ...(mask === undefined ? {} : { mask }),
      ...(this.softCap === undefined ? {} : { softCap: this.softCap }),
      ...(this.dropout > 0 && training
        ? { dropout: this.dropout, training, ...(ctx.key === undefined ? {} : { key: ctx.key }) }
        : {}),
    }
    if (!this.absorb) {
      const latents = squeeze(cache.keys, 1)
      const keyContent = splitHeads(linear(latents, weight('k_up')), h)
      const values = splitHeads(linear(latents, weight('v_up')), h)
      const keys = concat([keyContent, repeat(cache.values, h, 1)], -1)
      const r = attention(concat([qContent, qRope], -1), keys, values, shared)
      tap(ctx, 'weights', r.weights)
      return { output: linear(mergeHeads(r.output), weight('o_proj')), cache }
    }
    // Absorbed: q_C W_UK scores against the latents, the output stays in the latent space, and W_UV is folded into W_O.
    const absorbedQuery = matmul(qContent, reshape(weight('k_up'), [h, dh, dc]))
    const keys = concat([cache.keys, cache.values], -1)
    const r = attention(concat([absorbedQuery, qRope], -1), keys, cache.keys, { enableGqa: true, ...shared })
    tap(ctx, 'weights', r.weights)
    const outputHeads = swapaxes(reshape(weight('o_proj'), [e, h, dv]), 0, 1)
    const folded = reshape(swapaxes(matmul(outputHeads, reshape(weight('v_up'), [h, dv, dc])), 0, 1), [e, h * dc])
    return { output: linear(mergeHeads(r.output), folded), cache }
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }

  override extraRepr(): string {
    return `embed_dim=${this.embedDim}, num_heads=${this.numHeads}, head_dim=${this.headDim}, latent=${this.latent}, rope_width=${this.ropeWidth}${this.queryLatent === undefined ? '' : `, query_latent=${this.queryLatent}`}${this.absorb ? ', absorbed' : ''}`
  }
}
