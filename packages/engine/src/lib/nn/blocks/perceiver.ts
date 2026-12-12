/**
 * The Perceiver family (Jaegle et al. 2021, 2022): a bottleneck of a few learned latent vectors that cross-attend to an
 * input of any length, so the cost of attention grows with the input length times the number of latents and not with its
 * square. `PerceiverEncoder` reads an input array into the latents, with cross-attends followed by a stack of latent
 * self-attention layers (the weights of the repeats shared if asked); `PerceiverDecoder` (Perceiver IO) reads outputs
 * out of the latents with queries of the caller's choosing; `PerceiverCrossAttention` is the one cross-attention block
 * both are made of. The input carries no positions of its own: add the encodings the data needs before the encoder.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key, normal } from '../../random/index.ts'
import { add, asTensor, broadcastTo, equal, isValue, mul, type TensorLike, type Value } from '../../tensor/index.ts'
import { type AttentionInput, type AttentionOutput, MultiheadAttention } from '../module/attention.ts'
import { Composite, ModuleList } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { type ApplyContext, childScope, initKey, type Params } from '../module/module.ts'
import { LayerNorm } from '../module/normalisation.ts'
import { FeedForward, TransformerBlock, TransformerStack } from './transformer.ts'

/** The input of {@link PerceiverCrossAttention}. */
export interface PerceiverCrossAttentionInput {
  /** The queries `[B, Q, dim]` that read the context. */
  readonly query: TensorLike
  /** What they read `[B, S, contextDim]`. */
  readonly context: TensorLike
  /** `[B, S]`: true (nonzero) where a context position is real, false where it is padding. */
  readonly mask?: TensorLike
}

/**
 * A Perceiver cross-attention block: pre-norm multi-head attention from queries to a context of another width, with a
 * residual connection, then a pre-norm feed-forward block with its own: `q + attn(norm(q), norm(c))`, then `h + ffn(norm(h))`.
 * It is the block the encoder reads its input with and the decoder reads the latents with.
 *
 * @concept perceiver
 * @index module Perceiver cross-attention block.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * const read = new blocks.PerceiverCrossAttention(8, 3, 2)
 * read.forward({ query: zeros([1, 4, 8]), context: zeros([1, 20, 3]) }).shape // => [1, 4, 8]
 * ```
 */
export class PerceiverCrossAttention extends Composite<PerceiverCrossAttentionInput, Value> {
  readonly kind = 'PerceiverCrossAttention'
  readonly dim: number
  readonly contextDim: number
  readonly numHeads: number

  constructor(
    dim: number,
    contextDim: number,
    numHeads: number,
    options: { readonly hidden?: number; readonly key?: Key } = {},
  ) {
    const k = initKey('PerceiverCrossAttention', options.key)
    super({
      norm_q: new LayerNorm(dim),
      norm_kv: new LayerNorm(contextDim),
      attn: new MultiheadAttention(dim, numHeads, {
        kdim: contextDim,
        vdim: contextDim,
        batchFirst: true,
        key: foldIn(k, 0),
      }),
      norm_ffn: new LayerNorm(dim),
      ffn: new FeedForward(dim, options.hidden ?? 4 * dim, { key: foldIn(k, 1) }),
    })
    this.dim = dim
    this.contextDim = contextDim
    this.numHeads = numHeads
  }

  protected override prepare(x: unknown): unknown {
    return x
  }

  apply(params: Params, input: PerceiverCrossAttentionInput, ctx: ApplyContext = {}): Value {
    const p = this.parts(params, ctx)
    const query = asTensor(input.query)
    const context = p.run<Value, Value>('norm_kv', asTensor(input.context))
    const read = p.run<AttentionInput, AttentionOutput>('attn', {
      query: p.run<Value, Value>('norm_q', query),
      key: context,
      value: context,
      needWeights: false,
      ...(input.mask === undefined ? {} : { keyPaddingMask: equal(asTensor(input.mask), 0) }),
    }).output
    const h = add(query, read)
    const out = add(h, p.run<Value, Value>('ffn', p.run<Value, Value>('norm_ffn', h)))
    p.done()
    return out
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape.slice(0, -1), this.dim]
  }
}

/** Options of {@link PerceiverEncoder}. */
export interface PerceiverEncoderOptions {
  /** The number of latent vectors, M. */
  readonly latents: number
  /** The width of a latent vector. */
  readonly width: number
  /** How many times the latents read the input, C (default 1). */
  readonly crossAttends?: number
  /** Latent self-attention layers after each read, S (default 2). */
  readonly latentLayers?: number
  /** Attention heads in the cross-attends and the latent layers (default 1). */
  readonly heads?: number
  /**
   * Share the weights of the repeats, as the Perceiver does: the first cross-attend has its own, the later ones one
   * more set, and every repeat uses the same latent layers (default false: separate weights for every repeat).
   */
  readonly shareWeights?: boolean
  readonly key?: Key
}

/** The input of {@link PerceiverEncoder}: the array `[B, N, inputDim]`, with an optional mask of its real positions `[B, N]`. */
export type PerceiverInput = Value | { readonly x: TensorLike; readonly mask?: TensorLike }

/**
 * A Perceiver encoder: M learned latent vectors read an input array of any length N by cross-attention (their cost is
 * M N scores, not N squared), then process what they read with S layers of self-attention among themselves (M squared
 * scores each), and the pair is repeated C times. The output is the latent array `[B, M, width]`, whatever N was; the
 * parameters do not depend on N. Without position information in the input the output does not depend on the order of
 * the input rows.
 *
 * @concept perceiver
 * @index module Perceiver encoder: learned latents cross-attend to an input of any length.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * const encoder = new blocks.PerceiverEncoder(3, { latents: 4, width: 8, heads: 2, latentLayers: 1 })
 * encoder.forward(zeros([2, 50, 3])).shape // => [2, 4, 8]
 * ```
 */
export class PerceiverEncoder extends Composite<PerceiverInput, Value> {
  readonly kind = 'PerceiverEncoder'
  readonly inputDim: number
  readonly latents: number
  readonly width: number
  readonly crossAttends: number
  readonly latentLayers: number
  readonly shareWeights: boolean

  constructor(inputDim: number, options: PerceiverEncoderOptions) {
    const { latents, width } = options
    const crossAttends = options.crossAttends ?? 1
    const latentLayers = options.latentLayers ?? 2
    const heads = options.heads ?? 1
    const share = options.shareWeights ?? false
    for (const [what, v] of [
      ['inputDim', inputDim],
      ['latents', latents],
      ['width', width],
      ['crossAttends', crossAttends],
      ['heads', heads],
    ] as const)
      if (!Number.isInteger(v) || v < 1)
        throw new OmaiError('value', `PerceiverEncoder: ${what} must be a positive integer, got ${v}`)
    if (!Number.isInteger(latentLayers) || latentLayers < 0)
      throw new OmaiError('value', `PerceiverEncoder: latentLayers must be a non-negative integer, got ${latentLayers}`)
    const k = initKey('PerceiverEncoder', options.key)
    const reads = share ? Math.min(crossAttends, 2) : crossAttends
    const stacks = share ? 1 : crossAttends
    super(
      {
        cross: new ModuleList(
          Array.from(
            { length: reads },
            (_, i) => new PerceiverCrossAttention(width, inputDim, heads, { key: foldIn(foldIn(k, 1), i) }),
          ),
        ),
        ...(latentLayers === 0
          ? {}
          : {
              latent: new ModuleList(
                Array.from(
                  { length: stacks },
                  (_, i) =>
                    new TransformerStack(
                      latentLayers,
                      (j) =>
                        new TransformerBlock(width, heads, {
                          causal: false,
                          rope: false,
                          gated: false,
                          norm: 'layer',
                          bias: true,
                          key: foldIn(foldIn(foldIn(k, 2), i), j),
                        }),
                    ),
                ),
              ),
            }),
      },
      { latents: mul(normal(foldIn(k, 0), [latents, width]), 0.02) },
    )
    this.inputDim = inputDim
    this.latents = latents
    this.width = width
    this.crossAttends = crossAttends
    this.latentLayers = latentLayers
    this.shareWeights = share
  }

  override initParams(key: Key): Params {
    return { ...super.initParams(key), latents: mul(normal(foldIn(key, 1000), [this.latents, this.width]), 0.02) }
  }

  protected override prepare(x: unknown): unknown {
    return isValue(x) || Array.isArray(x) ? { x: asTensor(x as TensorLike) } : x
  }

  apply(params: Params, input: PerceiverInput, ctx: ApplyContext = {}): Value {
    const inp = isValue(input) ? { x: input } : input
    const x = asTensor(inp.x)
    if (x.shape.length !== 3 || x.shape[2] !== this.inputDim)
      throw new OmaiError(
        'shape',
        `PerceiverEncoder: expected an input [B, N, ${this.inputDim}], got [${x.shape.join(', ')}]`,
      )
    const p = this.parts(params, ctx)
    const crossList = this.part<ModuleList<PerceiverCrossAttention>>('cross')
    const crossScope = childScope(p.context('cross'), crossList.buffers)
    const crossParams = (params['cross'] ?? {}) as Params
    const stackList = this.has('latent') ? this.part<ModuleList<TransformerStack>>('latent') : undefined
    const stackScope = stackList === undefined ? undefined : childScope(p.context('latent'), stackList.buffers)
    const stackParams = (params['latent'] ?? {}) as Params
    let z: Value = broadcastTo(params['latents'] as Value, [x.shape[0] ?? 1, this.latents, this.width])
    for (let c = 0; c < this.crossAttends; c++) {
      const read = this.shareWeights ? Math.min(c, 1) : c
      z = crossList
        .at(read)
        .apply(
          (crossParams[String(read)] ?? {}) as Params,
          { query: z, context: x, ...(inp.mask === undefined ? {} : { mask: inp.mask }) },
          crossScope.child(String(read), c),
        )
      if (stackList !== undefined && stackScope !== undefined) {
        const s = this.shareWeights ? 0 : c
        z = stackList
          .at(s)
          .apply((stackParams[String(s)] ?? {}) as Params, { x: z }, stackScope.child(String(s), c)).output
      }
    }
    crossScope.done()
    stackScope?.done()
    p.done()
    return z
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape.slice(0, -2), this.latents, this.width]
  }

  override extraRepr(): string {
    return `inputDim=${this.inputDim}, latents=${this.latents}, width=${this.width}, crossAttends=${this.crossAttends}, latentLayers=${this.latentLayers}`
  }
}

/** Options of {@link PerceiverDecoder}. */
export interface PerceiverDecoderOptions {
  /** The width of an output query. */
  readonly queryDim: number
  /** The width of an output. */
  readonly outputDim: number
  /** Attention heads (default 1; must divide `queryDim`). */
  readonly heads?: number
  readonly key?: Key
}

/** The input of {@link PerceiverDecoder}. */
export interface PerceiverDecoderInput {
  /** The latent array `[B, M, width]`. */
  readonly latents: TensorLike
  /** One query per output wanted `[B, Q, queryDim]`: positions, task ids, anything the output is indexed by. */
  readonly queries: TensorLike
}

/**
 * A Perceiver IO decoder: each output query cross-attends to the latents (queries from the caller, keys and values from
 * the latents), a feed-forward block follows, and a linear map gives the output. The number of outputs is the number of
 * queries, independent of the input length and of the number of latents; the output for one query does not depend on the
 * other queries.
 *
 * @concept perceiver
 * @index module Perceiver IO decoder: output queries cross-attend to the latents.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * const decoder = new blocks.PerceiverDecoder(8, { queryDim: 6, outputDim: 2 })
 * decoder.forward({ latents: zeros([1, 4, 8]), queries: zeros([1, 10, 6]) }).shape // => [1, 10, 2]
 * ```
 */
export class PerceiverDecoder extends Composite<PerceiverDecoderInput, Value> {
  readonly kind = 'PerceiverDecoder'
  readonly width: number
  readonly queryDim: number
  readonly outputDim: number

  constructor(width: number, options: PerceiverDecoderOptions) {
    const k = initKey('PerceiverDecoder', options.key)
    super({
      read: new PerceiverCrossAttention(options.queryDim, width, options.heads ?? 1, { key: foldIn(k, 0) }),
      out: new Linear(options.queryDim, options.outputDim, { key: foldIn(k, 1) }),
    })
    this.width = width
    this.queryDim = options.queryDim
    this.outputDim = options.outputDim
  }

  protected override prepare(x: unknown): unknown {
    return x
  }

  apply(params: Params, input: PerceiverDecoderInput, ctx: ApplyContext = {}): Value {
    const p = this.parts(params, ctx)
    const read = p.run<PerceiverCrossAttentionInput, Value>('read', { query: input.queries, context: input.latents })
    const out = p.run<Value, Value>('out', read)
    p.done()
    return out
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape.slice(0, -1), this.outputDim]
  }
}
