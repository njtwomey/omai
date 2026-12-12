/**
 * Transformer building blocks in the modern pre-norm form: plain and gated (SwiGLU-style) feed-forward blocks, a
 * `TransformerBlock` with grouped-query self-attention, rotary positions, a KV cache and optional cross-attention,
 * stacks of such blocks, an `EncoderDecoder` (T5 style) and a GPT- and LLaMA-shaped decoder-only `TransformerLM`.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import { add, asTensor, isValue, mul, type TensorLike, type Value } from '../../tensor/index.ts'
import { type ActivationName, activation } from '../functional/activations.ts'
import { linear } from '../functional/linear.ts'
import { learnedPositions, type RopeScaling, sinusoidalPositions } from '../functional/positional.ts'
import { GroupedQueryAttention, type GroupedQueryOutput, type KVCache } from '../module/attention.ts'
import { Composite, ModuleList } from '../module/containers.ts'
import { MultiHeadLatentAttention } from '../module/latent-attention.ts'
import { Embedding, Linear } from '../module/layers.ts'
import { type ApplyContext, childScope, initKey, type Module, type Params } from '../module/module.ts'
import { LayerNorm, RMSNorm } from '../module/normalisation.ts'
import { LearnedPositionalEmbedding } from '../module/positional.ts'
import { Dropout } from '../module/regularisation.ts'
import { timestepEmbedding } from './generative.ts'

const keyAt =
  (k: Key) =>
  (i: number): Key =>
    foldIn(k, i)

/** Options of {@link FeedForward}. */
export interface FeedForwardOptions {
  readonly activation?: ActivationName
  readonly dropout?: number
  readonly bias?: boolean
  readonly key?: Key
}

/**
 * The position-wise feed-forward block of a transformer: `fc2(dropout(act(fc1(x))))`, expanding to a hidden width
 * (four times the model width by default).
 *
 * @concept transformer
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * new blocks.FeedForward(8).eval().forward(zeros([2, 3, 8])).shape // => [2, 3, 8]
 * ```
 */
export class FeedForward extends Composite {
  readonly kind = 'FeedForward'
  readonly dim: number
  readonly hidden: number
  private readonly act: (x: Value) => Value

  constructor(dim: number, hidden: number = 4 * dim, options: FeedForwardOptions = {}) {
    const k = keyAt(initKey('FeedForward', options.key))
    const bias = options.bias ?? true
    super({
      fc1: new Linear(dim, hidden, { bias, key: k(0) }),
      dropout: new Dropout(options.dropout ?? 0),
      fc2: new Linear(hidden, dim, { bias, key: k(2) }),
    })
    this.dim = dim
    this.hidden = hidden
    const f = activation(options.activation ?? 'gelu')
    this.act = (x) => f(x)
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const p = this.parts(params, ctx)
    const y = p.run<Value, Value>('fc2', p.run<Value, Value>('dropout', this.act(p.run<Value, Value>('fc1', x))))
    p.done()
    return y
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }

  override extraRepr(): string {
    return `dim=${this.dim}, hidden=${this.hidden}`
  }
}

/**
 * The gated feed-forward block of LLaMA and PaLM (SwiGLU, GeGLU, ReGLU): `down_proj(act(gate_proj(x)) * up_proj(x))`,
 * without biases by default.
 *
 * @concept transformer
 * @reference Shazeer (2020), GLU variants improve transformer.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * new blocks.GatedFeedForward(8, 16).forward(zeros([1, 2, 8])).shape // => [1, 2, 8]
 * ```
 */
export class GatedFeedForward extends Composite {
  readonly kind = 'GatedFeedForward'
  readonly dim: number
  readonly hidden: number
  private readonly act: (x: Value) => Value

  constructor(dim: number, hidden: number, options: FeedForwardOptions = {}) {
    const k = keyAt(initKey('GatedFeedForward', options.key))
    const bias = options.bias ?? false
    super({
      gate_proj: new Linear(dim, hidden, { bias, key: k(0) }),
      up_proj: new Linear(dim, hidden, { bias, key: k(1) }),
      dropout: new Dropout(options.dropout ?? 0),
      down_proj: new Linear(hidden, dim, { bias, key: k(3) }),
    })
    this.dim = dim
    this.hidden = hidden
    const f = activation(options.activation ?? 'silu')
    this.act = (x) => f(x)
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const p = this.parts(params, ctx)
    const h = mul(this.act(p.run<Value, Value>('gate_proj', x)), p.run<Value, Value>('up_proj', x))
    const y = p.run<Value, Value>('down_proj', p.run<Value, Value>('dropout', h))
    p.done()
    return y
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }

  override extraRepr(): string {
    return `dim=${this.dim}, hidden=${this.hidden}`
  }
}

/** Options of {@link TransformerBlock}. */
export interface TransformerBlockOptions {
  /** Key and value heads (grouped-query attention; default numHeads). */
  readonly numKvHeads?: number
  /** Feed-forward hidden width (default 4 dim, or 8/3 dim rounded for a gated block). */
  readonly hidden?: number
  /** Gated feed-forward (SwiGLU) instead of the plain one (default true). */
  readonly gated?: boolean
  readonly activation?: ActivationName
  /** RMS or layer normalisation (default rms). */
  readonly norm?: 'rms' | 'layer'
  /** Normalise before each sub-block (default true) or after the residual sum. */
  readonly preNorm?: boolean
  /** Causal self-attention (default true). */
  readonly causal?: boolean
  /** Sliding-window self-attention. */
  readonly window?: number
  /** Rotary position base (default 10000; false for none). */
  readonly rope?: number | false
  /** Change the rotary frequencies for a longer context (linear, NTK, YaRN or Llama 3; see {@link RopeScaling}). */
  readonly ropeScaling?: RopeScaling
  /** ALiBi distance biases in the self-attention (usually with `rope: false`). */
  readonly alibi?: boolean
  /** A cross-attention sub-block to a context (an encoder-decoder's decoder). */
  readonly crossAttention?: boolean
  readonly dropout?: number
  readonly bias?: boolean
  /** Normalise each head's queries and keys with a learned gain before the rotation (QK-norm; see `GroupedQueryAttention`). */
  readonly qkNorm?: 'rms' | 'layer'
  readonly softCap?: number
  /**
   * The self-attention: `'gqa'` (default; grouped-query attention, `numKvHeads` key-value heads) or `'mla'`
   * (multi-head latent attention, which caches a latent of width `latent` and a rotary key of width `ropeWidth` per token
   * instead of keys and values; `numKvHeads` does not apply, `rope` gives the base of the rotary key).
   */
  readonly attention?: 'gqa' | 'mla'
  /** For `attention: 'mla'`: the width of the cached key-value latent. */
  readonly latent?: number
  /** For `attention: 'mla'`: the width of the decoupled rotary key (even). */
  readonly ropeWidth?: number
  /** For `attention: 'mla'`: compress the queries through a latent of this width too. */
  readonly queryLatent?: number
  /** For `attention: 'mla'`: decode with the up-projections absorbed. */
  readonly absorb?: boolean
  /** An attention sink in the self-attention of `attention: 'gqa'`: `'learned'` (a logit per head, starting at softmax-one) or a fixed logit. */
  readonly sink?: 'learned' | number
  readonly key?: Key
}

/** The input of a transformer block or stack. */
export interface BlockInput {
  /** `[B, L, D]`. */
  readonly x: TensorLike
  /** The self-attention cache of earlier positions. */
  readonly cache?: KVCache
  /** The cross-attention source `[B, S, D]`. */
  readonly context?: TensorLike
  /** A boolean self-attention mask (true = attend), combined with the causal mask. */
  readonly mask?: TensorLike
}

/** The output of a transformer block: its output and the self-attention cache including the new positions. */
export interface BlockOutput {
  readonly output: Value
  readonly cache: KVCache
}

const normOf = (kind: 'rms' | 'layer', dim: number, bias: boolean): Module =>
  kind === 'rms' ? new RMSNorm(dim, { eps: 1e-6 }) : new LayerNorm(dim, { bias })

/**
 * A transformer block: (grouped-query) self-attention with rotary positions and a KV cache, optional cross-attention
 * to a context, and a (gated) feed-forward block, each with a residual connection and RMS or layer normalisation
 * before (pre-norm, LLaMA and GPT-2) or after (post-norm, the original Transformer) the residual.
 *
 * @concept transformer
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * new blocks.TransformerBlock(8, 2, { numKvHeads: 1 }).forward({ x: zeros([1, 4, 8]) }).output.shape // => [1, 4, 8]
 * ```
 */
export class TransformerBlock extends Composite<BlockInput | Value, BlockOutput> {
  readonly kind = 'TransformerBlock'
  readonly dim: number
  readonly numHeads: number
  readonly preNorm: boolean
  readonly crossAttention: boolean

  constructor(dim: number, numHeads: number, options: TransformerBlockOptions = {}) {
    const k = keyAt(initKey('TransformerBlock', options.key))
    const gated = options.gated ?? true
    const hidden = options.hidden ?? (gated ? Math.round((8 * dim) / 3) : 4 * dim)
    const norm = options.norm ?? 'rms'
    const bias = options.bias ?? false
    const attn = (i: number, cross: boolean): GroupedQueryAttention =>
      new GroupedQueryAttention(dim, numHeads, {
        numKvHeads: options.numKvHeads ?? numHeads,
        causal: cross ? false : (options.causal ?? true),
        rope: cross ? false : options.rope === undefined ? 10000 : options.rope,
        ...(cross || options.ropeScaling === undefined ? {} : { ropeScaling: options.ropeScaling }),
        ...(cross || options.alibi === undefined ? {} : { alibi: options.alibi }),
        bias,
        ...(options.qkNorm === undefined ? {} : { qkNorm: options.qkNorm }),
        ...(cross || options.window === undefined ? {} : { window: options.window }),
        ...(options.softCap === undefined ? {} : { softCap: options.softCap }),
        ...(cross || options.sink === undefined ? {} : { sink: options.sink }),
        key: k(i),
      })
    const cross = options.crossAttention ?? false
    const selfAttention = (): GroupedQueryAttention | MultiHeadLatentAttention => {
      if (options.attention !== 'mla') return attn(1, false)
      if (options.latent === undefined || options.ropeWidth === undefined)
        throw new OmaiError('value', "TransformerBlock: attention 'mla' needs latent and ropeWidth")
      return new MultiHeadLatentAttention(dim, numHeads, {
        latent: options.latent,
        ropeWidth: options.ropeWidth,
        causal: options.causal ?? true,
        ...(options.queryLatent === undefined ? {} : { queryLatent: options.queryLatent }),
        ...(options.absorb === undefined ? {} : { absorb: options.absorb }),
        ...(options.window === undefined ? {} : { window: options.window }),
        ...(typeof options.rope === 'number' ? { rope: options.rope } : {}),
        ...(options.softCap === undefined ? {} : { softCap: options.softCap }),
        key: k(1),
      })
    }
    super({
      attn_norm: normOf(norm, dim, bias),
      attn: selfAttention(),
      ...(cross ? { cross_norm: normOf(norm, dim, bias), cross_attn: attn(3, true) } : {}),
      ffn_norm: normOf(norm, dim, bias),
      ffn: gated
        ? new GatedFeedForward(dim, hidden, { activation: options.activation ?? 'silu', bias, key: k(5) })
        : new FeedForward(dim, hidden, { activation: options.activation ?? 'gelu', bias, key: k(5) }),
      dropout: new Dropout(options.dropout ?? 0),
    })
    this.dim = dim
    this.numHeads = numHeads
    this.preNorm = options.preNorm ?? true
    this.crossAttention = cross
  }

  protected override prepare(x: unknown): unknown {
    return isValue(x) || Array.isArray(x) ? { x: asTensor(x as TensorLike) } : x
  }

  apply(params: Params, input: BlockInput | Value, ctx: ApplyContext = {}): BlockOutput {
    const inp: BlockInput = isValue(input) ? { x: input } : input
    const p = this.parts(params, ctx)
    const drop = (v: Value): Value => p.run<Value, Value>('dropout', v)
    const sub = (h: Value, normName: string, f: (v: Value) => Value): Value => {
      if (this.preNorm) return add(h, drop(f(p.run<Value, Value>(normName, h))))
      return p.run<Value, Value>(normName, add(h, drop(f(h))))
    }
    let cache: KVCache | undefined
    let h = asTensor(inp.x)
    h = sub(h, 'attn_norm', (v) => {
      const r = p.run<object, GroupedQueryOutput>('attn', {
        x: v,
        ...(inp.cache === undefined ? {} : { cache: inp.cache }),
        ...(inp.mask === undefined ? {} : { mask: inp.mask }),
      })
      cache = r.cache
      return r.output
    })
    if (this.crossAttention) {
      if (inp.context === undefined) throw new OmaiError('value', 'TransformerBlock: cross-attention needs a context')
      const context = asTensor(inp.context)
      h = sub(h, 'cross_norm', (v) => p.run<object, GroupedQueryOutput>('cross_attn', { x: v, context }).output)
    }
    h = sub(h, 'ffn_norm', (v) => p.run<Value, Value>('ffn', v))
    p.done()
    return { output: h, cache: cache as KVCache }
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }

  override extraRepr(): string {
    return `dim=${this.dim}, heads=${this.numHeads}, ${this.preNorm ? 'pre' : 'post'}-norm${this.crossAttention ? ', cross-attention' : ''}`
  }
}

/** The input of a {@link TransformerStack}. */
export interface StackInput {
  readonly x: TensorLike
  /** One cache per application of a block (per block when the stack is not looped), from an earlier step. */
  readonly caches?: readonly KVCache[]
  /** How many times the group of blocks is applied, for this call (default the stack's own `loops`). */
  readonly loops?: number
  readonly context?: TensorLike
  readonly mask?: TensorLike
}

/** The output of a {@link TransformerStack}: the output and one cache per block. */
export interface StackOutput {
  readonly output: Value
  readonly caches: readonly KVCache[]
}

/**
 * A stack of transformer blocks with an optional final normalisation (`blocks.*`, `norm`): a decoder-only stack, an
 * encoder (non-causal blocks) or a decoder with cross-attention, threading one KV cache per block for incremental
 * decoding. With `loops` above 1 the group of blocks is applied that many times in a row with the same parameters (a
 * weight-tied or looped stack: the Universal Transformer, ALBERT, looped language models), the depth being the blocks
 * times the loops, each application with its own cache; `stepEmbedding` adds the sinusoidal embedding of the loop index
 * to the state before each pass, so the shared blocks can tell the passes apart. The loops can be given again at each
 * call (more passes at inference than in training).
 *
 * @concept transformer
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * new blocks.TransformerStack(2, (i) => new blocks.TransformerBlock(8, 2)).forward({ x: zeros([1, 3, 8]) }).caches.length // => 2
 * ```
 */
export class TransformerStack extends Composite<StackInput | Value, StackOutput> {
  readonly kind = 'TransformerStack'
  /** The blocks that have parameters (the group that is looped). */
  readonly numLayers: number
  /** How many times the group is applied unless a call says otherwise. */
  readonly loops: number
  readonly stepEmbedding: boolean

  constructor(
    numLayers: number,
    block: (i: number) => TransformerBlock,
    options: { readonly finalNorm?: Module; readonly loops?: number; readonly stepEmbedding?: boolean } = {},
  ) {
    const loops = options.loops ?? 1
    if (!Number.isInteger(loops) || loops < 1)
      throw new OmaiError('value', `TransformerStack: loops must be a positive integer, got ${loops}`)
    super({
      blocks: new ModuleList(Array.from({ length: numLayers }, (_, i) => block(i))),
      ...(options.finalNorm === undefined ? {} : { norm: options.finalNorm }),
    })
    this.numLayers = numLayers
    this.loops = loops
    this.stepEmbedding = options.stepEmbedding ?? false
  }

  /** Block applications in a pass of the whole stack: the blocks times the loops. */
  get depth(): number {
    return this.numLayers * this.loops
  }

  protected override prepare(x: unknown): unknown {
    return isValue(x) || Array.isArray(x) ? { x: asTensor(x as TensorLike) } : x
  }

  /** The blocks, in order. */
  get blockList(): readonly TransformerBlock[] {
    return this.part<ModuleList<TransformerBlock>>('blocks').modules
  }

  /** Empty caches for a batch: one per application of a block (the blocks times `loops`, which defaults to the stack's). */
  emptyCaches(batch: number, loops: number = this.loops): KVCache[] {
    const list = this.blockList
    return Array.from({ length: list.length * loops }, (_, a) =>
      (list[a % list.length] as TransformerBlock)
        .part<GroupedQueryAttention | MultiHeadLatentAttention>('attn')
        .emptyCache(batch),
    )
  }

  apply(params: Params, input: StackInput | Value, ctx: ApplyContext = {}): StackOutput {
    const inp: StackInput = isValue(input) ? { x: input } : input
    const p = this.parts(params, ctx)
    const list = this.part<ModuleList<TransformerBlock>>('blocks')
    const inner = childScope(p.context('blocks'), list.buffers)
    const listParams = (params['blocks'] ?? {}) as Params
    let h = asTensor(inp.x)
    const caches: KVCache[] = []
    const loops = inp.loops ?? this.loops
    if (!Number.isInteger(loops) || loops < 1)
      throw new OmaiError('value', `TransformerStack: loops must be a positive integer, got ${loops}`)
    const blocks = this.blockList
    const dim = blocks[0]?.dim ?? 0
    for (let a = 0; a < blocks.length * loops; a++) {
      const i = a % blocks.length
      // A pass of the group starts with its embedding; every application draws its own dropout key (index a).
      if (this.stepEmbedding && i === 0) h = add(h, timestepEmbedding([Math.floor(a / blocks.length)], dim))
      const cache = inp.caches?.[a]
      const r = (blocks[i] as TransformerBlock).apply(
        (listParams[String(i)] ?? {}) as Params,
        {
          x: h,
          ...(cache === undefined ? {} : { cache }),
          ...(inp.context === undefined ? {} : { context: inp.context }),
          ...(inp.mask === undefined ? {} : { mask: inp.mask }),
        },
        inner.child(String(i), a),
      )
      h = r.output
      caches.push(r.cache)
    }
    inner.done()
    const output = this.has('norm') ? p.run<Value, Value>('norm', h) : h
    p.done()
    return { output, caches }
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }
}

/**
 * An encoder-decoder transformer from two stacks: the encoder's output is the decoder's cross-attention context
 * (T5 and the original Transformer, in the pre-norm form).
 *
 * @concept transformer
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { zeros } from 'omai-engine/tensor'
 * const m = blocks.encoderDecoder(8, 2, { encoderLayers: 1, decoderLayers: 1 })
 * m.forward({ source: zeros([1, 5, 8]), target: zeros([1, 3, 8]) }).output.shape // => [1, 3, 8]
 * ```
 */
export class EncoderDecoder extends Composite<
  { readonly source: TensorLike; readonly target: TensorLike; readonly caches?: readonly KVCache[] },
  StackOutput
> {
  readonly kind = 'EncoderDecoder'

  constructor(encoder: TransformerStack, decoder: TransformerStack) {
    super({ encoder, decoder })
  }

  protected override prepare(x: unknown): unknown {
    return x
  }

  /** Encode a source once (to reuse across decoding steps). */
  encode(params: Params, source: TensorLike, ctx: ApplyContext = {}): Value {
    return this.part<TransformerStack>('encoder').apply((params['encoder'] ?? {}) as Params, { x: source }, ctx).output
  }

  apply(
    params: Params,
    input: { readonly source: TensorLike; readonly target: TensorLike; readonly caches?: readonly KVCache[] },
    ctx: ApplyContext = {},
  ): StackOutput {
    const p = this.parts(params, ctx)
    const memory = p.run<StackInput, StackOutput>('encoder', { x: input.source }).output
    const out = p.run<StackInput, StackOutput>('decoder', {
      x: input.target,
      context: memory,
      ...(input.caches === undefined ? {} : { caches: input.caches }),
    })
    p.done()
    return out
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape]
  }
}

/**
 * Build an encoder-decoder transformer: a non-causal encoder stack and a causal decoder stack with cross-attention,
 * both pre-norm with a final RMS normalisation.
 *
 * @param dim - Model width.
 * @param numHeads - Attention heads.
 * @param options - Layer counts and the block options.
 * @returns The model.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * blocks.encoderDecoder(8, 2, { encoderLayers: 2, decoderLayers: 1 }).kind // => 'EncoderDecoder'
 * ```
 */
export function encoderDecoder(
  dim: number,
  numHeads: number,
  options: TransformerBlockOptions & { readonly encoderLayers?: number; readonly decoderLayers?: number } = {},
): EncoderDecoder {
  const k = initKey('EncoderDecoder', options.key)
  const { encoderLayers = 6, decoderLayers = 6, ...block } = options
  const encoder = new TransformerStack(
    encoderLayers,
    (i) => new TransformerBlock(dim, numHeads, { ...block, causal: false, key: foldIn(foldIn(k, 0), i) }),
    { finalNorm: new RMSNorm(dim, { eps: 1e-6 }) },
  )
  const decoder = new TransformerStack(
    decoderLayers,
    (i) => new TransformerBlock(dim, numHeads, { ...block, crossAttention: true, key: foldIn(foldIn(k, 1), i) }),
    { finalNorm: new RMSNorm(dim, { eps: 1e-6 }) },
  )
  return new EncoderDecoder(encoder, decoder)
}

/** How a language model tells its attention where each token sits. */
export type PositionScheme = 'rope' | 'learned' | 'sinusoidal' | 'alibi' | 'none'

/** Options of {@link TransformerLM}. */
export interface TransformerLMOptions extends TransformerBlockOptions {
  /** Share the embedding with the output projection (default true). */
  readonly tieEmbeddings?: boolean
  /**
   * The position scheme: `'rope'` (default; rotary positions in every block, with the block options `rope` and
   * `ropeScaling`), `'learned'` (a trainable table `params.pos.weight` `[maxLength, dim]` added to the embeddings, as
   * GPT-2), `'sinusoidal'` (the fixed encodings of the original Transformer added to the embeddings), `'alibi'`
   * (distance biases on the scores of every head, Press et al. 2022) or `'none'` (no position signal, which a causal
   * model can still infer from the mask). The others turn rotary positions off. Not for `attention: 'mla'`, which
   * carries its own rotary key.
   */
  readonly positions?: PositionScheme
  /** The length of the learned position table (default 512; `positions: 'learned'` only). */
  readonly maxLength?: number
  /**
   * Share the blocks' parameters across depth (the Universal Transformer, ALBERT, looped language models): `true` holds
   * one block and applies it `numLayers` times; a number `g` holds a group of `g` blocks (`g` must divide
   * `numLayers`) and applies the group `numLayers / g` times. The depth, and so the cost, stays `numLayers`; the
   * parameters shrink to the group's. Each application has its own cache. Not with `attention: 'mla'`.
   */
  readonly tied?: boolean | number
  /** With `tied`, the passes of the group instead of `numLayers / g` (a call can give another number). */
  readonly loops?: number
  /** With `tied`, add the sinusoidal embedding of the pass index before each pass (default false). */
  readonly stepEmbedding?: boolean
}

/** The input of {@link TransformerLM}: token ids `[B, T]`, or with caches from earlier steps. */
export type LMInput =
  | TensorLike
  | {
      readonly tokens: TensorLike
      readonly caches?: readonly KVCache[]
      /** For a `tied` model: the passes of the group in this call (default the model's). */
      readonly loops?: number
    }

/**
 * A decoder-only transformer language model (GPT and LLaMA shaped): token embedding, a stack of pre-norm blocks with
 * rotary positions, a final normalisation and an output projection (tied to the embedding by default); returns logits
 * `[B, T, V]` and the KV caches for incremental decoding.
 *
 * @concept language-models
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * new blocks.TransformerLM(50, 16, 2, 2).forward([[1, 2, 3]]).output.shape // => [1, 3, 50]
 * ```
 */
export class TransformerLM extends Composite<LMInput, StackOutput> {
  readonly kind = 'TransformerLM'
  readonly vocabSize: number
  readonly dim: number
  readonly tieEmbeddings: boolean
  readonly positions: PositionScheme

  constructor(vocabSize: number, dim: number, numLayers: number, numHeads: number, options: TransformerLMOptions = {}) {
    const k = initKey('TransformerLM', options.key)
    const tie = options.tieEmbeddings ?? true
    const positions = options.positions ?? 'rope'
    if (positions !== 'rope' && options.attention === 'mla')
      throw new OmaiError('value', `TransformerLM: positions '${positions}' does not apply to attention 'mla'`)
    const group =
      options.tied === undefined || options.tied === false ? numLayers : options.tied === true ? 1 : options.tied
    if (!Number.isInteger(group) || group < 1 || numLayers % group !== 0)
      throw new OmaiError(
        'value',
        `TransformerLM: tied must be true or a group size dividing the ${numLayers} layers, got ${options.tied}`,
      )
    if (options.tied === undefined || options.tied === false) {
      if (options.loops !== undefined || options.stepEmbedding === true)
        throw new OmaiError('value', 'TransformerLM: loops and stepEmbedding need tied')
    } else if (options.attention === 'mla')
      throw new OmaiError('value', "TransformerLM: tied does not apply to attention 'mla'")
    const loops = options.loops ?? numLayers / group
    const block: TransformerBlockOptions = {
      ...options,
      ...(positions === 'rope' ? {} : { rope: false as const }),
      ...(positions === 'alibi' ? { alibi: true } : {}),
    }
    super({
      embed: new Embedding(vocabSize, dim, { key: foldIn(k, 0) }),
      ...(positions === 'learned'
        ? { pos: new LearnedPositionalEmbedding(options.maxLength ?? 512, dim, { key: foldIn(k, 3) }) }
        : {}),
      stack: new TransformerStack(
        group,
        (i) => new TransformerBlock(dim, numHeads, { ...block, key: foldIn(foldIn(k, 1), i) }),
        {
          finalNorm: options.norm === 'layer' ? new LayerNorm(dim) : new RMSNorm(dim, { eps: 1e-6 }),
          loops,
          ...(options.stepEmbedding === undefined ? {} : { stepEmbedding: options.stepEmbedding }),
        },
      ),
      ...(tie ? {} : { lm_head: new Linear(dim, vocabSize, { bias: false, key: foldIn(k, 2) }) }),
    })
    this.vocabSize = vocabSize
    this.dim = dim
    this.tieEmbeddings = tie
    this.positions = positions
  }

  protected override prepare(x: unknown): unknown {
    return x
  }

  /** Empty caches for a batch: one per application of a block (more than the blocks when the model is looped). */
  emptyCaches(batch: number, loops?: number): KVCache[] {
    return this.part<TransformerStack>('stack').emptyCaches(batch, loops)
  }

  /** The block applications in a pass (the layers the model computes, however many have their own parameters). */
  get depth(): number {
    return this.part<TransformerStack>('stack').depth
  }

  apply(params: Params, input: LMInput, ctx: ApplyContext = {}): StackOutput {
    const record =
      typeof input === 'object' && input !== null && 'tokens' in input
        ? (input as { readonly tokens: TensorLike; readonly caches?: readonly KVCache[]; readonly loops?: number })
        : { tokens: input as TensorLike }
    const p = this.parts(params, ctx)
    let h = p.run<Value, Value>('embed', asTensor(record.tokens, 'int32'))
    // Positions count from the length of the caches, so a decoding step is placed after what it follows.
    const length = h.shape[1] ?? 0
    const past = record.caches?.[0]?.keys.shape[2] ?? 0
    if (this.positions === 'learned')
      h = add(h, learnedPositions((params['pos'] as Params)['weight'] as Value, length, past))
    else if (this.positions === 'sinusoidal') h = add(h, sinusoidalPositions(length, this.dim, { offset: past }))
    const r = p.run<StackInput, StackOutput>('stack', {
      x: h,
      ...(record.caches === undefined ? {} : { caches: record.caches }),
      ...(record.loops === undefined ? {} : { loops: record.loops }),
    })
    const embed = (params['embed'] ?? {}) as Params
    const logits = this.tieEmbeddings
      ? linear(r.output, embed['weight'] as Value)
      : p.run<Value, Value>('lm_head', r.output)
    p.done()
    return { output: logits, caches: r.caches }
  }

  outputShape(inputShape: readonly number[]): number[] {
    return [...inputShape, this.vocabSize]
  }

  override extraRepr(): string {
    return `vocab=${this.vocabSize}, dim=${this.dim}${this.tieEmbeddings ? ', tied' : ''}`
  }
}
