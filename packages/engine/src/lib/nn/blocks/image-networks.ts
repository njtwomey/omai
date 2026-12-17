/**
 * Image classifiers by name: LeNet, a VGG-style network, a ResNet, a small vision transformer and a gMLP, each built
 * from the library's layers with depth and width as knobs, sized for small images (the 8 by 8 digits by default) and a
 * `NamedSequential`, so every layer is read by its name and the network can be cut after any of them. `uNet` is the
 * image-to-image network with skip connections. `imageNetworks` is the table of the classifiers by name.
 */

import { OmaiError } from '../../base/index.ts'
import { foldIn, type Key, normal } from '../../random/index.ts'
import {
  bool,
  choice,
  dict,
  int,
  knobOption,
  type OptionTable,
  optionTable,
  real,
  type SpaceValue,
} from '../../space/index.ts'
import {
  add,
  arange,
  broadcastTo,
  concat,
  full,
  mean,
  moveaxis,
  mul,
  pow,
  reshape,
  sliceAxis,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import { ReLU, Tanh } from '../module/activations.ts'
import { Composite, NamedSequential, Sequential } from '../module/containers.ts'
import { Conv2d } from '../module/conv.ts'
import { Flatten, Linear } from '../module/layers.ts'
import { type ApplyContext, initKey, Module, type Params, tapOutput } from '../module/module.ts'
import { BatchNorm2d, LayerNorm } from '../module/normalisation.ts'
import { AdaptiveAvgPool2d, AvgPool2d, MaxPool2d } from '../module/pooling.ts'
import { Dropout } from '../module/regularisation.ts'
import { TransformerEncoderLayer } from '../module/transformer.ts'
import { PatchEmbedding } from '../module/vision.ts'
import { GatedMlpBlock } from './gmlp.ts'
import { BasicBlock, DoubleConv, UNetDown, UNetUp } from './vision.ts'

/** The size of an input image, as `[channels, height, width]` by name. */
export interface ImageShape {
  readonly channels: number
  readonly height: number
  readonly width: number
}

/** Options every image classifier takes. */
export interface ImageNetworkOptions {
  /** The input images (default one channel of 8 by 8, the digits). */
  readonly image?: ImageShape
  /** The number of classes (default 10). */
  readonly classes?: number
  /** The initialisation key. */
  readonly key?: Key
}

const DIGIT: ImageShape = { channels: 1, height: 8, width: 8 }

/** Keys of the layers of one network, in the order they are made. */
const keys = (kind: string, key: Key | undefined): (() => Key) => {
  const base = initKey(kind, key)
  let i = 0
  return () => foldIn(base, i++)
}

/** The size after pooling a map by two, or an error when the map has become too small. */
const halved = (kind: string, h: number, w: number): [number, number] => {
  if (h < 2 || w < 2)
    throw new OmaiError('value', `${kind}: a ${h} by ${w} map cannot be halved; use fewer stages or larger images`)
  return [Math.floor(h / 2), Math.floor(w / 2)]
}

/** Options of {@link leNet}. */
export interface LeNetOptions extends ImageNetworkOptions {
  /** The channels of the convolutions, one convolution and pooling stage each (default `[6, 16]`). */
  readonly filters?: readonly number[]
  /** The widths of the hidden fully connected layers (default `[120, 84]`). */
  readonly hidden?: readonly number[]
  /** The side of the convolution kernels (default 5, padded to keep the size). */
  readonly kernelSize?: number
  /** The activation (default `tanh`, as LeNet-5). */
  readonly activation?: 'tanh' | 'relu'
  /** The pooling (default `avg`, as LeNet-5). */
  readonly pooling?: 'avg' | 'max'
}

/**
 * LeNet-5 (LeCun et al. 1998) for small images: stages of convolution, activation and 2 by 2 pooling (`conv1`,
 * `act1`, `pool1`, ...), then `flatten` and fully connected layers (`fc1`, `act3`, ..., the last one the class
 * scores). The convolutions are padded to keep the size, where the original takes 32 by 32 images and lets them shrink.
 *
 * @param options - The image and classes, the filters, hidden widths, kernel, activation and pooling.
 * @returns The network, `[batch, channels, height, width]` to `[batch, classes]`.
 * @concept convolution
 * @reference LeCun, Bottou, Bengio and Haffner (1998), Gradient-based learning applied to document recognition.
 * @index function LeNet-5 convolutional classifier for small images, by name.
 * @example
 * ```ts
 * import { blocks, layerTable } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const net = blocks.leNet({ key: key(0) })
 * net.names().slice(0, 4) // => ['conv1', 'act1', 'pool1', 'conv2']
 * net.parameterCount() // => 21386
 * layerTable(net, [1, 1, 8, 8]).at(-1)?.outputShape // => [1, 10]
 * ```
 */
export function leNet(options: LeNetOptions = {}): NamedSequential {
  const image = options.image ?? DIGIT
  const classes = options.classes ?? 10
  const filters = options.filters ?? [6, 16]
  const hidden = options.hidden ?? [120, 84]
  const kernel = options.kernelSize ?? 5
  const activation = (): Module => (options.activation === 'relu' ? new ReLU() : new Tanh())
  const next = keys('LeNet', options.key)
  const parts: Record<string, Module> = {}
  let channels = image.channels
  let [h, w] = [image.height, image.width]
  let act = 1
  filters.forEach((out, i) => {
    const conv = new Conv2d(channels, out, kernel, { padding: Math.floor(kernel / 2), key: next() })
    ;[, , h = 0, w = 0] = conv.outputShape([1, channels, h, w])
    parts[`conv${i + 1}`] = conv
    parts[`act${act++}`] = activation()
    parts[`pool${i + 1}`] = options.pooling === 'max' ? new MaxPool2d(2) : new AvgPool2d(2)
    ;[h, w] = halved('leNet', h, w)
    channels = out
  })
  parts['flatten'] = new Flatten()
  let width = channels * h * w
  hidden.forEach((out, i) => {
    parts[`fc${i + 1}`] = new Linear(width, out, { key: next() })
    parts[`act${act++}`] = activation()
    width = out
  })
  parts[`fc${hidden.length + 1}`] = new Linear(width, classes, { key: next() })
  return new NamedSequential(parts, { kind: 'LeNet' })
}

/** Options of {@link vgg}. */
export interface VggOptions extends ImageNetworkOptions {
  /** The channels of each stage (default `[16, 32]`); a stage ends by halving the map. */
  readonly widths?: readonly number[]
  /** The 3 by 3 convolutions per stage, one number for all or one per stage (default 2). */
  readonly depth?: number | readonly number[]
  /** The widths of the hidden fully connected layers (default `[64]`). */
  readonly hidden?: readonly number[]
  /** Batch normalisation after each convolution (default true, torchvision's `vgg_bn`). */
  readonly batchNorm?: boolean
  /** Dropout after each hidden fully connected layer (default 0). */
  readonly dropout?: number
}

const perStage = (kind: string, depth: number | readonly number[], stages: number): readonly number[] => {
  const out = typeof depth === 'number' ? toFlat(full([stages], depth)) : depth
  if (out.length !== stages || out.some((d) => !Number.isInteger(d) || d < 1))
    throw new OmaiError('value', `${kind}: depth needs a positive whole number for each of the ${stages} stages`)
  return out
}

/**
 * A VGG-style network (Simonyan and Zisserman 2015): stages of 3 by 3 convolutions with ReLU (`conv1_1`, `bn1_1`,
 * `relu1_1`, `conv1_2`, ...), each stage ended by 2 by 2 max pooling (`pool1`), then fully connected layers.
 *
 * @param options - The image and classes, stage widths and depths, hidden widths, batch normalisation and dropout.
 * @returns The network, `[batch, channels, height, width]` to `[batch, classes]`.
 * @concept convolution
 * @reference Simonyan and Zisserman (2015), Very deep convolutional networks for large-scale image recognition.
 * @index function VGG-style classifier of small images: stacked 3x3 convolutions.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const net = blocks.vgg({ widths: [8, 16], depth: 1, key: key(0) })
 * net.names().slice(0, 4) // => ['conv1_1', 'bn1_1', 'relu1_1', 'pool1']
 * net.outputShape([4, 1, 8, 8]) // => [4, 10]
 * ```
 */
export function vgg(options: VggOptions = {}): NamedSequential {
  const image = options.image ?? DIGIT
  const classes = options.classes ?? 10
  const widths = options.widths ?? [16, 32]
  const depth = perStage('vgg', options.depth ?? 2, widths.length)
  const hidden = options.hidden ?? [64]
  const norm = options.batchNorm ?? true
  const next = keys('Vgg', options.key)
  const parts: Record<string, Module> = {}
  let channels = image.channels
  let [h, w] = [image.height, image.width]
  widths.forEach((out, i) => {
    for (let j = 1; j <= (depth[i] ?? 1); j++) {
      const at = `${i + 1}_${j}`
      parts[`conv${at}`] = new Conv2d(channels, out, 3, { padding: 1, bias: !norm, key: next() })
      if (norm) parts[`bn${at}`] = new BatchNorm2d(out)
      parts[`relu${at}`] = new ReLU()
      channels = out
    }
    parts[`pool${i + 1}`] = new MaxPool2d(2)
    ;[h, w] = halved('vgg', h, w)
  })
  parts['flatten'] = new Flatten()
  let width = channels * h * w
  hidden.forEach((out, i) => {
    parts[`fc${i + 1}`] = new Linear(width, out, { key: next() })
    parts[`act${i + 1}`] = new ReLU()
    if ((options.dropout ?? 0) > 0) parts[`drop${i + 1}`] = new Dropout(options.dropout)
    width = out
  })
  parts[`fc${hidden.length + 1}`] = new Linear(width, classes, { key: next() })
  return new NamedSequential(parts, { kind: 'VGG' })
}

/** Options of {@link resNet}. */
export interface ResNetOptions extends ImageNetworkOptions {
  /** The channels of each stage (default `[16, 32]`); every stage after the first halves the map. */
  readonly widths?: readonly number[]
  /** The residual blocks per stage, one number for all or one per stage (default 1; ResNet-18 has 2). */
  readonly depth?: number | readonly number[]
}

/**
 * A ResNet (He et al. 2016) for small images: a 3 by 3 stem (`conv1`, `bn1`, `relu`), stages of basic residual
 * blocks (`layer1`, `layer2`, ..., torchvision's names inside them), global average pooling and the class scores
 * (`fc`). `widths: [64, 128, 256, 512]` with `depth: 2` is ResNet-18 with the small-image stem.
 *
 * @param options - The image and classes, stage widths and depths.
 * @returns The network, `[batch, channels, height, width]` to `[batch, classes]`.
 * @concept residual-connections
 * @reference He, Zhang, Ren and Sun (2016), Deep residual learning for image recognition.
 * @index function Small ResNet classifier: stages of residual blocks, by name.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const net = blocks.resNet({ widths: [8, 16], key: key(0) })
 * net.names() // => ['conv1', 'bn1', 'relu', 'layer1', 'layer2', 'pool', 'flatten', 'fc']
 * net.outputShape([4, 1, 8, 8]) // => [4, 10]
 * ```
 */
export function resNet(options: ResNetOptions = {}): NamedSequential {
  const image = options.image ?? DIGIT
  const classes = options.classes ?? 10
  const widths = options.widths ?? [16, 32]
  const depth = perStage('resNet', options.depth ?? 1, widths.length)
  const next = keys('ResNet', options.key)
  const first = widths[0] ?? 16
  const parts: Record<string, Module> = {
    conv1: new Conv2d(image.channels, first, 3, { padding: 1, bias: false, key: next() }),
    bn1: new BatchNorm2d(first),
    relu: new ReLU(),
  }
  let channels = first
  widths.forEach((out, i) => {
    const blocks = Array.from({ length: depth[i] ?? 1 }, (_, j) => {
      const block = new BasicBlock(channels, out, { stride: i > 0 && j === 0 ? 2 : 1, key: next() })
      channels = out
      return block
    })
    parts[`layer${i + 1}`] = new Sequential(...blocks)
  })
  parts['pool'] = new AdaptiveAvgPool2d(1)
  parts['flatten'] = new Flatten()
  parts['fc'] = new Linear(channels, classes, { key: next() })
  return new NamedSequential(parts, { kind: 'ResNet' })
}

/**
 * The first step of a transformer over patches: a learnt class token put before the tokens (when asked for) and a
 * learnt position embedding added to every token. `[B, N, D]` to `[B, N + 1, D]`, or `[B, N, D]` without the token.
 *
 * @concept vision-transformer
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * new blocks.PositionedTokens(16, 8, { classToken: true, key: key(0) }).forward(zeros([2, 16, 8])).shape // => [2, 17, 8]
 * ```
 */
export class PositionedTokens extends Module {
  readonly kind = 'PositionedTokens'
  readonly tokens: number
  readonly dim: number
  readonly classToken: boolean

  constructor(tokens: number, dim: number, options: { readonly classToken?: boolean; readonly key?: Key } = {}) {
    super()
    this.tokens = tokens
    this.dim = dim
    this.classToken = options.classToken ?? true
    this.params = this.initParams(initKey('PositionedTokens', options.key))
  }

  override initParams(key: Key): Params {
    const small = (i: number, shape: readonly number[]): Value => mul(normal(foldIn(key, i), shape), 0.02)
    const length = this.tokens + (this.classToken ? 1 : 0)
    return {
      pos_embed: small(0, [1, length, this.dim]),
      ...(this.classToken ? { cls_token: small(1, [1, 1, this.dim]) } : {}),
    }
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const token = params['cls_token'] as Value | undefined
    const all = token === undefined ? x : concat([broadcastTo(token, [x.shape[0] ?? 1, 1, this.dim]), x], 1)
    return tapOutput(ctx, add(all, params['pos_embed'] as Value))
  }

  protected override ownTaps(): readonly string[] {
    return ['output']
  }

  outputShape(s: readonly number[]): number[] {
    return [s[0] ?? 1, this.tokens + (this.classToken ? 1 : 0), this.dim]
  }

  override extraRepr(): string {
    return `tokens=${this.tokens}, dim=${this.dim}, class_token=${this.classToken}`
  }
}

/**
 * One vector per row of tokens: the first token (`cls`, the class token) or the mean of all (`mean`). `[B, N, D]` to
 * `[B, D]`.
 *
 * @concept vision-transformer
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(new blocks.TokenPooling('mean').forward([[[1, 2], [3, 4]]])) // => [[2, 3]]
 * ```
 */
export class TokenPooling extends Module {
  readonly kind = 'TokenPooling'
  readonly mode: 'cls' | 'mean'

  constructor(mode: 'cls' | 'mean' = 'cls') {
    super()
    this.mode = mode
  }

  apply(_params: Params, x: Value): Value {
    return this.mode === 'mean' ? mean(x, 1) : reshape(sliceAxis(x, 1, 0, 1), [x.shape[0] ?? 0, x.shape[2] ?? 0])
  }

  outputShape(s: readonly number[]): number[] {
    return [s[0] ?? 1, s[2] ?? 0]
  }

  override extraRepr(): string {
    return this.mode
  }
}

/** Options of the classifiers over patches. */
export interface PatchNetworkOptions extends ImageNetworkOptions {
  /** The side of the square patches the image is cut into (default 2: sixteen patches of a digit). */
  readonly patchSize?: number
  /** The width of a token (default 32). */
  readonly dim?: number
  /** The number of blocks (default 2). */
  readonly depth?: number
  /** The width inside a block's feed-forward part (default twice `dim`). */
  readonly ffDim?: number
}

const patchCount = (kind: string, image: ImageShape, patch: number): number => {
  if (image.height % patch !== 0 || image.width % patch !== 0)
    throw new OmaiError('value', `${kind}: a ${image.height} by ${image.width} image does not cut into ${patch}s`)
  return (image.height / patch) * (image.width / patch)
}

/** Options of {@link visionTransformer}. */
export interface VisionTransformerOptions extends PatchNetworkOptions {
  /** The attention heads of each block (default 4). */
  readonly heads?: number
  /** What the class scores are read from: the class token (default) or the mean token. */
  readonly pooling?: 'cls' | 'mean'
  /** Dropout inside the blocks (default 0). */
  readonly dropout?: number
}

/**
 * A vision transformer (Dosovitskiy et al. 2021) small enough for a tab: patches become tokens (`patch_embed`), a
 * class token and positions are added (`tokens`), pre-norm encoder blocks with GELU follow (`block1`, ...), then a
 * final normalisation (`norm`), the pooled token (`pool`) and the class scores (`head`). The attention weights of a
 * block are tapped as `block1.self_attn.weights`.
 *
 * @param options - The image and classes, patch size, token width, depth, heads, pooling and dropout.
 * @returns The network, `[batch, channels, height, width]` to `[batch, classes]`.
 * @concept vision-transformer
 * @reference Dosovitskiy et al. (2021), An image is worth 16x16 words: transformers for image recognition at scale.
 * @index function Small vision transformer (ViT) classifier, by name.
 * @example
 * ```ts
 * import { blocks, layerActivations } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * const net = blocks.visionTransformer({ dim: 16, depth: 1, heads: 2, key: key(0) })
 * net.names() // => ['patch_embed', 'tokens', 'block1', 'norm', 'pool', 'head']
 * layerActivations(net, zeros([1, 1, 8, 8]))['block1.self_attn.weights']?.shape // => [1, 17, 17]
 * ```
 */
export function visionTransformer(options: VisionTransformerOptions = {}): NamedSequential {
  const image = options.image ?? DIGIT
  const classes = options.classes ?? 10
  const patch = options.patchSize ?? 2
  const dim = options.dim ?? 32
  const heads = options.heads ?? 4
  const pooling = options.pooling ?? 'cls'
  if (dim % heads !== 0)
    throw new OmaiError('value', `visionTransformer: the width ${dim} does not divide into ${heads} heads`)
  const tokens = patchCount('visionTransformer', image, patch)
  const next = keys('VisionTransformer', options.key)
  const parts: Record<string, Module> = {
    patch_embed: new PatchEmbedding(patch, image.channels, dim, { key: next() }),
    tokens: new PositionedTokens(tokens, dim, { classToken: pooling === 'cls', key: next() }),
  }
  for (let i = 1; i <= (options.depth ?? 2); i++) {
    parts[`block${i}`] = new TransformerEncoderLayer(dim, heads, {
      dimFeedforward: options.ffDim ?? 2 * dim,
      dropout: options.dropout ?? 0,
      activation: 'gelu',
      normFirst: true,
      batchFirst: true,
      key: next(),
    }) as Module
  }
  parts['norm'] = new LayerNorm(dim)
  parts['pool'] = new TokenPooling(pooling)
  parts['head'] = new Linear(dim, classes, { key: next() })
  return new NamedSequential(parts, { kind: 'VisionTransformer' })
}

/**
 * A gMLP classifier (Liu et al. 2021): patches become tokens (`patch_embed`), gated MLP blocks mix them (`block1`,
 * ...), then normalisation (`norm`), the mean token (`pool`) and the class scores (`head`). There is no attention and
 * no position embedding: the positions are in the spatial weights of each block (`block1.sgu.proj.weight`).
 *
 * @param options - The image and classes, patch size, token width, depth and the block's inner width.
 * @returns The network, `[batch, channels, height, width]` to `[batch, classes]`.
 * @concept gating
 * @reference Liu, Dai, So and Le (2021), Pay attention to MLPs.
 * @index function gMLP image classifier: gated MLP blocks over patches.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * const net = blocks.gMlp({ dim: 16, depth: 1, key: key(0) })
 * net.names() // => ['patch_embed', 'block1', 'norm', 'pool', 'head']
 * net.outputShape([4, 1, 8, 8]) // => [4, 10]
 * ```
 */
export function gMlp(options: PatchNetworkOptions = {}): NamedSequential {
  const image = options.image ?? DIGIT
  const classes = options.classes ?? 10
  const patch = options.patchSize ?? 2
  const dim = options.dim ?? 32
  const tokens = patchCount('gMlp', image, patch)
  const next = keys('GatedMlp', options.key)
  const parts: Record<string, Module> = {
    patch_embed: new PatchEmbedding(patch, image.channels, dim, { key: next() }),
  }
  for (let i = 1; i <= (options.depth ?? 2); i++)
    parts[`block${i}`] = new GatedMlpBlock(dim, options.ffDim ?? 2 * dim, tokens, { key: next() })
  parts['norm'] = new LayerNorm(dim)
  parts['pool'] = new TokenPooling('mean')
  parts['head'] = new Linear(dim, classes, { key: next() })
  return new NamedSequential(parts, { kind: 'gMLP' })
}

/** Options of {@link uNet}. */
export interface UNetOptions {
  /** The channels of the input images (default 1). */
  readonly inChannels?: number
  /** The channels of the output images (default 1). */
  readonly outChannels?: number
  /** The channels of each level, from the full size down (default `[8, 16, 32]`); each level halves the map. */
  readonly widths?: readonly number[]
  /** The initialisation key. */
  readonly key?: Key
}

/**
 * A U-Net (Ronneberger et al. 2015): a contracting path of double convolutions (`inc`, `down1`, ...), an expanding
 * path that upsamples and concatenates the map of the same size (`up1`, ...), and a 1 by 1 convolution to the output
 * channels (`outc`). The output has the size of the input, whose sides must divide by two once per level below the
 * first.
 *
 * @concept convolution
 * @reference Ronneberger, Fischer and Brox (2015), U-Net: convolutional networks for biomedical image segmentation.
 * @index module U-Net: image to image through a bottleneck with skip connections.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * const net = blocks.uNet({ widths: [4, 8, 16], key: key(0) })
 * net.forward(zeros([2, 1, 8, 8])).shape // => [2, 1, 8, 8]
 * net.partList.map(([name]) => name) // => ['inc', 'down1', 'down2', 'up1', 'up2', 'outc']
 * ```
 */
export class UNet extends Composite {
  readonly kind = 'UNet'
  readonly widths: readonly number[]
  readonly outChannels: number

  constructor(options: UNetOptions = {}) {
    const widths = options.widths ?? [8, 16, 32]
    if (widths.length < 2 || widths.slice(1).some((c) => c % 2 !== 0))
      throw new OmaiError('value', 'uNet: give at least two levels, even widths below the first')
    const next = keys('UNet', options.key)
    const outChannels = options.outChannels ?? 1
    const first = widths[0] ?? 8
    const parts: Record<string, Module<never, unknown>> = {
      inc: new DoubleConv(options.inChannels ?? 1, first, { key: next() }),
    }
    for (let i = 1; i < widths.length; i++)
      parts[`down${i}`] = new UNetDown(widths[i - 1] ?? 0, widths[i] ?? 0, { key: next() })
    for (let i = 1; i < widths.length; i++) {
      const from = widths.length - i
      parts[`up${i}`] = new UNetUp(widths[from] ?? 0, widths[from - 1] ?? 0, { key: next() }) as Module<never, unknown>
    }
    parts['outc'] = new Conv2d(first, outChannels, 1, { key: next() })
    super(parts)
    this.widths = widths
    this.outChannels = outChannels
  }

  apply(params: Params, x: Value, ctx: ApplyContext = {}): Value {
    const p = this.parts(params, ctx)
    const levels = this.widths.length
    const skips: Value[] = [p.run<Value, Value>('inc', x)]
    for (let i = 1; i < levels; i++) skips.push(p.run<Value, Value>(`down${i}`, skips[i - 1] as Value))
    let h = skips[levels - 1] as Value
    for (let i = 1; i < levels; i++)
      h = p.run<readonly [Value, Value], Value>(`up${i}`, [h, skips[levels - 1 - i] as Value])
    const y = p.run<Value, Value>('outc', h)
    p.done()
    return y
  }

  outputShape(s: readonly number[]): number[] {
    return [s[0] ?? 1, this.outChannels, s[2] ?? 0, s[3] ?? 0]
  }
}

/**
 * A U-Net by name: `new UNet(options)`.
 *
 * @param options - Input and output channels, the widths of the levels and a key.
 * @returns The network, `[batch, inChannels, height, width]` to `[batch, outChannels, height, width]`.
 * @concept convolution
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * blocks.uNet({ widths: [4, 8] }).outputShape([1, 1, 8, 8]) // => [1, 1, 8, 8]
 * ```
 */
export function uNet(options: UNetOptions = {}): UNet {
  return new UNet(options)
}

/**
 * Rows of pixels back into images: `[n, height * width * channels]` (the layout of tabular image data such as
 * `digits()`, channels last within a row) to the `[n, channels, height, width]` the convolutions read. The first part of
 * a network that a tabular estimator trains.
 *
 * @concept convolution
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(new blocks.ImageRows({ channels: 1, height: 2, width: 2 }).forward([[1, 2, 3, 4]])) // => [[[[1, 2], [3, 4]]]]
 * ```
 */
export class ImageRows extends Module {
  readonly kind = 'ImageRows'
  readonly image: ImageShape

  constructor(image: ImageShape) {
    super()
    this.image = image
  }

  apply(_params: Params, x: Value): Value {
    const { channels, height, width } = this.image
    const n = x.shape[0] ?? 0
    if (x.shape.length !== 2 || x.shape[1] !== channels * height * width)
      throw new OmaiError(
        'shape',
        `ImageRows: expected [n, ${channels * height * width}] rows of ${height} by ${width} by ${channels} pixels, got [${x.shape.join(', ')}]`,
      )
    // One channel needs no reordering: the row is the image.
    return channels === 1
      ? reshape(x, [n, 1, height, width])
      : moveaxis(reshape(x, [n, height, width, channels]), -1, 1)
  }

  outputShape(s: readonly number[]): number[] {
    return [s[0] ?? 1, this.image.channels, this.image.height, this.image.width]
  }

  override extraRepr(): string {
    return `${this.image.channels}x${this.image.height}x${this.image.width}`
  }
}

/** A classifier of the table, built for images of a shape and a number of classes. */
export type ImageNetworkBuilder = (image: ImageShape, classes: number, key?: Key) => NamedSequential

/** What a classifier of the table is made of. */
export interface ImageNetworkProperties {
  readonly family: 'convolutional' | 'attention' | 'mlp'
  /** Whether it uses batch statistics, so training and evaluation differ and a minibatch of one cannot train it. */
  readonly batchStatistics: boolean
}

type Knob = number | string | boolean

/** One network of the table: its knobs, and the builder they make. */
const network = (
  description: string,
  properties: ImageNetworkProperties,
  space: ReturnType<typeof dict>,
  build: (k: (name: string) => Knob, common: ImageNetworkOptions) => NamedSequential,
) =>
  knobOption<ImageNetworkBuilder, ImageNetworkProperties, Knob>(
    description,
    properties,
    space,
    (k) =>
      (image, classes, key): NamedSequential =>
        build(k, { image, classes, ...(key === undefined ? {} : { key }) }),
  )

/** Stage widths that double from the first: `[w, 2w, 4w, ...]`. */
const doubling = (first: number, stages: number): number[] => toFlat(mul(pow(2, arange(stages)), first))

/**
 * The image classifiers by name, with their knobs: `lenet`, `vgg`, `resnet`, `vit` and `gmlp`. `make` gives the
 * builder for a configuration, which takes the image shape, the number of classes and a key. The knobs are depth and
 * width; the builders themselves (`leNet`, `vgg`, ...) take every option.
 *
 * What the builders' defaults reach on the digits (every fifth row held out, Adam over minibatches of 64, one thread,
 * means over three to five seeds): LeNet with ReLU and max pooling 0.95 in 8 epochs (2 s), VGG 0.98 in 4 (6 s), ResNet
 * 0.97 in 6 (11 s), the vision transformer 0.95 in 10 (15 s), gMLP 0.96 in 12 (8 s). PyTorch's copies of the same
 * networks reach 0.96, 0.98, 0.98, 0.92 and 0.96.
 *
 * @concept architectures
 * @index table Image classifiers by name (LeNet, VGG, ResNet, ViT, gMLP) with knobs.
 * @example
 * ```ts
 * import { blocks } from 'omai-engine/nn'
 * blocks.imageNetworks.names // => ['lenet', 'vgg', 'resnet', 'vit', 'gmlp']
 * const net = blocks.imageNetworks.make({ kind: 'resnet', width: 8 })({ channels: 1, height: 8, width: 8 }, 10)
 * net.outputShape([2, 1, 8, 8]) // => [2, 10]
 * ```
 */
export const imageNetworks: OptionTable<ImageNetworkBuilder, ImageNetworkProperties> = optionTable(
  {
    lenet: network(
      'LeNet-5: two stages of convolution and pooling, then fully connected layers',
      { family: 'convolutional', batchStatistics: false },
      dict({
        filters1: int(1, 64, { default: 6, label: 'first filters' }),
        filters2: int(1, 128, { default: 16, label: 'second filters' }),
        hidden1: int(4, 512, { default: 120, label: 'first hidden width' }),
        hidden2: int(4, 512, { default: 84, label: 'second hidden width' }),
        activation: choice(['tanh', 'relu'], { default: 'tanh', label: 'activation' }),
        pooling: choice(['avg', 'max'], { default: 'avg', label: 'pooling' }),
      }),
      (k, common) =>
        leNet({
          ...common,
          filters: [k('filters1') as number, k('filters2') as number],
          hidden: [k('hidden1') as number, k('hidden2') as number],
          activation: k('activation') as 'tanh' | 'relu',
          pooling: k('pooling') as 'avg' | 'max',
        }),
    ),
    vgg: network(
      'VGG: stages of stacked 3x3 convolutions, each ended by max pooling',
      { family: 'convolutional', batchStatistics: true },
      dict({
        width: int(2, 128, { default: 16, label: 'first stage channels' }),
        stages: int(1, 3, { default: 2, label: 'stages' }),
        depth: int(1, 4, { default: 2, label: 'convolutions per stage' }),
        hidden: int(4, 512, { default: 64, label: 'hidden width' }),
        batchNorm: bool({ default: true, label: 'batch normalisation' }),
        dropout: real(0, 0.9, { default: 0, label: 'dropout' }),
      }),
      (k, common) =>
        vgg({
          ...common,
          widths: doubling(k('width') as number, k('stages') as number),
          depth: k('depth') as number,
          hidden: [k('hidden') as number],
          batchNorm: k('batchNorm') as boolean,
          dropout: k('dropout') as number,
        }),
    ),
    resnet: network(
      'ResNet: stages of residual blocks, global average pooling',
      { family: 'convolutional', batchStatistics: true },
      dict({
        width: int(2, 128, { default: 16, label: 'first stage channels' }),
        stages: int(1, 4, { default: 2, label: 'stages' }),
        depth: int(1, 4, { default: 1, label: 'blocks per stage' }),
      }),
      (k, common) =>
        resNet({
          ...common,
          widths: doubling(k('width') as number, k('stages') as number),
          depth: k('depth') as number,
        }),
    ),
    vit: network(
      'Vision transformer: patches as tokens, self-attention blocks',
      { family: 'attention', batchStatistics: false },
      dict({
        patchSize: int(1, 8, { default: 2, label: 'patch side' }),
        dim: int(4, 256, { default: 32, label: 'token width' }),
        depth: int(1, 12, { default: 2, label: 'blocks' }),
        heads: int(1, 8, { default: 4, label: 'heads' }),
        pooling: choice(['cls', 'mean'], { default: 'cls', label: 'read from' }),
      }),
      (k, common) =>
        visionTransformer({
          ...common,
          patchSize: k('patchSize') as number,
          dim: k('dim') as number,
          depth: k('depth') as number,
          heads: k('heads') as number,
          pooling: k('pooling') as 'cls' | 'mean',
        }),
    ),
    gmlp: network(
      'gMLP: patches as tokens, gated MLP blocks',
      { family: 'mlp', batchStatistics: false },
      dict({
        patchSize: int(1, 8, { default: 2, label: 'patch side' }),
        dim: int(4, 256, { default: 32, label: 'token width' }),
        depth: int(1, 12, { default: 2, label: 'blocks' }),
      }),
      (k, common) =>
        gMlp({ ...common, patchSize: k('patchSize') as number, dim: k('dim') as number, depth: k('depth') as number }),
    ),
  },
  { default: 'lenet', label: 'network' },
)

/** A configuration of {@link imageNetworks}: the network's name and the knobs given. */
export type ImageNetworkConfig = SpaceValue
