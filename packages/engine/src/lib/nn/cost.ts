/**
 * The cost of a network from its description, without building it: parameters, multiply-adds, output shapes and
 * receptive fields of convolution, pooling, dense, normalisation, activation, dropout and flatten layers and of a
 * sequence of them, by arithmetic alone, so it is cheap enough for a slider and handles VGG-16 without allocating its
 * 138 M weights. Shapes are one example's, channels first (`[C, ...spatial]`, PyTorch's layout without the batch);
 * a dense layer acts on the last axis. Multiply-adds are counted as the published tables count them (torchvision,
 * ptflops, fvcore); FLOPs are about twice that (`functionFlops` in `describe.ts` counts them on a built module).
 * Design: `docs/aifn/cost-model.md`.
 */

import { OmaiError } from '../base/index.ts'
import { type TensorLike, toVector } from '../tensor/index.ts'
import { type ConvLayerSpec, type ReceptiveFieldLevel, receptiveField } from './receptive-field.ts'

/**
 * One layer of a network description (`kind`), with an optional label for the rows.
 *
 * @example
 * ```ts
 * import { layerCost, type LayerSpec } from 'omai-engine/nn'
 * const depthwise: LayerSpec = { kind: 'conv', outChannels: 32, kernel: 3, padding: 1, groups: 32 }
 * layerCost(depthwise, [32, 56, 56]).params // => 320
 * ```
 */
export type LayerSpec =
  | {
      readonly kind: 'conv'
      readonly outChannels: number
      readonly kernel: number | readonly number[]
      readonly stride?: number | readonly number[]
      /** Zero padding on both sides of each axis, or `same` (stride 1). */
      readonly padding?: number | readonly number[] | 'same'
      readonly dilation?: number | readonly number[]
      /** Groups of channels convolved separately (default 1; the input channels for a depthwise convolution). */
      readonly groups?: number
      /** A bias per output channel (default true). */
      readonly bias?: boolean
      readonly label?: string
    }
  | {
      readonly kind: 'pool'
      readonly kernel: number | readonly number[]
      /** Default the kernel. */
      readonly stride?: number | readonly number[]
      readonly padding?: number | readonly number[]
      readonly label?: string
    }
  | {
      /** Adaptive pooling to a given spatial size (the input's size when it already has it; 1 is global pooling). */
      readonly kind: 'adaptivePool'
      readonly output: number | readonly number[]
      readonly label?: string
    }
  | {
      /** A dense (linear) layer on the last axis. */
      readonly kind: 'dense'
      readonly outFeatures: number
      readonly bias?: boolean
      readonly label?: string
    }
  | {
      /** Batch normalisation per channel (axis 0), or layer normalisation over the last axis. */
      readonly kind: 'norm'
      readonly over?: 'channel' | 'feature'
      /** A learnt scale and shift (default true). */
      readonly affine?: boolean
      readonly label?: string
    }
  | { readonly kind: 'activation'; readonly label?: string }
  | { readonly kind: 'dropout'; readonly label?: string }
  | { readonly kind: 'flatten'; readonly label?: string }
  | { readonly kind: 'sequence'; readonly layers: readonly LayerSpec[]; readonly label?: string }

/**
 * The cost of one layer at an input shape.
 *
 * @example
 * ```ts
 * import { layerCost } from 'omai-engine/nn'
 * layerCost({ kind: 'pool', kernel: 2 }, [16, 32, 32]).outputShape // => [16, 16, 16]
 * ```
 */
export interface LayerCost {
  /** Trainable parameters. */
  readonly params: number
  /** Multiply-adds of one forward pass of one example. */
  readonly multiplyAdds: number
  readonly outputShape: readonly number[]
}

/**
 * One row of {@link networkCost}: a layer with its shapes, cost and the receptive field after it.
 *
 * @example
 * ```ts
 * import { networkCost } from 'omai-engine/nn'
 * networkCost([{ kind: 'conv', outChannels: 4, kernel: 5, label: 'stem' }], [1, 32, 32]).layers[0]?.label // => 'stem'
 * ```
 */
export interface LayerCostRow extends LayerCost {
  readonly label: string
  readonly kind: LayerSpec['kind']
  readonly inputShape: readonly number[]
  /**
   * The receptive field after this layer (input units per output unit and their spacing, per spatial axis), while the
   * layers keep positions; absent from the first layer that mixes them (flatten, dense, adaptive pooling) on.
   */
  readonly receptiveField?: ReceptiveFieldLevel
}

/**
 * The cost of a network: the totals and one row per layer, in order.
 *
 * @example
 * ```ts
 * import { networkCost } from 'omai-engine/nn'
 * networkCost([{ kind: 'dense', outFeatures: 10 }], [784]).multiplyAdds // => 7840
 * ```
 */
export interface NetworkCost extends LayerCost {
  readonly layers: readonly LayerCostRow[]
}

const perAxis = (v: number | readonly number[] | undefined, d: number, fallback: number): number[] =>
  Array.from({ length: d }, (_, i) => (v === undefined ? fallback : typeof v === 'number' ? v : (v[i] ?? fallback)))

const product = (xs: readonly number[]): number => xs.reduce((a, b) => a * b, 1)

/** The output length of a window along one axis (PyTorch's floor rule). */
const windowOut = (n: number, k: number, s: number, p: number, d: number): number =>
  Math.floor((n + 2 * p - d * (k - 1) - 1) / s) + 1

function check(cond: boolean, message: string): void {
  if (!cond) throw new OmaiError('shape', `layerCost: ${message}`)
}

/**
 * The parameters, multiply-adds and output shape of one layer at one example's input shape: a convolution costs
 * out_elements x (in_channels / groups) x kernel volume multiply-adds and out x in / groups x kernel volume (+ out)
 * parameters; a dense layer rows x in x out (and in x out (+ out)); normalisation one multiply-add per element (the
 * scale and shift at inference) and 2 parameters per channel or feature when affine; pooling, activations, dropout and
 * flatten none. A sequence is the sum of its layers.
 *
 * @param spec - The layer.
 * @param input - One example's input shape, `[C, ...spatial]` for convolution and pooling.
 * @returns Parameters, multiply-adds and the output shape.
 * @throws OmaiError with code `shape` when the input does not fit the layer (too few axes, channels not divisible by
 *   the groups, a window larger than the padded input).
 * @example
 * ```ts
 * import { layerCost } from 'omai-engine/nn'
 * layerCost({ kind: 'conv', outChannels: 64, kernel: 3, padding: 1 }, [3, 224, 224]) // => { params: 1792, multiplyAdds: 86704128, outputShape: [64, 224, 224] }
 * ```
 */
export function layerCost(spec: LayerSpec, input: TensorLike): LayerCost {
  const inputFlat = toVector(input, 'layerCost')
  switch (spec.kind) {
    case 'conv': {
      check(inputFlat.length >= 2, `a convolution needs [C, ...spatial], got [${inputFlat.join(', ')}]`)
      const [c = 0, ...spatial] = inputFlat
      const d = spatial.length
      const groups = spec.groups ?? 1
      check(
        c % groups === 0 && spec.outChannels % groups === 0,
        `${c} -> ${spec.outChannels} channels in ${groups} groups`,
      )
      const k = perAxis(spec.kernel, d, 1)
      const s = perAxis(spec.stride, d, 1)
      const dil = perAxis(spec.dilation, d, 1)
      const out =
        spec.padding === 'same'
          ? [...spatial]
          : spatial.map((n, i) =>
              windowOut(
                n,
                k[i] ?? 1,
                s[i] ?? 1,
                perAxis(spec.padding as number | readonly number[], d, 0)[i] ?? 0,
                dil[i] ?? 1,
              ),
            )
      check(
        out.every((n) => n >= 1),
        `the kernel does not fit the input [${inputFlat.join(', ')}]`,
      )
      const volume = product(k) * (c / groups)
      return {
        params: spec.outChannels * volume + (spec.bias === false ? 0 : spec.outChannels),
        multiplyAdds: spec.outChannels * product(out) * volume,
        outputShape: [spec.outChannels, ...out],
      }
    }
    case 'pool': {
      check(inputFlat.length >= 2, `pooling needs [C, ...spatial], got [${inputFlat.join(', ')}]`)
      const [c = 0, ...spatial] = inputFlat
      const d = spatial.length
      const k = perAxis(spec.kernel, d, 1)
      const s = perAxis(spec.stride ?? spec.kernel, d, 1)
      const p = perAxis(spec.padding, d, 0)
      const out = spatial.map((n, i) => windowOut(n, k[i] ?? 1, s[i] ?? 1, p[i] ?? 0, 1))
      check(
        out.every((n) => n >= 1),
        `the window does not fit the input [${inputFlat.join(', ')}]`,
      )
      return { params: 0, multiplyAdds: 0, outputShape: [c, ...out] }
    }
    case 'adaptivePool': {
      const [c = 0, ...spatial] = inputFlat
      return { params: 0, multiplyAdds: 0, outputShape: [c, ...perAxis(spec.output, spatial.length, 1)] }
    }
    case 'dense': {
      const inFeatures = inputFlat.at(-1) ?? 1
      const rows = product(inputFlat.slice(0, -1))
      return {
        params: inFeatures * spec.outFeatures + (spec.bias === false ? 0 : spec.outFeatures),
        multiplyAdds: rows * inFeatures * spec.outFeatures,
        outputShape: [...inputFlat.slice(0, -1), spec.outFeatures],
      }
    }
    case 'norm': {
      const width = spec.over === 'feature' ? (inputFlat.at(-1) ?? 1) : (inputFlat[0] ?? 1)
      return {
        params: spec.affine === false ? 0 : 2 * width,
        multiplyAdds: product(inputFlat),
        outputShape: [...inputFlat],
      }
    }
    case 'flatten':
      return { params: 0, multiplyAdds: 0, outputShape: [product(inputFlat)] }
    case 'activation':
    case 'dropout':
      return { params: 0, multiplyAdds: 0, outputShape: [...inputFlat] }
    case 'sequence': {
      const net = networkCost(spec.layers, inputFlat)
      return { params: net.params, multiplyAdds: net.multiplyAdds, outputShape: net.outputShape }
    }
  }
}

/** The geometry of a layer that keeps positions, for the receptive field (undefined: it mixes them). */
function geometryOf(spec: LayerSpec): ConvLayerSpec | 'keeps' | undefined {
  switch (spec.kind) {
    case 'conv':
      return {
        kernel: spec.kernel,
        ...(spec.stride === undefined ? {} : { stride: spec.stride }),
        ...(spec.dilation === undefined ? {} : { dilation: spec.dilation }),
        ...(spec.padding === undefined ? {} : { padding: spec.padding }),
      }
    case 'pool':
      return {
        kernel: spec.kernel,
        stride: spec.stride ?? spec.kernel,
        ...(spec.padding === undefined ? {} : { padding: spec.padding }),
      }
    case 'norm':
    case 'activation':
    case 'dropout':
      return 'keeps'
    default:
      return undefined
  }
}

/**
 * The cost of a sequence of layers at one example's input shape: the total parameters and multiply-adds, the output
 * shape, and one row per layer (nested sequences flattened) with its input and output shapes, its cost and the
 * receptive field after it (`receptiveField` over the convolution and pooling layers so far, until a layer mixes
 * positions).
 *
 * @param layers - The layers, input first.
 * @param input - One example's input shape, `[C, ...spatial]`.
 * @returns The totals and the rows.
 * @throws OmaiError with code `shape` when a layer does not fit its input.
 * @example
 * ```ts
 * import { networkCost } from 'omai-engine/nn'
 * const cost = networkCost([{ kind: 'conv', outChannels: 8, kernel: 3 }, { kind: 'pool', kernel: 2 }, { kind: 'flatten' }, { kind: 'dense', outFeatures: 10 }], [1, 28, 28])
 * cost.outputShape // => [10]
 * cost.params // => 13610
 * cost.layers[1]?.receptiveField?.size // => [4, 4]
 * ```
 */
export function networkCost(layers: readonly LayerSpec[], input: TensorLike): NetworkCost {
  const inputFlat = toVector(input, 'networkCost')
  const rows: LayerCostRow[] = []
  const geometry: ConvLayerSpec[] = []
  let mixed = false
  let shape: readonly number[] = [...inputFlat]
  const visit = (spec: LayerSpec): void => {
    if (spec.kind === 'sequence') {
      for (const inner of spec.layers) visit(inner)
      return
    }
    const cost = layerCost(spec, shape)
    const g = geometryOf(spec)
    if (g === undefined) mixed = true
    else if (g !== 'keeps') geometry.push(g)
    const field = mixed ? undefined : receptiveField(geometry, Math.max(1, shape.length - 1)).at(-1)
    rows.push({
      label: spec.label ?? `${spec.kind} ${rows.length}`,
      kind: spec.kind,
      inputShape: shape,
      ...cost,
      ...(field === undefined ? {} : { receptiveField: field }),
    })
    shape = cost.outputShape
  }
  for (const spec of layers) visit(spec)
  return {
    params: rows.reduce((a, r) => a + r.params, 0),
    multiplyAdds: rows.reduce((a, r) => a + r.multiplyAdds, 0),
    outputShape: shape,
    layers: rows,
  }
}
