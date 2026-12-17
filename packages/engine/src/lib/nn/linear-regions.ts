/**
 * Activation patterns and linear regions of a piecewise linear network. A network of affine layers and rectifiers is one
 * affine map on each region of input space where the same units are on; `activationPatterns` says which units are on at
 * each input, and `linearRegions` groups the inputs by region and gives the affine map of each.
 */

import { vjp } from '../autodiff/index.ts'
import { OmaiError } from '../base/index.ts'
import {
  asTensor,
  broadcastTo,
  concat,
  eye,
  greater,
  mul,
  reshape,
  sizeOf,
  sliceAxis,
  stack,
  sub as subtract,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import type { Module, Params } from './module/module.ts'
import { layerActivations, namedModules } from './named-layers.ts'

/** Rectifiers with two pieces: on where the output is positive. */
const RECTIFIERS: ReadonlySet<string> = new Set(['ReLU', 'LeakyReLU'])
/** Modules that only compose others. */
const CONTAINERS: ReadonlySet<string> = new Set(['Sequential', 'NamedSequential', 'Residual'])
/** Modules that are one affine map of their input in evaluation mode. */
const AFFINE: ReadonlySet<string> = new Set([
  ...['Linear', 'Identity', 'Flatten', 'Unflatten', 'ImageRows', 'ZeroPad2d', 'Upsample', 'PixelShuffle'],
  ...['Conv1d', 'Conv2d', 'Conv3d', 'ConvTranspose1d', 'ConvTranspose2d'],
  ...['AvgPool1d', 'AvgPool2d', 'AvgPool3d', 'AdaptiveAvgPool1d', 'AdaptiveAvgPool2d', 'GlobalAvgPool'],
  ...['BatchNorm1d', 'BatchNorm2d', 'BatchNorm3d', 'Dropout', 'Dropout1d', 'Dropout2d', 'Dropout3d'],
])

/** Options of {@link activationPatterns} and {@link linearRegions}. */
export interface RegionOptions {
  /** The parameters to run with (default the module's own). */
  readonly params?: Params
  /** The buffers to run with (default the module's own). */
  readonly buffers?: Params
}

/** Which rectifier units are on at each input. */
export interface ActivationPatterns {
  /** `[inputs, units]`: true where the unit is on; the units of the layers side by side, in the order of `layers`. */
  readonly patterns: Tensor<'bool'>
  /** The rectifier layers by name, with how many units each has. */
  readonly layers: readonly { readonly name: string; readonly units: number }[]
}

/** The linear regions that a set of inputs falls in, and the affine map of the network on each. */
export interface LinearRegions {
  /** `[inputs]`: the region of each input, numbered in the order the regions first appear. */
  readonly region: Tensor<'int32'>
  /** How many different regions the inputs fall in. */
  readonly count: number
  /** `[count, units]`: the activation pattern of each region. */
  readonly patterns: Tensor<'bool'>
  /** `[count, outputs, features]`: on region `r` the output is `slopes[r] x + offsets[r]`, with `x` flattened. */
  readonly slopes: Tensor<'float64'>
  /** `[count, outputs]`: the constant term of each region's map. */
  readonly offsets: Tensor<'float64'>
}

// The names of the rectifiers of a network, after checking that everything else in it is affine.
function rectifiers(net: Module, who: string): readonly string[] {
  const all = [['', net] as const, ...namedModules(net)]
  for (const [name, m] of all) {
    if (AFFINE.has(m.kind) || RECTIFIERS.has(m.kind) || CONTAINERS.has(m.kind)) continue
    throw new OmaiError(
      'value',
      `${who}: ${name === '' ? 'the network' : name} is a ${m.kind}; only affine layers and ReLU or LeakyReLU are read`,
    )
  }
  return all.filter(([, m]) => RECTIFIERS.has(m.kind)).map(([name]) => (name === '' ? 'output' : name))
}

/**
 * Which rectifier units of a network are on at each input, read by layer name from one forward pass in evaluation mode.
 *
 * @param net - A network of affine layers and `ReLU` or `LeakyReLU` modules.
 * @param x - Inputs `[n, ...]`.
 * @param options - `params` and `buffers`, to read a network during training.
 * @returns The patterns and the layers they come from.
 * @throws OmaiError with code `value` for a network with a layer that is neither affine nor a rectifier.
 * @concept probing
 * @index function Which ReLU units of a network are on at each input.
 * @example
 * ```ts
 * import { activationPatterns, Linear, ReLU, Sequential } from 'omai-engine/nn'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * const net = new Sequential(new Linear(1, 2), new ReLU()).loadStateDict({
 *   '0.weight': tensor([[1], [-1]]),
 *   '0.bias': tensor([0, 0]),
 * })
 * toArray(activationPatterns(net, [[2], [-3]]).patterns) // => [[1, 0], [0, 1]]
 * ```
 */
export function activationPatterns(net: Module, x: TensorLike, options: RegionOptions = {}): ActivationPatterns {
  const names = rectifiers(net, 'activationPatterns')
  const input = asTensor(x)
  const n = input.shape[0] ?? 0
  const seen = layerActivations(net, input, options)
  const columns = names.map((name) => {
    const a = seen[name] as Tensor
    return reshape(greater(a, 0), [n, sizeOf(a.shape) / Math.max(1, n)]) as Tensor<'bool'>
  })
  return {
    patterns: (columns.length === 0 ? zeros([n, 0], { dtype: 'bool' }) : concat(columns, 1)) as Tensor<'bool'>,
    layers: names.map((name, i) => ({ name, units: columns[i]?.shape[1] ?? 0 })),
  }
}

/**
 * The linear regions a set of inputs falls in (inputs with the same activation pattern share one), with the affine map
 * the network computes on each, from one pullback per output at one input of every region. On a grid of inputs,
 * `region` is the picture of the regions and `count` their number; read during a fit (`readouts`, with `params`) it shows
 * how the regions move and multiply as the network trains.
 *
 * @param net - A network of affine layers and `ReLU` or `LeakyReLU` modules.
 * @param x - Inputs `[n, ...]`.
 * @param options - `params` and `buffers`, to read a network during training.
 * @returns The region of each input and, per region, its pattern, slopes and offsets.
 * @throws OmaiError with code `value` for a network with a layer that is neither affine nor a rectifier.
 * @concept probing
 * @index function The linear regions of a ReLU network and the affine map on each.
 * @example
 * ```ts
 * import { linearRegions, Linear, ReLU, Sequential } from 'omai-engine/nn'
 * import { tensor, toArray } from 'omai-engine/tensor'
 * // |x| = relu(x) + relu(-x): two regions, with slopes 1 and -1.
 * const net = new Sequential(new Linear(1, 2), new ReLU(), new Linear(2, 1)).loadStateDict({
 *   '0.weight': tensor([[1], [-1]]),
 *   '0.bias': tensor([0, 0]),
 *   '2.weight': tensor([[1, 1]]),
 *   '2.bias': tensor([0]),
 * })
 * const found = linearRegions(net, [[-2], [-1], [3]])
 * toArray(found.region) // => [0, 0, 1]
 * toArray(found.slopes) // => [[[-1]], [[1]]]
 * ```
 */
export function linearRegions(net: Module, x: TensorLike, options: RegionOptions = {}): LinearRegions {
  rectifiers(net, 'linearRegions')
  const input = asTensor(x)
  const n = input.shape[0] ?? 0
  if (n === 0) throw new OmaiError('value', 'linearRegions: give at least one input')
  const { patterns } = activationPatterns(net, input, options)
  const units = patterns.shape[1] ?? 0
  const bits = toFlat(patterns)
  // Number the patterns in the order they first appear.
  const ids = new Map<string, number>()
  const first: number[] = []
  const region: number[] = []
  for (let i = 0; i < n; i++) {
    const code = bits.slice(i * units, (i + 1) * units).join('')
    let id = ids.get(code)
    if (id === undefined) {
      id = first.length
      ids.set(code, id)
      first.push(i)
    }
    region.push(id)
  }
  const count = first.length
  const representatives = take(input, first, 0) as Tensor<'float64'>
  const features = sizeOf(representatives.shape) / count
  const params = options.params ?? net.params
  const buffers = options.buffers ?? net.buffers
  // Each row of a batch goes through on its own in evaluation mode, so one pullback gives a row of every region's slopes.
  const { out, pullback } = vjp((batch: Value) => net.apply(params, batch, { train: false, buffers }), representatives)
  const outputs = sizeOf((out as Tensor).shape) / count
  const identity = eye(outputs)
  const rows = Array.from({ length: outputs }, (_, k) => {
    const column = broadcastTo(sliceAxis(identity, 0, k, k + 1), [count, outputs])
    const gradient = pullback(reshape(column, (out as Tensor).shape) as Value) as Tensor
    return reshape(gradient, [count, features])
  })
  const slopes = stack(rows, 1) as Tensor<'float64'>
  const flat = reshape(representatives, [count, 1, features])
  const offsets = subtract(reshape(out as Tensor, [count, outputs]), sum(mul(slopes, flat), 2)) as Tensor<'float64'>
  return {
    region: tensor(region, { dtype: 'int32' }),
    count,
    patterns: take(patterns, first, 0) as Tensor<'bool'>,
    slopes,
    offsets,
  }
}
