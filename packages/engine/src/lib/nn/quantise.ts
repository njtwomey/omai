/**
 * Quantisation, which stores weights as low-bit integers with a scale and zero point: quantisation parameters per
 * tensor or per channel, quantise, dequantise and fake quantisation with a straight-through gradient for
 * quantisation-aware training, error measures, the GPTQ and AWQ post-training algorithms for linear layers, and
 * `quantiseModule` for round-to-nearest quantisation of a whole parameter tree.
 */

import { customVjp } from '../autodiff/index.ts'
import { allFinite, maxOf, minOf, OmaiError } from '../base/index.ts'
import { cholesky, inv } from '../numerics/linalg/index.ts'
import { type Key, uniform } from '../random/index.ts'
import type { SpaceValue } from '../space/index.ts'
import {
  add,
  asTensor,
  cast,
  clip,
  div,
  floor,
  fromStorage,
  greaterEqual,
  item,
  lessEqual,
  logicalAnd,
  logicalNot,
  matmul,
  mean,
  mul,
  primalOf,
  reshape,
  round,
  sub,
  swapaxes,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  treeFlatten,
  treePaths,
  treeUnflatten,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  defineContract,
  type ObservationOf,
  type RealSteps,
  runAlgorithm,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  tensor as tensorSource,
  channels as traceChannels,
  withContract,
} from '../trace/index.ts'
import type { Params } from './module/module.ts'
import { gptqOrders } from './quantise-options.ts'

/** How a tensor maps to b-bit integers: a scale and zero point per tensor or per channel along an axis. */
export interface QuantParams {
  readonly bits: number
  /** Symmetric (zero point 0, signed range) or affine (unsigned range with a zero point). */
  readonly symmetric: boolean
  readonly qmin: number
  readonly qmax: number
  /** One scale per tensor, or per index of `axis`. */
  readonly scale: readonly number[]
  readonly zeroPoint: readonly number[]
  /** The channel axis of per-channel parameters (undefined: per tensor). */
  readonly axis?: number
}

/** Options of {@link quantParams}. */
export interface QuantOptions {
  /** Bit width (default 8). */
  readonly bits?: number
  /** Symmetric (default) or affine. */
  readonly symmetric?: boolean
  /** Per-channel parameters along this axis (default: per tensor). */
  readonly axis?: number
  /**
   * The range to quantise to, in place of the tensor's own: `[lo, hi]`, or a number c for `[-c, c]`. {@link quantise}
   * clips the values outside it; {@link mseRange} chooses one.
   */
  readonly range?: number | readonly [number, number]
  /** Symmetric only: the signed range without its extra negative code, `[-(2^(b-1) - 1), 2^(b-1) - 1]`. */
  readonly restricted?: boolean
}

const normAxis = (axis: number, rank: number): number => (axis < 0 ? axis + rank : axis)

/** The values of each channel along an axis (or one group of everything). */
function channels(x: Tensor, axis: number | undefined): number[][] {
  const data = toFlat(x)
  if (axis === undefined) return [data]
  const a = normAxis(axis, x.shape.length)
  const n = x.shape[a] ?? 1
  const inner = x.shape.slice(a + 1).reduce((p, c) => p * c, 1)
  const groups: number[][] = Array.from({ length: n }, () => [])
  for (const [i, v] of data.entries()) groups[Math.floor(i / inner) % n]?.push(v)
  return groups
}

/**
 * Quantisation parameters from a tensor's range (PyTorch's MinMax observer): symmetric scale max|x| / qmax with the
 * signed range [-2^(b-1), 2^(b-1) - 1], or affine scale (max - min) / (2^b - 1) with the range widened to include 0 and
 * a zero point, per tensor or per channel. A given `range` replaces the tensor's own.
 *
 * @param x - The tensor (traced values use their primal).
 * @param options - Bits (8), symmetric (true), per-channel axis, range and the restricted code range.
 * @throws OmaiError `value` for bits outside 2 to 16, an empty range, or a restricted affine quantiser.
 * @returns The parameters.
 * @concept quantisation
 * @example
 * ```ts
 * import { quantParams } from 'omai-engine/nn'
 * quantParams([-1, 0.5, 2], { bits: 8, symmetric: false }).zeroPoint // => [85]
 * ```
 */
export function quantParams(x: TensorLike, options: QuantOptions = {}): QuantParams {
  const t = primalOf(asTensor(x))
  const bits = options.bits ?? 8
  if (!(bits >= 2 && bits <= 16)) throw new OmaiError('value', `quantParams: bits must be in [2, 16], got ${bits}`)
  const symmetric = options.symmetric ?? true
  if (options.restricted && !symmetric)
    throw new OmaiError('value', 'quantParams: only a symmetric quantiser has a restricted range')
  const given = typeof options.range === 'number' ? ([-options.range, options.range] as const) : options.range
  if (given !== undefined && !(given[0] < given[1]))
    throw new OmaiError('value', 'quantParams: the range must have its low end below its high end')
  const qmin = symmetric ? -(2 ** (bits - 1)) + (options.restricted ? 1 : 0) : 0
  const qmax = symmetric ? 2 ** (bits - 1) - 1 : 2 ** bits - 1
  const scale: number[] = []
  const zeroPoint: number[] = []
  for (const own of channels(t, options.axis)) {
    const g = given ?? own
    if (symmetric) {
      const m = maxOf(g.map(Math.abs))
      scale.push(m > 0 ? m / qmax : 1)
      zeroPoint.push(0)
    } else {
      const lo = Math.min(minOf(g), 0)
      const hi = Math.max(maxOf(g), 0)
      const s = hi > lo ? (hi - lo) / (qmax - qmin) : 1
      scale.push(s)
      zeroPoint.push(Math.min(Math.max(qmin - Math.round(lo / s), qmin), qmax))
    }
  }
  return {
    bits,
    symmetric,
    qmin,
    qmax,
    scale,
    zeroPoint,
    ...(options.axis === undefined ? {} : { axis: options.axis }),
  }
}

/** Options of {@link mseRange}. */
export interface MseRangeOptions extends Omit<QuantOptions, 'range' | 'axis'> {
  /** How many ranges to try, evenly spaced up to the tensor's own (default 100), or the values of c to try. */
  readonly grid?: number | readonly number[]
}

/** What {@link mseRange} found. */
export interface MseRange {
  /** The range with the least error: `[-c, c]`, or the ends of an affine range. */
  readonly range: readonly [number, number]
  /** The parameters that quantise to it. */
  readonly params: QuantParams
  /** The mean squared error there. */
  readonly mse: number
  /** The candidates tried `[g, 2]` and the mean squared error of each `[g]`: the curve that was minimised. */
  readonly ranges: Tensor
  readonly errors: Tensor
}

/**
 * The clipping range that minimises the mean squared error of quantising and dequantising, by search over a grid: a
 * narrow range rounds finely and clips the tails, a wide one clips nothing and rounds coarsely. A symmetric quantiser
 * tries `[-c, c]`; an affine one shrinks both ends of the data's range together.
 *
 * @param x - The tensor.
 * @param options - Bits, symmetric, restricted and the grid.
 * @returns The best range, its parameters and error, and the whole curve.
 * @index function Clipping range of a quantiser by least squared error.
 * @example
 * ```ts
 * import { mseRange } from 'omai-engine/nn'
 * // One outlier among small values: clipping it costs less than rounding everything coarsely.
 * const x = [...Array(2000).keys()].map((i) => (i % 21) / 10 - 1).concat(20)
 * mseRange(x, { bits: 3 }).range[1] < 10 // => true
 * ```
 */
export function mseRange(x: TensorLike, options: MseRangeOptions = {}): MseRange {
  const t = primalOf(asTensor(x)) as Tensor
  const { grid = 100, ...quant } = options
  const data = toFlat(t)
  const symmetric = quant.symmetric ?? true
  const [lo, hi] = [Math.min(minOf(data), 0), Math.max(maxOf(data), 0)]
  const top = maxOf(data.map(Math.abs))
  const candidates: (readonly [number, number])[] =
    typeof grid !== 'number'
      ? grid.map((c) => [-c, c] as const)
      : Array.from({ length: grid }, (_, i) => {
          const share = (i + 1) / grid
          return symmetric ? ([-top * share, top * share] as const) : ([lo * share, hi * share] as const)
        })
  if (candidates.length === 0) throw new OmaiError('value', 'mseRange: the grid is empty')
  const tried = candidates.map((range) => {
    const params = quantParams(t, { ...quant, range })
    const error = sub(dequantise(quantise(t, params), params), t)
    return { range, params, mse: item(mean(mul(error, error))) }
  })
  const best = tried.reduce((a, b) => (b.mse < a.mse ? b : a))
  return {
    ...best,
    ranges: tensor(tried.map((c) => [c.range[0], c.range[1]])),
    errors: tensor(tried.map((c) => c.mse)),
  }
}

/** The scale and zero point as tensors broadcastable against x. */
function broadcastParams(x: Value, qp: QuantParams): { scale: Value; zero: Value } {
  if (qp.axis === undefined) return { scale: asTensor(qp.scale[0] ?? 1), zero: asTensor(qp.zeroPoint[0] ?? 0) }
  const a = normAxis(qp.axis, x.shape.length)
  const shape = x.shape.map((n, i) => (i === a ? n : 1))
  return {
    scale: fromStorage(Float64Array.from(qp.scale), shape, 'float64'),
    zero: fromStorage(Float64Array.from(qp.zeroPoint), shape, 'float64'),
  }
}

/**
 * Options of {@link quantise}.
 *
 * @example
 * ```ts
 * import { quantise, quantParams } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(quantise([0], quantParams([-1, 1], { bits: 4 }), { rounding: 'stochastic', key: key(1) })) // => [0]
 * ```
 */
export interface QuantiseOptions {
  /** Round to nearest, half to even (default), or stochastically: floor(x / s + u) with u ~ U[0, 1), unbiased. */
  readonly rounding?: 'nearest' | 'stochastic'
  /** The key of the uniform draws (needed for stochastic rounding). */
  readonly key?: Key
}

/**
 * Quantise to integers: clamp(round(x / scale) + zeroPoint, qmin, qmax), rounding half to even; or, with stochastic
 * rounding (Gupta et al. 2015), clamp(floor(x / scale + u) + zeroPoint, qmin, qmax) with u uniform on [0, 1), which
 * rounds up with probability equal to the fractional part, so inside the range the dequantised value is x on average.
 *
 * @param x - The tensor.
 * @param qp - The parameters.
 * @param options - The rounding (default nearest) and, for stochastic rounding, a key.
 * @returns int32 codes.
 * @throws OmaiError with code `value` for stochastic rounding without a key.
 * @reference Gupta, Agrawal, Gopalakrishnan and Narayanan (2015), Deep learning with limited numerical precision.
 * @example
 * ```ts
 * import { quantise, quantParams } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(quantise([-1, 0.5, 1], quantParams([-1, 0.5, 1], { bits: 4 }))) // => [-7, 4, 7]
 * toArray(quantise([-1, 1], quantParams([-1, 1], { bits: 4 }), { rounding: 'stochastic', key: key(0) })) // => [-7, 7]
 * ```
 */
export function quantise(x: TensorLike, qp: QuantParams, options: QuantiseOptions = {}): Tensor<'int32'> {
  const v = primalOf(asTensor(x))
  const { scale, zero } = broadcastParams(v, qp)
  const scaled = div(v, scale)
  let rounded: Value
  if (options.rounding === 'stochastic') {
    if (options.key === undefined) throw new OmaiError('value', 'quantise: stochastic rounding needs a key')
    rounded = floor(add(scaled, uniform(options.key, v.shape)))
  } else rounded = round(scaled)
  return primalOf(cast(clip(add(rounded, zero), qp.qmin, qp.qmax), 'int32')) as Tensor<'int32'>
}

/**
 * Back to real values: (q - zeroPoint) scale.
 *
 * @param q - Integer codes.
 * @param qp - The parameters.
 * @returns The dequantised tensor.
 * @example
 * ```ts
 * import { dequantise, quantParams } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(dequantise([-7, 7], quantParams([-1, 1], { bits: 4 }))) // => [-1, 1]
 * ```
 */
export function dequantise(q: TensorLike, qp: QuantParams): Tensor {
  const v = asTensor(q, 'float64')
  const { scale, zero } = broadcastParams(v, qp)
  return primalOf(mul(sub(v, zero), scale))
}

/**
 * Fake quantisation for quantisation-aware training: the forward pass is dequantise(quantise(x)); the backward pass
 * is the straight-through estimator, the identity where the rounded integer round(x / s) + z is inside [qmin, qmax] (the
 * representable range [(qmin - z) s, (qmax - z) s] widened by half a step) and zero outside (PyTorch's
 * fake_quantize_per_tensor_affine).
 *
 * @param x - The value (traced values are fine).
 * @param qp - The parameters (default: from x's own range, 8-bit symmetric).
 * @returns The fake-quantised value.
 * @concept quantisation-aware-training
 * @example
 * ```ts
 * import { fakeQuantise, quantParams } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(fakeQuantise([0.3, 1], quantParams([0.3, 1], { bits: 2 }))) // => [0, 1]
 * ```
 */
export function fakeQuantise(x: TensorLike, qp?: QuantParams): Value {
  const v = asTensor(x)
  const p = qp ?? quantParams(v)
  const inRange = (u: Value): Value => cast(representable(u, p), 'float64')
  const f = customVjp({
    name: 'fakeQuantise',
    forward: (u) => dequantise(quantise(u, p), p),
    vjp: (g, [u]) => [mul(g, inRange(u as Value))],
    jvp: ([u], [t]) => (t === null || t === undefined ? null : mul(t, inRange(u as Value))),
  })
  return f(v)
}

/**
 * Which values the integer grid holds without clamping: those whose rounded integer round(x / scale) + zeroPoint lies in
 * [qmin, qmax], that is the representable range [(qmin - z) s, (qmax - z) s] widened by half a step on each side (a value
 * in that half step rounds to the end of the grid). The mask of PyTorch's fake quantisation, and the share outside it is
 * what {@link quantise} clamps.
 */
function representable(x: Value, qp: QuantParams): Value {
  const { scale, zero } = broadcastParams(x, qp)
  const q = add(round(div(x, scale)), zero)
  return logicalAnd(greaterEqual(q, qp.qmin), lessEqual(q, qp.qmax))
}

/** Quantisation error of a tensor against its quantised copy. */
export interface QuantError {
  readonly mse: number
  readonly maxAbs: number
  /** Signal-to-quantisation-noise ratio, 10 log10(sum x^2 / sum (x - xq)^2), in dB. */
  readonly sqnr: number
  /**
   * The share of values the grid clamps, when the parameters are given: those outside the representable range
   * [(qmin - z) s, (qmax - z) s] by more than half a step (a value within half a step of an end rounds onto it and is not
   * clipped, so the parameters of the data's own min and max clip nothing).
   */
  readonly clipped?: number
}

/**
 * How far a quantised copy is from the original: mean squared error, largest absolute error and SQNR in dB; given the
 * quantisation parameters, also the share of values that were clipped (outside the representable range, where the
 * error is the clipping error rather than the rounding error).
 *
 * @param x - The original.
 * @param xq - The (dequantised) copy.
 * @param options - The quantisation parameters, for the clipped share.
 * @returns The errors.
 * @example
 * ```ts
 * import { quantisationError, quantParams } from 'omai-engine/nn'
 * quantisationError([1, 2], [1, 2]).sqnr // => Infinity
 * quantisationError([-1, 0, 1, 4], [-1, 0, 1, 1], { qp: quantParams([-1, 1], { bits: 4 }) }).clipped // => 0.25
 * ```
 */
export function quantisationError(
  x: TensorLike,
  xq: TensorLike,
  options: { readonly qp?: QuantParams } = {},
): QuantError {
  const a = toFlat(primalOf(asTensor(x)))
  const b = toFlat(primalOf(asTensor(xq)))
  let noise = 0
  let signal = 0
  let maxAbs = 0
  for (const [i, v] of a.entries()) {
    const e = v - (b[i] ?? 0)
    noise += e * e
    signal += v * v
    maxAbs = Math.max(maxAbs, Math.abs(e))
  }
  return {
    mse: noise / Math.max(1, a.length),
    maxAbs,
    sqnr: noise === 0 ? Number.POSITIVE_INFINITY : 10 * Math.log10(signal / noise),
    ...(options.qp === undefined ? {} : { clipped: clippedShare(primalOf(asTensor(x)), options.qp) }),
  }
}

/** The share of values the grid of the parameters clamps. */
function clippedShare(x: Value, qp: QuantParams): number {
  return toFlat(mean(cast(logicalNot(representable(x, qp)), 'float64')))[0] ?? 0
}

/**
 * The output error of a quantised linear layer on calibration inputs: mean ||x W^T - x Wq^T||^2 per sample.
 *
 * @param weight - `[out, in]`.
 * @param quantised - `[out, in]`, dequantised.
 * @param inputs - Calibration inputs `[n, in]`.
 * @returns The mean squared output error per sample.
 * @example
 * ```ts
 * import { outputError } from 'omai-engine/nn'
 * outputError([[1, 2]], [[1, 1]], [[1, 1]]) // => 1
 * ```
 */
export function outputError(weight: TensorLike, quantised: TensorLike, inputs: TensorLike): number {
  const x = asTensor(inputs)
  const d = toFlat(matmul(x, swapaxes(sub(asTensor(weight), asTensor(quantised)), 0, 1)))
  const n = x.shape[0] ?? 1
  return d.reduce((s, v) => s + v * v, 0) / n
}

/** Options of {@link gptq}. */
export interface GptqOptions {
  readonly bits?: number
  readonly symmetric?: boolean
  /** Dampening as a fraction of the mean diagonal of H (default 0.01). */
  readonly percDamp?: number
  /** Quantise columns in order of decreasing Hessian diagonal (GPTQ's act-order; default false). */
  readonly actOrder?: boolean
  /** The column order, a value of `gptqOrders.space` (takes precedence over `actOrder`). */
  readonly order?: SpaceValue
}

/** Result of {@link gptq} and {@link awq}. */
export interface QuantisedWeight {
  /** The dequantised weight `[out, in]`. */
  readonly weight: Tensor
  /** The integer codes `[out, in]`. */
  readonly codes: Tensor<'int32'>
  /** Per-output-row parameters. */
  readonly params: QuantParams
}

/** The paths {@link gptqAlgorithm} logs. */
export type GptqPath = 'quant/column' | 'quant/error' | 'quant/loss' | 'quant/weights'

/** What a stepped GPTQ logs: the column quantised, its rounding error, the loss so far and the weight as it stands. */
export const gptqContract: Contract<unknown, GptqPath> = defineContract({
  'quant/column': scalar({
    description: 'the column quantised at this step (a column of the original weight)',
    quantity: 'progress',
  }),
  'quant/error': scalar({
    description: 'the squared rounding error of the column, summed over rows, before compensation',
    direction: 'lower',
  }),
  'quant/loss': scalar({
    description:
      'the damped calibration error (2/n)||X E||^2 + lambda ||E||^2 over the columns quantised so far (E the change of the weight)',
    direction: 'lower',
    quantity: 'objective',
  }),
  'quant/weights': tensorSource({
    role: 'state',
    shape: ['out', 'in'],
    description: 'the weight as it stands: quantised columns done, the rest with the error spread onto them',
  }),
})

/**
 * The state of {@link gptqAlgorithm}, in the order columns are quantised: the next position `j`, the working weight
 * (the remaining columns carry the compensation so far), and the dequantised values and codes of the columns done.
 */
export interface GptqState {
  readonly j: number
  readonly work: Float64Array
  readonly quantised: Float64Array
  readonly codes: Int32Array
  /**
   * The damped calibration error of the columns done: with H = U^-1 U^-T the change of a row is t U, t the rounding
   * errors over the diagonal of U, so e H e^T = |t|^2 and each column adds its own term.
   */
  readonly loss?: number
}

// A NaN or an infinity in the weight or the calibration inputs would be quantised and spread as if it were a number.
function requireFinite(who: string, what: string, t: Tensor): void {
  if (!allFinite(toFlat(t))) throw new OmaiError('value', `${who}: the ${what} has a NaN or an infinite entry`)
}

/** What {@link gptqAlgorithm} writes. */
export interface GptqChannels {
  readonly columns: RealSteps
  readonly 'quant/column': RealSteps
  readonly 'quant/error': RealSteps
  readonly 'quant/loss': RealSteps
  readonly 'quant/weights': TensorSteps<'float64'>
}

/**
 * The channels of {@link gptqAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { gptqChannels } from 'omai-engine/nn'
 * Object.keys(gptqChannels) // => ['columns', 'quant/column', 'quant/error', 'quant/loss', 'quant/weights']
 * ```
 */
export const gptqChannels: ChannelTable<GptqChannels> = {
  columns: stepChannels.real('columns quantised so far'),
  'quant/column': stepChannels.real(gptqContract['quant/column'].description),
  'quant/error': stepChannels.real(gptqContract['quant/error'].description, 'lower'),
  'quant/loss': stepChannels.real(gptqContract['quant/loss'].description, 'lower'),
  'quant/weights': stepChannels.float64(gptqContract['quant/weights'].description, 'out', 'in'),
}

function gptqRun(
  weight: TensorLike,
  inputs: TensorLike,
  options: GptqOptions,
): {
  readonly algorithm: Algorithm<GptqState, GptqPath>
  readonly finish: (s: GptqState) => QuantisedWeight
  readonly cols: number
} {
  const w0 = primalOf(asTensor(weight))
  const x = primalOf(asTensor(inputs))
  const [rows = 0, cols = 0] = w0.shape
  if (x.shape[1] !== cols) throw new OmaiError('shape', 'gptq: inputs must be [n, in] with in the weight width')
  requireFinite('gptq', 'weight', w0)
  requireFinite('gptq', 'calibration inputs', x)
  const n = x.shape[0] ?? 1
  const h = toFlat(mul(matmul(swapaxes(x, 0, 1), x), 2 / n))
  const w = toFlat(w0)
  // Dead inputs: no information about their columns, so zero them (as the reference implementation).
  for (let j = 0; j < cols; j++) {
    if ((h[j * cols + j] ?? 0) === 0) {
      h[j * cols + j] = 1
      for (let r = 0; r < rows; r++) w[r * cols + j] = 0
    }
  }
  let mean = 0
  for (let j = 0; j < cols; j++) mean += (h[j * cols + j] ?? 0) / cols
  const damp = (options.percDamp ?? 0.01) * mean
  for (let j = 0; j < cols; j++) h[j * cols + j] = (h[j * cols + j] ?? 0) + damp
  const diagonal = Array.from({ length: cols }, (_, j) => h[j * cols + j] ?? 0)
  const orderOf = gptqOrders.make(options.order ?? (options.actOrder === true ? { kind: 'activation' } : undefined))
  const order = orderOf(diagonal)
  // Permute H and W to the quantisation order.
  const hp = new Float64Array(cols * cols)
  for (const [i, a] of order.entries()) for (const [j, b] of order.entries()) hp[i * cols + j] = h[a * cols + b] ?? 0
  const wp = new Float64Array(rows * cols)
  for (let r = 0; r < rows; r++) for (const [j, b] of order.entries()) wp[r * cols + j] = w[r * cols + b] ?? 0
  // U upper triangular with H^-1 = U^T U.
  const hinv = inv(fromStorage(hp, [cols, cols], 'float64'))
  const u = toFlat(swapaxes(cholesky(hinv), 0, 1))
  const qp = quantParams(fromStorage(Float64Array.from(wp), [rows, cols], 'float64'), {
    bits: options.bits ?? 4,
    symmetric: options.symmetric ?? false,
    axis: 0,
  })
  const colParams: QuantParams = { ...qp, axis: 0 }
  /** A matrix in quantisation order, back in the original column order. */
  const unpermute = <T extends Float64Array | Int32Array>(a: T, make: (n: number) => T): T => {
    const out = make(rows * cols)
    for (let r = 0; r < rows; r++) for (const [j, b] of order.entries()) out[r * cols + b] = a[r * cols + j] ?? 0
    return out
  }
  const algorithm: Algorithm<GptqState, GptqPath> = {
    name: 'gptq',
    config: { rows, cols, bits: qp.bits, symmetric: qp.symmetric, order: gptqOrders.optionOf(options.order).name },
    init: () => ({
      j: 0,
      work: Float64Array.from(wp),
      quantised: new Float64Array(rows * cols),
      codes: new Int32Array(rows * cols),
      loss: 0,
    }),
    step: (s, ctx) => {
      const { j } = s
      const work = Float64Array.from(s.work)
      const quantised = Float64Array.from(s.quantised)
      const codes = Int32Array.from(s.codes)
      const col = fromStorage(
        Float64Array.from({ length: rows }, (_, r) => work[r * cols + j] ?? 0),
        [rows],
        'float64',
      )
      const q = quantise(col, colParams)
      const dq = toFlat(dequantise(q, colParams))
      const d = u[j * cols + j] ?? 1
      const qv = toFlat(q)
      let squared = 0
      for (let r = 0; r < rows; r++) {
        const diff = (work[r * cols + j] ?? 0) - (dq[r] ?? 0)
        squared += diff * diff
        const err = diff / d
        quantised[r * cols + j] = dq[r] ?? 0
        codes[r * cols + j] = qv[r] ?? 0
        for (let k = j + 1; k < cols; k++) work[r * cols + k] = (work[r * cols + k] ?? 0) - err * (u[j * cols + k] ?? 0)
      }
      const loss = (s.loss ?? 0) + squared / (d * d)
      ctx.log('quant/column', order[j] ?? j)
      ctx.log('quant/error', squared)
      ctx.log('quant/loss', loss)
      if (ctx.wants('quant/weights')) {
        const shown = Float64Array.from(work, (v, i) => (i % cols <= j ? (quantised[i] ?? 0) : v))
        ctx.log(
          'quant/weights',
          fromStorage(
            unpermute(shown, (m) => new Float64Array(m)),
            [rows, cols],
            'float64',
          ),
        )
      }
      return { j: j + 1, work, quantised, codes, loss }
    },
    done: (s) => (s.j >= cols ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${cols} columns quantised` : undefined),
    schema: withContract(
      traceChannels({ metrics: { columns: { description: gptqChannels.columns.description, quantity: 'progress' } } }),
      gptqContract,
    ),
    observe: (s): ObservationOf<GptqChannels> => ({ metrics: { columns: s.j } }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as GptqState,
  }
  const finish = (s: GptqState): QuantisedWeight => ({
    weight: fromStorage(
      unpermute(s.quantised, (m) => new Float64Array(m)),
      [rows, cols],
      'float64',
    ),
    codes: fromStorage(
      unpermute(s.codes, (m) => new Int32Array(m)),
      [rows, cols],
      'int32',
    ),
    params: qp,
  })
  return { algorithm, finish, cols }
}

/**
 * GPTQ (Frantar et al. 2022) as a stepped algorithm: each step quantises one column of a linear layer's weight on a
 * per-row grid and spreads its rounding error over the columns still to do through the Cholesky factor of the inverse
 * Hessian H = 2 X^T X / n + damping of the calibration inputs. The column order is a slot (`gptqOrders`). The state
 * serialises; {@link gptq} is this run to the end.
 *
 * @param weight - `[out, in]`.
 * @param inputs - Calibration inputs `[n, in]`.
 * @param options - Bits (4), symmetric (false), dampening, order or act-order.
 * @returns The algorithm, one step per column.
 * @throws OmaiError with code `shape` when the inputs are not as wide as the weight, and `value` when the weight or the
 *   inputs hold a NaN or an infinity.
 * @concept quantisation
 * @index algorithm GPTQ quantisation.
 * @example
 * ```ts
 * import { gptqAlgorithm } from 'omai-engine/nn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * runAlgorithm(gptqAlgorithm([[0.5, -1], [2, 0.1]], [[1, 0], [0, 1], [1, 1]], { bits: 4 }), { maxSteps: 5 }).state.j // => 2
 * ```
 */
export function gptqAlgorithm(
  weight: TensorLike,
  inputs: TensorLike,
  options: GptqOptions = {},
): Algorithm<GptqState, keyof GptqChannels> {
  return gptqRun(weight, inputs, options).algorithm
}

/**
 * GPTQ (Frantar et al. 2022): quantise a linear layer's weight column by column on a per-row grid, spreading each
 * column's rounding error over the remaining columns through the Cholesky factor of the inverse Hessian
 * H = 2 X^T X / n + damping of the calibration inputs, so the layer's output on those inputs changes least. This is
 * {@link gptqAlgorithm} run to the end.
 *
 * @param weight - `[out, in]`.
 * @param inputs - Calibration inputs `[n, in]`.
 * @param options - Bits (4), symmetric (false), dampening and act-order.
 * @returns The quantised weight, codes and parameters.
 * @throws OmaiError with code `shape` when the inputs are not as wide as the weight, and `value` when the weight or the
 *   inputs hold a NaN or an infinity.
 * @reference Frantar, Ashkboos, Hoefler and Alistarh (2022), GPTQ: accurate post-training quantization for generative
 *   pre-trained transformers (Algorithm 1).
 * @example
 * ```ts
 * import { gptq } from 'omai-engine/nn'
 * gptq([[0.5, -1], [2, 0.1]], [[1, 0], [0, 1], [1, 1]], { bits: 4 }).weight.shape // => [2, 2]
 * ```
 */
export function gptq(weight: TensorLike, inputs: TensorLike, options: GptqOptions = {}): QuantisedWeight {
  const { algorithm, finish, cols } = gptqRun(weight, inputs, options)
  return finish(runAlgorithm(algorithm, { maxSteps: cols }).state)
}

/** Options of {@link awq}. */
export interface AwqOptions {
  readonly bits?: number
  readonly symmetric?: boolean
  /** Grid points for alpha in [0, 1] (default 20). */
  readonly gridSize?: number
}

/** Result of {@link awq}. */
export interface AwqResult extends QuantisedWeight {
  /** The chosen exponent. */
  readonly alpha: number
  /** The per-input-channel scales s. */
  readonly scales: readonly number[]
  /** The calibration output error at the chosen alpha. */
  readonly error: number
}

/** Round-to-nearest per-row quantisation of W diag(s), divided back by s. */
function scaledRtn(w: Tensor, s: readonly number[], bits: number, symmetric: boolean): QuantisedWeight {
  const sv = fromStorage(Float64Array.from(s), [1, s.length], 'float64')
  const scaled = primalOf(mul(w, sv))
  const qp = quantParams(scaled, { bits, symmetric, axis: 0 })
  const codes = quantise(scaled, qp)
  return { weight: primalOf(div(dequantise(codes, qp), sv)), codes, params: qp }
}

/** The paths {@link awqAlgorithm} logs. */
export type AwqPath = 'quant/alpha' | 'quant/error' | 'quant/best'

/** What a stepped AWQ search logs: the exponent tried, the output error it gave, and the best exponent so far. */
export const awqContract: Contract<unknown, AwqPath> = defineContract({
  'quant/alpha': scalar({ description: 'the exponent alpha tried at this step' }),
  'quant/error': scalar({
    description: 'the output error on the calibration inputs at this alpha',
    direction: 'lower',
    quantity: 'objective',
  }),
  'quant/best': scalar({ description: 'the best exponent so far' }),
})

/** The state of {@link awqAlgorithm}: grid points tried, and the best exponent and its error so far (-1: none yet). */
export interface AwqState {
  readonly g: number
  readonly bestAlpha: number
  readonly bestError: number
}

/** What {@link awqAlgorithm} writes. */
export interface AwqChannels {
  readonly error: RealSteps
  readonly 'quant/alpha': RealSteps
  readonly 'quant/error': RealSteps
  readonly 'quant/best': RealSteps
}

/**
 * The channels of {@link awqAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { awqChannels } from 'omai-engine/nn'
 * Object.keys(awqChannels) // => ['error', 'quant/alpha', 'quant/error', 'quant/best']
 * ```
 */
export const awqChannels: ChannelTable<AwqChannels> = {
  error: stepChannels.real('the least output error so far', 'lower'),
  'quant/alpha': stepChannels.real(awqContract['quant/alpha'].description),
  'quant/error': stepChannels.real(awqContract['quant/error'].description, 'lower'),
  'quant/best': stepChannels.real(awqContract['quant/best'].description),
}

function awqRun(
  weight: TensorLike,
  inputs: TensorLike,
  options: AwqOptions,
): {
  readonly algorithm: Algorithm<AwqState, AwqPath>
  readonly finish: (s: AwqState) => AwqResult
  readonly points: number
} {
  const w = primalOf(asTensor(weight))
  const x = primalOf(asTensor(inputs))
  requireFinite('awq', 'weight', w)
  requireFinite('awq', 'calibration inputs', x)
  const cols = w.shape[1] ?? 0
  const bits = options.bits ?? 4
  const symmetric = options.symmetric ?? false
  const grid = options.gridSize ?? 20
  const xv = toFlat(x)
  const n = x.shape[0] ?? 1
  const meanAbs = Array.from({ length: cols }, (_, j) => {
    let s = 0
    for (let i = 0; i < n; i++) s += Math.abs(xv[i * cols + j] ?? 0)
    return s / n
  })
  const at = (alpha: number): AwqResult => {
    const raw = meanAbs.map((m) => Math.max(m, 1e-8) ** alpha)
    // Normalise as the reference implementation: s / sqrt(max s min s).
    const norm = Math.sqrt(maxOf(raw) * minOf(raw))
    const scales = raw.map((v) => v / norm)
    const q = scaledRtn(w, scales, bits, symmetric)
    return { ...q, alpha, scales, error: outputError(w, q.weight, x) }
  }
  const algorithm: Algorithm<AwqState, AwqPath> = {
    name: 'awq',
    config: { bits, symmetric, gridSize: grid },
    init: () => ({ g: 0, bestAlpha: -1, bestError: -1 }),
    step: (s, ctx) => {
      const tried = at(s.g / grid)
      const better = s.bestAlpha < 0 || tried.error < s.bestError
      const next: AwqState = better
        ? { g: s.g + 1, bestAlpha: tried.alpha, bestError: tried.error }
        : { ...s, g: s.g + 1 }
      ctx.log('quant/alpha', tried.alpha)
      ctx.log('quant/error', tried.error)
      ctx.log('quant/best', next.bestAlpha)
      return next
    },
    done: (s) => (s.g > grid ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `all ${grid + 1} exponents of the grid tried` : undefined),
    schema: withContract(
      traceChannels({ metrics: { error: { description: awqChannels.error.description, direction: 'lower' } } }),
      awqContract,
    ),
    observe: (s): ObservationOf<AwqChannels> => (s.bestAlpha < 0 ? {} : { metrics: { error: s.bestError } }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as AwqState,
  }
  return { algorithm, finish: (s) => at(s.bestAlpha), points: grid + 1 }
}

/**
 * AWQ (Lin et al. 2023) as a stepped algorithm: each step tries one exponent alpha on the grid in [0, 1], scaling the
 * weight's columns by s_j = mean|x_j|^alpha before round-to-nearest quantisation and dividing back, and keeps the
 * alpha with the smallest output error on the calibration inputs. The state (grid points tried, the best alpha and its
 * error) serialises; {@link awq} is this run to the end.
 *
 * @param weight - `[out, in]`.
 * @param inputs - Calibration inputs `[n, in]`.
 * @param options - Bits (4), symmetric (false), grid size (20).
 * @returns The algorithm, one step per grid point.
 * @throws OmaiError with code `value` when the weight or the inputs hold a NaN or an infinity.
 * @concept quantisation
 * @index algorithm AWQ activation-aware weight quantisation.
 * @example
 * ```ts
 * import { awqAlgorithm } from 'omai-engine/nn'
 * import { runAlgorithm } from 'omai-engine/trace'
 * runAlgorithm(awqAlgorithm([[0.5, -1], [2, 0.1]], [[1, 0], [0, 3]], { bits: 3, gridSize: 4 }), { maxSteps: 10 }).steps // => 5
 * ```
 */
export function awqAlgorithm(
  weight: TensorLike,
  inputs: TensorLike,
  options: AwqOptions = {},
): Algorithm<AwqState, keyof AwqChannels> {
  return awqRun(weight, inputs, options).algorithm
}

/**
 * AWQ (Lin et al. 2023): activation-aware weight quantisation. Input channels with large activations matter more, so
 * the weight's columns are scaled by s_j = mean|x_j|^alpha before round-to-nearest quantisation and divided back
 * after; alpha is chosen on a grid in [0, 1] to minimise the layer's output error on calibration inputs (alpha = 0 is
 * plain round-to-nearest, so AWQ is never worse on the calibration data). This is {@link awqAlgorithm} run to the end.
 *
 * @param weight - `[out, in]`.
 * @param inputs - Calibration inputs `[n, in]`.
 * @param options - Bits (4), symmetric (false), grid size.
 * @returns The quantised weight, codes, parameters, alpha, scales and error.
 * @throws OmaiError with code `value` when the weight or the inputs hold a NaN or an infinity.
 * @reference Lin, Tang, Tang, Yang, Dang and Han (2023), AWQ: activation-aware weight quantization for LLM compression
 *   and acceleration.
 * @example
 * ```ts
 * import { awq } from 'omai-engine/nn'
 * awq([[0.5, -1], [2, 0.1]], [[1, 0], [0, 3]], { bits: 3 }).scales.length // => 2
 * ```
 */
export function awq(weight: TensorLike, inputs: TensorLike, options: AwqOptions = {}): AwqResult {
  const { algorithm, finish, points } = awqRun(weight, inputs, options)
  return finish(runAlgorithm(algorithm, { maxSteps: points }).state)
}

/** Options of {@link quantiseModule}. */
export interface QuantiseModuleOptions {
  readonly bits?: number
  readonly symmetric?: boolean
  /** Per-output-channel scales (default true). */
  readonly perChannel?: boolean
  /** Which parameters to quantise (default: leaves named `weight` with at least two axes). */
  readonly filter?: (path: string, value: Value) => boolean
}

/** Result of {@link quantiseModule}. */
export interface QuantisedParams {
  /** The parameter tree with quantised (dequantised float) weights. */
  readonly params: Params
  /** The error of each quantised tensor, by path. */
  readonly report: Readonly<Record<string, QuantError>>
}

/**
 * Post-training round-to-nearest quantisation of a parameter tree: every Linear and convolution weight (by default) is
 * replaced by its quantised copy (per output channel by default); the rest is unchanged. Load the result with
 * `module.setParams` to evaluate the quantised model.
 *
 * @param params - The parameter tree (a module's `params`).
 * @param options - Bits (8), symmetric (true), per-channel (true), a filter.
 * @returns The quantised tree and an error report.
 * @concept quantisation
 * @example
 * ```ts
 * import { quantiseModule, Linear } from 'omai-engine/nn'
 * import { key } from 'omai-engine/random'
 * Object.keys(quantiseModule(new Linear(4, 2, { key: key(0) }).params, { bits: 4 }).report) // => ['weight']
 * ```
 */
export function quantiseModule(params: Params, options: QuantiseModuleOptions = {}): QuantisedParams {
  const filter =
    options.filter ??
    ((path: string, v: Value) => (path === 'weight' || path.endsWith('.weight')) && v.shape.length >= 2)
  const paths = treePaths(params)
  const { def } = treeFlatten(params)
  const report: Record<string, QuantError> = {}
  const leaves = Object.entries(paths).map(([path, v]) => {
    if (!filter(path, v)) return v
    const qp = quantParams(v, {
      bits: options.bits ?? 8,
      symmetric: options.symmetric ?? true,
      ...((options.perChannel ?? true) ? { axis: 0 } : {}),
    })
    const q = dequantise(quantise(v, qp), qp)
    report[path] = quantisationError(v, q)
    return reshape(q, v.shape)
  })
  return { params: treeUnflatten(def, leaves) as Params, report }
}
