/**
 * ROCKET features (Dempster, Petitjean and Webb, 2020): many convolution kernels with random lengths, weights, biases,
 * dilations and paddings, none of them learnt, and of each kernel's output two numbers, the proportion of positive
 * values and the largest one. A linear classifier on these features is fast and hard to beat.
 */

import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import {
  type DirectValue,
  type FittedFacts,
  type ObservableDirectEstimator,
  observableEstimator,
  type TransformerAnswers,
  type Verbs,
} from '../estimator/index.ts'
import { checkOptions } from '../estimator/options.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { bool, dict, int } from '../space/index.ts'
import {
  add,
  arange,
  argmax,
  asTensor,
  cast,
  concat,
  div,
  expandDims,
  greater,
  item,
  matmul,
  max,
  mean,
  mul,
  reshape,
  sizeOf,
  sqrt,
  square,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type ChannelTable, onceChannel, valueTypes } from '../trace/index.ts'
import { seriesList } from './_series-list.ts'

/** One random convolution kernel. */
export type RocketKernel = {
  /** Its weights, of length 7, 9 or 11 and mean zero. */
  readonly weights: number[]
  readonly bias: number
  /** The step between the samples it reads. */
  readonly dilation: number
  /** The zeros taken to lie before and after the series. */
  readonly padding: number
}

const LENGTHS = [7, 9, 11] as const

/**
 * Draw random kernels for series of a given length, as ROCKET does: length 7, 9 or 11; standard normal weights with
 * their mean taken off; a uniform bias in [-1, 1]; a dilation on an exponential scale up to the one that spans the
 * series; and padding half the time (always, where the series is too short for the kernel without it).
 *
 * @param length - The length of the series.
 * @param options - `kernels` (default 500) and the `key` they are drawn from.
 * @returns The kernels.
 * @index function Draw the random convolution kernels of ROCKET.
 * @example
 * ```ts
 * import { key } from 'omai-engine/random'
 * import { rocketKernels } from 'omai-engine/timeseries'
 * const kernels = rocketKernels(100, { kernels: 50, key: key(0) })
 * kernels.every((k) => [7, 9, 11].includes(k.weights.length) && (k.weights.length - 1) * k.dilation < 100) // => true
 * ```
 */
export function rocketKernels(
  length: number,
  options: { readonly kernels?: number; readonly key: Key },
): RocketKernel[] {
  const count = options.kernels ?? 500
  if (!(Number.isInteger(length) && length >= 1)) throw new OmaiError('value', 'rocketKernels: an empty series')
  if (!(Number.isInteger(count) && count >= 1))
    throw new OmaiError('value', 'rocketKernels: the kernels must be a positive whole number')
  return toFlat(arange(count)).map((i) => {
    const own = foldIn(options.key, i)
    const [a = 0, b = 0, c = 0, d = 0] = toFlat(uniform(foldIn(own, 0), [4]))
    const size = LENGTHS[Math.floor(a * LENGTHS.length)] ?? 7
    const drawn = toFlat(normal(foldIn(own, 1), [size]))
    const mean = drawn.reduce((s, v) => s + v, 0) / size
    const span = Math.max(0, Math.log2((length - 1) / (size - 1)))
    const dilation = Math.floor(2 ** (c * span))
    const half = ((size - 1) * dilation) / 2
    const padding = d < 0.5 || length - (size - 1) * dilation < 1 ? half : 0
    return { weights: drawn.map((v) => v - mean), bias: 2 * b - 1, dilation, padding }
  })
}

/** A series to mean 0 and variance 1 (a constant one to 0). */
function standardised(series: Value): Value {
  const sd = item(sqrt(mean(square(sub(series, mean(series))))))
  return div(sub(series, mean(series)), sd > 0 ? sd : 1)
}

/** The output of a kernel along a series, from the first window to the last. */
function convolve(series: Value, kernel: RocketKernel): Value {
  const { weights, bias, dilation, padding } = kernel
  const length = sizeOf(series.shape)
  const size = weights.length
  const n = Math.max(1, length + 2 * padding - (size - 1) * dilation)
  // The series with the zeros of the padding before it and as many after as the last window reaches.
  const after = Math.max(0, n - 1 + (size - 1) * dilation - padding - length + 1)
  const extended = concat([zeros([padding]), series, zeros([after])])
  const windows = take(extended, add(expandDims(arange(n), 1), mul(arange(size), dilation)))
  return add(matmul(windows, asTensor(weights, 'float64')), bias)
}

/** The options of {@link rocketTransform}. */
export interface RocketTransformOptions {
  /** Whether to standardise each series first (default true). */
  readonly normalise?: boolean
}

/** The ROCKET features of a set of series. */
export interface RocketFeatures {
  /** `[series, 2 * kernels]`: for each kernel the proportion of positive values, then the maximum. */
  readonly features: Tensor<'float64'>
  /** `[series, kernels]`: the proportion of positive values. */
  readonly ppv: Tensor<'float64'>
  /** `[series, kernels]`: the largest output. */
  readonly max: Tensor<'float64'>
  /** `[series, kernels]`: the time at the middle of the window that gave the maximum. */
  readonly maxAt: Tensor<'float64'>
}

/**
 * The ROCKET features of series under given kernels.
 *
 * @param x - Series: the rows of a matrix, or a list of any lengths.
 * @param kernels - The kernels, as {@link rocketKernels} draws them.
 * @param options - Whether to standardise.
 * @returns The features, and per kernel where its maximum was.
 * @index function ROCKET features of series under given kernels.
 * @example
 * ```ts
 * import { rocketTransform } from 'omai-engine/timeseries'
 * import { toFlat } from 'omai-engine/tensor'
 * // A kernel that answers a step up: it is largest where the step is.
 * const kernel = { weights: [-1, -1, -1, 0, 1, 1, 1], bias: 0, dilation: 1, padding: 0 }
 * const { max, maxAt } = rocketTransform([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], [kernel], { normalise: false })
 * const found = [toFlat(max), toFlat(maxAt)]
 * found // => [[3], [5]]
 * ```
 */
export function rocketTransform(
  x: unknown,
  kernels: readonly RocketKernel[],
  options: RocketTransformOptions = {},
): RocketFeatures {
  const series = seriesList(x, 'rocketTransform').map((s) => {
    const values = asTensor(s, 'float64')
    return (options.normalise ?? true) ? standardised(values) : values
  })
  // For each series and kernel: the share of positive outputs, the largest, and the time at the middle of its window.
  const found = series.map((s) =>
    kernels.map((kernel) => {
      const out = convolve(s, kernel)
      const best = item(argmax(out))
      return {
        ppv: item(mean(cast(greater(out, 0), 'float64'))),
        max: item(max(out)),
        maxAt: best - kernel.padding + ((kernel.weights.length - 1) * kernel.dilation) / 2,
      }
    }),
  )
  const matrix = (pick: (f: { ppv: number; max: number; maxAt: number }) => number): Tensor<'float64'> =>
    asTensor(
      found.map((row) => row.map(pick)),
      'float64',
    ) as Tensor<'float64'>
  const ppv = matrix((f) => f.ppv)
  const peak = matrix((f) => f.max)
  return {
    features: reshape(stack([ppv, peak], 2), [series.length, 2 * kernels.length]) as Tensor<'float64'>,
    ppv,
    max: peak,
    maxAt: matrix((f) => f.maxAt),
  }
}

/** The hyperparameters of {@link rocket}. */
export interface RocketHyper {
  /** The number of kernels: twice as many features. */
  readonly nKernels: number
  /** Whether to standardise each series first. */
  readonly normalise: boolean
}

/** What a fitted {@link rocket} holds: its kernels and the length they were drawn for. */
export type RocketParams = {
  readonly kernels: RocketKernel[]
  readonly length: number
}

/** What the fit of {@link rocket} can report: the kernels it drew. */
export interface RocketFitChannels {
  readonly 'kernel/lengths': Tensor<'int32'>
  readonly 'kernel/dilations': Tensor<'int32'>
  readonly 'kernel/biases': Tensor<'float64'>
  readonly 'kernel/paddings': Tensor<'int32'>
}

/** What a query of {@link rocket} can report. */
export interface RocketPredictChannels {
  readonly 'query/ppv': Tensor<'float64'>
  readonly 'query/max': Tensor<'float64'>
  readonly 'query/maxAt': Tensor<'float64'>
}

const FIT: ChannelTable<RocketFitChannels> = {
  'kernel/lengths': onceChannel('the number of weights of each kernel', valueTypes.int32(['kernels'])),
  'kernel/dilations': onceChannel('the dilation of each kernel', valueTypes.int32(['kernels'])),
  'kernel/biases': onceChannel('the bias of each kernel', valueTypes.float64(['kernels'])),
  'kernel/paddings': onceChannel('the padding of each kernel', valueTypes.int32(['kernels'])),
}

/**
 * The predict channels of {@link rocket}: per series and kernel, the two features and where the maximum was.
 *
 * @example
 * ```ts
 * import { ROCKET_CHANNELS } from 'omai-engine/timeseries'
 * Object.keys(ROCKET_CHANNELS) // => ['query/ppv', 'query/max', 'query/maxAt']
 * ```
 */
export const ROCKET_CHANNELS: ChannelTable<RocketPredictChannels> = {
  'query/ppv': onceChannel(
    'the proportion of positive values of each kernel on each series',
    valueTypes.float64(['queries', 'kernels']),
  ),
  'query/max': onceChannel(
    'the largest output of each kernel on each series',
    valueTypes.float64(['queries', 'kernels']),
  ),
  'query/maxAt': onceChannel(
    'the time of the largest output of each kernel on each series',
    valueTypes.float64(['queries', 'kernels']),
  ),
}

/** What a fitted {@link rocket} does. */
export interface RocketVerbs extends Verbs, FittedFacts {
  /** The features `[series, 2 * kernels]`. */
  transform(x: TensorLike): Tensor
  /** The output of one kernel along each series. */
  activations(x: TensorLike, kernel: number): number[][]
  /** The kernels drawn. */
  readonly kernels: RocketKernel[]
  /** The names of the features. */
  featureNamesOut(): string[]
  /** The length of series the kernels were drawn for. */
  readonly nFeaturesIn: number
}

/** The type of {@link rocket}. */
export type Rocket = ObservableDirectEstimator<
  RocketHyper,
  DirectValue<RocketParams, RocketVerbs>,
  TransformerAnswers,
  RocketFitChannels,
  RocketPredictChannels
>

/**
 * ROCKET as a transformer: `fit` draws the kernels for the length of the series (from the fit's key), and
 * `transform` gives two features a kernel, to put before a linear classifier.
 *
 * @param hyper - The number of kernels (default 500) and whether to standardise each series (default true).
 * @returns The estimator: `fit({ x })` with one series a row.
 * @index estimator ROCKET random convolution features of time series.
 * @example
 * ```ts
 * import { rocket } from 'omai-engine/timeseries'
 * const x = [[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]]
 * const fitted = rocket({ nKernels: 20 }).fit({ x })
 * fitted.transform(x).shape // => [2, 40]
 * ```
 */
export function rocket(hyper: Partial<RocketHyper> = {}): Rocket {
  checkOptions('timeseries/rocket', hyper, { nKernels: 'number', normalise: 'boolean' })
  const who = 'rocket'
  const defaults: RocketHyper = { nKernels: 500, normalise: true }
  return observableEstimator<
    RocketHyper,
    RocketParams,
    RocketVerbs,
    TransformerAnswers,
    RocketFitChannels,
    RocketPredictChannels
  >(
    {
      name: 'timeseries/rocket',
      kind: 'transformer',
      defaults,
      hyperSpace: (h) =>
        dict({
          nKernels: int(1, Math.max(2000, h.nKernels), { default: h.nKernels, label: 'kernels' }),
          normalise: bool({ default: h.normalise, label: 'standardise each series' }),
        }),
      channels: { fit: FIT, predict: ROCKET_CHANNELS },
      fit: (data, h, options, report) => {
        const length = Math.max(...seriesList(data.x, who).map((s) => s.length))
        const kernels = rocketKernels(length, { kernels: h.nKernels, key: resolveKey(options, 'rocket') })
        const int32 = (values: number[]): Tensor<'int32'> => asTensor(values, 'int32') as Tensor<'int32'>
        const at = report.at(0)
        at('kernel/lengths', () => int32(kernels.map((k) => k.weights.length)))
        at('kernel/dilations', () => int32(kernels.map((k) => k.dilation)))
        at('kernel/paddings', () => int32(kernels.map((k) => k.padding)))
        at(
          'kernel/biases',
          () =>
            asTensor(
              kernels.map((k) => k.bias),
              'float64',
            ) as Tensor<'float64'>,
        )
        return { kernels, length }
      },
      chain: (p, h) => (x, step) => {
        const found = step('rocket', () => rocketTransform(x, p.kernels, { normalise: h.normalise }))
        return {
          answers: { transformed: step('transformed', (): Tensor => found().features) },
          channels: {
            'query/ppv': step('query/ppv', () => found().ppv),
            'query/max': step('query/max', () => found().max),
            'query/maxAt': step('query/maxAt', () => found().maxAt),
          },
        }
      },
      verbs: (p, h, chain) => ({
        transform: (x) => chain(x).answers.transformed(),
        activations: (x, kernel) => {
          const k = p.kernels[kernel]
          if (k === undefined) throw new OmaiError('value', `rocket: there is no kernel ${kernel}`)
          return seriesList(x, who).map((s) => {
            const values = asTensor(s, 'float64')
            return toFlat(convolve(h.normalise ? standardised(values) : values, k))
          })
        },
        kernels: p.kernels,
        featureNamesOut: () => p.kernels.flatMap((_, k) => [`kernel${k}_ppv`, `kernel${k}_max`]),
        nFeaturesIn: p.length,
      }),
    },
    { ...defaults, ...hyper },
  )
}
