/**
 * Normalisation layers as functions, torch.nn.functional style: batch, layer, RMS, group, instance and local response
 * normalisation, Lp normalisation along an axis, and the weight reparametrisations: weight normalisation (`w = g v /
 * ||v||`) and spectral normalisation, which divides a weight by its largest singular value estimated by power
 * iteration. Batch, layer, RMS, group and instance normalisation are each one fused primitive (`tensor/ops/normalise.ts`):
 * their values are the chains of operations they were written as, bit for bit, and their gradients are the closed forms.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  concat,
  div,
  matmul,
  maximum,
  mean,
  moveaxis,
  mul,
  type NormSpec,
  norm,
  normaliseFixedLanes,
  normaliseLanes,
  pow,
  promoteFloat,
  reshape,
  sizeOf,
  sliceAxis,
  sqrt,
  square,
  stopGradient,
  sub,
  sum,
  swapaxes,
  type TensorLike,
  type Value,
  zeros,
} from '../../tensor/index.ts'

const fl = (x: TensorLike): Value => promoteFloat(x)[0] as Value

/** `[1, C, 1, ...]` for a per-channel vector broadcast against `[B, C, *S]`. */
const channelShape = (v: Value, rank: number): Value => reshape(v, [1, -1, ...new Array<number>(rank - 2).fill(1)])

/** The scale and shift as the fused normalisation takes them (one entry per parameter, the input's dtype), or the chain of operations. */
interface Affine {
  readonly weight: Value | undefined
  readonly bias: Value | undefined
}

/** The scale and shift that are present, as the options of the fused normalisation take them. */
const presentAffine = (affine: Affine): { readonly weight?: Value; readonly bias?: Value } => ({
  ...(affine.weight === undefined ? {} : { weight: affine.weight }),
  ...(affine.bias === undefined ? {} : { bias: affine.bias }),
})

/**
 * Normalise the lanes of `x` and apply `weight` and `bias`: inside the fused primitive when each has `length` entries and the
 * input's dtype, else (a scale of another shape that broadcasts, another dtype) by the operations after it, as the chain did.
 * `stats` also returns the mean and variance of each lane.
 */
function normaliseAffine(
  x: Value,
  spec: NormSpec,
  affine: Affine,
  length: number,
  broadcast: (v: Value) => Value,
  stats = false,
): readonly Value[] {
  const fits = (t: Value | undefined): boolean => t === undefined || (sizeOf(t.shape) === length && t.dtype === x.dtype)
  if (fits(affine.weight) && fits(affine.bias)) {
    return normaliseLanes(x, spec, { ...presentAffine(affine), stats })
  }
  const [y, ...rest] = normaliseLanes(x, spec, { stats })
  let out = y as Value
  if (affine.weight !== undefined) out = mul(out, broadcast(affine.weight))
  if (affine.bias !== undefined) out = add(out, broadcast(affine.bias))
  return [out, ...rest]
}

const affineOf = (options: { readonly weight?: TensorLike; readonly bias?: TensorLike }): Affine => ({
  weight: options.weight === undefined ? undefined : fl(options.weight),
  bias: options.bias === undefined ? undefined : fl(options.bias),
})

/** The running averages after a batch: `(1 - f) running + f batch`, the variance term unbiased (as PyTorch); the batch statistics carry no gradient. */
function updatedRunning(
  mean_: Value,
  variance_: Value,
  count: number,
  runningMean: TensorLike,
  runningVar: TensorLike,
  momentum: number | null | undefined,
  numBatchesTracked: number | undefined,
): { readonly runningMean: Value; readonly runningVar: Value } {
  const f = momentum === null ? 1 / ((numBatchesTracked ?? 0) + 1) : (momentum ?? 0.1)
  const unbiased = mul(stopGradient(variance_), count / Math.max(count - 1, 1))
  return {
    runningMean: add(mul(fl(runningMean), 1 - f), mul(stopGradient(mean_), f)),
    runningVar: add(mul(fl(runningVar), 1 - f), mul(unbiased, f)),
  }
}

/** Options of {@link batchNorm}. */
export interface BatchNormOptions {
  /** Running mean `[C]` (absent: batch statistics are always used and none are returned). */
  readonly runningMean?: TensorLike
  /** Running variance `[C]`. */
  readonly runningVar?: TensorLike
  /** Scale `[C]`. */
  readonly weight?: TensorLike
  /** Shift `[C]`. */
  readonly bias?: TensorLike
  /** Normalise by batch statistics and update the running ones (default true). */
  readonly training?: boolean
  /** Weight of the new batch in the running averages (default 0.1); `null` is a cumulative average. */
  readonly momentum?: number | null
  /** Batches seen before this one (for the cumulative average). */
  readonly numBatchesTracked?: number
  readonly eps?: number
}

/** Result of {@link batchNorm}. */
export interface BatchNormResult {
  readonly output: Value
  /** The updated running mean (unchanged in evaluation; absent without running statistics). */
  readonly runningMean?: Value
  /** The updated running variance (updated with the unbiased batch variance, as PyTorch). */
  readonly runningVar?: Value
}

/**
 * Batch normalisation (torch.nn.functional.batch_norm, Ioffe and Szegedy 2015): normalise each channel (axis 1) by
 * its mean and variance over the batch and spatial axes, then scale and shift. In training the batch statistics are
 * used and the running averages are updated and returned (running_mean <- (1 - m) running_mean + m mean, the variance
 * term unbiased); in evaluation the running statistics are used.
 *
 * @param input - Input `[B, C, *S]`.
 * @param options - Running statistics, affine weight and bias, training flag, momentum and eps (1e-5).
 * @returns The output and the updated running statistics.
 * @concept batch-normalisation
 * @reference Ioffe and Szegedy (2015), Batch normalization: accelerating deep network training by reducing internal
 *   covariate shift.
 * @example
 * ```ts
 * import { batchNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(batchNorm([[1], [3]], { eps: 0 }).output) // => [[-1], [1]]
 * ```
 */
export function batchNorm(input: TensorLike, options: BatchNormOptions = {}): BatchNormResult {
  const x = fl(input)
  const rank = x.shape.length
  if (rank < 2) throw new OmaiError('shape', 'batchNorm: input must be [B, C, ...]')
  const eps = options.eps ?? 1e-5
  const hasRunning = options.runningMean !== undefined && options.runningVar !== undefined
  const training = options.training ?? true
  const affine = affineOf(options)
  const [batch = 0, channels = 0] = x.shape
  const inner = sizeOf(x.shape.slice(2))
  if (training || !hasRunning) {
    // A lane is one channel over the batch and spatial axes; the running averages need the batch statistics, so they come back
    // from the same pass.
    const spec: NormSpec = { layout: { kind: 'channels', groups: 1, outer: batch, channels, inner }, center: true, eps }
    const track = hasRunning && training
    const [y, m, v] = normaliseAffine(x, spec, affine, channels, (t) => channelShape(t, rank), track)
    if (!track) {
      return {
        output: y as Value,
        ...(hasRunning
          ? { runningMean: fl(options.runningMean as TensorLike), runningVar: fl(options.runningVar as TensorLike) }
          : {}),
      }
    }
    const updated = updatedRunning(
      reshape(m as Value, [channels]),
      reshape(v as Value, [channels]),
      batch * inner,
      options.runningMean as TensorLike,
      options.runningVar as TensorLike,
      options.momentum,
      options.numBatchesTracked,
    )
    return { output: y as Value, ...updated }
  }
  // Evaluation: the running statistics, one entry for each channel, in place of the batch's.
  const runningMean = fl(options.runningMean as TensorLike)
  const runningVar = fl(options.runningVar as TensorLike)
  const fits = (t: Value): boolean => sizeOf(t.shape) === channels && t.dtype === x.dtype
  if (fits(runningMean) && fits(runningVar)) {
    const spec: NormSpec = { layout: { kind: 'channels', groups: 1, outer: batch, channels, inner }, center: true, eps }
    const direct = [affine.weight, affine.bias].every((t) => t === undefined || fits(t))
    let y = normaliseFixedLanes(x, spec, runningMean, runningVar, direct ? presentAffine(affine) : {})
    if (!direct && affine.weight !== undefined) y = mul(y, channelShape(affine.weight, rank))
    if (!direct && affine.bias !== undefined) y = add(y, channelShape(affine.bias, rank))
    return { output: y, runningMean, runningVar }
  }
  let y = div(sub(x, channelShape(runningMean, rank)), sqrt(add(channelShape(runningVar, rank), eps)))
  if (affine.weight !== undefined) y = mul(y, channelShape(affine.weight, rank))
  if (affine.bias !== undefined) y = add(y, channelShape(affine.bias, rank))
  return { output: y, runningMean, runningVar }
}

/** Options of the affine normalisations. */
export interface AffineNormOptions {
  readonly weight?: TensorLike
  readonly bias?: TensorLike
  readonly eps?: number
}

const lastAxes = (x: Value, normalizedShape: number | readonly number[], name: string): number[] => {
  const shape = typeof normalizedShape === 'number' ? [normalizedShape] : normalizedShape
  const rank = x.shape.length
  if (shape.some((n, i) => x.shape[rank - shape.length + i] !== n))
    throw new OmaiError('shape', `${name}: input [${x.shape.join(', ')}] does not end in [${shape.join(', ')}]`)
  return shape.map((_, i) => rank - shape.length + i)
}

/**
 * Layer normalisation (torch.nn.functional.layer_norm, Ba et al. 2016): normalise over the trailing `normalizedShape`
 * axes of each example, then scale and shift elementwise.
 *
 * @param input - Input `[..., *normalizedShape]`.
 * @param normalizedShape - The trailing shape to normalise over.
 * @param options - Elementwise weight and bias of that shape, and eps (1e-5).
 * @returns The normalised input.
 * @concept layer-normalisation
 * @example
 * ```ts
 * import { layerNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(layerNorm([[1, 3]], 2, { eps: 0 })) // => [[-1, 1]]
 * ```
 */
export function layerNorm(
  input: TensorLike,
  normalizedShape: number | readonly number[],
  options: AffineNormOptions = {},
): Value {
  const x = fl(input)
  const axes = lastAxes(x, normalizedShape, 'layerNorm')
  const n = sizeOf(axes.map((a) => x.shape[a] ?? 1))
  const spec: NormSpec = {
    layout: { kind: 'rows', rows: n === 0 ? 0 : sizeOf(x.shape) / n, n, rps: 1, chunk: 1 },
    center: true,
    eps: options.eps ?? 1e-5,
  }
  return normaliseAffine(x, spec, affineOf(options), n, (t) => t)[0] as Value
}

/**
 * Root-mean-square normalisation (torch.nn.functional.rms_norm, Zhang and Sennrich 2019): divide by the root mean
 * square over the trailing axes (no centring), then scale. LLaMA's and T5's normalisation.
 *
 * @param input - Input `[..., *normalizedShape]`.
 * @param normalizedShape - The trailing shape to normalise over.
 * @param options - Elementwise weight and eps (default the float64 machine epsilon, as PyTorch).
 * @returns The normalised input.
 * @reference Zhang and Sennrich (2019), Root mean square layer normalization.
 * @example
 * ```ts
 * import { rmsNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(rmsNorm([[3, 4]], 2, { eps: 0 })).flat().map((v) => Math.round(v * 1e6) / 1e6) // => [0.848528, 1.131371]
 * ```
 */
export function rmsNorm(
  input: TensorLike,
  normalizedShape: number | readonly number[],
  options: Omit<AffineNormOptions, 'bias'> = {},
): Value {
  const x = fl(input)
  const axes = lastAxes(x, normalizedShape, 'rmsNorm')
  const n = sizeOf(axes.map((a) => x.shape[a] ?? 1))
  const spec: NormSpec = {
    layout: { kind: 'rows', rows: n === 0 ? 0 : sizeOf(x.shape) / n, n, rps: 1, chunk: 1 },
    center: false,
    eps: options.eps ?? Number.EPSILON,
  }
  return normaliseAffine(x, spec, affineOf(options), n, (t) => t)[0] as Value
}

/**
 * Group normalisation (torch.nn.functional.group_norm, Wu and He 2018): split the channels into groups and normalise
 * each group of each example over its channels and spatial axes, then scale and shift per channel.
 *
 * @param input - Input `[B, C, *S]`.
 * @param numGroups - The number of groups (dividing C).
 * @param options - Per-channel weight and bias, and eps (1e-5).
 * @returns The normalised input.
 * @reference Wu and He (2018), Group normalization.
 * @example
 * ```ts
 * import { groupNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(groupNorm([[[1], [3]]], 1, { eps: 0 })) // => [[[-1], [1]]]
 * ```
 */
export function groupNorm(input: TensorLike, numGroups: number, options: AffineNormOptions = {}): Value {
  const x = fl(input)
  const [b = 0, c = 0, ...spatial] = x.shape
  if (c % numGroups !== 0) throw new OmaiError('shape', `groupNorm: ${c} channels do not divide into ${numGroups}`)
  // A lane is a group of channels of one example: contiguous, with a scale and shift for each channel.
  const inner = sizeOf(spatial)
  const spec: NormSpec = {
    layout: {
      kind: 'rows',
      rows: b * numGroups,
      n: (c / numGroups) * inner,
      rps: numGroups,
      chunk: Math.max(inner, 1),
    },
    center: true,
    eps: options.eps ?? 1e-5,
  }
  return normaliseAffine(x, spec, affineOf(options), c, (t) => channelShape(t, x.shape.length))[0] as Value
}

/** Options of {@link instanceNorm}. */
export interface InstanceNormOptions extends AffineNormOptions {
  readonly runningMean?: TensorLike
  readonly runningVar?: TensorLike
  /** Normalise by each instance's own statistics (default true; false uses the running statistics). */
  readonly useInputStats?: boolean
  readonly momentum?: number
}

/**
 * Instance normalisation (torch.nn.functional.instance_norm, Ulyanov et al. 2016): normalise each channel of each
 * example over its spatial axes (style transfer). With running statistics, their update (averaged over the batch) is
 * returned as for batch normalisation.
 *
 * @param input - Input `[B, C, *S]`.
 * @param options - Per-channel weight and bias, eps (1e-5), and optional running statistics with momentum (0.1).
 * @returns The output and, when running statistics are given, their update.
 * @example
 * ```ts
 * import { instanceNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(instanceNorm([[[1, 3]]], { eps: 0 }).output) // => [[[-1, 1]]]
 * ```
 */
export function instanceNorm(input: TensorLike, options: InstanceNormOptions = {}): BatchNormResult {
  const x = fl(input)
  const [b = 0, c = 0, ...spatial] = x.shape
  const useInput = options.useInputStats ?? true
  const hasRunning = options.runningMean !== undefined && options.runningVar !== undefined
  if (!useInput) {
    if (!hasRunning) throw new OmaiError('value', 'instanceNorm: useInputStats false needs running statistics')
    return batchNorm(x, { ...options, training: false })
  }
  // An instance is a channel of an example: a lane of contiguous spatial values, with a scale and shift for each channel.
  const inner = sizeOf(spatial)
  const spec: NormSpec = {
    layout: { kind: 'rows', rows: b * c, n: inner, rps: c, chunk: Math.max(inner, 1) },
    center: true,
    eps: options.eps ?? 1e-5,
  }
  const [y, m, v] = normaliseAffine(x, spec, affineOf(options), c, (t) => channelShape(t, x.shape.length), hasRunning)
  if (!hasRunning) return { output: y as Value }
  // The running averages of every instance, as batch normalisation of the batch folded into the channels updates them, then
  // averaged over the batch.
  const tile = (t: TensorLike | undefined): Value =>
    reshape(
      concat(
        Array.from({ length: b }, () => fl(t as TensorLike)),
        0,
      ),
      [b * c],
    )
  const updated = updatedRunning(
    m as Value,
    v as Value,
    inner,
    tile(options.runningMean),
    tile(options.runningVar),
    options.momentum ?? 0.1,
    undefined,
  )
  return {
    output: y as Value,
    runningMean: mean(reshape(updated.runningMean, [b, c]), 0),
    runningVar: mean(reshape(updated.runningVar, [b, c]), 0),
  }
}

/**
 * Local response normalisation across channels (torch.nn.functional.local_response_norm, AlexNet): divide by
 * (k + alpha / size * sum of squares over `size` neighbouring channels)^beta.
 *
 * @param input - Input `[B, C, *S]`.
 * @param size - The number of neighbouring channels.
 * @param alpha - Scale (default 1e-4).
 * @param beta - Exponent (default 0.75).
 * @param k - Offset (default 1).
 * @returns The normalised input.
 * @example
 * ```ts
 * import { localResponseNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(localResponseNorm([[[0], [0]]], 2)) // => [[[0], [0]]]
 * ```
 */
export function localResponseNorm(input: TensorLike, size: number, alpha = 1e-4, beta = 0.75, k = 1): Value {
  const x = fl(input)
  const c = x.shape[1] ?? 0
  const sq = square(x)
  // Zero-pad the channel axis by floor(size / 2) before and (size - 1) / 2 after, then sum sliding windows.
  const before = Math.floor(size / 2)
  const after = Math.floor((size - 1) / 2)
  const zerosLike = (n: number): Value => zeros([x.shape[0] ?? 0, n, ...x.shape.slice(2)])
  const padded = concat(
    [zerosLike(before), sq, zerosLike(after)].filter((v) => (v.shape[1] ?? 0) > 0),
    1,
  )
  let total: Value = sliceAxis(padded, 1, 0, c)
  for (let j = 1; j < size; j++) total = add(total, sliceAxis(padded, 1, j, j + c))
  return div(x, pow(add(mul(total, alpha / size), k), beta))
}

/**
 * Lp-normalise along an axis (torch.nn.functional.normalize): x / max(||x||_p, eps).
 *
 * @param input - Input.
 * @param p - The norm's order (default 2).
 * @param axis - The axis (default 1).
 * @param eps - Floor of the norm (default 1e-12).
 * @returns The normalised input.
 * @example
 * ```ts
 * import { normalize } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(normalize([[3, 4]])) // => [[0.6, 0.8]]
 * ```
 */
export function normalize(input: TensorLike, p = 2, axis = 1, eps = 1e-12): Value {
  const x = fl(input)
  return div(x, maximum(norm(x, p, axis, true), eps))
}

/** All axes of a rank except one. */
const otherAxes = (rank: number, axis: number): number[] =>
  Array.from({ length: rank }, (_, i) => i).filter((i) => i !== (axis < 0 ? rank + axis : axis))

/**
 * Weight normalisation (torch.nn.utils.parametrizations.weight_norm, Salimans and Kingma 2016): w = g v / ||v||, the
 * norm taken over every axis except `axis` (one norm per output unit by default), so direction and length are learnt
 * separately.
 *
 * @param v - The direction parameter (the weight's shape).
 * @param g - The magnitude, with size 1 on every axis but `axis` (`[out, 1, ...]` by default).
 * @param axis - The axis kept (default 0; `null` for a single norm of the whole weight).
 * @returns The weight.
 * @reference Salimans and Kingma (2016), Weight normalization.
 * @example
 * ```ts
 * import { weightNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(weightNorm([[3, 4]], [[10]])) // => [[6, 8]]
 * ```
 */
export function weightNorm(v: TensorLike, g: TensorLike, axis: number | null = 0): Value {
  const vv = fl(v)
  const n = axis === null ? norm(reshape(vv, [-1]), 2) : sqrt(sum(square(vv), otherAxes(vv.shape.length, axis), true))
  return mul(fl(g), div(vv, n))
}

/** Options of {@link spectralNorm}. */
export interface SpectralNormOptions {
  /** Power iterations per call in training (default 1). */
  readonly nPowerIterations?: number
  readonly eps?: number
  /** The output axis of the weight (default 0; 1 for transposed convolutions). */
  readonly axis?: number
  /** Run the power iterations (default true); in evaluation the stored vectors are used as they are. */
  readonly training?: boolean
}

/** Result of {@link spectralNorm}. */
export interface SpectralNormResult {
  /** The weight divided by its estimated largest singular value. */
  readonly weight: Value
  /** The updated left singular vector estimate (a buffer). */
  readonly u: Value
  /** The updated right singular vector estimate (a buffer). */
  readonly v: Value
  /** The estimated spectral norm. */
  readonly sigma: Value
}

/**
 * Spectral normalisation (torch.nn.utils.parametrizations.spectral_norm, Miyato et al. 2018): divide the weight by an
 * estimate of its largest singular value from power iteration, with the vectors u and v kept as buffers between calls.
 * The weight is viewed as a matrix `[shape[axis], rest]`; the iterations do not carry gradients, and sigma = u^T W v
 * does.
 *
 * @param weight - The weight.
 * @param u - Left vector `[shape[axis]]`.
 * @param v - Right vector `[rest]`.
 * @param options - Iterations, eps (1e-12), axis and training flag.
 * @returns The normalised weight, the updated vectors and sigma.
 * @reference Miyato, Kataoka, Koyama and Yoshida (2018), Spectral normalization for generative adversarial networks.
 * @example
 * ```ts
 * import { spectralNorm } from 'omai-engine/nn'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(spectralNorm([[2, 0], [0, 1]], [1, 0], [1, 0]).sigma) // => 2
 * ```
 */
export function spectralNorm(
  weight: TensorLike,
  u: TensorLike,
  v: TensorLike,
  options: SpectralNormOptions = {},
): SpectralNormResult {
  const w = fl(weight)
  const axis = options.axis ?? 0
  const eps = options.eps ?? 1e-12
  const moved = axis === 0 ? w : moveaxis(w, axis, 0)
  const mat = reshape(moved, [moved.shape[0] ?? 0, -1])
  const matConst = stopGradient(mat)
  const unit = (x: Value): Value => div(x, maximum(norm(x, 2), eps))
  let uu = fl(u)
  let vv = fl(v)
  if (options.training ?? true) {
    for (let i = 0; i < (options.nPowerIterations ?? 1); i++) {
      vv = unit(reshape(matmul(swapaxes(matConst, 0, 1), reshape(uu, [-1, 1])), [-1]))
      uu = unit(reshape(matmul(matConst, reshape(vv, [-1, 1])), [-1]))
    }
    uu = stopGradient(uu)
    vv = stopGradient(vv)
  }
  const sigma = sum(mul(uu, reshape(matmul(mat, reshape(vv, [-1, 1])), [-1])))
  return { weight: div(w, sigma), u: uu, v: vv, sigma }
}
