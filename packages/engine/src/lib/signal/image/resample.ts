/**
 * Resampling with a filter, Pillow's way and OpenCV's: an output pixel is a weighted sum of the input pixels under a
 * kernel centred on it, and when the image shrinks the kernel widens with it, so detail that the smaller image cannot
 * hold is averaged away rather than aliased. Area resampling (OpenCV's `INTER_AREA`) weighs each input pixel by how much
 * of it the output pixel covers. `resize` (scikit-image) and `nn.functional.interpolate` (torch) keep their own
 * conventions.
 */

import { OmaiError } from '../../base/index.ts'
import {
  abs,
  add,
  arange,
  clip,
  cos,
  div,
  equal,
  floor,
  greater,
  greaterEqual,
  less,
  lessEqual,
  logicalAnd,
  matmul,
  maximum,
  minimum,
  mul,
  primalOf,
  promoteFloat,
  reshape,
  sin,
  sliceAxis,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  transpose,
  type Value,
  where,
} from '../../tensor/index.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** A resampling kernel: its half-width in input pixels at full size, and its weight at a distance. */
export interface ResampleFilter {
  readonly support: number
  weight(distance: Value): Value
}

const sinc = (x: Value): Value => {
  const zero = equal(x, 0)
  const t = where(zero, 1, mul(x, Math.PI))
  return where(zero, 1, div(sin(t), t))
}

/** Keys's cubic with a = -1/2 (Catmull-Rom), Pillow's bicubic. */
function cubic(distance: Value): Value {
  const d = abs(distance)
  const near = add(mul(sub(mul(1.5, d), 2.5), mul(d, d)), 1)
  const far = mul(sub(mul(add(mul(sub(d, 5), d), 8), d), 4), -0.5)
  return where(less(d, 1), near, where(less(d, 2), far, 0))
}

/**
 * The kernels of {@link resample}, Pillow's: `box` (nearest pixels averaged), `bilinear` (a triangle), `hamming` (a
 * windowed sinc, sharper than bilinear at the same width), `bicubic` (Catmull-Rom) and `lanczos` (a sinc windowed by a
 * sinc, three lobes).
 *
 * @concept resampling
 * @index table The resampling kernels of an image resize.
 * @example
 * ```ts
 * import { image } from 'omai-engine/signal'
 * Object.keys(image.resampleFilters) // => ['box', 'bilinear', 'hamming', 'bicubic', 'lanczos']
 * ```
 */
export const resampleFilters: Readonly<Record<'box' | 'bilinear' | 'hamming' | 'bicubic' | 'lanczos', ResampleFilter>> =
  {
    box: { support: 0.5, weight: (x) => where(logicalAnd(greater(x, -0.5), lessEqual(x, 0.5)), 1, 0) },
    bilinear: { support: 1, weight: (x) => maximum(sub(1, abs(x)), 0) },
    hamming: {
      support: 1,
      weight: (x) => where(less(abs(x), 1), mul(sinc(x), add(0.54, mul(0.46, cos(mul(x, Math.PI))))), 0),
    },
    bicubic: { support: 2, weight: cubic },
    lanczos: {
      support: 3,
      weight: (x) => where(logicalAnd(greaterEqual(x, -3), less(x, 3)), mul(sinc(x), sinc(div(x, 3))), 0),
    },
  }

/** The names {@link resample} takes: a kernel of {@link resampleFilters}, `nearest` or `area`. */
export type ResampleMethod = keyof typeof resampleFilters | 'nearest' | 'area'

/** Options of {@link resampleWeights}. */
export interface ResampleWeightsOptions {
  /** The kernel (default 'bicubic'). */
  readonly method?: ResampleMethod
  /** The stretch `[from, to]` of the input to resample, in continuous pixel coordinates (default all of it). */
  readonly range?: readonly [number, number]
}

/**
 * The weights {@link resample} applies along one axis: row `o` holds the share each input pixel has in output pixel `o`.
 * A resize is one such matrix on each axis, so this shows what a method keeps and what it mixes; a negative weight is
 * what sharpens (and overshoots) in bicubic and lanczos.
 *
 * @param size - Input pixels along the axis.
 * @param out - Output pixels.
 * @param options - The method and the stretch of the input.
 * @returns `[out, size]`, every row summing to one.
 * @throws OmaiError with code `value` for sizes that are not positive whole numbers, an empty stretch or an unknown method.
 * @concept resampling
 * @index function The weight matrix of a resize along one axis.
 * @example
 * ```ts
 * import { image } from 'omai-engine/signal'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(image.resampleWeights(4, 2, { method: 'area' })) // => [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]]
 * ```
 */
export function resampleWeights(size: number, out: number, options: ResampleWeightsOptions = {}): Tensor {
  if (!(Number.isInteger(size) && Number.isInteger(out) && size > 0 && out > 0))
    throw new OmaiError('value', `resampleWeights: sizes must be positive whole numbers, got ${size} to ${out}`)
  const [from, to] = options.range ?? [0, size]
  if (!(from >= 0 && to <= size && to > from))
    throw new OmaiError('value', 'resampleWeights: the range must be a part of the axis with some length')
  const method = options.method ?? 'bicubic'
  if (method !== 'nearest' && method !== 'area' && !Object.hasOwn(resampleFilters, method))
    throw new OmaiError('value', `resampleWeights: no method ${String(method)}`)
  const scale = (to - from) / out
  const index = arange(size)
  const at = reshape(arange(out), [out, 1])
  if (method === 'nearest') {
    const source = clip(floor(add(from, mul(add(at, 0.5), scale))), 0, size - 1)
    return concrete(where(equal(index, source), 1, 0))
  }
  let weights: Value
  if (method === 'area') {
    // The share of the output pixel [o s, (o + 1) s] that falls on each input pixel [i, i + 1].
    const start = add(from, mul(at, scale))
    weights = maximum(sub(minimum(add(index, 1), add(start, scale)), maximum(index, start)), 0)
  } else {
    const filter = resampleFilters[method]
    const stretch = Math.max(scale, 1)
    const support = filter.support * stretch
    const centre = add(from, mul(add(at, 0.5), scale))
    // Pillow's window: whole pixels from floor(centre - support + 1/2), floor(centre + support + 1/2) not included.
    const inside = logicalAnd(
      greaterEqual(index, floor(add(sub(centre, support), 0.5))),
      less(index, floor(add(add(centre, support), 0.5))),
    )
    weights = where(inside, filter.weight(div(sub(add(index, 0.5), centre), stretch)), 0)
  }
  const total = sum(weights, 1, true)
  return concrete(div(weights, where(equal(total, 0), 1, total)))
}

/** Options of {@link resample}. */
export interface ResampleOptions {
  /** The kernel (default 'bicubic', Pillow's choice when resizing). */
  readonly method?: ResampleMethod
  /** The part of the input to resample, `[x0, y0, x1, y1]` in continuous pixel coordinates (default all of it). */
  readonly box?: readonly [number, number, number, number]
}

/**
 * Resize an image with a filter (Pillow's `Image.resize`, and OpenCV's `INTER_AREA` as `area`). Pixel `i` covers
 * `[i, i + 1]`; the kernel widens by the shrink factor, so shrinking is antialiased. Values are not clipped: bicubic and
 * lanczos overshoot at edges.
 *
 * @param x - Image `[h, w]` or `[h, w, c]`.
 * @param size - The output `[height, width]`.
 * @param options - The method and the part of the input to resample.
 * @returns The resized image, with the input's rank.
 * @throws OmaiError with code `shape` for a wrong rank, `value` for an empty size or box or an unknown method.
 * @concept resampling
 * @index function Resize an image with an antialiasing filter or by area.
 * @example
 * ```ts
 * import { image } from 'omai-engine/signal'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(image.resample([[1, 3], [5, 7]], [1, 1], { method: 'area' })) // => [[4]]
 * toArray(image.resample([[0, 4]], [1, 4], { method: 'bilinear' })) // => [[0, 1, 3, 4]]
 * ```
 */
export function resample(x: TensorLike, size: readonly [number, number], options: ResampleOptions = {}): Tensor {
  const image = concrete((promoteFloat(x) as [Value])[0])
  const rank = image.shape.length
  if (rank !== 2 && rank !== 3) throw new OmaiError('shape', 'resample: images are [h, w] or [h, w, c]')
  const [h = 0, w = 0, c = 1] = image.shape
  const [oh, ow] = size
  if (!(Number.isInteger(oh) && Number.isInteger(ow) && oh > 0 && ow > 0 && h > 0 && w > 0))
    throw new OmaiError('value', `resample: sizes must be positive whole numbers, got ${h} by ${w} to ${oh} by ${ow}`)
  const [x0, y0, x1, y1] = options.box ?? [0, 0, w, h]
  if (!(x0 >= 0 && y0 >= 0 && x1 <= w && y1 <= h && x1 > x0 && y1 > y0))
    throw new OmaiError('value', 'resample: the box must be a part of the image with some area')
  const method = options.method ?? 'bicubic'
  const down = resampleWeights(h, oh, { method, range: [y0, y1] })
  const across = transpose(resampleWeights(w, ow, { method, range: [x0, x1] }))
  const plane = (p: Value): Value => matmul(matmul(down, p), across)
  if (rank === 2) return concrete(plane(image))
  return concrete(
    stack(
      Array.from({ length: c }, (_, k) => plane(reshape(sliceAxis(image, 2, k, k + 1), [h, w]))),
      2,
    ),
  )
}
