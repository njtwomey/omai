/**
 * Linear convolution and cross-correlation of arrays, numpy and scipy.signal style: 1-D `convolve` and
 * `correlate` (differentiable in both inputs) with full, same and valid output modes, by a direct loop or by FFT with
 * scipy's `method` choice (`'auto'` picks by a cost model measured here), the lags of a cross-correlation, and FFT-based
 * and overlap-add convolution for long signals.
 */

import { OmaiError } from '../../base/index.ts'
import {
  add,
  allocate,
  arg,
  batchRows,
  bind1,
  cast,
  cMul,
  definePrimitive,
  flip,
  type MaybeZero,
  type Primitive,
  pad,
  promoteFloat,
  sizeOf,
  sliceAxis,
  sumToShape,
  type TensorLike,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { fftn, ifftn } from '../fourier/fft.ts'
import { nextFastLen } from '../fourier/helpers.ts'

/** Output extent of a convolution: the full overlap, the size of the first input, or only complete overlaps. */
export type ConvolutionMode = 'full' | 'same' | 'valid'

function vector(x: TensorLike, name: string): Value {
  const [v] = promoteFloat(x) as [Value]
  if (v.shape.length !== 1 || (v.shape[0] ?? 0) === 0)
    throw new OmaiError('shape', `${name}: inputs must be non-empty 1-D arrays`)
  return v
}

/**
 * The slice `[start, stop)` of the full convolution of inputs of lengths `n1` and `n2` that a mode returns (numpy's
 * convention, centred like scipy's _centered: `same` is the larger input's length).
 *
 * @param n1 - Length of the first input.
 * @param n2 - Length of the second input.
 * @param mode - full, same or valid.
 * @returns The start and stop of the slice.
 * @example
 * ```ts
 * import { convolutionRange } from 'omai-engine/numerics/convolution'
 * convolutionRange(5, 3, 'same') // => [1, 6]
 * ```
 */
export function convolutionRange(n1: number, n2: number, mode: ConvolutionMode): [number, number] {
  const full = n1 + n2 - 1
  if (mode === 'full') return [0, full]
  if (mode === 'same') {
    const size = Math.max(n1, n2)
    const start = Math.floor((full - size) / 2)
    return [start, start + size]
  }
  const size = Math.max(n1, n2) - Math.min(n1, n2) + 1
  const start = Math.min(n1, n2) - 1
  return [start, start + size]
}

/** The slice `[start, stop)` of the full linear convolution of two vectors, by a direct loop. */
interface ConvolveParams {
  readonly start: number
  readonly stop: number
}

/**
 * The direct convolution y_t = sum_i x_i k_(t - i) for t in `[start, stop)`, with i ascending (the order of the
 * matrix product of sliding windows this replaced, so the results are bit-identical). Time O(n m), memory O(n + m). Linear in each input, so its derivative rules are
 * convolutions of the same kind: the cotangent is embedded in the full-length output and correlated with the other input.
 * For the batch rule, an input may carry leading axes (a stack of rows, each convolved as one vector); the other then
 * has the same leading axes or none (one vector for every row).
 */
const convolvePrimitive: Primitive<ConvolveParams> = definePrimitive<ConvolveParams>({
  name: 'convolve',
  abstractEval: (xs, { start, stop }) => [{ shape: [...leadOf(xs), stop - start], dtype: arg(xs, 0).dtype }],
  impl: ([x, k], { start, stop }) => {
    const xt = x as NonNullable<typeof x>
    const kt = k as NonNullable<typeof k>
    const xd = xt.data
    const kd = kt.data
    const n = xt.shape[xt.shape.length - 1] ?? 0
    const m = kt.shape[kt.shape.length - 1] ?? 0
    const len = stop - start
    const lead = leadOf([xt, kt])
    const rows = sizeOf(lead)
    const xs = xt.shape.length > 1 ? n : 0
    const ks = kt.shape.length > 1 ? m : 0
    const out = allocate(xt.dtype, rows * len)
    for (let r = 0; r < rows; r++) {
      const xo = r * xs
      const ko = r * ks
      const oo = r * len - start
      for (let t = start; t < stop; t++) {
        let s = 0
        const lo = Math.max(0, t - m + 1)
        const hi = Math.min(n - 1, t)
        for (let i = lo; i <= hi; i++) s += (xd[xo + i] ?? 0) * (kd[ko + t - i] ?? 0)
        out[oo + t] = s
      }
    }
    return [xt.backend.wrap(xt.dtype, [...lead, len], out)]
  },
  jvp: ([x, k], [tx, tk], p) => [
    sumOf(
      tx === null || tx === undefined ? null : bind1(convolvePrimitive, [tx, k as Value], p),
      tk === null || tk === undefined ? null : bind1(convolvePrimitive, [x as Value, tk], p),
    ),
  ],
  // With g embedded at [start, stop) of the full output, dx_i = sum_t g_t k_(t - i) and dk_j = sum_t g_t x_(t - j):
  // full convolutions of g with the reversed other input, cropped. An input nothing tracked depends on (`needs`) gets none.
  // A vector shared by every row gets the sum of the rows' cotangents.
  vjp: ([g], [x, k], { start, stop }, _outs, needs) => {
    if (g === null || g === undefined) return [null, null]
    const xv = x as Value
    const kv = k as Value
    const last = g.shape.length - 1
    const n = xv.shape[xv.shape.length - 1] ?? 0
    const m = kv.shape[kv.shape.length - 1] ?? 0
    const widths = g.shape.map((_, a): [number, number] => (a === last ? [start, n + m - 1 - stop] : [0, 0]))
    const embedded = pad(g, widths)
    const back = (other: Value, params: ConvolveParams, shape: readonly number[]): Value =>
      sumToShape(bind1(convolvePrimitive, [embedded, flip(other, other.shape.length - 1)], params), shape)
    return [
      needs?.[0] === false ? null : back(kv, { start: m - 1, stop: m - 1 + n }, xv.shape),
      needs?.[1] === false ? null : back(xv, { start: n - 1, stop: n - 1 + m }, kv.shape),
    ]
  },
  // The rows of a batch are independent convolutions; a vector shared by the examples stays one vector.
  batch: (xs, ds, p, size) => ({ outputs: [bind1(convolvePrimitive, batchRows(xs, ds, size), p)], dims: [0] }),
})

// The leading (row) axes of a batched call: those of whichever input has any.
function leadOf(xs: readonly { readonly shape: readonly number[] }[]): number[] {
  const withLead = xs.find((x) => x.shape.length > 1)
  return withLead === undefined ? [] : withLead.shape.slice(0, -1)
}

function sumOf(a: MaybeZero, b: MaybeZero): MaybeZero {
  return a === null ? b : b === null ? a : add(a, b)
}

/** How the 1-D convolutions are computed: the direct loop, the FFT, or whichever {@link chooseConvolutionMethod} judges cheaper. */
export type ConvolutionMethod = 'direct' | 'fft' | 'auto'

/** The multiply-adds of the direct loop for the outputs `[start, stop)` of a convolution of lengths `n` and `m`. */
function directMultiplyAdds(n: number, m: number, start: number, stop: number): number {
  // The sum over t < T of the overlap of the two inputs at output t, which is min(n, t + 1) - max(0, t - m + 1).
  const upTo = (t: number): number => {
    const rising = t <= n ? (t * (t + 1)) / 2 : (n * (n + 1)) / 2 + n * (t - n)
    const falling = t <= m ? 0 : ((t - m) * (t - m + 1)) / 2
    return rising - falling
  }
  return upTo(stop) - upTo(start)
}

/**
 * The cheaper way to convolve inputs of lengths `n1` and `n2` (scipy.signal.choose_conv_method, with the costs measured
 * here): the direct loop costs about 1.3 ns a multiply-add and 6 ns an output, only for the outputs the mode keeps; the FFT
 * costs about 100 ns a sample of the padded length (`nextFastLen(n1 + n2 - 1)`) and 5 us, whatever the mode. The FFT is
 * chosen when the loop would take 1.25 times as long: at about 100 multiply-adds an output sample, which is a shorter
 * input of about 100 taps against a long signal (the full output of two inputs of 256 samples is already FFT's).
 *
 * @param n1 - Length of the first input.
 * @param n2 - Length of the second input.
 * @param mode - full, same or valid.
 * @returns `'direct'` or `'fft'`.
 * @example
 * ```ts
 * import { chooseConvolutionMethod } from 'omai-engine/numerics/convolution'
 * chooseConvolutionMethod(10000, 20) // => 'direct'
 * chooseConvolutionMethod(10000, 500) // => 'fft'
 * ```
 */
export function chooseConvolutionMethod(n1: number, n2: number, mode: ConvolutionMode = 'full'): 'direct' | 'fft' {
  const [start, stop] = convolutionRange(n1, n2, mode)
  const direct = 1.3 * directMultiplyAdds(n1, n2, start, stop) + 6 * (stop - start)
  const fft = 100 * nextFastLen(n1 + n2 - 1) + 5000
  return direct > 1.25 * fft ? 'fft' : 'direct'
}

/** The convolution through the FFT, cropped to the mode and in the inputs' dtype (the FFT is in double precision). */
function fftRoute(x: Value, k: Value, start: number, stop: number): Value {
  const full = fftConvolve(x, k)
  const cropped = start === 0 && stop === (full.shape[0] ?? 0) ? full : sliceAxis(full, 0, start, stop)
  return cropped.dtype === x.dtype ? cropped : cast(cropped, x.dtype)
}

/**
 * Discrete linear convolution of two 1-D arrays (numpy.convolve): (a * v)_k = sum_j a_j v_(k - j), differentiable in both
 * inputs. `method` is scipy's: `'direct'` (the default) is a loop (O(n m) time, O(n + m) memory) that adds the terms
 * in order of i, the same bits as numpy's; `'fft'` is {@link fftConvolve} cropped to the mode (O((n + m) log(n + m)), its
 * values differ from the loop's in the last bits: by 1e-16 of the largest, times a few); `'auto'` takes the cheaper by
 * {@link chooseConvolutionMethod}.
 *
 * @param a - First input.
 * @param v - Second input.
 * @param mode - full (default), same or valid.
 * @param method - direct (default), fft or auto.
 * @returns The convolution.
 * @concept convolution
 * @index function Discrete 1-D linear convolution, like numpy.convolve, by loop or FFT.
 * @example
 * ```ts
 * import { convolve } from 'omai-engine/numerics/convolution'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(convolve([1, 2, 3], [0, 1, 0.5])) // => [0, 1, 2.5, 4, 1.5]
 * ```
 */
export function convolve(
  a: TensorLike,
  v: TensorLike,
  mode: ConvolutionMode = 'full',
  method: ConvolutionMethod = 'direct',
): Value {
  vector(a, 'convolve')
  vector(v, 'convolve')
  const [x, k] = promoteFloat(a, v) as [Value, Value]
  const n = x.shape[0] ?? 0
  const m = k.shape[0] ?? 0
  const [start, stop] = convolutionRange(n, m, mode)
  const route = method === 'auto' ? chooseConvolutionMethod(n, m, mode) : method
  if (route === 'fft') return fftRoute(x, k, start, stop)
  return bind1(convolvePrimitive, [x, k], { start, stop })
}

/**
 * Cross-correlation of two 1-D arrays (numpy.correlate): c_k = sum_n a_(n + k) v_n, which is the convolution with v
 * reversed. As numpy, when v is longer than a the `same` output is the middle of the full one counted from the other end
 * (the `valid` and `full` outputs do not depend on it). `method` is that of {@link convolve}.
 *
 * @param a - First input.
 * @param v - Second input.
 * @param mode - valid (default, as numpy), same or full.
 * @param method - direct (default), fft or auto.
 * @returns The correlation.
 * @example
 * ```ts
 * import { correlate } from 'omai-engine/numerics/convolution'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(correlate([1, 2, 3], [0, 1, 0.5], 'full')) // => [0.5, 2, 3.5, 3, 0]
 * ```
 */
export function correlate(
  a: TensorLike,
  v: TensorLike,
  mode: ConvolutionMode = 'valid',
  method: ConvolutionMethod = 'direct',
): Value {
  const kernel = vector(v, 'correlate')
  // numpy swaps a longer v to the front and reverses the result, which centres 'same' on the other side: the middle
  // max(n, m) entries of the full output start at (n + m - 1 - max) / 2 counted from the end, not the start.
  const [x] = promoteFloat(a) as [Value]
  if (mode === 'same' && (kernel.shape[0] ?? 0) > (x.shape[0] ?? 0))
    return flip(convolve(kernel, flip(x, 0), mode, method), 0)
  return convolve(x, flip(kernel, 0), mode, method)
}

/**
 * The lags of each output of a cross-correlation (scipy.signal.correlation_lags).
 *
 * @param n1 - Length of the first input.
 * @param n2 - Length of the second input.
 * @param mode - The correlation mode (default full).
 * @returns The lags.
 * @example
 * ```ts
 * import { correlationLags } from 'omai-engine/numerics/convolution'
 * correlationLags(3, 2) // => [-1, 0, 1, 2]
 * ```
 */
export function correlationLags(n1: number, n2: number, mode: ConvolutionMode = 'full'): number[] {
  const full = Array.from({ length: n1 + n2 - 1 }, (_, i) => i - (n2 - 1))
  if (mode === 'full') return full
  if (mode === 'same') {
    const mid = Math.floor(full.length / 2)
    const bound = Math.floor(n1 / 2)
    return full.slice(mid - bound, mid + bound + (n1 % 2))
  }
  const bound = n1 - n2
  return bound >= 0
    ? Array.from({ length: bound + 1 }, (_, i) => i)
    : Array.from({ length: 1 - bound }, (_, i) => bound + i)
}

/** Crop each axis of a full n-d result to the mode, as scipy.signal (same: the shape of in1, centred). */
function cropNd(
  full: Value,
  s1: readonly number[],
  s2: readonly number[],
  axes: readonly number[],
  mode: ConvolutionMode,
): Value {
  let out = full
  for (const a of axes) {
    const n1 = s1[a] ?? 0
    const n2 = s2[a] ?? 0
    const total = n1 + n2 - 1
    let start = 0
    let size = total
    if (mode === 'same') {
      size = n1
      start = Math.floor((total - size) / 2)
    } else if (mode === 'valid') {
      size = Math.max(n1 - n2, n2 - n1) + 1
      start = Math.floor((total - size) / 2)
    }
    out = sliceAxis(out, a, start, start + size)
  }
  return out
}

/**
 * Convolution of two n-dimensional arrays by FFT (scipy.signal.fftconvolve): zero-pad to a fast length, multiply the
 * spectra, invert. O(N log N) instead of O(N M); differentiable in both inputs.
 *
 * @param in1 - First input.
 * @param in2 - Second input (same rank).
 * @param mode - full (default), same (the shape of in1) or valid.
 * @param axes - Axes to convolve over (default all; the others broadcast).
 * @returns The convolution.
 * @example
 * ```ts
 * import { fftConvolve } from 'omai-engine/numerics/convolution'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(fftConvolve([1, 2, 3], [0, 1, 0.5])).map((v) => Math.round(v * 1e12) / 1e12) // => [0, 1, 2.5, 4, 1.5]
 * ```
 */
export function fftConvolve(
  in1: TensorLike,
  in2: TensorLike,
  mode: ConvolutionMode = 'full',
  axes?: readonly number[],
): Value {
  const [a, b] = promoteFloat(in1, in2) as [Value, Value]
  if (a.shape.length !== b.shape.length) throw new OmaiError('shape', 'fftConvolve: inputs must have the same rank')
  const list = (axes ?? a.shape.map((_, i) => i)).map((x) => (x < 0 ? x + a.shape.length : x))
  const sizes = list.map((ax) => nextFastLen((a.shape[ax] ?? 0) + (b.shape[ax] ?? 0) - 1))
  const product = cMul(fftn(a, sizes, list), fftn(b, sizes, list))
  const full = ifftn(product, undefined, list).re
  let trimmed = full
  list.forEach((ax) => {
    trimmed = sliceAxis(trimmed, ax, 0, (a.shape[ax] ?? 0) + (b.shape[ax] ?? 0) - 1)
  })
  return cropNd(trimmed, a.shape, b.shape, list, mode)
}

/**
 * Convolution by the overlap-add method (scipy.signal.oaconvolve), for a long signal and a short kernel in one
 * dimension: FFT-convolve blocks of the signal and add the overlapping tails. Same result as fftConvolve; memory is
 * per block.
 *
 * @param in1 - Signal (1-D).
 * @param in2 - Kernel (1-D).
 * @param mode - full (default), same or valid.
 * @returns The convolution.
 * @example
 * ```ts
 * import { oaConvolve } from 'omai-engine/numerics/convolution'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(oaConvolve([1, 2, 3, 4, 5, 6], [1, -1])).map((v) => Math.round(v * 1e12) / 1e12) // => [1, 1, 1, 1, 1, 1, -6]
 * ```
 */
export function oaConvolve(in1: TensorLike, in2: TensorLike, mode: ConvolutionMode = 'full'): Value {
  const x = vector(in1, 'oaConvolve')
  const k = vector(in2, 'oaConvolve')
  const n1 = x.shape[0] ?? 0
  const n2 = k.shape[0] ?? 0
  const full = n2 > n1 ? overlapAdd(k, x) : overlapAdd(x, k)
  return cropNd(full, [n1], [n2], [0], mode)
}

/** The full convolution of a long signal with a shorter kernel, block by block. */
function overlapAdd(x: Value, k: Value): Value {
  const n = x.shape[0] ?? 0
  const m = k.shape[0] ?? 0
  // Block length chosen so that each FFT has a fast size of about 8 m.
  const fftLen = nextFastLen(Math.max(8 * m, 2 * m))
  const block = fftLen - m + 1
  let out: Value = zeros([n + m - 1])
  for (let start = 0; start < n; start += block) {
    const stop = Math.min(n, start + block)
    const piece = fftConvolve(sliceAxis(x, 0, start, stop), k)
    const len = piece.shape[0] ?? 0
    out = add(out, pad(piece, [[start, n + m - 1 - start - len]]))
  }
  return out
}
