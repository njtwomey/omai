/**
 * The causal convolution of multichannel sequences with one kernel per channel, the long convolution of S4, S4D and Hyena,
 * without the Toeplitz tensor: a direct loop over the lags (bit for bit what the product with the dense Toeplitz matrix
 * summed, in the same order, so a result and a gradient keep their bits) for short kernels and short sequences, and the real
 * FFT for long ones, which agrees to rounding error. The direct convolution is a primitive with its derivative rules, which
 * are the same convolution with the roles swapped (an anti-causal one for the input, a correlation for the kernel), so the
 * three primitives of the file are closed under differentiation to any order. `channelCausalConvolution` and
 * `causalConvolution` of `state-space.ts` call it.
 */

import { OmaiError } from '../../base/index.ts'
import { irfft, nextFastLen, rfft } from '../../numerics/fourier/index.ts'
import {
  add,
  allocate,
  arg,
  batchAtFront,
  bind1,
  cMul,
  definePrimitive,
  expandDims,
  type MaybeZero,
  moveaxis,
  type Primitive,
  reshape,
  sliceAxis,
  swapaxes,
  type Tensor,
  type Value,
} from '../../tensor/index.ts'

/** y[b, t, c] = sum over the lags k = t - s below the kernel's length of K[c, k] u[b, s, c], the sources s ascending. */
function convolutionKernel(u: Tensor, kernel: Tensor): Tensor {
  const [bs = 0, l = 0, c = 0] = u.shape
  const m = kernel.shape[1] ?? 0
  const ud = u.data
  const kd = kernel.data
  const out = allocate(u.dtype, bs * l * c)
  // One channel of one example, and the kernel of the channel reversed (kr[j] = K[m - 1 - j]), both contiguous, so that the
  // sources and the lags of a sum are read in step.
  const x = new Float64Array(l)
  const kr = new Float64Array(m)
  for (let ch = 0; ch < c; ch++) {
    for (let j = 0; j < m; j++) kr[j] = kd[ch * m + (m - 1 - j)] as number
    for (let b = 0; b < bs; b++) {
      for (let s = 0; s < l; s++) x[s] = ud[(b * l + s) * c + ch] as number
      for (let t = 0; t < l; t++) {
        const lo = Math.max(0, t - m + 1)
        let acc = 0
        for (let s = lo, j = m - 1 - t + lo; s <= t; s++, j++) acc += (kr[j] as number) * (x[s] as number)
        out[(b * l + t) * c + ch] = acc
      }
    }
  }
  return u.backend.wrap(u.dtype, u.shape, out)
}

/** The adjoint in the input: du[b, s, c] = sum over t >= s, t - s below the kernel's length, of K[c, t - s] g[b, t, c], t ascending. */
function inputAdjointKernel(g: Tensor, kernel: Tensor): Tensor {
  const [bs = 0, l = 0, c = 0] = g.shape
  const m = kernel.shape[1] ?? 0
  const gd = g.data
  const kd = kernel.data
  const out = allocate(g.dtype, bs * l * c)
  const gc = new Float64Array(l)
  const kr = new Float64Array(m)
  for (let ch = 0; ch < c; ch++) {
    for (let j = 0; j < m; j++) kr[j] = kd[ch * m + j] as number
    for (let b = 0; b < bs; b++) {
      for (let t = 0; t < l; t++) gc[t] = gd[(b * l + t) * c + ch] as number
      for (let s = 0; s < l; s++) {
        const hi = Math.min(l - 1, s + m - 1)
        let acc = 0
        for (let t = s, j = 0; t <= hi; t++, j++) acc += (kr[j] as number) * (gc[t] as number)
        out[(b * l + s) * c + ch] = acc
      }
    }
  }
  return g.backend.wrap(g.dtype, g.shape, out)
}

/**
 * The adjoint in the kernel: dK[c, k] = sum over t >= k of (sum over the groups of (sum over the `rows` examples of the group of
 * g[b, t, c] u[b, t - k, c])), each sum in ascending order and t outermost: the order of the matrix product over the examples
 * of a group, the sum over the groups of a batch and the scatter into the kernel that the Toeplitz form had. With one group (all
 * the examples are its `rows`) the sum over the groups is the group's own.
 */
function kernelAdjointKernel(g: Tensor, u: Tensor, taps: number, rows: number): Tensor {
  const [bs = 0, l = 0, c = 0] = g.shape
  const gd = g.data
  const ud = u.data
  const out = allocate(g.dtype, c * taps)
  // The examples of one time step are neighbours, so the inner sum reads in step.
  const gt = new Float64Array(l * bs)
  const ut = new Float64Array(l * bs)
  const lags = Math.min(taps, l)
  const group = Math.max(1, rows)
  for (let ch = 0; ch < c; ch++) {
    for (let t = 0; t < l; t++) {
      for (let b = 0; b < bs; b++) {
        gt[t * bs + b] = gd[(b * l + t) * c + ch] as number
        ut[t * bs + b] = ud[(b * l + t) * c + ch] as number
      }
    }
    for (let lag = 0; lag < lags; lag++) {
      let acc = 0
      for (let t = lag; t < l; t++) {
        let across = 0
        for (let first = 0; first < bs; first += group) {
          let inner = 0
          const last = Math.min(bs, first + group)
          for (let b = first, p = t * bs + first, q = (t - lag) * bs + first; b < last; b++, p++, q++)
            inner += (gt[p] as number) * (ut[q] as number)
          across += inner
        }
        acc += across
      }
      out[ch * taps + lag] = acc
    }
  }
  return g.backend.wrap(g.dtype, [c, taps], out)
}

/** The parameters of the convolution and of its adjoint in the input: the examples are groups of `rows` (see {@link kernelAdjointKernel}). */
interface Examples {
  readonly rows: number
}

/** The parameters of the adjoint in the kernel: the number of taps of the kernel and the grouping of the examples. */
interface KernelExamples extends Examples {
  readonly taps: number
}

const addMaybe = (a: MaybeZero, b: MaybeZero): MaybeZero => (a === null ? b : b === null ? a : add(a, b))

/** The direct convolution of `u` with the kernels, as the rules of the primitives use it (the derivative of a direct run stays direct). */
function convolve(u: Value, kernel: Value, p: Examples): Value {
  return bind1(convolutionPrimitive, [u, kernel], { rows: p.rows })
}

/** The anti-causal convolution of a `[B, L, C]` cotangent with the kernels `[C, M]`: the adjoint in the input. */
export function inputAdjoint(g: Value, kernel: Value, p: Examples): Value {
  return bind1(inputAdjointPrimitive, [g, kernel], { rows: p.rows })
}

/** The correlation of a `[B, L, C]` cotangent with `[B, L, C]` inputs, `[C, taps]`: the adjoint in the kernel. */
export function kernelAdjoint(g: Value, u: Value, p: KernelExamples): Value {
  return bind1(kernelAdjointPrimitive, [g, u], { taps: p.taps, rows: p.rows })
}

/** The examples of a batch go into the channels: `[n, B, L, C]` becomes `[B, L, n C]`. */
const intoChannels = (x: Value): Value => {
  const [n = 1, b = 1, l = 1, c = 1] = x.shape
  return reshape(moveaxis(x, 0, 2), [b, l, n * c])
}

/** The inverse of {@link intoChannels}: `[B, L, n C]` becomes `[n, B, L, C]`. */
const outOfChannels = (x: Value, n: number): Value => {
  const [b = 1, l = 1, nc = 1] = x.shape
  return moveaxis(reshape(x, [b, l, n, nc / n]), 2, 0)
}

/** The kernels of the examples of a batch, `[n, C, M]`, go end to end: `[n C, M]`. */
const kernelsIntoChannels = (k: Value): Value => reshape(k, [(k.shape[0] ?? 1) * (k.shape[1] ?? 1), k.shape[2] ?? 1])

/** The batch rule of the two primitives that map `[B, L, C]` and a kernel `[C, M]` to `[B, L, C]`. */
function sequenceBatch(primitive: () => Primitive<Examples>): NonNullable<Primitive<Examples>['batch']> {
  return (inputs, dims, p, size) => {
    const [x, k] = batchAtFront(inputs, dims, size) as [Value, Value]
    const y = bind1(primitive(), [intoChannels(x), kernelsIntoChannels(k)], p)
    return { outputs: [outOfChannels(y, size)], dims: [0] }
  }
}

/**
 * The causal convolution of `u` `[B, L, C]` with a kernel per channel `[C, M]` (a kernel longer than the sequence has its
 * extra taps ignored). Bilinear: the derivative in `u` is the anti-causal convolution of the cotangent with the kernel, and
 * in the kernel the correlation of the cotangent with `u`.
 */
const convolutionPrimitive: Primitive<Examples> = definePrimitive<Examples>({
  name: 'causalConvolution',
  abstractEval: (xs) => [{ shape: arg(xs, 0).shape, dtype: arg(xs, 0).dtype }],
  impl: ([u, k]) => [convolutionKernel(u as Tensor, k as Tensor)],
  jvp: ([u, k], [tu, tk], p) => [
    addMaybe(
      tu === null || tu === undefined ? null : convolve(tu, k as Value, p),
      tk === null || tk === undefined ? null : convolve(u as Value, tk, p),
    ),
  ],
  vjp: ([g], [u, k], p, _outs, needs) => {
    if (g === null || g === undefined) return [null, null]
    const kernel = k as Value
    return [
      needs?.[0] === false ? null : inputAdjoint(g, kernel, p),
      needs?.[1] === false ? null : kernelAdjoint(g, u as Value, { ...p, taps: kernel.shape[1] ?? 0 }),
    ]
  },
  batch: sequenceBatch(() => convolutionPrimitive),
})

/** The adjoint of {@link convolutionPrimitive} in `u`, bilinear in the cotangent and the kernel. */
const inputAdjointPrimitive: Primitive<Examples> = definePrimitive<Examples>({
  name: 'causalConvolutionInput',
  abstractEval: (xs) => [{ shape: arg(xs, 0).shape, dtype: arg(xs, 0).dtype }],
  impl: ([g, k]) => [inputAdjointKernel(g as Tensor, k as Tensor)],
  jvp: ([g, k], [tg, tk], p) => [
    addMaybe(
      tg === null || tg === undefined ? null : inputAdjoint(tg, k as Value, p),
      tk === null || tk === undefined ? null : inputAdjoint(g as Value, tk, p),
    ),
  ],
  // <A(g, K), w> = <g, C(w, K)> = <K, B(g, w)>, with C the convolution and B the adjoint in the kernel.
  vjp: ([w], [g, k], p, _outs, needs) => {
    if (w === null || w === undefined) return [null, null]
    const kernel = k as Value
    return [
      needs?.[0] === false ? null : convolve(w, kernel, p),
      needs?.[1] === false ? null : kernelAdjoint(g as Value, w, { ...p, taps: kernel.shape[1] ?? 0 }),
    ]
  },
  batch: sequenceBatch(() => inputAdjointPrimitive),
})

/** The adjoint of {@link convolutionPrimitive} in the kernel: `[C, taps]`, bilinear in the cotangent and `u`. */
const kernelAdjointPrimitive: Primitive<KernelExamples> = definePrimitive<KernelExamples>({
  name: 'causalConvolutionKernel',
  abstractEval: (xs, { taps }) => [{ shape: [arg(xs, 0).shape[2] ?? 0, taps], dtype: arg(xs, 0).dtype }],
  impl: ([g, u], { taps, rows }) => [kernelAdjointKernel(g as Tensor, u as Tensor, taps, rows)],
  jvp: ([g, u], [tg, tu], p) => [
    addMaybe(
      tg === null || tg === undefined ? null : kernelAdjoint(tg, u as Value, p),
      tu === null || tu === undefined ? null : kernelAdjoint(g as Value, tu, p),
    ),
  ],
  // <B(g, u), w> = <g, C(u, w)> = <u, A(g, w)>, with C the convolution and A the adjoint in the input.
  vjp: ([w], [g, u], p, _outs, needs) => {
    if (w === null || w === undefined) return [null, null]
    return [
      needs?.[0] === false ? null : convolve(u as Value, w, p),
      needs?.[1] === false ? null : inputAdjoint(g as Value, w, p),
    ]
  },
  // Both inputs are `[B, L, C]`: the examples go into the channels and the result `[n C, taps]` is cut into the examples.
  batch: (inputs, dims, p, size) => {
    const [g, u] = batchAtFront(inputs, dims, size) as [Value, Value]
    const y = bind1(kernelAdjointPrimitive, [intoChannels(g), intoChannels(u)], p)
    return { outputs: [reshape(y, [size, (y.shape[0] ?? size) / size, p.taps])], dims: [0] }
  },
})

function check(u: Value, kernel: Value, name: string): void {
  if (u.shape.length !== 3 || kernel.shape.length !== 2 || kernel.shape[0] !== u.shape[2])
    throw new OmaiError(
      'shape',
      `${name}: inputs must be [B, L, C] with kernels [C, K], got [${u.shape}] and [${kernel.shape}]`,
    )
}

/**
 * The causal convolution of `u` `[B, L, C]` with one kernel per channel `[C, M]` by the direct loop: y[b, t, c] =
 * sum_{s <= t, t - s < M} K[c, t - s] u[b, s, c], the sources ascending, in time O(B C L min(L, M)) and memory O(B L C).
 * Differentiable to any order, in `u` and in the kernel; the gradient in the kernel sums the examples in groups of `rows`
 * first (default all of them: one group), then the groups, as a matrix product over the rows of a batch of matrices does.
 *
 * @param u - Inputs `[B, L, C]`.
 * @param kernel - Kernels `[C, M]` (taps beyond the length of the sequence do nothing).
 * @param rows - The size of the groups of examples (a divisor of B; default B).
 * @returns `[B, L, C]`.
 */
export function directCausalConvolution(u: Value, kernel: Value, rows: number = u.shape[0] ?? 1): Value {
  check(u, kernel, 'causalConvolution')
  return convolve(u, kernel, { rows: Math.max(1, rows) })
}

/**
 * The same convolution by the real FFT: both are zero-padded to a fast length of at least L + M' - 1 (M' the taps that count),
 * transformed, multiplied and inverted. Time O(B C N log N) with N the padded length; it agrees with the direct loop to
 * rounding error, not bit for bit. Built from `rfft` and `irfft`, so differentiable to any order.
 *
 * @param u - Inputs `[B, L, C]`.
 * @param kernel - Kernels `[C, M]`.
 * @returns `[B, L, C]`.
 */
export function fftCausalConvolution(u: Value, kernel: Value): Value {
  check(u, kernel, 'causalConvolution')
  const l = u.shape[1] ?? 0
  const taps = Math.min(kernel.shape[1] ?? 0, l)
  if (l === 0 || taps === 0) return directCausalConvolution(u, kernel)
  const size = nextFastLen(l + taps - 1, true)
  const spectrumU = rfft(swapaxes(u, 1, 2), size, 2) // [B, C, size / 2 + 1]
  const k = taps < (kernel.shape[1] ?? 0) ? sliceAxis(kernel, 1, 0, taps) : kernel
  const spectrumK = rfft(k, size, 1) // [C, size / 2 + 1]
  const product = cMul(spectrumU, { re: expandDims(spectrumK.re, 0), im: expandDims(spectrumK.im, 0) })
  return swapaxes(sliceAxis(irfft(product, size, 2), 2, 0, l), 1, 2) // [B, L, C]
}

/**
 * Whether the FFT is the route for `rows` convolutions (examples times channels) of sequences of length `l` with `taps`
 * taps: when the direct loop's multiply-adds, about l taps - taps^2 / 2 a row, are more than four times the N log2 N points of
 * the transforms of the padded length N, and the loop's total is at least 200,000 (below it both routes take well under a
 * millisecond, and the loop keeps its bits). Measured on the loop and on `rfft` and `irfft` of this library, the two routes
 * take equally long a little below that ratio and the FFT is two to ten times faster above it (B = 2, C = 16: L = 256 with
 * 256 taps 5.9 against 1.4 ms for a value and its gradient, L = 2,048 with 512 taps 135 against 7 ms; one row of L = 4,096 with
 * 4,096 taps 51 against 1.1 ms).
 */
export function fftPays(rows: number, l: number, taps: number): boolean {
  const m = Math.min(taps, l)
  if (m < 1) return false
  const direct = rows * (l * m - (m * m) / 2)
  if (direct < FFT_FLOOR) return false
  const size = nextFastLen(l + m - 1, true)
  return direct > FFT_RATIO * rows * size * Math.log2(size)
}

const FFT_RATIO = 4
const FFT_FLOOR = 200_000

/**
 * The causal convolution of `u` `[B, L, C]` with one kernel per channel `[C, M]`, by the direct loop or, where it is
 * cheaper (see {@link fftPays}), by the FFT.
 *
 * @param u - Inputs `[B, L, C]`.
 * @param kernel - Kernels `[C, M]`.
 * @param rows - The size of the groups of examples of the direct loop (see {@link directCausalConvolution}; default all).
 * @returns `[B, L, C]`.
 */
export function causalConvolve(u: Value, kernel: Value, rows?: number): Value {
  check(u, kernel, 'causalConvolution')
  const [b = 1, l = 0, c = 1] = u.shape
  return fftPays(b * c, l, kernel.shape[1] ?? 0)
    ? fftCausalConvolution(u, kernel)
    : directCausalConvolution(u, kernel, rows)
}
