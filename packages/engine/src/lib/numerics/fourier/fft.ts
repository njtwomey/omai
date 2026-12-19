/**
 * The fast Fourier transform, numpy.fft style: forward and inverse complex transforms along an axis, real-input and
 * Hermitian transforms, and 2-D and N-D transforms, with numpy's normalisation options. Lengths whose factors are 2, 3,
 * 5 and small primes use mixed-radix passes, lengths with a large prime factor Bluestein's algorithm, so all lengths
 * cost O(N log N); real transforms of even length run as a complex transform of half the length.
 */

import { OmaiError } from '../../base/index.ts'
import {
  type Aval,
  batchAtFront,
  bind,
  bind1,
  type ComplexLike,
  type ComplexValue,
  complex,
  definePrimitive,
  fromStorage,
  isComplex,
  type MaybeZero,
  neg,
  type Primitive,
  pad,
  promoteFloat,
  sliceAxis,
  type Tensor,
  type TensorLike,
  toVector,
  type Value,
  zeros,
  zerosLike,
} from '../../tensor/index.ts'
import { complexAxis, type RealForwardMode, type RealInverseMode, realForwardAxis, realInverseAxis } from './_kernel.ts'

/** Normalisation of a transform pair, as numpy.fft: which direction carries the 1 / n. */
export type FftNorm = 'backward' | 'ortho' | 'forward'

interface FftParams {
  readonly axis: number
  readonly sign: 1 | -1
  readonly scale: number
}

interface RealParams<M> {
  readonly axis: number
  readonly n: number
  readonly sign: 1 | -1
  readonly scale: number
  readonly mode: M
}

/** The adjoint of a real forward mode: the inverse mode whose sum is its transpose. */
const ADJOINT_OF_FORWARD: Readonly<Record<RealForwardMode, RealInverseMode>> = {
  half: 'halved',
  doubled: 'half',
  full: 'full',
}

/** The adjoint of a real inverse mode. */
const ADJOINT_OF_INVERSE: Readonly<Record<RealInverseMode, RealForwardMode>> = {
  half: 'doubled',
  halved: 'half',
  full: 'full',
}

const withAxisLength = (shape: readonly number[], axis: number, length: number): number[] =>
  shape.map((d, i) => (i === axis ? length : d))

/**
 * The DFT along one axis of a complex pair: X_k = scale sum_n x_n exp(sign 2 pi i k n / N). Linear, so its tangent is
 * the same transform and its cotangent the conjugate transform (opposite sign, same scale). A real tangent or
 * cotangent, and a cotangent wanted for one part only, go through the real transforms at half the cost.
 */
const fftPrimitive: Primitive<FftParams> = definePrimitive<FftParams>({
  name: 'fft',
  abstractEval: ([re, im]) => [re as NonNullable<typeof re>, im as NonNullable<typeof im>],
  impl: ([re, im], { axis, sign, scale }) => {
    const r = re as Tensor
    const out = complexAxis(r.data, (im as Tensor).data, r.shape, axis, sign, scale)
    return [fromStorage(out.re, r.shape, 'float64'), fromStorage(out.im, r.shape, 'float64')]
  },
  jvp: (_primals, [dre, dim], params) => transformPair(dre ?? null, dim ?? null, params),
  vjp: ([gre, gim], [re, im], params, _outputs, needs) => {
    if (gre === null && gim === null) return [null, null]
    const adjoint: FftParams = { ...params, sign: params.sign === 1 ? -1 : 1 }
    const wantRe = needs?.[0] !== false
    const wantIm = needs?.[1] !== false
    if (wantRe && wantIm) return transformPair(gre ?? null, gim ?? null, adjoint)
    const gr = gre ?? zerosLike(re as Value)
    const gi = gim ?? zerosLike(im as Value)
    // Re of the conjugate transform for the real part; Im of it, Re of the transform of -i g, for the imaginary part.
    if (wantRe) return [realPart(gr, gi, adjoint), null]
    if (wantIm) return [null, realPart(gi, neg(gr), adjoint)]
    return [null, null]
  },
  batch: (xs, ds, params, n) => {
    const outputs = bind(fftPrimitive, batchAtFront(xs, ds, n), { ...params, axis: params.axis + 1 })
    return { outputs, dims: [0, 0] }
  },
  linear: true,
  describe: ({ axis, sign }) => `fft(axis=${axis}, sign=${sign})`,
})

/**
 * The DFT of real data along an axis (`half`: the n / 2 + 1 non-negative frequencies, `doubled`: those with a mirror
 * counted twice, `full`: all n by Hermitian symmetry), through a complex transform of half the length for even n.
 * Linear; its cotangent is the real inverse transform of the adjoint mode.
 */
const rfftPrimitive: Primitive<RealParams<RealForwardMode>> = definePrimitive<RealParams<RealForwardMode>>({
  name: 'rfft',
  abstractEval: ([x], { axis, n, mode }) => {
    const aval: Aval = {
      shape: withAxisLength((x as Aval).shape, axis, mode === 'full' ? n : Math.floor(n / 2) + 1),
      dtype: 'float64',
    }
    return [aval, aval]
  },
  impl: ([x], { axis, sign, scale, mode }) => {
    const t = x as Tensor
    const out = realForwardAxis(t.data, t.shape, axis, sign, scale, mode)
    return [fromStorage(out.re, out.shape, 'float64'), fromStorage(out.im, out.shape, 'float64')]
  },
  jvp: (_primals, [dx], params) => (dx === null ? [null, null] : bind(rfftPrimitive, [dx as Value], params)),
  vjp: ([gre, gim], _inputs, params, [re]) => {
    if (gre === null && gim === null) return [null]
    const shape = (re as Value).shape
    const adjoint = {
      ...params,
      sign: params.sign === 1 ? (-1 as const) : (1 as const),
      mode: ADJOINT_OF_FORWARD[params.mode],
    }
    return [bind1(irfftPrimitive, [gre ?? zeros(shape), gim ?? zeros(shape)], adjoint)]
  },
  batch: (xs, ds, params, n) => {
    const outputs = bind(rfftPrimitive, batchAtFront(xs, ds, n), { ...params, axis: params.axis + 1 })
    return { outputs, dims: [0, 0] }
  },
  linear: true,
  describe: ({ axis, n, sign, mode }) => `rfft(axis=${axis}, n=${n}, sign=${sign}, ${mode})`,
})

/**
 * The real signal of length n along an axis from spectrum data (`half`: numpy's irfft over the Hermitian extension,
 * `halved`: the half spectrum alone, `full`: the real part of the transform of n bins), through a complex transform
 * of half the length for even n. Linear; its cotangent is the real forward transform of the adjoint mode.
 */
const irfftPrimitive: Primitive<RealParams<RealInverseMode>> = definePrimitive<RealParams<RealInverseMode>>({
  name: 'irfft',
  abstractEval: ([re], { axis, n }) => [{ shape: withAxisLength((re as Aval).shape, axis, n), dtype: 'float64' }],
  impl: ([re, im], { axis, n, sign, scale, mode }) => {
    const r = re as Tensor
    const out = realInverseAxis(r.data, (im as Tensor).data, r.shape, axis, n, sign, scale, mode)
    return [fromStorage(out.y, out.shape, 'float64')]
  },
  jvp: ([re, im], [dre, dim], params) =>
    dre === null && dim === null
      ? [null]
      : [bind1(irfftPrimitive, [dre ?? zerosLike(re as Value), dim ?? zerosLike(im as Value)], params)],
  vjp: ([g], _inputs, params, _outputs, needs) => {
    if (g === null || (needs?.[0] === false && needs?.[1] === false)) return [null, null]
    const adjoint = {
      ...params,
      sign: params.sign === 1 ? (-1 as const) : (1 as const),
      mode: ADJOINT_OF_INVERSE[params.mode],
    }
    const [cr, ci] = bind(rfftPrimitive, [g as Value], adjoint)
    return [needs?.[0] === false ? null : (cr as Value), needs?.[1] === false ? null : (ci as Value)]
  },
  batch: (xs, ds, params, n) => {
    const outputs = bind(irfftPrimitive, batchAtFront(xs, ds, n), { ...params, axis: params.axis + 1 })
    return { outputs, dims: [0] }
  },
  linear: true,
  describe: ({ axis, n, sign, mode }) => `irfft(axis=${axis}, n=${n}, sign=${sign}, ${mode})`,
})

/** The complex transform of a pair whose parts may be symbolic zeros: a real part alone costs a real transform. */
function transformPair(re: MaybeZero, im: MaybeZero, params: FftParams): MaybeZero[] {
  if (re === null && im === null) return [null, null]
  const n = ((re ?? im) as Value).shape[params.axis] ?? 1
  const real = { axis: params.axis, n, sign: params.sign, scale: params.scale, mode: 'full' as const }
  if (im === null) return [...bind(rfftPrimitive, [re as Value], real)]
  if (re === null) {
    // The transform of i y is i times the transform of y.
    const [yr, yi] = bind(rfftPrimitive, [im], real)
    return [neg(yi as Value), yr as Value]
  }
  return [...bind(fftPrimitive, [re, im], params)]
}

/** Re of the complex transform of (re, im) along the axis, through a real inverse transform of half the length. */
function realPart(re: Value, im: Value, params: FftParams): Value {
  const n = re.shape[params.axis] ?? 1
  return bind1(irfftPrimitive, [re, im], { axis: params.axis, n, sign: params.sign, scale: params.scale, mode: 'full' })
}

function normaliseAxis(axis: number, rank: number): number {
  const a = axis < 0 ? axis + rank : axis
  if (a < 0 || a >= rank) throw new OmaiError('value', `fft: axis ${axis} out of range for rank ${rank}`)
  return a
}

/** Crop or zero-pad along an axis to length n. */
function resize(x: Value, axis: number, n: number): Value {
  const len = x.shape[axis] ?? 0
  if (n === len) return x
  if (n < len) return sliceAxis(x, axis, 0, n)
  const widths = x.shape.map((_, i): [number, number] => (i === axis ? [0, n - len] : [0, 0]))
  return pad(x, widths)
}

function scaleFor(norm: FftNorm, n: number, inverse: boolean): number {
  if (norm === 'ortho') return 1 / Math.sqrt(n)
  if (norm === 'backward') return inverse ? 1 / n : 1
  return inverse ? 1 : 1 / n
}

function run(x: ComplexLike, n: number | undefined, axis: number, norm: FftNorm, inverse: boolean): ComplexValue {
  const z = complex(x)
  const a = normaliseAxis(axis, z.re.shape.length)
  const len = n ?? z.re.shape[a] ?? 0
  if (len < 1) throw new OmaiError('value', 'fft: the transform length must be positive')
  const re = resize(z.re, a, len)
  const im = resize(z.im, a, len)
  const [or, oi] = bind(fftPrimitive, [re, im], {
    axis: a,
    sign: inverse ? 1 : -1,
    scale: scaleFor(norm, len, inverse),
  })
  return { re: or as Value, im: oi as Value }
}

/**
 * The discrete Fourier transform along an axis (numpy.fft.fft): X_k = sum_n x_n exp(-2 pi i k n / N), by mixed-radix
 * passes when the prime factors of N are small and Bluestein's algorithm when one is large (O(N log N) for every
 * length). Differentiable.
 *
 * @param x - Real or complex input.
 * @param n - Transform length (crop or zero-pad; default the axis length).
 * @param axis - Axis (default -1).
 * @param norm - Normalisation (default backward: no scaling forward).
 * @returns The spectrum as a complex pair.
 * @concept fourier-transform
 * @index function Discrete Fourier transform along an axis, like numpy.fft.
 * @example
 * ```ts
 * import { fft } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(fft([1, 2, 3, 4]).re) // => [10, -2, -2, -2]
 * ```
 */
export function fft(x: ComplexLike, n?: number, axis = -1, norm: FftNorm = 'backward'): ComplexValue {
  return run(x, n, axis, norm, false)
}

/**
 * The inverse DFT (numpy.fft.ifft): x_n = (1 / N) sum_k X_k exp(2 pi i k n / N).
 *
 * @param x - Spectrum.
 * @param n - Transform length.
 * @param axis - Axis (default -1).
 * @param norm - Normalisation (default backward: 1 / N here).
 * @returns The signal as a complex pair.
 * @example
 * ```ts
 * import { ifft } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(ifft({ re: [10, -2, -2, -2], im: [0, 2, 0, -2] }).re) // => [1, 2, 3, 4]
 * ```
 */
export function ifft(x: ComplexLike, n?: number, axis = -1, norm: FftNorm = 'backward'): ComplexValue {
  return run(x, n, axis, norm, true)
}

/**
 * The DFT of real input, non-negative frequencies only (numpy.fft.rfft): n / 2 + 1 terms. An even length costs a
 * complex transform of half the length. Differentiable.
 *
 * @param x - Real input.
 * @param n - Transform length.
 * @param axis - Axis (default -1).
 * @param norm - Normalisation.
 * @returns The half spectrum.
 * @example
 * ```ts
 * import { rfft } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(rfft([1, 2, 3, 4]).im) // => [0, 2, 0]
 * ```
 */
export function rfft(x: ComplexLike, n?: number, axis = -1, norm: FftNorm = 'backward'): ComplexValue {
  // The real part of a complex input, as numpy (which warns that it discards the imaginary part).
  const [v] = promoteFloat(isComplex(x) ? x.re : x) as [Value]
  const a = normaliseAxis(axis, v.shape.length)
  const len = n ?? v.shape[a] ?? 0
  if (len < 1) throw new OmaiError('value', 'rfft: the transform length must be positive')
  const [re, im] = bind(rfftPrimitive, [resize(v, a, len)], {
    axis: a,
    n: len,
    sign: -1,
    scale: scaleFor(norm, len, false),
    mode: 'half',
  })
  return { re: re as Value, im: im as Value }
}

/**
 * The inverse of {@link rfft} (numpy.fft.irfft): the real signal of length n (default 2 (m - 1)) whose spectrum has
 * the given non-negative half, extended by Hermitian symmetry. An even length costs a complex transform of half the
 * length. Differentiable.
 *
 * @param x - Half spectrum.
 * @param n - Output length.
 * @param axis - Axis (default -1).
 * @param norm - Normalisation.
 * @returns The real signal.
 * @example
 * ```ts
 * import { irfft } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(irfft({ re: [10, -2, -2], im: [0, 2, 0] })) // => [1, 2, 3, 4]
 * ```
 */
export function irfft(x: ComplexLike, n?: number, axis = -1, norm: FftNorm = 'backward'): Value {
  const z = complex(x)
  const a = normaliseAxis(axis, z.re.shape.length)
  const m = z.re.shape[a] ?? 0
  const len = n ?? 2 * (m - 1)
  if (len < 1) throw new OmaiError('value', 'irfft: the output length must be positive')
  const half = Math.floor(len / 2) + 1
  // The imaginary parts at DC and Nyquist only add purely imaginary terms, so the transform ignores them as numpy does.
  return bind1(irfftPrimitive, [resize(z.re, a, half), resize(z.im, a, half)], {
    axis: a,
    n: len,
    sign: 1,
    scale: scaleFor(norm, len, true),
    mode: 'half',
  })
}

/**
 * The DFT of a Hermitian-symmetric signal given by its first half (numpy.fft.hfft): a real spectrum of length n.
 *
 * @param x - Half of the signal.
 * @param n - Output length (default 2 (m - 1)).
 * @param axis - Axis (default -1).
 * @param norm - Normalisation.
 * @returns The real spectrum.
 * @example
 * ```ts
 * import { hfft } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(hfft([1, 2, 3])) // => [8, -2, 0, -2]
 * ```
 */
export function hfft(x: ComplexLike, n?: number, axis = -1, norm: FftNorm = 'backward'): Value {
  const z = complex(x)
  const a = normaliseAxis(axis, z.re.shape.length)
  const len = n ?? 2 * ((z.re.shape[a] ?? 0) - 1)
  // hfft(x, n) = irfft(conj(x), n) with the opposite normalisation.
  const swapped: FftNorm = norm === 'backward' ? 'forward' : norm === 'forward' ? 'backward' : 'ortho'
  return irfft({ re: z.re, im: neg(z.im) }, len, a, swapped)
}

/**
 * The N-dimensional DFT over the given axes (numpy.fft.fftn; all axes by default).
 *
 * @param x - Input.
 * @param shape - Transform lengths per axis (default the input's).
 * @param axes - Axes (default all, or the last len(shape)).
 * @param norm - Normalisation.
 * @returns The spectrum.
 * @example
 * ```ts
 * import { fftn } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(fftn([[1, 2], [3, 4]]).re) // => [[10, -2], [-4, 0]]
 * ```
 */
export function fftn(
  x: ComplexLike,
  shape?: readonly number[],
  axes?: TensorLike,
  norm: FftNorm = 'backward',
): ComplexValue {
  const axesFlat = axes === undefined ? undefined : toVector(axes, 'fftn')
  return multi(x, shape, axesFlat, norm, false)
}

/**
 * The N-dimensional inverse DFT (numpy.fft.ifftn).
 *
 * @param x - Spectrum.
 * @param shape - Transform lengths per axis.
 * @param axes - Axes.
 * @param norm - Normalisation.
 * @returns The signal.
 * @example
 * ```ts
 * import { ifftn } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(ifftn({ re: [[10, -2], [-4, 0]], im: [[0, 0], [0, 0]] }).re) // => [[1, 2], [3, 4]]
 * ```
 */
export function ifftn(
  x: ComplexLike,
  shape?: readonly number[],
  axes?: TensorLike,
  norm: FftNorm = 'backward',
): ComplexValue {
  const axesFlat = axes === undefined ? undefined : toVector(axes, 'ifftn')
  return multi(x, shape, axesFlat, norm, true)
}

function multi(
  x: ComplexLike,
  shape: readonly number[] | undefined,
  axes: readonly number[] | undefined,
  norm: FftNorm,
  inverse: boolean,
): ComplexValue {
  let z = complex(x)
  const rank = z.re.shape.length
  const list =
    axes ??
    (shape === undefined
      ? Array.from({ length: rank }, (_, i) => i)
      : Array.from({ length: shape.length }, (_, i) => rank - shape.length + i))
  list.forEach((axis, i) => {
    z = run(z, shape?.[i], axis, norm, inverse)
  })
  return z
}

/**
 * The two-dimensional DFT over the last two axes (numpy.fft.fft2).
 *
 * @param x - Input.
 * @param norm - Normalisation.
 * @returns The spectrum.
 * @example
 * ```ts
 * import { fft2 } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(fft2([[1, 0], [0, 0]]).re) // => [[1, 1], [1, 1]]
 * ```
 */
export function fft2(x: ComplexLike, norm: FftNorm = 'backward'): ComplexValue {
  return multi(x, undefined, [-2, -1], norm, false)
}

/**
 * The two-dimensional inverse DFT over the last two axes (numpy.fft.ifft2).
 *
 * @param x - Spectrum.
 * @param norm - Normalisation.
 * @returns The signal.
 * @example
 * ```ts
 * import { ifft2 } from 'omai-engine/numerics/fourier'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(ifft2({ re: [[1, 1], [1, 1]], im: [[0, 0], [0, 0]] }).re) // => [[1, 0], [0, 0]]
 * ```
 */
export function ifft2(x: ComplexLike, norm: FftNorm = 'backward'): ComplexValue {
  return multi(x, undefined, [-2, -1], norm, true)
}
