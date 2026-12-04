/**
 * Element types: the dtypes a tensor can hold (bool, int32, float32, float64) and their typed-array storage,
 * numpy-style type promotion between operands and with weak JavaScript-number scalars (as in numpy and JAX), and
 * `finfo` and `iinfo` for the properties of float and integer types.
 */

import { OmaiError } from '../base/index.ts'
import { arenaFloat32, arenaFloat64, arenaInt32, arenaUint8 } from './_arena.ts'

/** Element types a tensor can hold. Arithmetic is defined on floats; `int32` and `bool` hold indices and masks. */
export type DType = 'float64' | 'float32' | 'int32' | 'bool'

/** Floating-point element types. */
export type FloatDType = 'float64' | 'float32'

/** The typed array that stores elements of a dtype. */
export type Storage<D extends DType> = D extends 'float64'
  ? Float64Array
  : D extends 'float32'
    ? Float32Array
    : D extends 'int32'
      ? Int32Array
      : Uint8Array

const RANK: Readonly<Record<DType, number>> = { bool: 0, int32: 1, float32: 2, float64: 3 }
const BY_RANK: readonly DType[] = ['bool', 'int32', 'float32', 'float64']

/**
 * Allocate zeroed storage for `size` elements of a dtype. Inside a transform call (see `inArena`) an array of 65 to 4,096
 * bytes is a view on one of the call's chunks, which is still a typed array of exactly `size` elements.
 *
 * @param dtype - The element type.
 * @param size - Number of elements.
 * @returns A zero-filled typed array of the matching class.
 * @throws OmaiError with code `shape` for a negative or non-integer size, or one too large to allocate.
 * @example
 * ```ts
 * import { allocate } from 'omai-engine/tensor'
 * allocate('int32', 3) instanceof Int32Array // => true
 * ```
 */
export function allocate<D extends DType>(dtype: D, size: number): Storage<D> {
  // A size that is negative, fractional or NaN, or too large for a typed array, is a shape error of the library (it used to
  // escape as a RangeError from the typed array constructor).
  if (!(size >= 0) || !Number.isSafeInteger(size)) {
    throw new OmaiError('shape', `cannot allocate ${size} elements: the size must be a non-negative integer`, { size })
  }
  try {
    switch (dtype) {
      case 'float64':
        return (arenaFloat64(size) ?? new Float64Array(size)) as Storage<D>
      case 'float32':
        return (arenaFloat32(size) ?? new Float32Array(size)) as Storage<D>
      case 'int32':
        return (arenaInt32(size) ?? new Int32Array(size)) as Storage<D>
      case 'bool':
        return (arenaUint8(size) ?? new Uint8Array(size)) as Storage<D>
    }
  } catch (error) {
    if (error instanceof RangeError)
      throw new OmaiError('shape', `cannot allocate ${size} elements of ${dtype}`, { size })
    throw error
  }
  throw new OmaiError('dtype', `unknown dtype ${String(dtype)}`)
}

/**
 * A number as an `int32` element, the one rule every conversion of the library follows (`cast`, `tensor`, `full`, weak
 * scalars, `pad`, the index arguments): truncate towards zero, saturate at the ends of the range (`+-Infinity` and
 * anything beyond 2^31 - 1 or below -2^31 become the nearest end) and send NaN to 0. This is what numpy does on arm64 and
 * what JAX and XLA do everywhere; C leaves it undefined and numpy on x86 gives -2^31 for an overflow, so a program that
 * needs the same answer on every machine should not rely on the platform's cast. Arithmetic is not a conversion: int32
 * `add`, `mul` and the like wrap modulo 2^32 as numpy's same-dtype arithmetic does.
 *
 * @param value - Any number.
 * @returns An integer in `[-2147483648, 2147483647]`.
 * @example
 * ```ts
 * import { toInt32 } from 'omai-engine/tensor'
 * toInt32(-2.9) // => -2
 * toInt32(3e9) // => 2147483647
 * toInt32(-Infinity) // => -2147483648
 * toInt32(Number.NaN) // => 0
 * ```
 */
export function toInt32(value: number): number {
  const v = Math.trunc(value)
  // NaN fails both comparisons and falls through to 0 (Math.trunc(NaN) is NaN, and `| 0` maps it to 0).
  return v >= 2147483647 ? 2147483647 : v <= -2147483648 ? -2147483648 : v | 0
}

/**
 * A number as a `bool` element: 0 for 0 and -0, 1 for everything else including NaN (numpy: `bool(nan)` is true).
 *
 * @param value - Any number.
 * @returns `0` or `1`.
 * @example
 * ```ts
 * import { toBool } from 'omai-engine/tensor'
 * toBool(0.5) // => 1
 * toBool(Number.NaN) // => 1
 * toBool(-0) // => 0
 * ```
 */
export function toBool(value: number): 0 | 1 {
  return value !== 0 ? 1 : 0
}

/**
 * Whether a dtype is floating point.
 *
 * @param dtype - The element type.
 * @returns `true` for `float64` and `float32`.
 * @example
 * ```ts
 * import { isFloat } from 'omai-engine/tensor'
 * isFloat('float32') // => true
 * isFloat('bool') // => false
 * ```
 */
export function isFloat(dtype: DType): dtype is FloatDType {
  return dtype === 'float64' || dtype === 'float32'
}

/**
 * The dtype two operands promote to (numpy rules on the chain bool < int32 < float32 < float64, except that int32
 * with float32 gives float64 so integers are represented exactly).
 *
 * @param a - First dtype.
 * @param b - Second dtype.
 * @returns The common dtype.
 * @example
 * ```ts
 * import { resultType } from 'omai-engine/tensor'
 * resultType('int32', 'float32') // => 'float64'
 * resultType('bool', 'int32') // => 'int32'
 * ```
 */
export function resultType(a: DType, b: DType): DType {
  if ((a === 'int32' && b === 'float32') || (a === 'float32' && b === 'int32')) return 'float64'
  return BY_RANK[Math.max(RANK[a], RANK[b])] ?? 'float64'
}

/**
 * The dtype a tensor promotes to when combined with a plain JavaScript number ("weak" scalars, as in numpy and JAX):
 * the tensor's dtype wins unless the number cannot be represented in it.
 *
 * @param dtype - The tensor's dtype.
 * @param scalar - The number.
 * @returns The result dtype.
 * @example
 * ```ts
 * import { weakResultType } from 'omai-engine/tensor'
 * weakResultType('float32', 2.5) // => 'float32'
 * weakResultType('int32', 2.5) // => 'float64'
 * ```
 */
export function weakResultType(dtype: DType, scalar: number): DType {
  if (isFloat(dtype)) return dtype
  if (Number.isInteger(scalar) && scalar >= -2147483648 && scalar <= 2147483647)
    return dtype === 'bool' ? 'int32' : dtype
  return 'float64'
}

/**
 * Floating-point properties of a float dtype.
 *
 * @param dtype - `float64` or `float32`.
 * @returns Machine epsilon, the largest finite value and the smallest normal value.
 * @example
 * ```ts
 * import { finfo } from 'omai-engine/tensor'
 * finfo('float64').eps // => 2.220446049250313e-16
 * ```
 */
export function finfo(dtype: FloatDType): { readonly eps: number; readonly max: number; readonly tiny: number } {
  return dtype === 'float64'
    ? { eps: Number.EPSILON, max: Number.MAX_VALUE, tiny: 2.2250738585072014e-308 }
    : { eps: 1.1920928955078125e-7, max: 3.4028234663852886e38, tiny: 1.1754943508222875e-38 }
}

/**
 * Integer properties of an integer-like dtype, as numpy's `iinfo` (bool is treated as a one-bit unsigned integer).
 *
 * @param dtype - `int32` or `bool`.
 * @returns The smallest and largest values and the number of bits.
 * @example
 * ```ts
 * import { iinfo } from 'omai-engine/tensor'
 * iinfo('int32').max // => 2147483647
 * ```
 */
export function iinfo(dtype: 'int32' | 'bool'): { readonly min: number; readonly max: number; readonly bits: number } {
  return dtype === 'int32' ? { min: -2147483648, max: 2147483647, bits: 32 } : { min: 0, max: 1, bits: 1 }
}
