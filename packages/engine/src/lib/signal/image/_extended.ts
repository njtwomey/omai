// A copy of an array extended at its borders, for windows that reach past them: every axis longer by the window's size less one, each
// position holding the value the border rule gives for the source position it stands for. A window is then a block of the copy at
// fixed offsets from its corner, read without any index arithmetic or border rule. Private to the image files.

import { OmaiError } from '../../base/index.ts'
import { extendIndex, type PadMode } from '../../numerics/convolution/index.ts'

/** Throw unless `origin` places a window of `size` inside itself: `-(size // 2) <= origin <= (size - 1) // 2`. */
export function checkOrigin(origin: number, size: number, name: string): void {
  if (!Number.isInteger(origin) || origin < -Math.floor(size / 2) || origin > Math.floor((size - 1) / 2))
    throw new OmaiError('value', `${name}: the origin must satisfy -(size // 2) <= origin <= (size - 1) // 2`)
}

/** An extended copy of an array: its values, the strides of the copy (row-major) and whether no value is a NaN or a negative zero. */
export interface ExtendedCopy {
  readonly values: Float64Array
  readonly strides: Int32Array
  /** True when every value orders as a number does under `<` (no NaN, no negative zero): selection and a sort then agree. */
  readonly plain: boolean
}

/**
 * The array extended for windows of `sizes` with their origins `origins`: axis d has `n + size - 1` positions, position j standing
 * for position `j - floor(size / 2) - origin` of the array under the border rule (`cval` where the rule gives no position).
 * A window placed with its corner at position p of the array is the block of the copy starting at p.
 *
 * @param data - The array's values, row-major.
 * @param shape - Its shape.
 * @param sizes - The window's size on each axis.
 * @param origins - The window's origin on each axis.
 * @param mode - The border rule.
 * @param cval - The value for a constant border.
 * @returns The copy.
 */
export function extendedCopy(
  data: ArrayLike<number>,
  shape: readonly number[],
  sizes: readonly number[],
  origins: readonly number[],
  mode: PadMode,
  cval: number,
): ExtendedCopy {
  const rank = shape.length
  // The index of each position of the copy in the array, times the axis's stride (-1 for a constant outside the array).
  const strides = new Int32Array(rank)
  let stride = 1
  for (let d = rank - 1; d >= 0; d--) {
    strides[d] = stride
    stride *= shape[d] ?? 1
  }
  const lengths: number[] = []
  const tables: Int32Array[] = []
  for (let d = 0; d < rank; d++) {
    const n = shape[d] ?? 1
    const s = sizes[d] ?? 1
    const length = Math.max(0, n + s - 1)
    const lo = Math.floor(s / 2) + (origins[d] ?? 0)
    const table = new Int32Array(length)
    for (let j = 0; j < length; j++) {
      const i = extendIndex(j - lo, n, mode)
      table[j] = i < 0 ? -1 : i * (strides[d] ?? 1)
    }
    lengths.push(length)
    tables.push(table)
  }
  const copyStrides = new Int32Array(rank)
  let size = 1
  for (let d = rank - 1; d >= 0; d--) {
    copyStrides[d] = size
    size *= lengths[d] ?? 1
  }
  const values = new Float64Array(size)
  if (rank === 0) values[0] = Number(data[0] ?? 0)
  else {
    const lastTable = tables[rank - 1] as Int32Array
    const lastLength = lengths[rank - 1] ?? 0
    const rows = lastLength === 0 ? 0 : size / lastLength
    for (let r = 0; r < rows; r++) {
      let rem = r
      let rowBase = 0
      let outside = false
      for (let d = rank - 2; d >= 0; d--) {
        const length = lengths[d] ?? 1
        const j = rem % length
        rem = (rem - j) / length
        const t = (tables[d] as Int32Array)[j] ?? -1
        if (t < 0) outside = true
        else rowBase += t
      }
      for (let j = 0; j < lastLength; j++) {
        const t = lastTable[j] ?? -1
        values[r * lastLength + j] = outside || t < 0 ? cval : Number(data[rowBase + t] ?? 0)
      }
    }
  }
  let plain = true
  for (let i = 0; i < values.length; i++) {
    const v = values[i] ?? 0
    if (Number.isNaN(v) || Object.is(v, -0)) {
      plain = false
      break
    }
  }
  return { values, strides: copyStrides, plain }
}
