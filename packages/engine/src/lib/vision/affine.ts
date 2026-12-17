/**
 * Affine warps of images and their boxes. A warp is a 3 by 3 matrix that takes a point of the input to a point of the
 * output, in continuous pixel coordinates `(x, y)` with the origin at the top-left corner,
 * so that pixel `(row, col)` is the square around `(col + 0.5, row + 0.5)` and boxes are read at their edges. The
 * parametrisation (rotation, shear, scale about a centre, then translation) is torchvision's.
 */

import { OmaiError } from '../base/index.ts'
import { image as imageOps } from '../signal/index.ts'
import {
  primalOf,
  promoteFloat,
  reshape,
  sliceAxis,
  stack,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { type BoxCoords, type BoxesLike, boxArea, boxesOf, clipBoxes } from './boxes.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** Options of {@link affineMatrix}. */
export interface AffineOptions {
  /** The rotation in degrees, clockwise on screen (default 0). */
  readonly angle?: number
  /** The translation `[tx, ty]` in pixels, applied last (default none). */
  readonly translate?: readonly [number, number]
  /** The scale factor (default 1). */
  readonly scale?: number
  /** The shear angles `[x, y]` in degrees (default none). */
  readonly shear?: readonly [number, number]
  /** The point `(x, y)` that rotation, shear and scale leave in place (default the image's centre). */
  readonly center?: readonly [number, number]
}

/**
 * The matrix of an affine warp from its parts, torchvision's `affine`: scale, shear and rotate about the centre, then
 * translate. It takes a point of the input to its place in the output.
 *
 * @param size - The image's `[height, width]`, for the default centre.
 * @param options - Angle, translation, scale, shear and centre.
 * @returns The `[3, 3]` matrix.
 * @throws OmaiError with code `value` for a scale that is not positive.
 * @concept geometric-transform
 * @index function The matrix of a rotation, shear, scale and translation.
 * @example
 * ```ts
 * import { affineMatrix } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(affineMatrix([4, 4], { translate: [1, 2] })) // => [[1, 0, 1], [0, 1, 2], [0, 0, 1]]
 * ```
 */
export function affineMatrix(size: readonly [number, number], options: AffineOptions = {}): Tensor {
  const [h, w] = size
  const scale = options.scale ?? 1
  if (!(scale > 0)) throw new OmaiError('value', `affineMatrix: scale must be positive, got ${scale}`)
  const radians = (degrees: number): number => (degrees * Math.PI) / 180
  const turn = radians(options.angle ?? 0)
  const [sx, sy] = (options.shear ?? [0, 0]).map(radians) as [number, number]
  const [cx, cy] = options.center ?? [w / 2, h / 2]
  const [tx, ty] = options.translate ?? [0, 0]
  const a = (scale * Math.cos(turn - sy)) / Math.cos(sy)
  const b = scale * ((-Math.cos(turn - sy) * Math.tan(sx)) / Math.cos(sy) - Math.sin(turn))
  const c = (scale * Math.sin(turn - sy)) / Math.cos(sy)
  const d = scale * ((-Math.sin(turn - sy) * Math.tan(sx)) / Math.cos(sy) + Math.cos(turn))
  return tensor([
    [a, b, cx + tx - a * cx - b * cy],
    [c, d, cy + ty - c * cx - d * cy],
    [0, 0, 1],
  ])
}

/** The top two rows of a warp matrix as numbers, checked to be invertible. */
function rowsOfMatrix(matrix: TensorLike, name: string): [number, number, number, number, number, number] {
  const m = toFlat(concrete((promoteFloat(matrix) as [Value])[0])) as readonly number[]
  if (m.length !== 9 && m.length !== 6) throw new OmaiError('shape', `${name}: the matrix is [3, 3] or [2, 3]`)
  const [a = 0, b = 0, tx = 0, c = 0, d = 0, ty = 0] = m
  if (Math.abs(a * d - b * c) < 1e-12) throw new OmaiError('value', `${name}: the matrix has no inverse`)
  return [a, b, tx, c, d, ty]
}

/** Options of {@link warpImage}. */
export interface WarpOptions {
  /** 1 bilinear (default) or 0 nearest. */
  readonly order?: 0 | 1
  /** The value outside the input (default 0). */
  readonly fill?: number
  /** The output's `[height, width]` (default the input's). */
  readonly size?: readonly [number, number]
}

/**
 * Warp an image by an affine matrix (torchvision's and Pillow's affine transform, with pixel centres at halves): each
 * output pixel samples the input where the inverse of the matrix sends it.
 *
 * @param x - Image `[h, w]` or `[h, w, c]`.
 * @param matrix - The input-to-output matrix, `[3, 3]` or `[2, 3]` (see {@link affineMatrix}).
 * @param options - Interpolation, fill value and output size.
 * @returns The warped image, with the input's rank.
 * @throws OmaiError with code `shape` for a wrong rank or matrix, `value` for a matrix with no inverse.
 * @concept geometric-transform
 * @index function Warp an image by an affine matrix.
 * @example
 * ```ts
 * import { affineMatrix, warpImage } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(warpImage([[1, 2, 3]], affineMatrix([1, 3], { translate: [1, 0] }))) // => [[0, 1, 2]]
 * ```
 */
export function warpImage(x: TensorLike, matrix: TensorLike, options: WarpOptions = {}): Tensor {
  const image = concrete((promoteFloat(x) as [Value])[0])
  const rank = image.shape.length
  if (rank !== 2 && rank !== 3) throw new OmaiError('shape', 'warpImage: images are [h, w] or [h, w, c]')
  const [h = 0, w = 0, c = 1] = image.shape
  const [a, b, tx, cc, d, ty] = rowsOfMatrix(matrix, 'warpImage')
  const det = a * d - b * cc
  // The inverse, output to input, in (x, y); affineTransform works in (row, column) indices, half a pixel off.
  const [ia, ib, ic, id] = [d / det, -b / det, -cc / det, a / det]
  const [ix, iy] = [-(ia * tx + ib * ty), -(ic * tx + id * ty)]
  const linear = [
    [id, ic],
    [ib, ia],
  ]
  const offset = [(ic + id) / 2 + iy - 0.5, (ia + ib) / 2 + ix - 0.5]
  const plane = (p: Value): Tensor =>
    imageOps.affineTransform(p, linear, {
      offset,
      outputShape: options.size ?? [h, w],
      order: options.order ?? 1,
      mode: 'grid-constant',
      cval: options.fill ?? 0,
    })
  if (rank === 2) return plane(image)
  const planes = Array.from({ length: c }, (_, k) => plane(reshape(sliceAxis(image, 2, k, k + 1), [h, w])))
  return concrete(stack(planes, 2))
}

/** Boxes after a warp, and which of the originals they are. */
export interface WarpedBoxes {
  /** `[m, 4]` as `[x0, y0, x1, y1]`. */
  readonly boxes: Tensor
  /** The index of each among the boxes given. */
  readonly kept: readonly number[]
}

/**
 * Move boxes with a warp: each box's four corners are mapped by the matrix, the box becomes the smallest upright one
 * around them, and it is clipped to the output. A box of which less than `minVisibility` of that area remains inside is
 * dropped.
 *
 * @param boxes - Boxes `[k, 4]` as `[x0, y0, x1, y1]`.
 * @param matrix - The input-to-output matrix.
 * @param size - The output's `[height, width]`.
 * @param options - `minVisibility`, the least share of the moved box that must stay inside (default 0: any area).
 * @returns The boxes that remain and their indices.
 * @throws OmaiError with code `shape` for boxes or a matrix of the wrong shape.
 * @concept geometric-transform
 * @index function Move boxes with an affine warp of their image.
 * @example
 * ```ts
 * import { affineMatrix, warpBoxes } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * const moved = warpBoxes([[1, 1, 3, 2]], affineMatrix([8, 8], { translate: [2, 3] }), [8, 8])
 * toArray(moved.boxes) // => [[3, 4, 5, 5]]
 * ```
 */
export function warpBoxes(
  boxes: BoxesLike,
  matrix: TensorLike,
  size: readonly [number, number],
  options: { readonly minVisibility?: number } = {},
): WarpedBoxes {
  const [a, b, tx, c, d, ty] = rowsOfMatrix(matrix, 'warpBoxes')
  const hulls = boxesOf(boxes, 'warpBoxes').map(([x0, y0, x1, y1]): BoxCoords => {
    const xs = [a * x0 + b * y0, a * x1 + b * y0, a * x0 + b * y1, a * x1 + b * y1]
    const ys = [c * x0 + d * y0, c * x1 + d * y0, c * x0 + d * y1, c * x1 + d * y1]
    return [Math.min(...xs) + tx, Math.min(...ys) + ty, Math.max(...xs) + tx, Math.max(...ys) + ty]
  })
  if (hulls.length === 0) return { boxes: zeros([0, 4]), kept: [] }
  const inside = clipBoxes(hulls, size)
  const [whole, visible] = [boxArea(hulls), boxArea(inside)]
  const least = options.minVisibility ?? 0
  const kept = hulls
    .map((_, i) => i)
    .filter((i) => (visible[i] as number) > 0 && (visible[i] as number) >= least * (whole[i] as number))
  return { boxes: kept.length === 0 ? zeros([0, 4]) : tensor(kept.map((i) => [...(inside[i] as BoxCoords)])), kept }
}
