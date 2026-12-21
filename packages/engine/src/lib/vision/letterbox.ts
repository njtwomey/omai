/**
 * Bringing pictures of any size to one shape: letterboxing (the whole picture, the rest padded, Pillow's
 * `ImageOps.pad`), covering (the shape filled, the excess cut, `ImageOps.fit`) and cropping at full resolution
 * (torchvision's `center_crop`). Each gives the matrix that takes input points to output points, so boxes move with the
 * pixels.
 */

import { OmaiError, roundHalfEven } from '../base/index.ts'
import { type Generated, type ImageData, requireImages, withLatents } from '../data/index.ts'
import { image as imageOps } from '../signal/index.ts'
import {
  pad,
  primalOf,
  promoteFloat,
  sliceAxis,
  stack,
  type Tensor,
  type TensorLike,
  tensor,
  type Value,
} from '../tensor/index.ts'
import { annotatedData, annotatedImages, warpAnnotated } from './_annotated.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** A picture brought to another shape. */
export interface ShapedImage {
  /** `[oh, ow]` or `[oh, ow, c]`. */
  readonly image: Tensor
  /** The `[3, 3]` matrix that takes a point `(x, y)` of the input to the output, for {@link warpBoxes}. */
  readonly matrix: Tensor
  /** Where the input lies in the output, `[top, left, height, width]`; the rest is fill. */
  readonly content: readonly [number, number, number, number]
}

/** Where a shape comes from: the size, the share of the spare room left before the picture, and the padding value. */
export interface CropOptions {
  /** Where the window or the picture sits, `[x, y]` from 0 (left, top) to 1 (right, bottom) (default the middle). */
  readonly centering?: readonly [number, number]
  /** The value of padding (default 0). */
  readonly fill?: number
}

/** Options of {@link letterbox}. */
export interface LetterboxOptions extends CropOptions {
  /** How the picture is resized (default 'bilinear'). */
  readonly method?: imageOps.ResampleMethod
}

/** Options of {@link coverCrop}. */
export interface CoverOptions {
  readonly centering?: readonly [number, number]
  /** How the window is resized (default 'bilinear'). */
  readonly method?: imageOps.ResampleMethod
}

interface Checked {
  readonly image: Tensor
  readonly h: number
  readonly w: number
  readonly oh: number
  readonly ow: number
  readonly cx: number
  readonly cy: number
}

function checked(
  x: TensorLike,
  size: readonly [number, number],
  centering: readonly [number, number] | undefined,
  name: string,
): Checked {
  const image = concrete((promoteFloat(x) as [Value])[0])
  if (image.shape.length !== 2 && image.shape.length !== 3)
    throw new OmaiError('shape', `${name}: images are [h, w] or [h, w, c]`)
  const [h = 0, w = 0] = image.shape
  const [oh, ow] = size
  if (!(Number.isInteger(oh) && Number.isInteger(ow) && oh > 0 && ow > 0 && h > 0 && w > 0))
    throw new OmaiError('value', `${name}: sizes must be positive whole numbers, got ${h} by ${w} to ${oh} by ${ow}`)
  const [cx, cy] = centering ?? [0.5, 0.5]
  if (!(cx >= 0 && cx <= 1 && cy >= 0 && cy <= 1))
    throw new OmaiError('value', `${name}: centering is two numbers from 0 to 1`)
  return { image, h, w, oh, ow, cx, cy }
}

const scaled = (sx: number, sy: number, tx: number, ty: number): Tensor =>
  tensor([
    [sx, 0, tx],
    [0, sy, ty],
    [0, 0, 1],
  ])

/** The image padded to `[oh, ow]` with its top-left corner at `(top, left)`. */
function placed(image: Tensor, oh: number, ow: number, top: number, left: number, fill: number): Tensor {
  const [h = 0, w = 0] = image.shape
  const widths: [number, number][] = [
    [top, oh - h - top],
    [left, ow - w - left],
  ]
  if (image.shape.length === 3) widths.push([0, 0])
  return concrete(pad(image, widths, fill))
}

/**
 * Resize a picture to fit inside a shape without changing its proportions, and pad the rest (Pillow's `ImageOps.pad`):
 * what detectors do to feed pictures of any shape to a network of one input size.
 *
 * @param x - Image `[h, w]` or `[h, w, c]`.
 * @param size - The output `[height, width]`.
 * @param options - The resize method, the padding value and where the picture sits.
 * @returns The padded picture, the matrix that moves points with it and where the picture lies.
 * @throws OmaiError with code `shape` for a wrong rank, `value` for a bad size or centering.
 * @concept image-resizing
 * @index function Fit a picture into a shape and pad the rest.
 * @example
 * ```ts
 * import { toArray } from 'omai-engine/tensor'
 * import { letterbox } from 'omai-engine/vision'
 * const out = letterbox([[1, 1]], [2, 2], { method: 'nearest' })
 * toArray(out.image) // => [[1, 1], [0, 0]]
 * out.content // => [0, 0, 1, 2]
 * ```
 */
export function letterbox(x: TensorLike, size: readonly [number, number], options: LetterboxOptions = {}): ShapedImage {
  const { image, h, w, oh, ow, cx, cy } = checked(x, size, options.centering, 'letterbox')
  let [nh, nw] = [oh, ow]
  if (w / h > ow / oh) nh = Math.max(1, roundHalfEven((h / w) * ow))
  else if (w / h < ow / oh) nw = Math.max(1, roundHalfEven((w / h) * oh))
  const left = roundHalfEven((ow - nw) * cx)
  const top = roundHalfEven((oh - nh) * cy)
  const resized = imageOps.resample(image, [nh, nw], { method: options.method ?? 'bilinear' })
  return {
    image: placed(resized, oh, ow, top, left, options.fill ?? 0),
    matrix: scaled(nw / w, nh / h, left, top),
    content: [top, left, nh, nw],
  }
}

/**
 * Resize a picture to fill a shape without changing its proportions, cutting off what sticks out (Pillow's
 * `ImageOps.fit`, CSS `object-fit: cover`).
 *
 * @param x - Image `[h, w]` or `[h, w, c]`.
 * @param size - The output `[height, width]`.
 * @param options - The resize method and which part to keep.
 * @returns The picture, the matrix that moves points with it and the whole output as its content.
 * @throws OmaiError with code `shape` for a wrong rank, `value` for a bad size or centering.
 * @concept image-resizing
 * @index function Fill a shape with a picture, cutting the excess.
 * @example
 * ```ts
 * import { toArray } from 'omai-engine/tensor'
 * import { coverCrop } from 'omai-engine/vision'
 * toArray(coverCrop([[1, 2, 3, 4], [5, 6, 7, 8]], [2, 2], { method: 'nearest' }).image) // => [[2, 3], [6, 7]]
 * ```
 */
export function coverCrop(x: TensorLike, size: readonly [number, number], options: CoverOptions = {}): ShapedImage {
  const { image, h, w, oh, ow, cx, cy } = checked(x, size, options.centering, 'coverCrop')
  let [ch, cw] = [h, w]
  if (w / h > ow / oh) cw = (ow / oh) * h
  else if (w / h < ow / oh) ch = w / (ow / oh)
  const [left, top] = [(w - cw) * cx, (h - ch) * cy]
  const box = [left, top, Math.min(w, left + cw), Math.min(h, top + ch)] as const
  return {
    image: imageOps.resample(image, [oh, ow], { method: options.method ?? 'bilinear', box }),
    matrix: scaled(ow / cw, oh / ch, (-left * ow) / cw, (-top * oh) / ch),
    content: [0, 0, oh, ow],
  }
}

/**
 * Cut a window of a shape out of a picture at its own resolution, padding where the picture is smaller (torchvision's
 * `center_crop`; the centering moves the window).
 *
 * @param x - Image `[h, w]` or `[h, w, c]`.
 * @param size - The window's `[height, width]`.
 * @param options - Where the window sits and the padding value.
 * @returns The window, the matrix that moves points with it and where the picture's pixels lie.
 * @throws OmaiError with code `shape` for a wrong rank, `value` for a bad size or centering.
 * @concept image-resizing
 * @index function Crop or pad a picture to a shape at its own resolution.
 * @example
 * ```ts
 * import { toArray } from 'omai-engine/tensor'
 * import { cropToShape } from 'omai-engine/vision'
 * toArray(cropToShape([[1, 2, 3, 4]], [1, 2]).image) // => [[2, 3]]
 * toArray(cropToShape([[7]], [1, 3]).image) // => [[0, 7, 0]]
 * ```
 */
export function cropToShape(x: TensorLike, size: readonly [number, number], options: CropOptions = {}): ShapedImage {
  const { image, h, w, oh, ow, cx, cy } = checked(x, size, options.centering, 'cropToShape')
  // The window's left and top edges in the input; negative where the picture is padded.
  const edge = (full: number, out: number, at: number): number =>
    full >= out ? roundHalfEven((full - out) * at) : -Math.floor((out - full) * at)
  const [x0, y0] = [edge(w, ow, cx), edge(h, oh, cy)]
  const [top, left] = [Math.max(0, -y0), Math.max(0, -x0)]
  const [kh, kw] = [Math.min(oh - top, h - Math.max(0, y0)), Math.min(ow - left, w - Math.max(0, x0))]
  const rows = sliceAxis(image, 0, Math.max(0, y0), Math.max(0, y0) + kh)
  const window = concrete(sliceAxis(rows, 1, Math.max(0, x0), Math.max(0, x0) + kw))
  return {
    image: placed(window, oh, ow, top, left, options.fill ?? 0),
    matrix: scaled(1, 1, 0 - x0, 0 - y0),
    content: [top, left, kh, kw],
  }
}

/** Options of {@link resizeShorterSide}. */
export interface ShorterSideOptions {
  /** How the picture is resized (default 'bilinear'). */
  readonly method?: imageOps.ResampleMethod
  /** The most the longer side may be: past it, the shorter side gives way (torchvision's `max_size`). */
  readonly maxSize?: number
}

/**
 * Resize a picture so that its shorter side has a given length and its proportions stay (torchvision's `Resize` with one
 * number): the longer side is the same multiple of the shorter, rounded down. With `maxSize` the longer side is held to
 * it and the shorter shrinks in proportion.
 *
 * @param x - Image `[h, w]` or `[h, w, c]`.
 * @param side - The length of the shorter side after resizing.
 * @param options - The resize method and the most the longer side may be.
 * @returns The resized picture, the matrix that moves points with it and where it lies (all of the output).
 * @throws OmaiError with code `shape` for a wrong rank, `value` for a side that is not a positive whole number or a
 *   `maxSize` that is not larger than it.
 * @concept image-resizing
 * @index function Resize a picture so its shorter side has a given length.
 * @example
 * ```ts
 * import { zeros } from 'omai-engine/tensor'
 * import { resizeShorterSide } from 'omai-engine/vision'
 * resizeShorterSide(zeros([4, 6]), 2).image.shape // => [2, 3]
 * resizeShorterSide(zeros([4, 12]), 2, { maxSize: 5 }).image.shape // => [1, 5]
 * ```
 */
export function resizeShorterSide(x: TensorLike, side: number, options: ShorterSideOptions = {}): ShapedImage {
  const image = concrete((promoteFloat(x) as [Value])[0])
  if (image.shape.length !== 2 && image.shape.length !== 3)
    throw new OmaiError('shape', 'resizeShorterSide: images are [h, w] or [h, w, c]')
  const [h = 0, w = 0] = image.shape
  if (!(Number.isInteger(side) && side > 0 && h > 0 && w > 0))
    throw new OmaiError('value', `resizeShorterSide: the side must be a positive whole number, got ${side}`)
  const most = options.maxSize
  if (most !== undefined && !(Number.isInteger(most) && most > side))
    throw new OmaiError('value', `resizeShorterSide: maxSize must be a whole number above the side, got ${most}`)
  const [short, long] = w <= h ? [w, h] : [h, w]
  let [newShort, newLong] = [side, Math.trunc((side * long) / short)]
  if (most !== undefined && newLong > most) [newShort, newLong] = [Math.trunc((most * newShort) / newLong), most]
  const [oh, ow] = w <= h ? [newLong, newShort] : [newShort, newLong]
  return {
    image: imageOps.resample(image, [oh, ow], { method: options.method ?? 'bilinear' }),
    matrix: scaled(ow / w, oh / h, 0, 0),
    content: [0, 0, oh, ow],
  }
}

/** Options of {@link withImageShape}. */
export interface ImageShapeOptions extends LetterboxOptions {
  /** The `[height, width]` every picture gets. */
  readonly size: readonly [number, number]
  /** {@link letterbox} (default), {@link coverCrop} or {@link cropToShape}. */
  readonly mode?: 'letterbox' | 'cover' | 'crop'
  /** The least share of a moved box that must stay in the picture (default 0). */
  readonly minVisibility?: number
}

/**
 * Bring every image of a dataset to one shape, its boxes and mask moving with the pixels (masks by their nearest pixel,
 * padded with class 0).
 *
 * @param input - Images and their truth.
 * @param options - The shape, how to reach it, and the options of that way.
 * @returns The reshaped images; `truth.latents` holds `imageShape` (`[n, 3, 3]`, input to output) and `keptBoxes`, per
 *   image the indices of the boxes that remain.
 * @throws OmaiError with code `value` for data that are not images or a bad size, mode or centering.
 * @concept image-resizing
 * @index function Bring a dataset of images and their boxes to one shape.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { toArray } from 'omai-engine/tensor'
 * import { withImageShape } from 'omai-engine/vision'
 * const d = asGenerated(images([[[1, 1]]], { boxes: [[[0, 0, 2, 1]]] }))
 * const out = withImageShape(d, { size: [4, 4] })
 * out.data.images.shape // => [1, 4, 4, 1]
 * toArray(out.data.boxes![0]!) // => [[0, 1, 4, 3]]
 * ```
 */
export function withImageShape(input: Generated, options: ImageShapeOptions): Generated<ImageData> {
  const { data } = requireImages(input, 'withImageShape')
  const mode = options.mode ?? 'letterbox'
  if (mode !== 'letterbox' && mode !== 'cover' && mode !== 'crop')
    throw new OmaiError('value', `withImageShape: no mode ${String(mode)}`)
  const shape = mode === 'letterbox' ? letterbox : mode === 'cover' ? coverCrop : cropToShape
  const done = annotatedImages(data).map((item) => {
    const out = shape(item.image, options.size, options)
    // The warp moves boxes and mask; the picture itself is the antialiased resize.
    const moved = warpAnnotated(item, out.matrix, { ...options, size: options.size, order: 0, fill: 0 })
    return { matrix: out.matrix, item: { ...moved, image: out.image }, kept: moved.kept }
  })
  return {
    data: annotatedData(
      data,
      done.map((d) => d.item),
    ),
    truth: withLatents(input, {
      imageShape: stack(
        done.map((d) => d.matrix),
        0,
      ),
      keptBoxes: done.map((d) => d.kept),
    }),
  }
}
