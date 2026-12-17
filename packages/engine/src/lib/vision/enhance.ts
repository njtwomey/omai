/**
 * Photometric adjustments of an image, the operations augmentation pipelines are made of: brightness, contrast,
 * saturation and sharpness by blending with a degenerate image (as torchvision and Pillow's `ImageEnhance` do), auto
 * contrast, posterising, solarising and equalising. Images are `[h, w, c]` (or batches `[n, h, w, c]`) with values in
 * [0, 1], and every result is clipped to that range.
 */

import { OmaiError } from '../base/index.ts'
import {
  add,
  clip,
  concat,
  div,
  floor,
  greater,
  greaterEqual,
  matmul,
  max,
  mean,
  min,
  mul,
  primalOf,
  promoteFloat,
  reshape,
  round,
  sliceAxis,
  stack,
  sub,
  type Tensor,
  type TensorLike,
  tensor,
  type Value,
  where,
} from '../tensor/index.ts'
import { equalizeHist } from './histograms.ts'

/** The BT.601 luma weights as a column, so `matmul(x, LUMA)` is the grey of RGB images. */
const LUMA = tensor([[0.299], [0.587], [0.114]])

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** An image or a batch of images, with its rank and channel count. */
function imageOf(x: TensorLike, name: string): { image: Value; rank: number; channels: number } {
  const image = (promoteFloat(x) as [Value])[0]
  const rank = image.shape.length
  const channels = image.shape[rank - 1] ?? 0
  if ((rank !== 3 && rank !== 4) || (channels !== 1 && channels !== 3))
    throw new OmaiError(
      'shape',
      `${name}: images are [h, w, c] or [n, h, w, c] with 1 or 3 channels, got [${image.shape}]`,
    )
  return { image, rank, channels }
}

const greyOf = (image: Value, channels: number): Value => (channels === 3 ? matmul(image, LUMA) : image)

/** `other + factor (x - other)`, clipped: the blend every enhancement is. */
const blend = (x: Value, other: Value | number, factor: TensorLike): Tensor =>
  concrete(clip(add(mul(sub(x, other), factor), other), 0, 1))

/**
 * Change the brightness: every value times `factor` (0 black, 1 unchanged), as Pillow's `ImageEnhance.Brightness` and
 * torchvision's `adjust_brightness`.
 *
 * @param x - Image `[h, w, c]` or batch `[n, h, w, c]`.
 * @param factor - A number, or a tensor that broadcasts against `x` (one per image: `[n, 1, 1, 1]`).
 * @returns The adjusted image.
 * @throws OmaiError with code `shape` for something that is not an image with 1 or 3 channels.
 * @concept colour
 * @index function Change an image's brightness.
 * @example
 * ```ts
 * import { adjustBrightness } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(adjustBrightness([[[0.2], [0.6]]], 2)) // => [[[0.4], [1]]]
 * ```
 */
export function adjustBrightness(x: TensorLike, factor: TensorLike): Tensor {
  return blend(imageOf(x, 'adjustBrightness').image, 0, factor)
}

/**
 * Change the contrast: blend with the image's mean grey (0 flat, 1 unchanged), as torchvision's `adjust_contrast`.
 *
 * @param x - Image `[h, w, c]` or batch `[n, h, w, c]`.
 * @param factor - A number, or a tensor that broadcasts against `x`.
 * @returns The adjusted image.
 * @throws OmaiError with code `shape` for something that is not an image with 1 or 3 channels.
 * @concept colour
 * @index function Change an image's contrast.
 * @example
 * ```ts
 * import { adjustContrast } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(adjustContrast([[[0.25], [0.75]]], 0)) // => [[[0.5], [0.5]]]
 * ```
 */
export function adjustContrast(x: TensorLike, factor: TensorLike): Tensor {
  const { image, rank, channels } = imageOf(x, 'adjustContrast')
  const middle = mean(greyOf(image, channels), [rank - 3, rank - 2, rank - 1], true)
  return blend(image, middle, factor)
}

/**
 * Change the saturation: blend each pixel with its own grey (0 grey, 1 unchanged), as torchvision's
 * `adjust_saturation` and Pillow's `ImageEnhance.Color`. One-channel images have no colour and come back unchanged.
 *
 * @param x - Image `[h, w, c]` or batch `[n, h, w, c]`.
 * @param factor - A number, or a tensor that broadcasts against `x`.
 * @returns The adjusted image.
 * @throws OmaiError with code `shape` for something that is not an image with 1 or 3 channels.
 * @concept colour
 * @index function Change an image's colour saturation.
 * @example
 * ```ts
 * import { adjustSaturation } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(adjustSaturation([[[1, 0, 0]]], 0)) // => [[[0.299, 0.299, 0.299]]]
 * ```
 */
export function adjustSaturation(x: TensorLike, factor: TensorLike): Tensor {
  const { image, channels } = imageOf(x, 'adjustSaturation')
  return blend(image, greyOf(image, channels), factor)
}

/**
 * Change the sharpness: blend with a smoothed copy (the 3 by 3 kernel of ones with 5 at the centre, over 13; border
 * pixels are not smoothed), so 0 is blurred, 1 unchanged and above 1 sharpened. torchvision's `adjust_sharpness` and
 * Pillow's `ImageEnhance.Sharpness`.
 *
 * @param x - Image `[h, w, c]` or batch `[n, h, w, c]`.
 * @param factor - A number, or a tensor that broadcasts against `x`.
 * @returns The adjusted image (unchanged when a side is below 3 pixels).
 * @throws OmaiError with code `shape` for something that is not an image with 1 or 3 channels.
 * @concept image-filtering
 * @index function Change an image's sharpness.
 * @example
 * ```ts
 * import { adjustSharpness } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(adjustSharpness([[[0], [0], [0]], [[0], [0.65], [0]], [[0], [0], [0]]], 0))[1] // => [[0], [0.25], [0]]
 * ```
 */
export function adjustSharpness(x: TensorLike, factor: TensorLike): Tensor {
  const { image, rank } = imageOf(x, 'adjustSharpness')
  const [rows, cols] = [rank - 3, rank - 2]
  const [h, w] = [image.shape[rows] ?? 0, image.shape[cols] ?? 0]
  if (h < 3 || w < 3) return concrete(image)
  const window = (dr: number, dc: number): Value =>
    sliceAxis(sliceAxis(image, rows, dr, h - 2 + dr), cols, dc, w - 2 + dc)
  let total: Value = mul(window(1, 1), 4)
  for (let dr = 0; dr < 3; dr++) for (let dc = 0; dc < 3; dc++) total = add(total, window(dr, dc))
  const inner = div(total, 13)
  // The border keeps the original pixels: put the smoothed inside back between them.
  const middle = sliceAxis(image, rows, 1, h - 1)
  const across = concat([sliceAxis(middle, cols, 0, 1), inner, sliceAxis(middle, cols, w - 1, w)], cols)
  const smooth = concat([sliceAxis(image, rows, 0, 1), across, sliceAxis(image, rows, h - 1, h)], rows)
  return blend(image, smooth, factor)
}

/**
 * Auto contrast: stretch each channel of each image so that its darkest value becomes 0 and its brightest 1
 * (torchvision's `autocontrast`, Pillow's `ImageOps.autocontrast`). A channel with one value is left alone.
 *
 * @param x - Image `[h, w, c]` or batch `[n, h, w, c]`.
 * @returns The stretched image.
 * @throws OmaiError with code `shape` for something that is not an image with 1 or 3 channels.
 * @concept contrast-stretching
 * @index function Stretch each channel to the full range.
 * @example
 * ```ts
 * import { autoContrast } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(autoContrast([[[0.25], [0.5], [0.75]]])) // => [[[0], [0.5], [1]]]
 * ```
 */
export function autoContrast(x: TensorLike): Tensor {
  const { image, rank } = imageOf(x, 'autoContrast')
  const lo = min(image, [rank - 3, rank - 2], true)
  const hi = max(image, [rank - 3, rank - 2], true)
  const varies = greater(hi, lo)
  return concrete(where(varies, div(sub(image, lo), where(varies, sub(hi, lo), 1)), image))
}

/**
 * Posterise: keep only the top `bits` bits of each value read as a byte (torchvision's and Pillow's `posterize`).
 *
 * @param x - Image `[h, w, c]` or batch `[n, h, w, c]`.
 * @param bits - Bits kept, 1 to 8.
 * @returns The image with at most `2^bits` levels per channel.
 * @throws OmaiError with code `value` for bits outside 1 to 8, `shape` for something that is not an image.
 * @concept quantisation
 * @index function Posterise an image to a few bits per channel.
 * @example
 * ```ts
 * import { posterize } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(posterize([[[0.1], [0.9]]], 1)) // => [[[0], [0.5019607843137255]]]
 * ```
 */
export function posterize(x: TensorLike, bits: number): Tensor {
  if (!(Number.isInteger(bits) && bits >= 1 && bits <= 8))
    throw new OmaiError('value', `posterize: bits must be a whole number from 1 to 8, got ${bits}`)
  const { image } = imageOf(x, 'posterize')
  const step = 2 ** (8 - bits)
  return concrete(div(mul(floor(div(round(mul(image, 255)), step)), step), 255))
}

/**
 * Solarise: invert every value at or above the threshold.
 *
 * @param x - Image `[h, w, c]` or batch `[n, h, w, c]`.
 * @param threshold - Values from here up are replaced by `1 - x` (default 0.5).
 * @returns The solarised image.
 * @throws OmaiError with code `shape` for something that is not an image with 1 or 3 channels.
 * @concept colour
 * @index function Invert the bright pixels of an image.
 * @example
 * ```ts
 * import { solarize } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(solarize([[[0.25], [0.75]]])) // => [[[0.25], [0.25]]]
 * ```
 */
export function solarize(x: TensorLike, threshold = 0.5): Tensor {
  const { image } = imageOf(x, 'solarize')
  return concrete(where(greaterEqual(image, threshold), sub(1, image), image))
}

/**
 * Equalise the histogram of each channel of an image on its own, by {@link equalizeHist}.
 *
 * @param x - Image `[h, w, c]` or batch `[n, h, w, c]`.
 * @returns The equalised image.
 * @throws OmaiError with code `shape` for something that is not an image with 1 or 3 channels.
 * @concept histogram-equalisation
 * @index function Equalise each channel's histogram.
 * @example
 * ```ts
 * import { equalizeChannels } from 'omai-engine/vision'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(equalizeChannels([[[0.2], [0.4], [0.6]]])) // => [[[0], [0.5019607843137255], [1]]]
 * ```
 */
export function equalizeChannels(x: TensorLike): Tensor {
  const { image, rank, channels } = imageOf(x, 'equalizeChannels')
  if (rank === 4)
    return concrete(
      stack(
        Array.from({ length: image.shape[0] ?? 0 }, (_, i) =>
          equalizeChannels(reshape(sliceAxis(image, 0, i, i + 1), image.shape.slice(1))),
        ),
        0,
      ),
    )
  const planes = Array.from({ length: channels }, (_, c) =>
    equalizeHist(reshape(sliceAxis(image, 2, c, c + 1), image.shape.slice(0, 2))),
  )
  return concrete(stack(planes, 2))
}
