/**
 * One image of a batch with what is drawn on it (boxes, their classes, a mask), and the warps that move all of them
 * together. The augmentations and the resizing to a shape share it. Private to vision.
 */

import { type ImageData, imageDims } from '../data/index.ts'
import {
  cast,
  primalOf,
  reshape,
  round,
  sliceAxis,
  stack,
  type Tensor,
  take,
  tensor,
  type Value,
} from '../tensor/index.ts'
import { type WarpOptions, warpBoxes, warpImage } from './affine.ts'

const concrete = (x: Value): Tensor => primalOf(x) as Tensor

/** One image of a batch with its annotations, as warps take and give them. */
export interface AnnotatedImage {
  /** `[h, w, c]`. */
  readonly image: Tensor
  readonly boxes: Tensor | null
  readonly boxLabels: Tensor<'int32'> | null
  /** A class per pixel `[h, w]`. */
  readonly mask: Tensor<'int32'> | null
}

/** Image `i` of a dataset with its boxes and mask. */
export function annotatedImage(data: ImageData, i: number): AnnotatedImage {
  const { h, w, c } = imageDims(data)
  return {
    image: concrete(reshape(sliceAxis(data.images, 0, i, i + 1), [h, w, c])),
    boxes: data.boxes?.[i] ?? null,
    boxLabels: data.boxLabels?.[i] ?? null,
    mask:
      data.masks === undefined
        ? null
        : (concrete(reshape(sliceAxis(data.masks, 0, i, i + 1), [h, w])) as Tensor<'int32'>),
  }
}

/** Images with their annotations put back into a dataset; boxes and masks stay only when every image has them. */
export function annotatedData(data: ImageData, items: readonly AnnotatedImage[]): ImageData {
  const { boxes: _b, boxLabels: _bl, masks: _m, ...rest } = data
  const boxes = items.map((item) => item.boxes)
  const labels = items.map((item) => item.boxLabels)
  const masks = items.map((item) => item.mask)
  return {
    ...rest,
    images: concrete(
      stack(
        items.map((item) => item.image),
        0,
      ),
    ),
    ...(boxes.every((b) => b !== null) ? { boxes: boxes as Tensor[] } : {}),
    ...(labels.every((b) => b !== null) ? { boxLabels: labels as Tensor<'int32'>[] } : {}),
    ...(masks.every((m) => m !== null) ? { masks: concrete(stack(masks as Tensor[], 0)) as Tensor<'int32'> } : {}),
  }
}

/** An annotated image warped: pixels with the options given, boxes with the matrix, the mask by its nearest pixel. */
export function warpAnnotated(
  item: AnnotatedImage,
  matrix: Tensor,
  options: WarpOptions & { readonly minVisibility?: number } = {},
): AnnotatedImage & { readonly kept: readonly number[] } {
  const [h = 0, w = 0] = options.size ?? item.image.shape
  const moved = item.boxes === null ? null : warpBoxes(item.boxes, matrix, [h, w], options)
  return {
    image: warpImage(item.image, matrix, options),
    boxes: moved?.boxes ?? null,
    boxLabels:
      moved === null || item.boxLabels === null
        ? null
        : (concrete(take(item.boxLabels, tensor([...moved.kept], { dtype: 'int32' }), 0)) as Tensor<'int32'>),
    mask:
      item.mask === null
        ? null
        : (concrete(
            cast(round(warpImage(item.mask, matrix, { ...options, order: 0, fill: 0 })), 'int32'),
          ) as Tensor<'int32'>),
    kept: moved?.kept ?? [],
  }
}
