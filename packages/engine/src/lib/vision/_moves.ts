/**
 * Moving an image's annotations with its pixels under an affine map `q = A p + t` of continuous coordinates (the origin at
 * the top-left corner, a pixel's centre at half-integers): the pixels and masks are sampled back through the inverse with
 * `signal`'s `affineTransform`, and each box becomes the upright box of its mapped corners, clipped to the image.
 */

import type { ImageData } from '../data/index.ts'
import { image as imageOps } from '../signal/index.ts'
import {
  add,
  cast,
  concat,
  greater,
  logicalAnd,
  matmul,
  max,
  maximum,
  min,
  minimum,
  nonzero,
  reshape,
  sliceAxis,
  stack,
  type Tensor,
  type TensorLike,
  take,
  tensor,
} from '../tensor/index.ts'

/** `q = [[a, b], [c, d]] p + [tx, ty]` with `p = (x, y)`. */
export interface Affine {
  readonly a: number
  readonly b: number
  readonly c: number
  readonly d: number
  readonly tx: number
  readonly ty: number
}

/** What a warp of one image reads: how pixels outside are filled and how they are interpolated. */
export interface WarpOptions {
  readonly fill?: number
  /** 1 (default) bilinear, 0 nearest; masks are always nearest. */
  readonly order?: 0 | 1
}

/** The output-index to input-index map of an affine, in (row, column) order. */
function backwards(m: Affine): { matrix: number[][]; offset: number[] } {
  const det = m.a * m.d - m.b * m.c
  const [ia, ib, ic, id] = [m.d / det, -m.b / det, -m.c / det, m.a / det]
  const ox = ia * (0.5 - m.tx) + ib * (0.5 - m.ty) - 0.5
  const oy = ic * (0.5 - m.tx) + id * (0.5 - m.ty) - 0.5
  return {
    matrix: [
      [id, ic],
      [ib, ia],
    ],
    offset: [oy, ox],
  }
}

/** An image `[h, w, c]` moved by the affine, `[oh, ow, c]`. */
export function warpImage(
  img: TensorLike,
  m: Affine,
  size: readonly [number, number],
  channels: number,
  options: WarpOptions = {},
): Tensor {
  const { matrix, offset } = backwards(m)
  const full = [
    [...(matrix[0] as number[]), 0],
    [...(matrix[1] as number[]), 0],
    [0, 0, 1],
  ]
  return imageOps.affineTransform(img, full, {
    offset: [...offset, 0],
    outputShape: [size[0], size[1], channels],
    order: options.order ?? 1,
    mode: 'grid-constant',
    cval: options.fill ?? 0,
  })
}

/** A mask `[h, w]` of classes moved by the affine, nearest neighbour, 0 outside. */
export function warpMask(mask: TensorLike, m: Affine, size: readonly [number, number]): Tensor<'int32'> {
  const { matrix, offset } = backwards(m)
  const moved = imageOps.affineTransform(cast(mask as Tensor, 'float64'), matrix, {
    offset,
    outputShape: [...size],
    order: 0,
    mode: 'grid-constant',
    cval: 0,
  })
  return cast(moved, 'int32') as Tensor<'int32'>
}

/** The boxes of one image moved by the affine and clipped to `[0, w] x [0, h]`; those left without area are dropped. */
export function movedBoxes(
  boxes: Tensor,
  labels: Tensor<'int32'> | undefined,
  m: Affine,
  size: readonly [number, number],
): { readonly boxes: Tensor; readonly labels: Tensor<'int32'> | undefined } {
  const k = boxes.shape[0] ?? 0
  if (k === 0) return { boxes, labels }
  const [h, w] = size
  // The four corners of each box, [k, 4, 2].
  const picks = tensor([0, 1, 2, 1, 0, 3, 2, 3], { dtype: 'int32' })
  const corners = reshape(take(boxes, picks, 1), [k, 4, 2])
  const turned = add(
    matmul(
      corners,
      tensor([
        [m.a, m.c],
        [m.b, m.d],
      ]),
    ),
    tensor([m.tx, m.ty]),
  )
  const low = maximum(min(turned, 1), 0)
  const high = minimum(max(turned, 1), tensor([w, h]))
  const column = (x: Tensor, j: number): Tensor => reshape(sliceAxis(x, 1, j, j + 1), [k]) as Tensor
  const wide = greater(column(high as Tensor, 0), column(low as Tensor, 0))
  const tall = greater(column(high as Tensor, 1), column(low as Tensor, 1))
  const kept = nonzero(logicalAnd(wide, tall))[0] as Tensor<'int32'>
  return {
    boxes: take(concat([low, high], 1) as Tensor, kept, 0) as Tensor,
    labels: labels === undefined ? undefined : (take(labels, kept, 0) as Tensor<'int32'>),
  }
}

/** The annotations of image `i` moved by the affine: its boxes, their labels and its mask. */
export function movedAnnotations(
  data: ImageData,
  i: number,
  m: Affine,
  size: readonly [number, number],
): { readonly boxes?: Tensor; readonly boxLabels?: Tensor<'int32'>; readonly mask?: Tensor<'int32'> } {
  const own = data.boxes?.[i]
  const moved = own === undefined ? undefined : movedBoxes(own, data.boxLabels?.[i], m, size)
  const [, h = 0, w = 0] = data.images.shape
  const mask =
    data.masks === undefined ? undefined : warpMask(reshape(sliceAxis(data.masks, 0, i, i + 1), [h, w]), m, size)
  return {
    ...(moved === undefined ? {} : { boxes: moved.boxes }),
    ...(moved?.labels === undefined ? {} : { boxLabels: moved.labels }),
    ...(mask === undefined ? {} : { mask }),
  }
}

/** The data with new images `[n, h, w, c]` and, for each image, its moved annotations. */
export function withMoved(data: ImageData, images: Tensor, moved: ReturnType<typeof movedAnnotations>[]): ImageData {
  const { boxes: _b, boxLabels: _bl, masks: _m, ...rest } = data
  const boxes = data.boxes === undefined ? undefined : moved.map((m) => m.boxes as Tensor)
  const boxLabels = data.boxLabels === undefined ? undefined : moved.map((m) => m.boxLabels as Tensor<'int32'>)
  const masks =
    data.masks === undefined ? undefined : (stack(moved.map((m) => m.mask as Tensor<'int32'>)) as Tensor<'int32'>)
  return {
    ...rest,
    images,
    ...(boxes === undefined ? {} : { boxes }),
    ...(boxLabels === undefined ? {} : { boxLabels }),
    ...(masks === undefined ? {} : { masks }),
  }
}
