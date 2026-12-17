/**
 * Random affine augmentation of images: each image turned, sheared, scaled and shifted by drawn amounts, its boxes and
 * mask moving with the pixels.
 */

import { OmaiError } from '../base/index.ts'
import { type Generated, type ImageData, imageDims, requireImages, withLatents } from '../data/index.ts'
import { type Key, uniform } from '../random/index.ts'
import { stack, tensor, toFlat } from '../tensor/index.ts'
import { annotatedData, annotatedImage, warpAnnotated } from './_annotated.ts'
import { affineMatrix } from './affine.ts'

/** Options of {@link withRandomAffine}. */
export interface RandomAffineOptions {
  /** The rotation is drawn from `[-degrees, degrees]`, or from the range given (default 0). */
  readonly degrees?: number | readonly [number, number]
  /** The largest shift as shares of the width and height (default none). */
  readonly translate?: readonly [number, number]
  /** The range of the scale factor (default `[1, 1]`). */
  readonly scale?: readonly [number, number]
  /** The horizontal shear is drawn from `[-shear, shear]` degrees, or from the range given (default 0). */
  readonly shear?: number | readonly [number, number]
  /** The chance that an image is warped (default 1). */
  readonly p?: number
  /** 1 bilinear (default) or 0 nearest. */
  readonly order?: 0 | 1
  /** The value outside the image (default 0). */
  readonly fill?: number
  /** The least share of a moved box that must stay in the picture (default 0). */
  readonly minVisibility?: number
  readonly key: Key
}

const range = (v: number | readonly [number, number] | undefined): readonly [number, number] =>
  typeof v === 'number' ? [-v, v] : (v ?? [0, 0])

/**
 * Random affine augmentation (torchvision's `RandomAffine`): each image is rotated, sheared, scaled and shifted by
 * amounts drawn from the ranges, the output keeping the input's size. Bounding boxes and masks move with the pixels.
 *
 * @param input - Images and their truth.
 * @param options - The ranges, the chance of warping and the key.
 * @returns The warped images; `truth.latents` holds the matrices `affine` (`[n, 3, 3]`, input to output), the drawn
 *   `angles`, `translations` (`[n, 2]`, pixels), `scales` and `shears`, and `keptBoxes`, per image the indices of the
 *   boxes that remain.
 * @throws OmaiError with code `value` for ranges that are not ordered, a scale that is not positive or a chance outside
 *   [0, 1].
 * @concept data-augmentation
 * @index function Random affine augmentation that moves boxes and masks.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { withRandomAffine } from 'omai-engine/vision'
 * const d = asGenerated(images([[[0, 1], [1, 0]]], { boxes: [[[0, 0, 1, 1]]] }))
 * withRandomAffine(d, { degrees: 90, key: key(0) }).data.images.shape // => [1, 2, 2, 1]
 * ```
 */
export function withRandomAffine(input: Generated, options: RandomAffineOptions): Generated<ImageData> {
  const { data } = requireImages(input, 'withRandomAffine')
  const { n, h, w } = imageDims(data)
  const [a0, a1] = range(options.degrees)
  const [s0, s1] = options.scale ?? [1, 1]
  const [h0, h1] = range(options.shear)
  const [mx, my] = options.translate ?? [0, 0]
  const p = options.p ?? 1
  if (!(a0 <= a1 && h0 <= h1 && s0 > 0 && s0 <= s1 && mx >= 0 && my >= 0 && p >= 0 && p <= 1))
    throw new OmaiError('value', 'withRandomAffine: ranges are ordered, scales positive, shifts and p not negative')
  const u = toFlat(uniform(options.key, [n, 6])) as readonly number[]
  const drawn = Array.from({ length: n }, (_, i) => {
    const at = (k: number): number => u[6 * i + k] as number
    if (at(0) >= p) return { angle: 0, translate: [0, 0] as const, scale: 1, shear: 0 }
    return {
      angle: a0 + (a1 - a0) * at(1),
      translate: [Math.round((2 * at(2) - 1) * mx * w), Math.round((2 * at(3) - 1) * my * h)] as const,
      scale: s0 + (s1 - s0) * at(4),
      shear: h0 + (h1 - h0) * at(5),
    }
  })
  const matrices = drawn.map((draw) => affineMatrix([h, w], { ...draw, shear: [draw.shear, 0] }))
  const items = matrices.map((matrix, i) => warpAnnotated(annotatedImage(data, i), matrix, options))
  return {
    data: annotatedData(data, items),
    truth: withLatents(input, {
      affine: stack(matrices, 0),
      angles: tensor(drawn.map((d) => d.angle)),
      translations: tensor(drawn.map((d) => [...d.translate])),
      scales: tensor(drawn.map((d) => d.scale)),
      shears: tensor(drawn.map((d) => d.shear)),
      keptBoxes: items.map((item) => item.kept),
    }),
  }
}
