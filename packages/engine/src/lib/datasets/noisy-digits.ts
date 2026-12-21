/**
 * Corrupted digit images with the clean ones kept: the digits of `strokeGlyphs` under additive Gaussian noise,
 * salt-and-pepper, speckle (noise that grows with the pixel) or an occluding square, at a chosen level. The task of a
 * denoising or inpainting model, with what was done to every pixel as truth.
 */

import { OmaiError } from '../base/index.ts'
import { type DatasetGenerator, generate, type ImageData, images, type Truth } from '../data/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  asTensor,
  cast,
  clip,
  floor,
  greaterEqual,
  less,
  logicalAnd,
  mul,
  ones,
  reshape,
  sliceAxis,
  sub,
  type Tensor,
  type TensorLike,
  type Value,
  where,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'
import { strokeGlyphs } from './stroke-glyphs.ts'

/** The kinds of corruption, in the order of the generator's knob. */
export const CORRUPTIONS: readonly ['gaussian', 'saltPepper', 'speckle', 'occlusion'] = [
  'gaussian',
  'saltPepper',
  'speckle',
  'occlusion',
]

/** A kind of corruption of images. */
export type Corruption = (typeof CORRUPTIONS)[number]

/**
 * Corrupt images with values in [0, 1]: `gaussian` adds noise of standard deviation `level`, `saltPepper` sets a fraction
 * `level` of the pixels to 0 or 1 in equal parts, `speckle` multiplies each pixel by `1 + level z`, and `occlusion`
 * blanks one square per image whose side is `level` of the image's shorter side (at least one pixel, none at level 0).
 * Results are clipped to [0, 1].
 *
 * @param key - The random key.
 * @param clean - The images `[n, height, width, channels]`.
 * @param kind - The corruption.
 * @param level - Its amount, at least 0 (and at most 1 for salt-and-pepper and occlusion).
 * @returns The corrupted images and a mask of the pixels the corruption could have changed (all of them for
 *   `gaussian` and `speckle`, the chosen ones for `saltPepper` and `occlusion`), `[n, height, width, 1]`.
 * @throws OmaiError with code `shape` for images that are not four-dimensional and `value` for a negative level.
 * @index function Corrupt images with Gaussian noise, salt and pepper, speckle or an occluding square.
 * @example
 * ```ts
 * import { corruptImages } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * import { zeros } from 'omai-engine/tensor'
 * corruptImages(key(0), zeros([2, 8, 8, 1]), 'occlusion', 0.5).touched.shape // => [2, 8, 8, 1]
 * ```
 */
export function corruptImages(
  key: Key,
  clean: TensorLike,
  kind: Corruption,
  level: number,
): { readonly noisy: Tensor; readonly touched: Tensor } {
  const x = asTensor(clean) as Tensor
  if (x.shape.length !== 4) throw new OmaiError('shape', `corruptImages: expected [n, h, w, c], got [${x.shape}]`)
  if (!(level >= 0)) throw new OmaiError('value', 'corruptImages: level must not be negative')
  const [n = 0, h = 0, w = 0] = x.shape
  const everywhere = ones([n, h, w, 1])
  if (kind === 'gaussian')
    return { noisy: clip(add(x, mul(normal(key, x.shape), level)), 0, 1) as Tensor, touched: everywhere }
  if (kind === 'speckle')
    return { noisy: clip(mul(x, add(1, mul(normal(key, x.shape), level))), 0, 1) as Tensor, touched: everywhere }
  if (kind === 'saltPepper') {
    const u = uniform(key, [n, h, w, 1])
    const noisy = where(less(u, level / 2), 0, where(less(u, level), 1, x))
    return { noisy: noisy as Tensor, touched: cast(less(u, level), 'float64') as Tensor }
  }
  // A square of whole pixels, its corner uniform over the places where it fits.
  const side = level === 0 ? 0 : Math.min(Math.max(1, Math.round(level * Math.min(h, w))), Math.min(h, w))
  const corner = uniform(key, [n, 2])
  const left = reshape(floor(mul(sliceAxis(corner, 1, 0, 1), w - side + 1)), [n, 1, 1, 1])
  const top = reshape(floor(mul(sliceAxis(corner, 1, 1, 2), h - side + 1)), [n, 1, 1, 1])
  const columns = reshape(arange(w), [1, 1, w, 1])
  const rows = reshape(arange(h), [1, h, 1, 1])
  const inColumns = logicalAnd(greaterEqual(columns, left), less(columns, add(left, side)))
  const inRows = logicalAnd(greaterEqual(rows, top), less(rows, add(top, side)))
  const hidden = logicalAnd(inColumns, inRows)
  return { noisy: where(hidden, 0, x) as Tensor, touched: cast(hidden, 'float64') as Tensor }
}

/** The truth of {@link noisyDigits}. */
export type NoisyDigitsTruth = Truth<
  {
    readonly paths?: Tensor
    readonly penWidth?: Tensor
    readonly clean: Tensor
    readonly corruption: Tensor
    readonly touched: Tensor
  },
  {
    readonly templates?: Value
    readonly pointCounts?: number[]
    readonly kind: 'gaussian' | 'occlusion' | 'saltPepper' | 'speckle'
    readonly level: number
  }
>

/**
 * Digits under corruption, with the clean images as truth. The digits are `strokeGlyphs` (`perClass` of each of
 * `classes`, drawn from jittered pen paths, without their own noise), corrupted by `kind` at `level` with
 * {@link corruptImages}. The truth has everything `strokeGlyphs` has (pen paths, pen width, templates), the clean
 * images, the corruption itself (noisy minus clean) and the mask of pixels it could have changed.
 *
 * @index dataset Stroke digits under Gaussian, salt-and-pepper, speckle or occlusion corruption, the clean images kept.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { noisyDigits } from 'omai-engine/datasets'
 * generate(noisyDigits, { knobs: { perClass: 2, size: 16 } }).data.images.shape // => [20, 16, 16, 1]
 * ```
 */
export const noisyDigits: DatasetGenerator<ImageData, NoisyDigitsTruth> = {
  name: 'noisyDigits',
  kind: 'image',
  description:
    'Digits drawn from pen paths under noise, salt and pepper, speckle or an occluding square, clean ones kept.',
  knobs: dict({
    perClass: int(1, 10_000, { default: 50, label: 'images per class', description: 'The images of each digit.' }),
    classes: int(2, 10, { default: 10, label: 'digits', description: 'How many digits, from 0.' }),
    size: int(8, 64, { default: 16, label: 'image side', description: 'The side of each square image in pixels.' }),
    jitter: real(0, 2, {
      default: 0.5,
      label: 'writer variation',
      description: 'The wobble of the path, the slant, scale, shift and pen width.',
    }),
    kind: choice([...CORRUPTIONS], {
      default: 'gaussian',
      label: 'corruption',
      description: 'Gaussian noise, salt and pepper, speckle (noise that grows with the pixel) or an occluding square.',
    }),
    level: real(0, 1, {
      default: 0.3,
      label: 'level',
      description:
        'The noise deviation, the fraction of pixels flipped, the speckle deviation or the occluder side as a fraction.',
    }),
  }),
  generate: (k, knobs) => {
    const inner = generate(strokeGlyphs, {
      key: foldIn(k, 0),
      knobs: {
        perClass: knobs['perClass'] as number,
        classes: knobs['classes'] as number,
        size: knobs['size'] as number,
        jitter: knobs['jitter'] as number,
        noise: 0,
      },
    })
    const clean = inner.truth.latents?.['clean'] as Tensor
    const kind = knobs['kind'] as Corruption
    const level = knobs['level'] as number
    const { noisy, touched } = corruptImages(foldIn(k, 1), clean, kind, level)
    return {
      data: images(noisy, {
        ...(inner.data.labels === undefined ? {} : { labels: inner.data.labels }),
        ...(inner.data.classes === undefined ? {} : { classes: inner.data.classes }),
        meta: stamp('noisyDigits', noisyDigits.description, knobs),
      }),
      truth: {
        latents: { ...inner.truth.latents, clean, corruption: sub(noisy, clean) as Tensor, touched },
        noiseScale: level,
        extra: { ...inner.truth.extra, kind, level },
      },
    }
  },
}
