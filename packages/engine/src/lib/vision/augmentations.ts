/**
 * Augmentations of images for self-supervised views, as data modifiers: random resized crops, colour jitter, random
 * greyscale, Gaussian blur and solarisation, the pieces of the SimCLR and BYOL pipelines, and `augmentedViews` to run a
 * pipeline twice on the same images. Each takes images `[n, h, w, c]` (values in [0, 1]) with a key, returns the changed
 * images and keeps the draws that made them (windows, factors, shifts, masks) in `truth.latents`. They sit in `vision`
 * rather than beside `withRandomCrop` because they resize, blur and convert colour with the vision routines, and the data
 * layer may not import them.
 */

import { OmaiError } from '../base/index.ts'
import { type Generated, type ImageData, imageDims, requireImages, withLatents } from '../data/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import { image as imageOps } from '../signal/index.ts'
import {
  add,
  clip,
  concat,
  greaterEqual,
  less,
  logicalAnd,
  matmul,
  mean,
  mod,
  mul,
  primalOf,
  reshape,
  sliceAxis,
  stack,
  sub,
  type Tensor,
  tensor,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import { movedAnnotations, withMoved } from './_moves.ts'
import { gaussianBlur } from './blur.ts'
import { hsvToRgb, rgbToHsv } from './colour.ts'

/** The image pixels replaced, the annotations left where they are. */
const withPixels = (data: ImageData, pixels: Value): ImageData => ({ ...data, images: primalOf(pixels) as Tensor })

/** The BT.601 luma weights as a column, so `matmul(x, LUMA)` is the grey of RGB images. */
const LUMA_COLUMN = tensor([[0.299], [0.587], [0.114]])

/** A per-image yes or no with probability p, as `[n]` booleans. */
const chance = (key: Key, n: number, p: number): Value => less(uniform(key, [n]), p)

const perImage = (x: Value): Value => reshape(x, [x.shape[0] ?? 1, 1, 1, 1])

function requireChance(p: number, name: string): void {
  if (!(p >= 0 && p <= 1)) throw new OmaiError('value', `${name}: p must be in [0, 1], got ${p}`)
}

/** Options of {@link withRandomResizedCrop}. */
export interface RandomResizedCropOptions {
  /** The side of the output in pixels, or `[height, width]`. */
  readonly size: number | readonly [number, number]
  /** The range of the crop's area as a share of the image's (default `[0.08, 1]`). */
  readonly scale?: readonly [number, number]
  /** The range of the crop's width over height, drawn log-uniformly (default `[3 / 4, 4 / 3]`). */
  readonly ratio?: readonly [number, number]
  readonly key: Key
}

/**
 * Random resized crops (torchvision's RandomResizedCrop, the first augmentation of SimCLR): for each image, up to ten
 * draws of an area share and an aspect ratio from the ranges give a window; the first that fits is placed uniformly in
 * the image, and when none fits the largest centred window within the ratio range is taken. The window is resized to
 * `size` bilinearly (with anti-aliasing when it shrinks). Boxes are cut to the window and scaled with it, those left
 * without area dropped; masks are cut and resized by nearest neighbour.
 *
 * @param input - Images and their truth.
 * @param options - Output size, area and ratio ranges, and key.
 * @returns The resized crops `[n, h, w, c]`; `truth.latents.cropBoxes` is `[n, 4]` as `[x0, y0, x1, y1]` in the
 *   original image's pixels.
 * @throws OmaiError with code `value` for an empty size or ranges that are not ordered inside (0, 1] and (0, infinity).
 * @concept data-augmentation
 * @reference Chen et al. (2020), A simple framework for contrastive learning of visual representations.
 * @index function Random resized crop augmentation.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { withRandomResizedCrop } from 'omai-engine/vision'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(images([[[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]]))
 * withRandomResizedCrop(d, { size: 8, key: key(0) }).data.images.shape // => [1, 8, 8, 1]
 * ```
 */
export function withRandomResizedCrop(input: Generated, options: RandomResizedCropOptions): Generated<ImageData> {
  const { data } = requireImages(input, 'withRandomResizedCrop')
  const { n, h, w, c } = imageDims(data)
  const [oh, ow] = typeof options.size === 'number' ? [options.size, options.size] : options.size
  const [s0, s1] = options.scale ?? [0.08, 1]
  const [r0, r1] = options.ratio ?? [3 / 4, 4 / 3]
  if (oh < 1 || ow < 1) throw new OmaiError('value', 'withRandomResizedCrop: the output needs a positive size')
  if (!(s0 > 0 && s0 <= s1 && s1 <= 1) || !(r0 > 0 && r0 <= r1))
    throw new OmaiError('value', 'withRandomResizedCrop: scale must lie in (0, 1] and ratio be positive, both ordered')
  const attempts = 10
  const u = uniform(options.key, [n, attempts, 4]).data
  const crops: Value[] = []
  const windows: (readonly [number, number, number, number])[] = []
  const moved: ReturnType<typeof movedAnnotations>[] = []
  for (let i = 0; i < n; i++) {
    let window: readonly [number, number, number, number] | undefined
    for (let t = 0; t < attempts && window === undefined; t++) {
      const at = (k: number): number => u[(i * attempts + t) * 4 + k] ?? 0
      const area = h * w * (s0 + (s1 - s0) * at(0))
      const ratio = Math.exp(Math.log(r0) + (Math.log(r1) - Math.log(r0)) * at(1))
      const cw = Math.round(Math.sqrt(area * ratio))
      const ch = Math.round(Math.sqrt(area / ratio))
      if (cw > 0 && cw <= w && ch > 0 && ch <= h)
        window = [Math.floor(at(3) * (w - cw + 1)), Math.floor(at(2) * (h - ch + 1)), cw, ch]
    }
    if (window === undefined) {
      const inRatio = w / h
      const cw = inRatio > r1 ? Math.round(h * r1) : w
      const ch = inRatio < r0 ? Math.round(w / r0) : h
      window = [Math.floor((w - cw) / 2), Math.floor((h - ch) / 2), cw, ch]
    }
    const [x0, y0, cw, ch] = window
    windows.push([x0, y0, x0 + cw, y0 + ch])
    const [sx, sy] = [ow / cw, oh / ch]
    moved.push(movedAnnotations(data, i, { a: sx, b: 0, c: 0, d: sy, tx: -x0 * sx, ty: -y0 * sy }, [oh, ow]))
    const image = reshape(sliceAxis(data.images, 0, i, i + 1), [h, w, c])
    crops.push(imageOps.resize(sliceAxis(sliceAxis(image, 0, y0, y0 + ch), 1, x0, x0 + cw), [oh, ow, c]))
  }
  return {
    data: withMoved(data, stack(crops, 0) as Tensor, moved),
    truth: withLatents(input, { cropBoxes: tensor(windows) }),
  }
}

/** Options of {@link withColourJitter}. */
export interface ColourJitterOptions {
  /** The brightness factor is drawn from `[max(0, 1 - b), 1 + b]` (default 0, unchanged). */
  readonly brightness?: number
  /** The contrast factor, from `[max(0, 1 - c), 1 + c]` (default 0). */
  readonly contrast?: number
  /** The saturation factor, from `[max(0, 1 - s), 1 + s]` (default 0). */
  readonly saturation?: number
  /** The hue shift in turns of the colour wheel, from `[-h, h]` with `h` at most 0.5 (default 0). */
  readonly hue?: number
  /** The chance that an image is jittered at all (default 1). */
  readonly p?: number
  readonly key: Key
}

/**
 * Colour jitter (torchvision's ColorJitter, SimCLR's strongest augmentation): with probability `p` an RGB image has
 * its brightness scaled, its contrast stretched about the mean grey level, its saturation scaled about the per-pixel grey
 * and its hue rotated on the colour wheel, in that order, each by a factor drawn per image; the result is clipped to
 * [0, 1]. The hue turn goes through HSV (`rgbToHsv` and `hsvToRgb`).
 *
 * @param input - RGB images `[n, h, w, 3]` with values in [0, 1].
 * @param options - Strengths, the chance of jittering and the key.
 * @returns The jittered images; `truth.latents` holds `jittered` (booleans) and the factors that were applied,
 *   `brightnessFactors`, `contrastFactors`, `saturationFactors` (1 when not jittered) and `hueShifts` in turns (0
 *   when not).
 * @throws OmaiError with code `shape` for images that are not RGB, `value` for a negative strength, a hue above 0.5 or
 *   a chance outside [0, 1].
 * @concept data-augmentation
 * @reference Chen et al. (2020), A simple framework for contrastive learning of visual representations.
 * @index function Colour jitter augmentation.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { withColourJitter } from 'omai-engine/vision'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(images([[[[0.2, 0.4, 0.6]]]]))
 * Array.from(withColourJitter(d, { brightness: 0, key: key(0) }).data.images.data) // => [0.2, 0.4, 0.6]
 * ```
 */
export function withColourJitter(input: Generated, options: ColourJitterOptions): Generated<ImageData> {
  const { data } = requireImages(input, 'withColourJitter')
  const { n, h, w, c } = imageDims(data)
  if (c !== 3) throw new OmaiError('shape', `withColourJitter: images must have 3 channels, got ${c}`)
  const [b, ct, s, hue, p] = [
    options.brightness ?? 0,
    options.contrast ?? 0,
    options.saturation ?? 0,
    options.hue ?? 0,
    options.p ?? 1,
  ]
  if (b < 0 || ct < 0 || s < 0) throw new OmaiError('value', 'withColourJitter: strengths must not be negative')
  if (!(hue >= 0 && hue <= 0.5)) throw new OmaiError('value', `withColourJitter: hue must be in [0, 0.5], got ${hue}`)
  requireChance(p, 'withColourJitter')
  const jittered = chance(foldIn(options.key, 0), n, p)
  const factor = (amount: number, stream: number): Value => {
    const lo = Math.max(0, 1 - amount)
    const drawn = add(mul(uniform(foldIn(options.key, stream), [n]), 1 + amount - lo), lo)
    return where(jittered, drawn, 1)
  }
  const [fb, fc, fs] = [factor(b, 1), factor(ct, 2), factor(s, 3)]
  const shifts = where(jittered, mul(sub(mul(uniform(foldIn(options.key, 4), [n]), 2), 1), hue), 0)
  const original: Value = data.images
  let x: Value = original
  if (b > 0) x = clip(mul(x, perImage(fb)), 0, 1)
  if (ct > 0) {
    const middle = mean(matmul(x, LUMA_COLUMN), [1, 2, 3], true)
    x = clip(add(mul(sub(x, middle), perImage(fc)), middle), 0, 1)
  }
  if (s > 0) {
    const grey = matmul(x, LUMA_COLUMN)
    x = clip(add(grey, mul(sub(x, grey), perImage(fs))), 0, 1)
  }
  if (hue > 0) {
    const turns = Array.from(toFlat(shifts))
    const rotated = turns.map((turn, i) => {
      const rgb = reshape(sliceAxis(x, 0, i, i + 1), [h, w, 3])
      if (turn === 0) return rgb
      const hsv = rgbToHsv(rgb)
      const wheel = mod(add(sliceAxis(hsv, 2, 0, 1), 360 * turn + 360), 360)
      return hsvToRgb(concat([wheel, sliceAxis(hsv, 2, 1, 3)], 2))
    })
    x = stack(rotated, 0)
  }
  // Images that were not drawn for jitter are the original pixels, bit for bit.
  x = where(perImage(jittered), x, original)
  return {
    data: withPixels(data, x),
    truth: withLatents(input, {
      jittered,
      brightnessFactors: fb,
      contrastFactors: fc,
      saturationFactors: fs,
      hueShifts: shifts,
    }),
  }
}

/** Options of {@link withRandomGreyscale}. */
export interface RandomGreyscaleOptions {
  /** The chance that an image is turned grey (default 0.1). */
  readonly p?: number
  readonly key: Key
}

/**
 * Random greyscale: with probability `p` an RGB image is replaced by its luma (BT.601 weights) copied to the three
 * channels. One-channel images are returned unchanged.
 *
 * @param input - Images `[n, h, w, c]` with 1 or 3 channels.
 * @param options - The chance and key.
 * @returns The images; `truth.latents.greyscaled` is the `[n]` mask of the images that were turned grey.
 * @throws OmaiError with code `shape` for other channel counts, `value` for a chance outside [0, 1].
 * @concept data-augmentation
 * @index function Random greyscale augmentation.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { withRandomGreyscale } from 'omai-engine/vision'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(images([[[[1, 0, 0]]]]))
 * Array.from(withRandomGreyscale(d, { p: 1, key: key(0) }).data.images.data) // => [0.299, 0.299, 0.299]
 * ```
 */
export function withRandomGreyscale(input: Generated, options: RandomGreyscaleOptions): Generated<ImageData> {
  const { data } = requireImages(input, 'withRandomGreyscale')
  const { n, c } = imageDims(data)
  const p = options.p ?? 0.1
  requireChance(p, 'withRandomGreyscale')
  if (c !== 1 && c !== 3) throw new OmaiError('shape', `withRandomGreyscale: images need 1 or 3 channels, got ${c}`)
  const grey = chance(options.key, n, p)
  if (c === 1) return { data, truth: withLatents(input, { greyscaled: mul(grey, 0) }) }
  const pixels = where(perImage(grey), matmul(data.images, LUMA_COLUMN), data.images)
  return { data: withPixels(data, pixels), truth: withLatents(input, { greyscaled: grey }) }
}

/** Options of {@link withGaussianBlur}. */
export interface GaussianBlurOptions {
  /** The range of the blur's standard deviation in pixels, drawn uniformly (default `[0.1, 2]`). */
  readonly sigma?: readonly [number, number]
  /** The kernel side as a share of the smaller image side, made odd (default 0.1, SimCLR's); at least 3 where the image allows. */
  readonly kernelFraction?: number
  /** The chance that an image is blurred (default 0.5). */
  readonly p?: number
  readonly key: Key
}

/**
 * Random Gaussian blur (SimCLR): with probability `p` each image is smoothed by a Gaussian of a standard deviation
 * drawn from `sigma`, on a square kernel of about a tenth of the image side (`vision.gaussianBlur`, reflected borders).
 *
 * @param input - Images `[n, h, w, c]`.
 * @param options - Sigma range, kernel share, chance and key.
 * @returns The images; `truth.latents` holds `blurred` (booleans) and `blurSigmas` (0 where not blurred).
 * @throws OmaiError with code `value` for a bad sigma range, kernel share or chance.
 * @concept data-augmentation
 * @reference Chen et al. (2020), A simple framework for contrastive learning of visual representations.
 * @index function Random Gaussian blur augmentation.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { withGaussianBlur } from 'omai-engine/vision'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(images([[[0, 0, 0], [0, 1, 0], [0, 0, 0]]]))
 * withGaussianBlur(d, { p: 0, key: key(0) }).data.images.shape // => [1, 3, 3, 1]
 * ```
 */
export function withGaussianBlur(input: Generated, options: GaussianBlurOptions): Generated<ImageData> {
  const { data } = requireImages(input, 'withGaussianBlur')
  const { n, h, w, c } = imageDims(data)
  const [lo, hi] = options.sigma ?? [0.1, 2]
  const fraction = options.kernelFraction ?? 0.1
  const p = options.p ?? 0.5
  if (!(lo > 0 && lo <= hi)) throw new OmaiError('value', 'withGaussianBlur: sigma must be an ordered positive range')
  if (!(fraction > 0)) throw new OmaiError('value', 'withGaussianBlur: kernelFraction must be positive')
  requireChance(p, 'withGaussianBlur')
  const side = Math.min(h, w)
  const odd = (m: number): number => (m % 2 === 1 ? m : m - 1)
  const kernel = Math.max(1, Math.min(odd(Math.max(3, Math.round(fraction * side))), odd(side)))
  const blurred = chance(foldIn(options.key, 0), n, p)
  const sigmas = where(blurred, add(mul(uniform(foldIn(options.key, 1), [n]), hi - lo), lo), 0)
  const [flags, widths] = [Array.from(toFlat(blurred)), Array.from(toFlat(sigmas))]
  const rows = flags.map((on, i) => {
    const image = reshape(sliceAxis(data.images, 0, i, i + 1), [h, w, c])
    return on ? reshape(gaussianBlur(image, [kernel, kernel], widths[i] ?? 1), [h, w, c]) : image
  })
  return {
    data: withPixels(data, stack(rows, 0)),
    truth: withLatents(input, { blurred, blurSigmas: sigmas }),
  }
}

/** Options of {@link withSolarize}. */
export interface SolarizeOptions {
  /** Pixels at or above this value are inverted (default 0.5). */
  readonly threshold?: number
  /** The chance that an image is solarised (default 0.2). */
  readonly p?: number
  readonly key: Key
}

/**
 * Random solarisation: with probability `p` every pixel value at or above the threshold of an image is inverted
 * (`1 - x`), the rest left alone (BYOL's last augmentation; images are in [0, 1]).
 *
 * @param input - Images `[n, h, w, c]` with values in [0, 1].
 * @param options - Threshold, chance and key.
 * @returns The images; `truth.latents.solarized` is the `[n]` mask of the images that were solarised.
 * @throws OmaiError with code `value` for a chance outside [0, 1].
 * @concept data-augmentation
 * @index function Random solarisation augmentation.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { withSolarize } from 'omai-engine/vision'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(images([[[0.25, 0.75]]]))
 * Array.from(withSolarize(d, { p: 1, key: key(0) }).data.images.data) // => [0.25, 0.25]
 * ```
 */
export function withSolarize(input: Generated, options: SolarizeOptions): Generated<ImageData> {
  const { data } = requireImages(input, 'withSolarize')
  const { n } = imageDims(data)
  const p = options.p ?? 0.2
  requireChance(p, 'withSolarize')
  const solarized = chance(options.key, n, p)
  const invert = logicalAnd(perImage(solarized), greaterEqual(data.images, options.threshold ?? 0.5))
  return {
    data: withPixels(data, where(invert, sub(1, data.images), data.images)),
    truth: withLatents(input, { solarized }),
  }
}

/** An augmentation pipeline: images and a key in, the augmented images out. */
export type ImagePipeline = (input: Generated<ImageData>, key: Key) => Generated<ImageData>

/**
 * Two views of every image, the input of every joint-embedding method (SimCLR, BYOL, DINO, VICReg): the pipeline is
 * run twice on the same images with two independent keys.
 *
 * @param input - Images and their truth.
 * @param pipeline - The augmentation, a function of the images and a key.
 * @param key - The key; the views use `foldIn(key, 0)` and `foldIn(key, 1)`.
 * @returns `first` and `second`, each the pipeline's output with its own drawn parameters in `truth.latents`.
 * @concept data-augmentation
 * @index function Two augmented views of every image for joint-embedding methods.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { augmentedViews, withSolarize } from 'omai-engine/vision'
 * import { key } from 'omai-engine/random'
 * const d = asGenerated(images([[[0.25, 0.75]], [[0.5, 0.5]]]))
 * const { first, second } = augmentedViews(d, (x, k) => withSolarize(x, { p: 0.5, key: k }), key(0))
 * [first.data.images.shape, second.data.images.shape] // => [[2, 1, 2, 1], [2, 1, 2, 1]]
 * ```
 */
export function augmentedViews(
  input: Generated,
  pipeline: ImagePipeline,
  key: Key,
): { readonly first: Generated<ImageData>; readonly second: Generated<ImageData> } {
  const images = requireImages(input, 'augmentedViews')
  return { first: pipeline(images, foldIn(key, 0)), second: pipeline(images, foldIn(key, 1)) }
}
