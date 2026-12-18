/**
 * Random geometric and photometric augmentations on the warps of `_moves.ts`: random affine maps and rotations, and
 * the automatic policies RandAugment (Cubuk et al. 2020) and TrivialAugment (Müller and Hutter 2021) over their
 * fourteen operations, with torchvision's magnitudes. Images are `[n, h, w, c]` with values in [0, 1]; boxes and masks
 * move with the pixels, and the draws are kept in `truth.latents`. The affine map and RandAugment here (`withMovedAffine`,
 * `withMovedRandAugment`, `augmentMovedImage`) do what `withRandomAffine` of `random-affine.ts` and `withRandAugment`
 * of `rand-augment.ts` do, one operation list at a time instead of as a stepped algorithm; rotation and TrivialAugment
 * exist only here.
 */

import { OmaiError } from '../base/index.ts'
import { type Generated, type ImageData, imageDims, requireImages, withLatents } from '../data/index.ts'
import { foldIn, type Key, uniform } from '../random/index.ts'
import {
  add,
  bincount,
  cast,
  clip,
  concat,
  cumsum,
  div,
  floor,
  greater,
  greaterEqual,
  item,
  maskedSelect,
  matmul,
  max,
  mean,
  min,
  minimum,
  mul,
  reshape,
  sliceAxis,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tensor,
  toFlat,
  where,
  zeros,
} from '../tensor/index.ts'
import { type Affine, movedAnnotations, type WarpOptions, warpImage, withMoved } from './_moves.ts'

/** A range: a number `a` for `[-a, a]`, or the two ends. */
export type SymmetricRange = number | readonly [number, number]

const ends = (r: SymmetricRange | undefined): [number, number] =>
  r === undefined ? [0, 0] : typeof r === 'number' ? [-Math.abs(r), Math.abs(r)] : [r[0], r[1]]

/** The affine that applies `[[a, b], [c, d]]` about the image's centre and then shifts. */
function aboutCentre(a: number, b: number, c: number, d: number, h: number, w: number, dx = 0, dy = 0): Affine {
  const [cx, cy] = [w / 2, h / 2]
  return { a, b, c, d, tx: cx + dx - a * cx - b * cy, ty: cy + dy - c * cx - d * cy }
}

const imageAt = (data: ImageData, i: number): Tensor => {
  const { h, w, c } = imageDims(data)
  return reshape(sliceAxis(data.images, 0, i, i + 1), [h, w, c]) as Tensor
}

/** Options of {@link withMovedAffine}. */
export interface MovedAffineOptions extends WarpOptions {
  /** The rotation in degrees, clockwise as seen (default none). */
  readonly degrees?: SymmetricRange
  /** The largest shift as shares of the width and the height; each image's shift is a whole number of pixels. */
  readonly translate?: readonly [number, number]
  /** The range of the scale factor (default `[1, 1]`). */
  readonly scale?: readonly [number, number]
  /** The horizontal shear angle in degrees (default none). */
  readonly shear?: SymmetricRange
  readonly key: Key
}

/**
 * Random affine maps (torchvision's RandomAffine): each image is sheared, rotated and scaled about its centre and then
 * shifted, by its own draws. Pixels from outside take `fill`; boxes become the upright boxes of their mapped corners.
 *
 * @param input - Images and their truth.
 * @param options - The ranges, the fill, the interpolation and a key.
 * @returns The images; `truth.latents` holds `matrices` `[n, 2, 3]` mapping a point `(x, y)` of the image to where it
 *   goes, `angles`, `scales`, `shears` in degrees and `shifts` `[n, 2]` in pixels.
 * @index function Random affine augmentation that moves boxes and masks.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { withMovedAffine } from 'omai-engine/vision'
 * const d = asGenerated(images([[[1, 2], [3, 4]]]))
 * Array.from(withMovedAffine(d, { degrees: [90, 90], key: key(0) }).data.images.data) // => [3, 1, 4, 2]
 * ```
 */
export function withMovedAffine(input: Generated, options: MovedAffineOptions): Generated<ImageData> {
  const { data } = requireImages(input, 'withMovedAffine')
  const { n, h, w, c } = imageDims(data)
  const [degrees, shears] = [ends(options.degrees), ends(options.shear)]
  const [s0, s1] = options.scale ?? [1, 1]
  const [fx, fy] = options.translate ?? [0, 0]
  if (!(s0 > 0 && s0 <= s1))
    throw new OmaiError('value', 'withMovedAffine: the scale range must be positive and ordered')
  const u = toFlat(uniform(options.key, [n, 5]))
  const between = (lo: number, hi: number, draw: number): number => lo + (hi - lo) * draw
  const draws = Array.from({ length: n }, (_, i) => {
    const [a = 0, b = 0, s = 0, x = 0, y = 0] = u.slice(5 * i, 5 * i + 5)
    const angle = between(degrees[0], degrees[1], a)
    const shear = between(shears[0], shears[1], b)
    const scale = between(s0, s1, s)
    const dx = Math.round(between(-fx * w, fx * w, x))
    const dy = Math.round(between(-fy * h, fy * h, y))
    const [cos, sin] = [Math.cos((angle * Math.PI) / 180), Math.sin((angle * Math.PI) / 180)]
    const t = Math.tan((shear * Math.PI) / 180)
    const map = aboutCentre(scale * cos, scale * (-cos * t - sin), scale * sin, scale * (-sin * t + cos), h, w, dx, dy)
    return { angle, shear, scale, dx, dy, map }
  })
  const images = draws.map((d, i) => warpImage(imageAt(data, i), d.map, [h, w], c, options))
  const moved = draws.map((d, i) => movedAnnotations(data, i, d.map, [h, w]))
  return {
    data: withMoved(data, stack(images) as Tensor, moved),
    truth: withLatents(input, {
      matrices: tensor(
        draws.map(({ map: m }) => [
          [m.a, m.b, m.tx],
          [m.c, m.d, m.ty],
        ]),
      ),
      angles: tensor(draws.map((d) => d.angle)),
      scales: tensor(draws.map((d) => d.scale)),
      shears: tensor(draws.map((d) => d.shear)),
      shifts: tensor(draws.map((d) => [d.dx, d.dy])),
    }),
  }
}

/** Options of {@link withRandomRotation}. */
export interface RandomRotationOptions extends WarpOptions {
  /** The rotation in degrees. */
  readonly degrees: SymmetricRange
  readonly key: Key
}

/**
 * Random rotations about the image centre, each image by its own angle: {@link withMovedAffine} with a rotation only.
 *
 * @param input - Images and their truth.
 * @param options - The angle range, the fill, the interpolation and a key.
 * @returns The images; `truth.latents.angles` is `[n]` in degrees.
 * @index function Random rotation augmentation of images.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { withRandomRotation } from 'omai-engine/vision'
 * const d = asGenerated(images([[[1, 2], [3, 4]]]))
 * Array.from(withRandomRotation(d, { degrees: [180, 180], key: key(0) }).data.images.data) // => [4, 3, 2, 1]
 * ```
 */
export function withRandomRotation(input: Generated, options: RandomRotationOptions): Generated<ImageData> {
  return withMovedAffine(input, options)
}

/** The operations of the automatic augmentation policies, in torchvision's order. */
export const AUGMENT_OPS = [
  'identity',
  'shearX',
  'shearY',
  'translateX',
  'translateY',
  'rotate',
  'brightness',
  'colour',
  'contrast',
  'sharpness',
  'posterize',
  'solarize',
  'autocontrast',
  'equalize',
] as const

/** One of {@link AUGMENT_OPS}. */
export type AugmentOp = (typeof AUGMENT_OPS)[number]

/** Luma weights as torchvision's `rgb_to_grayscale` has them. */
const GREY = tensor([[0.2989], [0.587], [0.114]])

/** `ratio a + (1 - ratio) b`, kept in [0, 1]. */
const blend = (a: TensorLike, b: TensorLike, ratio: number): Tensor =>
  clip(add(mul(a, ratio), mul(b, 1 - ratio)), 0, 1) as Tensor

/** A 3 by 3 smoothing (the centre weighs 5 of 13) of the inner pixels; the border pixels are left as they are. */
function smoothed(img: Tensor, h: number, w: number): Tensor {
  const window = (dy: number, dx: number): Tensor =>
    sliceAxis(sliceAxis(img, 0, dy, dy + h - 2), 1, dx, dx + w - 2) as Tensor
  let total = mul(window(1, 1), 4)
  for (const dy of [0, 1, 2]) for (const dx of [0, 1, 2]) total = add(total, window(dy, dx))
  const rows = sliceAxis(img, 0, 1, h - 1)
  const middle = concat([sliceAxis(rows, 1, 0, 1), div(total, 13), sliceAxis(rows, 1, w - 1, w)], 1)
  return concat([sliceAxis(img, 0, 0, 1), middle, sliceAxis(img, 0, h - 1, h)], 0) as Tensor
}

/** The 8-bit level of each value, as torchvision converts floats. */
const levels = (img: Tensor): Tensor => minimum(floor(mul(img, 255.999)), 255) as Tensor

/** Histogram equalisation of one channel `[h, w, 1]` at 8 bits (PIL's). */
function equalised(channel: Tensor): Tensor {
  const u = cast(reshape(levels(channel), [-1]), 'int32') as Tensor<'int32'>
  const counts = cast(bincount(u, 256), 'float64') as Tensor
  const used = maskedSelect(counts, greater(counts, 0)) as Tensor
  const k = used.shape[0] as number
  const step = Math.floor((item(sum(used)) - item(sliceAxis(used, 0, k - 1, k))) / 255)
  if (step === 0) return channel
  const table = floor(div(add(cumsum(counts, 0), Math.floor(step / 2)), step))
  const shifted = minimum(concat([zeros([1]), sliceAxis(table, 0, 0, 255)], 0), 255)
  return reshape(div(take(shifted as Tensor, u, 0), 255), channel.shape) as Tensor
}

/** A photometric operation on one image `[h, w, c]`. */
function recolour(img: Tensor, op: AugmentOp, value: number): Tensor {
  const [h = 0, w = 0, c = 1] = img.shape
  const grey = (): Tensor => (c === 3 ? (matmul(img, GREY) as Tensor) : img)
  const channels = (f: (x: Tensor) => Tensor): Tensor =>
    concat(
      Array.from({ length: c }, (_, q) => f(sliceAxis(img, 2, q, q + 1) as Tensor)),
      2,
    ) as Tensor
  switch (op) {
    case 'brightness':
      return blend(img, 0, 1 + value)
    case 'contrast':
      return blend(img, mean(grey()), 1 + value)
    case 'colour':
      return c === 3 ? blend(img, grey(), 1 + value) : img
    case 'sharpness':
      return h <= 2 || w <= 2 ? img : blend(img, smoothed(img, h, w), 1 + value)
    case 'posterize': {
      const step = 2 ** (8 - value)
      return div(mul(floor(div(levels(img), step)), step), 255) as Tensor
    }
    case 'solarize':
      return where(greaterEqual(img, value), sub(1, img), img) as Tensor
    case 'autocontrast': {
      const lo = min(img, [0, 1])
      const spread = sub(max(img, [0, 1]), lo)
      const varies = greater(spread, 0)
      const scale = where(varies, div(1, where(varies, spread, 1)), 1)
      return clip(mul(sub(img, where(varies, lo, 0)), scale), 0, 1) as Tensor
    }
    case 'equalize':
      return channels(equalised)
    default:
      return img
  }
}

/** The affine of a geometric operation, or nothing for a photometric one. */
function geometry(op: AugmentOp, value: number, h: number, w: number): Affine | undefined {
  switch (op) {
    case 'shearX':
      return aboutCentre(1, value, 0, 1, h, w)
    case 'shearY':
      return aboutCentre(1, 0, value, 1, h, w)
    case 'translateX':
      return { a: 1, b: 0, c: 0, d: 1, tx: value, ty: 0 }
    case 'translateY':
      return { a: 1, b: 0, c: 0, d: 1, tx: 0, ty: value }
    case 'rotate': {
      const r = (value * Math.PI) / 180
      return aboutCentre(Math.cos(r), -Math.sin(r), Math.sin(r), Math.cos(r), h, w)
    }
    default:
      return undefined
  }
}

/**
 * One operation of the automatic augmentation policies on one image. `value` is the operation's own parameter: the
 * shear coefficient; the shift in pixels; the angle in degrees; the change of the factor (the factor is `1 + value`) for
 * brightness, colour, contrast and sharpness; the bits kept by posterize; the threshold of solarize. Identity,
 * autocontrast and equalize ignore it.
 *
 * @param image - An image `[h, w, c]` with values in [0, 1].
 * @param op - The operation.
 * @param value - Its parameter.
 * @param options - How a geometric operation fills and interpolates.
 * @returns The new image.
 * @index function One augmentation operation of RandAugment on an image.
 * @example
 * ```ts
 * import { tensor, toArray } from 'omai-engine/tensor'
 * import { augmentMovedImage } from 'omai-engine/vision'
 * toArray(augmentMovedImage(tensor([[[0.25], [0.75]]]), 'solarize', 0.5)) // => [[[0.25], [0.25]]]
 * ```
 */
export function augmentMovedImage(image: TensorLike, op: AugmentOp, value: number, options: WarpOptions = {}): Tensor {
  const img = (Array.isArray(image) ? tensor(image as number[][][]) : image) as Tensor
  const [h = 0, w = 0, c = 1] = img.shape
  const map = geometry(op, value, h, w)
  return map === undefined ? recolour(img, op, value) : warpImage(img, map, [h, w], c, options)
}

/** The largest magnitude of each signed operation under a policy, and its bits and threshold at a magnitude bin. */
interface Policy {
  readonly shear: number
  readonly shift: (side: number) => number
  readonly angle: number
  readonly factor: number
  readonly posterize: number
}

const RAND: Policy = { shear: 0.3, shift: (side) => (150 / 331) * side, angle: 30, factor: 0.9, posterize: 4 }
const TRIVIAL: Policy = { shear: 0.99, shift: () => 32, angle: 135, factor: 0.99, posterize: 6 }
const BINS = 31

/** The parameter of an operation at a magnitude bin of 0 to 30, with its sign. */
function magnitudeOf(op: AugmentOp, bin: number, sign: number, policy: Policy, h: number, w: number): number {
  const share = bin / (BINS - 1)
  switch (op) {
    case 'shearX':
    case 'shearY':
      return sign * policy.shear * share
    case 'translateX':
      return sign * Math.trunc(policy.shift(w) * share)
    case 'translateY':
      return sign * Math.trunc(policy.shift(h) * share)
    case 'rotate':
      return sign * policy.angle * share
    case 'brightness':
    case 'colour':
    case 'contrast':
    case 'sharpness':
      return sign * policy.factor * share
    case 'posterize':
      return 8 - Math.round(bin / ((BINS - 1) / policy.posterize))
    case 'solarize':
      return 1 - share
    default:
      return 0
  }
}

/** Run a list of operations on every image: `plan(i)` gives the operations of image i with their parameters. */
function applyPlans(
  input: Generated,
  name: string,
  plan: (i: number, h: number, w: number) => readonly (readonly [number, number])[],
  options: WarpOptions,
): Generated<ImageData> {
  const { data } = requireImages(input, name)
  const { n, h, w, c } = imageDims(data)
  const plans = Array.from({ length: n }, (_, i) => plan(i, h, w))
  let now: ImageData = data
  const rounds = plans[0]?.length ?? 0
  for (let r = 0; r < rounds; r++) {
    const images: Tensor[] = []
    const moved: ReturnType<typeof movedAnnotations>[] = []
    for (let i = 0; i < n; i++) {
      const [op = 0, value = 0] = plans[i]?.[r] ?? []
      const map = geometry(AUGMENT_OPS[op] as AugmentOp, value, h, w)
      images.push(
        map === undefined
          ? recolour(imageAt(now, i), AUGMENT_OPS[op] as AugmentOp, value)
          : warpImage(imageAt(now, i), map, [h, w], c, options),
      )
      moved.push(movedAnnotations(now, i, map ?? { a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0 }, [h, w]))
    }
    now = withMoved(now, stack(images) as Tensor, moved)
  }
  return {
    data: now,
    truth: withLatents(input, {
      augmentOps: tensor(
        plans.map((p) => p.map(([op]) => op)),
        { dtype: 'int32' },
      ),
      augmentValues: tensor(plans.map((p) => p.map(([, v]) => v))),
    }),
  }
}

/** Options of {@link withMovedRandAugment}. */
export interface MovedRandAugmentOptions {
  /** How many operations each image gets, one after another (default 2). */
  readonly n?: number
  /** The strength of every operation, a bin of 0 to 30 (default 9). */
  readonly magnitude?: number
  readonly fill?: number
  readonly order?: 0 | 1
  readonly key: Key
}

/**
 * RandAugment: each image gets `n` operations drawn uniformly from the fourteen of {@link AUGMENT_OPS}, all at one
 * magnitude, a signed one turning either way with even odds. Two numbers tune the whole policy.
 *
 * @param input - Images with values in [0, 1] and their truth.
 * @param options - The number of operations, the magnitude, the fill and a key.
 * @returns The images; `truth.latents` holds `augmentOps` `[images, n]` (positions in `AUGMENT_OPS`) and
 *   `augmentValues` `[images, n]` (each operation's parameter).
 * @throws OmaiError `value` for a magnitude outside 0 to 30 or no operation.
 * @reference E. D. Cubuk, B. Zoph, J. Shlens and Q. V. Le, RandAugment (NeurIPS 2020).
 * @index function RandAugment policy over fourteen image operations.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { withMovedRandAugment } from 'omai-engine/vision'
 * const d = asGenerated(images([[[0.1, 0.5], [0.9, 0.3]]]))
 * withMovedRandAugment(d, { n: 3, key: key(0) }).data.images.shape // => [1, 2, 2, 1]
 * ```
 */
export function withMovedRandAugment(input: Generated, options: MovedRandAugmentOptions): Generated<ImageData> {
  const count = options.n ?? 2
  const bin = options.magnitude ?? 9
  if (!(Number.isInteger(count) && count >= 1))
    throw new OmaiError('value', 'withMovedRandAugment: n must be at least 1')
  if (!(Number.isInteger(bin) && bin >= 0 && bin < BINS))
    throw new OmaiError('value', 'withMovedRandAugment: the magnitude is a whole number from 0 to 30')
  return applyPlans(
    input,
    'withMovedRandAugment',
    (i, h, w) => {
      const u = toFlat(uniform(foldIn(options.key, i), [count, 2]))
      return Array.from({ length: count }, (_, r) => {
        const op = Math.floor((u[2 * r] as number) * AUGMENT_OPS.length)
        const sign = (u[2 * r + 1] as number) < 0.5 ? -1 : 1
        return [op, magnitudeOf(AUGMENT_OPS[op] as AugmentOp, bin, sign, RAND, h, w)] as const
      })
    },
    options,
  )
}

/** Options of {@link withTrivialAugment}. */
export interface TrivialAugmentOptions {
  readonly fill?: number
  readonly order?: 0 | 1
  readonly key: Key
}

/**
 * TrivialAugment (the wide space): each image gets one operation drawn uniformly, at a magnitude bin drawn uniformly.
 * There is nothing to tune.
 *
 * @param input - Images with values in [0, 1] and their truth.
 * @param options - The fill and a key.
 * @returns The images; `truth.latents` holds `augmentOps` and `augmentValues`, `[images, 1]`.
 * @reference S. G. Müller and F. Hutter, TrivialAugment: tuning-free yet state-of-the-art data augmentation (ICCV 2021).
 * @index function TrivialAugment: one random image operation at random strength.
 * @example
 * ```ts
 * import { asGenerated, images } from 'omai-engine/data'
 * import { key } from 'omai-engine/random'
 * import { withTrivialAugment } from 'omai-engine/vision'
 * const d = asGenerated(images([[[0.1, 0.5], [0.9, 0.3]]]))
 * withTrivialAugment(d, { key: key(0) }).data.images.shape // => [1, 2, 2, 1]
 * ```
 */
export function withTrivialAugment(input: Generated, options: TrivialAugmentOptions): Generated<ImageData> {
  return applyPlans(
    input,
    'withTrivialAugment',
    (i, h, w) => {
      const [a = 0, b = 0, s = 0] = toFlat(uniform(foldIn(options.key, i), [3]))
      const op = Math.floor(a * AUGMENT_OPS.length)
      const bin = Math.floor(b * BINS)
      return [[op, magnitudeOf(AUGMENT_OPS[op] as AugmentOp, bin, s < 0.5 ? -1 : 1, TRIVIAL, h, w)] as const]
    },
    options,
  )
}
